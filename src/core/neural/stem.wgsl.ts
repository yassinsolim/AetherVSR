import type { Activation } from './activation.js';

export interface StemShaderConfig {
  /** Output feature width. Must be a multiple of 4 for the packed layout. */
  readonly outChannels: number;
  /**
   * Kernel size. Odd, so the padding that keeps the layer same-resolution is
   * `(kernel - 1) / 2`. Defaults to 3; the selected architecture uses 5.
   */
  readonly kernel?: number;
  /** Output pixels per invocation along x and y. */
  readonly blockX: number;
  readonly blockY: number;
  readonly tileX: number;
  readonly tileY: number;
  readonly useF16: boolean;
  /** `relu` matches most SR stems; `none` leaves the projection linear. */
  readonly activation: Activation;
}

/**
 * Fused 3x3 convolution straight from the ingest texture into packed
 * activations: `RGB texture -> C_out feature tensor`, one pass.
 *
 * ## Why fused
 *
 * The obvious route is two passes — convert the texture to a packed C4 buffer,
 * then run the generic C4->C16 convolution. That works, and it is measured
 * against this, but it writes and re-reads a whole activation buffer for no
 * arithmetic reason.
 *
 * ## Staging
 *
 * The kernel footprints of neighbouring outputs overlap almost entirely, so each
 * workgroup loads its texels once into workgroup memory, already normalised, and
 * every invocation convolves from there. At a 5x5 kernel, a 2x2 block and an 8x8
 * workgroup that is 400 texture loads per 256 outputs instead of 6400.
 *
 * ## Weight layout
 *
 * `array<vec4<T>>` indexed `[oc * 9 + tap]`, each vector holding
 * `(wr, wg, wb, 0)`. One `dot` of a staged RGB texel consumes a whole tap for one
 * output channel. No channel loop, no swizzling.
 *
 * ## Padding
 *
 * Zero padding sized to keep the layer same-resolution: `(kernel - 1) / 2`,
 * so 1 for a 3x3 and 2 for a 5x5. This matches `Conv2d(..., padding=pad)` in
 * PyTorch. Clamp-to-edge would avoid a dark border ring but would then disagree
 * with the reference the weights were trained under, which is the more
 * expensive kind of wrong.
 */
export function buildStemShader(config: StemShaderConfig): string {
  const { outChannels, blockX, blockY, tileX, tileY, useF16, activation } = config;
  const kernel = config.kernel ?? 3;
  if (kernel % 2 !== 1 || kernel < 1) {
    throw new Error(`stem kernel must be odd and positive, got ${kernel}`);
  }
  const pad = (kernel - 1) / 2;
  const taps = kernel * kernel;

  if (outChannels % 4 !== 0) {
    throw new Error(`stem requires outChannels % 4 === 0, got ${outChannels}`);
  }
  if (!Number.isInteger(blockX) || blockX < 1 || !Number.isInteger(blockY) || blockY < 1) {
    throw new Error(`stem requires blockX and blockY >= 1, got ${blockX}x${blockY}`);
  }

  const T = useF16 ? 'f16' : 'f32';
  const V = `vec4<${T}>`;
  const enable = useF16 ? 'enable f16;\n' : '';
  const groups = outChannels / 4;
  const tileW = tileX * blockX + 2 * pad;
  const tileH = tileY * blockY + 2 * pad;
  const each = <R,>(n: number, f: (k: number) => R): R[] => Array.from({ length: n }, (_, k) => f(k));

  const activate = (expr: string): string => {
    switch (activation) {
      case 'relu':
        return `max(${expr}, ${T}(0.0))`;
      case 'tanh':
        return `tanh(${expr})`;
      case 'none':
        return expr;
    }
  };

  // acc[oc][m][i]. Flattened to scalars so they stay in registers.
  const accDecl = each(outChannels, (oc) =>
    each(blockY, (m) =>
      each(blockX, (i) => `  var acc${oc}_${m}_${i}: ${T} = biases[${oc}u];`).join('\n'),
    ).join('\n'),
  ).join('\n');

  // One staged texel per (row, column, tap), reused across every output channel.
  const macBody = each(blockY, (m) =>
    each(blockX, (i) => {
      const load = `      let s${m}_${i} = tile[at + ${m * tileW + i}u];`;
      const dots = each(outChannels, (oc) => `      acc${oc}_${m}_${i} += dot(w${oc}, s${m}_${i});`).join(
        '\n',
      );
      return `${load}\n${dots}`;
    }).join('\n'),
  ).join('\n');

  const weightLoads = each(
    outChannels,
    (oc) => `      let w${oc} = weights[${oc}u * TAPS + tap].xyz;`,
  ).join('\n');

  const stores = each(blockY, (m) => {
    const body = each(groups, (g) =>
      each(blockX, (i) => {
        const lanes = each(4, (l) => activate(`acc${g * 4 + l}_${m}_${i}`)).join(', ');
        return (
          `      if (x + ${i}u < W) { ` +
          `output[${g}u * W * H + y * W + x + ${i}u] = ${V}(${lanes}); }`
        );
      }).join('\n'),
    ).join('\n');
    return `  {\n    let y = outY + ${m}u;\n    if (y < H) {\n${body}\n    }\n  }`;
  }).join('\n');

  return /* wgsl */ `${enable}
const OUT_C: u32 = ${outChannels}u;
const KERNEL: u32 = ${kernel}u;
const TAPS: u32 = ${taps}u;
const BLOCK_X: u32 = ${blockX}u;
const BLOCK_Y: u32 = ${blockY}u;
const TILE_W: u32 = ${tileW}u;
const TILE_N: u32 = ${tileW * tileH}u;

struct Params {
  width: u32,
  height: u32,
  // Per-channel input transform applied before the convolution:
  //   value = (sample - mean) * scale
  // Networks trained on [0,1] RGB use mean 0, scale 1. Networks trained with a
  // dataset mean subtracted carry it here so no separate pass is needed.
  mean: vec4<f32>,
  scale: vec4<f32>,
};

@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var<storage, read> weights: array<${V}>;
@group(0) @binding(2) var<storage, read> biases: array<${T}>;
@group(0) @binding(3) var<storage, read_write> output: array<${V}>;
@group(0) @binding(4) var<uniform> params: Params;

var<workgroup> tile: array<vec3<${T}>, ${tileW * tileH}>;

@compute @workgroup_size(${tileX}, ${tileY}, 1)
fn main(
  @builtin(global_invocation_id) gid: vec3u,
  @builtin(local_invocation_id) lid: vec3u,
  @builtin(local_invocation_index) lindex: u32,
  @builtin(workgroup_id) wid: vec3u,
) {
  let W = params.width;
  let H = params.height;

  // Zero outside the image, matching Conv2d(padding=pad). Only RGB is staged: a
  // decoder surface may deliver anything in alpha.
  let origin = vec2i(wid.xy * vec2u(${tileX * blockX}u, ${tileY * blockY}u)) - ${pad};
  for (var i = lindex; i < TILE_N; i += ${tileX * tileY}u) {
    let p = origin + vec2i(i32(i % TILE_W), i32(i / TILE_W));
    var v = vec3<${T}>();
    if (all(p >= vec2i(0)) && p.x < i32(W) && p.y < i32(H)) {
      v = vec3<${T}>((textureLoad(src, p, 0).rgb - params.mean.rgb) * params.scale.rgb);
    }
    tile[i] = v;
  }
  workgroupBarrier();

  let x = gid.x * BLOCK_X;
  let outY = gid.y * BLOCK_Y;

${accDecl}

  for (var ky = 0u; ky < KERNEL; ky++) {
    for (var kx = 0u; kx < KERNEL; kx++) {
      let tap = ky * KERNEL + kx;
      let at = (lid.y * BLOCK_Y + ky) * TILE_W + lid.x * BLOCK_X + kx;
${weightLoads}
${macBody}
    }
  }

${stores}
}
`;
}

/**
 * Planar `[oc][ic][tap]` stem weights (ic = 3, RGB) -> `[oc][tap]` vec4 with the
 * unused alpha lane zeroed.
 *
 * Runs once at model load. The alpha lane is explicitly zero so the fetch's
 * alpha can never contribute regardless of what the decoder put there.
 */
export function packStemWeights(
  planar: Float32Array,
  outChannels: number,
  kernel = 3,
): Float32Array<ArrayBuffer> {
  const taps = kernel * kernel;
  const expected = outChannels * 3 * taps;
  if (planar.length !== expected) {
    throw new Error(`stem weights must be ${expected} elements (oc*3*${taps}), got ${planar.length}`);
  }
  const out = new Float32Array(new ArrayBuffer(outChannels * taps * 4 * 4));
  for (let oc = 0; oc < outChannels; oc++) {
    for (let ic = 0; ic < 3; ic++) {
      for (let tap = 0; tap < taps; tap++) {
        out[(oc * taps + tap) * 4 + ic] = planar[(oc * 3 + ic) * taps + tap] as number;
      }
    }
  }
  return out;
}
