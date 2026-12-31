export interface UpsampleHeadShaderConfig {
  /** Low-resolution feature width. Multiple of 4. */
  readonly inChannels: number;
  readonly useF16: boolean;
  readonly format: 'rgba8unorm' | 'rgba16float';
  /** Output pixels per invocation along each axis, at high resolution. Even. */
  readonly blockX: number;
  readonly blockY: number;
  readonly tileX: number;
  readonly tileY: number;
  /**
   * Add a nearest-upsampled copy of the source image to the head's output, so
   * the network learns a residual rather than the whole picture. Nearest is
   * exactly reproducible in the reference implementation and exactly
   * shift-equivariant in whole low-resolution pixels.
   */
  readonly globalResidual: boolean;
}

const each = <R,>(n: number, f: (k: number) => R): R[] => Array.from({ length: n }, (_, k) => f(k));

/**
 * Resize-convolution reconstruction: nearest 2x upsample of the feature map,
 * then a 3x3 convolution to RGB at high resolution, in one pass.
 *
 * ## The fold
 *
 * After a nearest 2x upsample the nine taps of an output pixel land on only
 * 2x2 distinct low-resolution pixels, and which taps share a pixel depends only
 * on the output's parity. Summing the weights that share a pixel therefore
 * gives four 2x2 kernels, one per parity, that compute the same function:
 *
 *   even x: hx-1 -> lx-1,  hx, hx+1 -> lx      taps lx-1, lx
 *   odd  x: hx-1, hx -> lx,  hx+1   -> lx+1    taps lx, lx+1
 *
 * {@link packUpsampleHeadWeights} does the summation once at model load. The
 * border is unchanged: an output tap outside the upsampled image maps to a
 * low-resolution pixel outside the source, and both read as zero.
 *
 * Per output pixel this is 4 taps instead of 9. An invocation also fetches each
 * low-resolution pixel once and shares it between all the outputs that use it.
 *
 * ## Relationship to sub-pixel convolution
 *
 * The four folded kernels are the four effective filters a depth-to-space head
 * would learn. Training resize-then-convolve instead ties them together, which
 * is the standard remedy for the checkerboard artefacts of learned upsamplers.
 */
export function buildUpsampleHeadShader(config: UpsampleHeadShaderConfig): string {
  const { inChannels, useF16, format, tileX, tileY, globalResidual } = config;
  if (inChannels % 4 !== 0) {
    throw new Error(`upsample head requires inChannels % 4 === 0, got ${inChannels}`);
  }
  if (config.blockX % 2 !== 0 || config.blockY % 2 !== 0) {
    throw new Error(`upsample head requires even blocks, got ${config.blockX}x${config.blockY}`);
  }
  // Low-resolution pixels per invocation.
  const blockX = config.blockX / 2;
  const blockY = config.blockY / 2;
  const T = useF16 ? 'f16' : 'f32';
  const V = `vec4<${T}>`;
  const groups = inChannels / 4;

  const accumulators = each(blockY * 2, (y) => each(blockX * 2, (x) =>
    `  var a${y}_${x} = vec3<${T}>(biases[0], biases[1], biases[2]);`).join('\n')).join('\n');
  const fetches = each(blockY + 2, (y) => each(blockX + 2, (x) =>
    `    let v${y}_${x} = fetch(base + vec2i(${x - 1}, ${y - 1}), cg);`).join('\n')).join('\n');
  const weightLoads = each(4, (parity) => each(4, (tap) =>
    `    let w${parity}_${tap} = mat4x3<${T}>(weights[w + ${parity * 16 + tap * 4}u].xyz, ` +
    `weights[w + ${parity * 16 + tap * 4 + 1}u].xyz, weights[w + ${parity * 16 + tap * 4 + 2}u].xyz, ` +
    `weights[w + ${parity * 16 + tap * 4 + 3}u].xyz);`).join('\n')).join('\n');
  const macs = each(blockY * 2, (y) => each(blockX * 2, (x) => {
    const parity = (y % 2) * 2 + (x % 2);
    // Registers are offset by the one-pixel halo, and an odd output starts one tap later.
    const row = Math.floor(y / 2) + (y % 2);
    const col = Math.floor(x / 2) + (x % 2);
    const terms = each(4, (tap) =>
      `w${parity}_${tap} * v${row + (tap >> 1)}_${col + (tap & 1)}`).join(' + ');
    return `    a${y}_${x} += ${terms};`;
  }).join('\n')).join('\n');
  const stores = each(blockY, (y) => each(blockX, (x) => [
    `  if (base.x + ${x} < size.x && base.y + ${y} < size.y) {`,
    `    let r = ${globalResidual ? `textureLoad(source, base + vec2i(${x}, ${y}), 0).rgb` : 'vec3f(0.0)'};`,
    ...each(4, (k) =>
      `    textureStore(dst, (base + vec2i(${x}, ${y})) * 2 + vec2i(${k & 1}, ${k >> 1}), ` +
      `vec4f(saturate(vec3f(a${y * 2 + (k >> 1)}_${x * 2 + (k & 1)}) + r), 1.0));`),
    '  }',
  ].join('\n')).join('\n')).join('\n');

  return /* wgsl */ `${useF16 ? 'enable f16;\n' : ''}
struct Params {
  width: u32,   // low-resolution width
  height: u32,  // low-resolution height
};

@group(0) @binding(0) var<storage, read> features: array<${V}>;
@group(0) @binding(1) var<storage, read> weights: array<${V}>;
@group(0) @binding(2) var<storage, read> biases: array<${T}>;
@group(0) @binding(3) var dst: texture_storage_2d<${format}, write>;
@group(0) @binding(4) var<uniform> params: Params;
${globalResidual ? '@group(0) @binding(5) var source: texture_2d<f32>;' : ''}

var<private> size: vec2i;

fn fetch(p: vec2i, cg: u32) -> ${V} {
  if (any(p < vec2i(0)) || any(p >= size)) { return ${V}(); }
  return features[(cg * params.height + u32(p.y)) * params.width + u32(p.x)];
}

@compute @workgroup_size(${tileX}, ${tileY}, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  size = vec2i(vec2u(params.width, params.height));
  let base = vec2i(gid.xy) * vec2i(${blockX}, ${blockY});
  if (any(base >= size)) { return; }
${accumulators}
  for (var cg = 0u; cg < ${groups}u; cg++) {
    let w = cg * 64u;
${fetches}
${weightLoads}
${macs}
  }
${stores}
}
`;
}

/**
 * Folds planar `[colour][inChannels][tap]` 3x3 weights into
 * `[ic/4][parity][tap][lane]` vec4 columns of RGB, where `parity` is
 * `oddY * 2 + oddX` and `tap` indexes the 2x2 low-resolution pixels.
 *
 * Runs once at model load, never per frame. Sums in double precision, so half
 * precision rounds each folded weight once.
 */
export function packUpsampleHeadWeights(
  planar: Float32Array,
  inChannels: number,
): Float32Array<ArrayBuffer> {
  const expected = 3 * inChannels * 9;
  if (planar.length !== expected) {
    throw new Error(`head weights must be ${expected} elements (3*inC*9), got ${planar.length}`);
  }
  const folded = new Float64Array(inChannels * 4 * 4 * 4);
  for (let colour = 0; colour < 3; colour++) {
    for (let ic = 0; ic < inChannels; ic++) {
      for (let parity = 0; parity < 4; parity++) {
        const oddX = parity & 1;
        const oddY = parity >> 1;
        for (let tap = 0; tap < 9; tap++) {
          const tx = (oddX + (tap % 3) + 1 >> 1) - oddX;
          const ty = (oddY + Math.floor(tap / 3) + 1 >> 1) - oddY;
          const index = ((ic >> 2) * 64 + parity * 16 + (ty * 2 + tx) * 4 + (ic & 3)) * 4 + colour;
          folded[index] = (folded[index] ?? 0) + (planar[(colour * inChannels + ic) * 9 + tap] ?? 0);
        }
      }
    }
  }
  return Float32Array.from(folded);
}
