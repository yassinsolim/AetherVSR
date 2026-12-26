/** Block size of the motion field, in low-resolution pixels. */
export const MOTION_BLOCK = 8;
/** Downsampling factor of the coarse search level. */
export const COARSE_SCALE = 4;

/** Mean luma difference up to which history is fully trusted. */
const TRUST = 0.008;
/** Mean luma difference from which history is discarded. */
const REJECT = 0.03;
/** Largest history weight. More lowers PSNR on clean video; see BENCHMARKS.md. */
const MAX_WEIGHT = 0.5;

/** Stores `(luma, 3x3 mean luma)` of the source, so later passes read one texture. */
export const LUMA_SHADER = /* wgsl */ `
@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var smp: sampler;
@group(0) @binding(2) var dst: texture_storage_2d<rgba16float, write>;

fn luma(c: vec3f) -> f32 { return dot(c, vec3f(0.2126, 0.7152, 0.0722)); }

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let size = textureDimensions(source);
  if (any(id.xy >= size)) { return; }
  let p = vec2f(id.xy) + 0.5;
  // Four bilinear taps cover the 3x3 box exactly: weights 1, 2/2, 2/2, 4/4.
  let texel = 1.0 / vec2f(size);
  let mean = (textureSampleLevel(source, smp, (p + vec2f(-1.0, -1.0)) * texel, 0.0).rgb
    + 2.0 * textureSampleLevel(source, smp, (p + vec2f(0.5, -1.0)) * texel, 0.0).rgb
    + 2.0 * textureSampleLevel(source, smp, (p + vec2f(-1.0, 0.5)) * texel, 0.0).rgb
    + 4.0 * textureSampleLevel(source, smp, (p + vec2f(0.5, 0.5)) * texel, 0.0).rgb) / 9.0;
  textureStore(dst, id.xy, vec4f(luma(textureLoad(source, id.xy, 0).rgb), luma(mean), 0.0, 1.0));
}
`;

/** 4x4 box downsample of the luma, for the coarse search. */
export const COARSE_LUMA_SHADER = /* wgsl */ `
@group(0) @binding(0) var luma: texture_2d<f32>;
@group(0) @binding(1) var smp: sampler;
@group(0) @binding(2) var dst: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
  if (any(id.xy >= textureDimensions(dst))) { return; }
  let texel = 1.0 / vec2f(textureDimensions(luma));
  let p = vec2f(id.xy) * ${COARSE_SCALE}.0;
  let sum = textureSampleLevel(luma, smp, (p + vec2f(1.0, 1.0)) * texel, 0.0).r
    + textureSampleLevel(luma, smp, (p + vec2f(3.0, 1.0)) * texel, 0.0).r
    + textureSampleLevel(luma, smp, (p + vec2f(1.0, 3.0)) * texel, 0.0).r
    + textureSampleLevel(luma, smp, (p + vec2f(3.0, 3.0)) * texel, 0.0).r;
  textureStore(dst, id.xy, vec4f(sum * 0.25, 0.0, 0.0, 1.0));
}
`;

/** Full search over +-4 coarse pixels, one vector per motion block. */
export const COARSE_SEARCH_SHADER = /* wgsl */ `
@group(0) @binding(0) var current: texture_2d<f32>;
@group(0) @binding(1) var previous: texture_2d<f32>;
@group(0) @binding(2) var dst: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
  if (any(id.xy >= textureDimensions(dst))) { return; }
  let last = vec2i(textureDimensions(current)) - 1;
  let origin = vec2i(id.xy) * ${MOTION_BLOCK / COARSE_SCALE} - 2;
  var block: array<f32, 36>;
  for (var i = 0; i < 36; i++) {
    block[i] = textureLoad(current, clamp(origin + vec2i(i % 6, i / 6), vec2i(0), last), 0).r;
  }
  var best = 1e9;
  var vector = vec2i(0);
  for (var c = 0; c < 81; c++) {
    let v = vec2i(c % 9, c / 9) - 4;
    // Prefers the shorter of two equally good vectors, which is what flat areas offer.
    var cost = 0.02 * length(vec2f(v));
    for (var i = 0; i < 36; i++) {
      cost += abs(block[i] - textureLoad(previous, clamp(origin + v + vec2i(i % 6, i / 6), vec2i(0), last), 0).r);
    }
    if (cost < best) { best = cost; vector = v; }
  }
  textureStore(dst, id.xy, vec4f(vec2f(vector) * ${COARSE_SCALE}.0, 0.0, 1.0));
}
`;

/**
 * Refines the coarse vectors at source resolution: an integer search, then
 * gradient steps on the 3x3-mean luma. A vector rounded to a fixed fraction of a
 * pixel is wrong by the same amount every frame, and history then lags behind
 * slow motion; the gradient step has no such grid.
 */
export const REFINE_SHADER = /* wgsl */ `
@group(0) @binding(0) var current: texture_2d<f32>;
@group(0) @binding(1) var previous: texture_2d<f32>;
@group(0) @binding(2) var smp: sampler;
@group(0) @binding(3) var coarse: texture_2d<f32>;
@group(0) @binding(4) var lastMotion: texture_2d<f32>;
@group(0) @binding(5) var dst: texture_storage_2d<rgba16float, write>;

var<private> block: array<f32, 64>;
var<private> origin: vec2f;
var<private> texel: vec2f;
var<private> best: f32;
var<private> vector: vec2f;

fn consider(v: vec2f) {
  var cost = 0.01 * length(v);
  for (var i = 0; i < 64; i++) {
    let p = origin + vec2f(f32(i % 8), f32(i / 8)) + v;
    cost += abs(block[i] - textureSampleLevel(previous, smp, p * texel, 0.0).r);
  }
  if (cost < best) { best = cost; vector = v; }
}

@compute @workgroup_size(8, 4)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let grid = vec2i(textureDimensions(dst));
  let at = vec2i(id.xy);
  if (any(at >= grid)) { return; }
  let last = vec2i(textureDimensions(current)) - 1;
  texel = 1.0 / vec2f(textureDimensions(current));
  let corner = at * ${MOTION_BLOCK};
  origin = vec2f(corner) + 0.5;
  for (var i = 0; i < 64; i++) {
    block[i] = textureLoad(current, min(corner + vec2i(i % 8, i / 8), last), 0).r;
  }
  best = 1e9;
  consider(vec2f(0.0));
  consider(textureLoad(lastMotion, at, 0).xy);
  consider(textureLoad(coarse, at, 0).xy);
  consider(textureLoad(coarse, max(at - vec2i(1, 0), vec2i(0)), 0).xy);
  consider(textureLoad(coarse, max(at - vec2i(0, 1), vec2i(0)), 0).xy);
  consider(textureLoad(coarse, min(at + vec2i(1, 0), grid - 1), 0).xy);
  consider(textureLoad(coarse, min(at + vec2i(0, 1), grid - 1), 0).xy);
  for (var step = 2.0; step >= 1.0; step *= 0.5) {
    let centre = vector;
    for (var i = 0; i < 9; i++) {
      if (i != 4) { consider(centre + step * vec2f(f32(i % 3 - 1), f32(i / 3 - 1))); }
    }
  }
  let start = vector;
  for (var pass_ = 0; pass_ < 3; pass_++) {
    var xx = 1e-4;
    var yy = 1e-4;
    var xy = 0.0;
    var rx = 0.0;
    var ry = 0.0;
    for (var i = 0; i < 144; i++) {
      let at = corner + vec2i(i % 12, i / 12) - 2;
      let now = textureLoad(current, clamp(at, vec2i(0), last), 0).g;
      let p = vec2f(at) + 0.5 + vector;
      let e = textureSampleLevel(previous, smp, (p + vec2f(1.0, 0.0)) * texel, 0.0).g;
      let w = textureSampleLevel(previous, smp, (p - vec2f(1.0, 0.0)) * texel, 0.0).g;
      let s = textureSampleLevel(previous, smp, (p + vec2f(0.0, 1.0)) * texel, 0.0).g;
      let n = textureSampleLevel(previous, smp, (p - vec2f(0.0, 1.0)) * texel, 0.0).g;
      let g = 0.5 * vec2f(e - w, s - n);
      let r = now - textureSampleLevel(previous, smp, p * texel, 0.0).g;
      xx += g.x * g.x;
      yy += g.y * g.y;
      xy += g.x * g.y;
      rx += g.x * r;
      ry += g.y * r;
    }
    let step = vec2f(yy * rx - xy * ry, xx * ry - xy * rx) / (xx * yy - xy * xy);
    vector = clamp(vector + clamp(step, vec2f(-0.5), vec2f(0.5)), start - 1.0, start + 1.0);
  }
  textureStore(dst, at, vec4f(vector, best / 64.0, 1.0));
}
`;

/**
 * Picks, for every source pixel, the best of the four surrounding block vectors
 * and says how far history can be trusted there.
 */
export const SELECT_SHADER = /* wgsl */ `
@group(0) @binding(0) var current: texture_2d<f32>;
@group(0) @binding(1) var previous: texture_2d<f32>;
@group(0) @binding(2) var smp: sampler;
@group(0) @binding(3) var motion: texture_2d<f32>;
@group(0) @binding(4) var dst: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let size = vec2i(textureDimensions(current));
  let at = vec2i(id.xy);
  if (any(at >= size)) { return; }
  let texel = 1.0 / vec2f(size);
  let grid = vec2i(textureDimensions(motion)) - 1;
  var patchLuma: array<f32, 9>;
  for (var i = 0; i < 9; i++) {
    patchLuma[i] = textureLoad(current, clamp(at + vec2i(i % 3 - 1, i / 3 - 1), vec2i(0), size - 1), 0).r;
  }
  let p = vec2f(at) + 0.5;
  let block = vec2i(floor(p / ${MOTION_BLOCK}.0 - 0.5));
  let blend = p / ${MOTION_BLOCK}.0 - 0.5 - vec2f(block);
  var around: array<vec2f, 5>;
  for (var c = 0; c < 4; c++) {
    around[c] = textureLoad(motion, clamp(block + vec2i(c & 1, c >> 1), vec2i(0), grid), 0).xy;
  }
  // Zoom and rotation change the vector within a block; interpolation follows them.
  around[4] = mix(mix(around[0], around[1], blend.x), mix(around[2], around[3], blend.x), blend.y);
  var best = 1e9;
  var vector = vec2f(0.0);
  for (var c = 4; c >= 0; c--) {
    let v = around[c];
    var cost = 0.0;
    for (var i = 0; i < 9; i++) {
      let q = p + v + vec2f(f32(i % 3 - 1), f32(i / 3 - 1));
      cost += abs(patchLuma[i] - textureSampleLevel(previous, smp, q * texel, 0.0).r);
    }
    if (cost < best) { best = cost; vector = v; }
  }
  // The mean ignores coding noise but misses fine texture; the patch cost sees both.
  let origin = p + vector;
  let change = textureLoad(current, at, 0).g - textureSampleLevel(previous, smp, origin * texel, 0.0).g;
  let difference = max(abs(change), 0.5 * best / 9.0);
  let inside = all(origin >= vec2f(0.0)) && all(origin <= vec2f(size));
  let trust = select(0.0, 1.0 - smoothstep(${TRUST}, ${REJECT}, difference), inside);
  textureStore(dst, at, vec4f(vector, trust, change));
}
`;

/**
 * Blends the reprojected history into the upscaled frame. History first follows
 * the local brightness change, then is clamped to one standard deviation around
 * the mean of the new frame's 3x3 neighbourhood.
 */
export const RESOLVE_SHADER = /* wgsl */ `
@group(0) @binding(0) var upscaled: texture_2d<f32>;
@group(0) @binding(1) var history: texture_2d<f32>;
@group(0) @binding(2) var smp: sampler;
@group(0) @binding(3) var selected: texture_2d<f32>;
@group(0) @binding(4) var dst: texture_storage_2d<rgba16float, write>;

/** Catmull-Rom in five bilinear taps; the corner taps carry almost no weight. */
fn sampleHistory(p: vec2f, texel: vec2f) -> vec3f {
  let centre = floor(p - 0.5) + 0.5;
  let f = p - centre;
  let w0 = f * (-0.5 + f * (1.0 - 0.5 * f));
  let w1 = 1.0 + f * f * (-2.5 + 1.5 * f);
  let w2 = f * (0.5 + f * (2.0 - 1.5 * f));
  let w3 = f * f * (-0.5 + 0.5 * f);
  let w12 = w1 + w2;
  let t0 = (centre - 1.0) * texel;
  let t12 = (centre + w2 / w12) * texel;
  let t3 = (centre + 2.0) * texel;
  let top = w12.x * w0.y;
  let left = w0.x * w12.y;
  let middle = w12.x * w12.y;
  let right = w3.x * w12.y;
  let bottom = w12.x * w3.y;
  return (textureSampleLevel(history, smp, vec2f(t12.x, t0.y), 0.0).rgb * top
    + textureSampleLevel(history, smp, vec2f(t0.x, t12.y), 0.0).rgb * left
    + textureSampleLevel(history, smp, t12, 0.0).rgb * middle
    + textureSampleLevel(history, smp, vec2f(t3.x, t12.y), 0.0).rgb * right
    + textureSampleLevel(history, smp, vec2f(t12.x, t3.y), 0.0).rgb * bottom)
    / (top + left + middle + right + bottom);
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let size = vec2i(textureDimensions(upscaled));
  let at = vec2i(id.xy);
  if (any(at >= size)) { return; }
  let colour = textureLoad(upscaled, at, 0).rgb;
  let s = textureLoad(selected, at / 2, 0);
  let texel = 1.0 / vec2f(size);
  let origin = vec2f(at) + 0.5 + s.xy * 2.0;

  var mean = colour;
  var square = colour * colour;
  for (var i = 0; i < 9; i++) {
    if (i == 4) { continue; }
    let c = textureLoad(upscaled, clamp(at + vec2i(i % 3 - 1, i / 3 - 1), vec2i(0), size - 1), 0).rgb;
    mean += c;
    square += c * c;
  }
  mean /= 9.0;
  let reach = sqrt(max(square / 9.0 - mean * mean, vec3f(0.0))) + 1.0 / 255.0;
  let past = clamp(sampleHistory(origin, texel) + s.w, mean - reach, mean + reach);
  textureStore(dst, at, vec4f(mix(colour, past, ${MAX_WEIGHT} * s.z), 1.0));
}
`;
