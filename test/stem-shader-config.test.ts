import { describe, expect, it } from 'vitest';
import { buildStemShader, packStemWeights } from '../src/core/neural/stem.wgsl.js';

/**
 * These assertions pin the shape of the generated ingest shader and the
 * packing layout, the same way `conv-shader-config.test.ts` pins the other
 * generators. A GPU never complains about a wrong constant — it just computes
 * something else — so what the generator emits is checked here, on the CPU,
 * and the refusals that keep misconfigured benches from "passing".
 *
 * Numerical correctness is checked on the real device by `verifyStem`.
 */

const base = {
  outChannels: 16,
  blockX: 2,
  blockY: 2,
  tileX: 8,
  tileY: 8,
  useF16: true,
  activation: 'relu' as const,
};

const count = (src: string, needle: string): number => src.split(needle).length - 1;

describe('stem shader structure', () => {
  it('defaults the kernel to 3 and derives taps and padding from it', () => {
    const src = buildStemShader({ ...base });
    expect(src).toContain('const KERNEL: u32 = 3u;');
    expect(src).toContain('const TAPS: u32 = 9u;');
    // Same-resolution padding: (kernel - 1) / 2 = 1, so the staged tile gains
    // one halo row/column on each side: 8*2+2 wide.
    expect(src).toContain('const TILE_W: u32 = 18u;');
    expect(src).toContain('const TILE_N: u32 = 324u;');
  });

  it('recomputes the tile for a 5x5 kernel, as the golden harness builds it', () => {
    const src = buildStemShader({ ...base, kernel: 5 });
    expect(src).toContain('const KERNEL: u32 = 5u;');
    expect(src).toContain('const TAPS: u32 = 25u;');
    expect(src).toContain('const TILE_W: u32 = 20u;');
    expect(src).toContain('const TILE_N: u32 = 400u;');
  });

  it('emits the workgroup size from tileX and tileY', () => {
    expect(buildStemShader({ ...base }).startsWith('enable f16;')).toBe(true);
    expect(buildStemShader({ ...base })).toContain('@workgroup_size(8, 8, 1)');
    expect(buildStemShader({ ...base, tileX: 4, tileY: 4, outChannels: 16 })).toContain(
      '@workgroup_size(4, 4, 1)',
    );
  });

  it('reloads the weights per tap and dots every channel against every block position', () => {
    const src = buildStemShader({ ...base });
    // The tap loops are runtime loops, so the unrolled body holds one load per
    // output channel and one dot per (channel, block position): the kernel taps
    // multiply both at run time.
    expect(count(src, 'let w')).toBe(16);
    expect(count(src, '+= dot(')).toBe(16 * 2 * 2);
    expect(count(src, 'let s0_0 = tile[at')).toBe(1);
  });

  it('indexes weights oc-major and dots only the RGB lanes of the staged texel', () => {
    const src = buildStemShader({ ...base });
    // One vec4 per output channel per tap, reloaded for every tap in the loop.
    expect(src).toContain('let w0 = weights[0u * TAPS + tap].xyz;');
    // The dot consumes the staged texel's .xyz: the fetch's alpha lane must not
    // contribute whatever the decoder put there.
    expect(src).toContain('dot(w0, s0_0)');
    expect(src).toContain('.xyz;');
  });

  it('emits the requested activation and no other', () => {
    const relu = buildStemShader({ ...base });
    expect(relu).toContain('max(acc');
    expect(relu).not.toContain('tanh(acc');
    const tanh = buildStemShader({ ...base, activation: 'tanh' });
    expect(tanh).toContain('tanh(acc');
    const none = buildStemShader({ ...base, activation: 'none' });
    expect(none).not.toContain('max(acc');
    expect(none).not.toContain('tanh(acc');
  });

  it('enables f16 only for the half-precision variant', () => {
    expect(buildStemShader({ ...base, useF16: false })).not.toContain('enable f16;');
    expect(buildStemShader({ ...base, useF16: false })).toContain('vec4<f32>');
    expect(buildStemShader({ ...base, useF16: true })).toContain('vec4<f16>');
  });

  it('stages the texel with the per-channel mean and scale, zero outside the image', () => {
    const src = buildStemShader({ ...base });
    expect(src).toContain('(textureLoad(src, p, 0).rgb - params.mean.rgb) * params.scale.rgb');
    expect(src).toContain('var v = vec3<');
  });
});

describe('stem configuration refusals', () => {
  it('rejects output channels the packed vec4 layout cannot represent', () => {
    expect(() => buildStemShader({ ...base, outChannels: 6 })).toThrow(/outChannels % 4/);
    expect(() => buildStemShader({ ...base, outChannels: 4 })).not.toThrow();
  });

  it('rejects even kernels and non-positive block sizes rather than padding them', () => {
    expect(() => buildStemShader({ ...base, kernel: 4 })).toThrow(/odd and positive/);
    expect(() => buildStemShader({ ...base, kernel: 0 })).toThrow(/odd and positive/);
    expect(() => buildStemShader({ ...base, blockX: 0 })).toThrow(/blockX and blockY/);
    expect(() => buildStemShader({ ...base, blockY: 1.5 })).toThrow(/blockX and blockY/);
  });
});

describe('packStemWeights', () => {
  const planar = new Float32Array(3 * 9); // one output channel, 3 input channels, 3x3 taps
  for (let i = 0; i < planar.length; i++) planar[i] = i;

  it('folds the planar [oc][ic][tap] layout into vec4s with a zero alpha lane', () => {
    const packed = packStemWeights(planar, 1, 3);
    expect(packed).toHaveLength(9 * 4);
    // Tap 0 keeps (r, g, b) from the planar channel slices and a 0 where the
    // texture's alpha would land: it must never contribute.
    expect(Array.from(packed.slice(0, 4))).toEqual([0, 9, 18, 0]);
    expect(Array.from(packed.slice(4, 8))).toEqual([1, 10, 19, 0]);
  });

  it('scales with the kernel and refuses a planar array of the wrong shape', () => {
    expect(packStemWeights(planar, 1, 3)).toHaveLength(9 * 4);
    expect(() => packStemWeights(new Float32Array(3 * 25), 1, 3)).toThrow(/27 elements/);
    expect(() => packStemWeights(new Float32Array(3 * 25), 1, 5)).not.toThrow();
  });
});
