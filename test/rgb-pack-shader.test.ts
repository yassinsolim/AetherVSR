import { describe, expect, it } from 'vitest';
import { buildRgbPackShader } from '../src/core/neural/rgb-pack.wgsl.js';

/**
 * The unfused stem's RGB-pack stage: texture to C4 activation buffer. The
 * generated WGSL is what the benchmark harness binds against, so the pinned
 * properties here are the ones correctness depends on: the zeroed alpha and
 * the f16/f32 element type split.
 */

describe('buildRgbPackShader', () => {
  it('zeroes the fourth channel and packs only RGB channels from the texel', () => {
    const shader = buildRgbPackShader({ useF16: false });
    // Alpha must be a constant zero, never the decoder's alpha channel.
    expect(shader).toContain('${V}(${T}(norm.r), ${T}(norm.g), ${T}(norm.b), ${T}(0.0))'
      .replace('${V}', 'vec4<f32>').replace(/\$\{T\}/g, 'f32'));
    expect(shader).toContain('let norm = (raw - params.mean) * params.scale;');
  });

  it('switches the output element type to f16 with the enable directive', () => {
    const shader = buildRgbPackShader({ useF16: true });
    expect(shader.startsWith('enable f16;')).toBe(true);
    expect(shader).toContain('output: array<vec4<f16>>;');
    // Params stays f32: means and scales are host-supplied normalization.
    expect(shader).toContain('mean: vec4<f32>,');
    // The non-f16 build must not carry the extension or the f16 type.
    const f32 = buildRgbPackShader({ useF16: false });
    expect(f32.startsWith('enable f16;')).toBe(false);
    expect(f32).toContain('vec4<f32>');
  });

  it('keeps the one-texel-per-invocation texture load layout', () => {
    const shader = buildRgbPackShader({ useF16: false });
    expect(shader).toContain('let x = i % W;');
    expect(shader).toContain('let y = i / W;');
    expect(shader).toContain('textureLoad(src, vec2i(i32(x), i32(y)), 0)');
  });
});
