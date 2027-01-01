import { describe, expect, it } from 'vitest';
import { buildBlitShader } from '../src/core/neural/blit.wgsl.js';

/**
 * The presentation blit: a fullscreen triangle whose shader the format is
 * woven into. Nothing executes on the GPU in these tests; the assertions pin
 * the generated WGSL's structure, which is what the desktop session's bind
 * group layout depends on.
 */

describe('buildBlitShader', () => {
  it('records the target format and keeps the fixed binding contract', () => {
    for (const format of ['rgba8unorm', 'bgra8unorm'] as const) {
      const shader = buildBlitShader(format);
      expect(shader).toContain(`// target format: ${format}`);
      expect(shader).toContain('@binding(0) var samp: sampler;');
      expect(shader).toContain('@binding(1) var src: texture_2d<f32>;');
    }
  });

  it('draws one oversized triangle covering the viewport with the y-flip in the uv', () => {
    const shader = buildBlitShader('rgba8unorm');
    expect(shader).toContain('vec2f(f32((index << 1u) & 2u), f32(index & 2u))');
    expect(shader).toContain('out.uv = vec2f(uv.x, 1.0 - uv.y)');
    // Same-size blit must be nearest-sampled rather than filtered.
    expect(shader).not.toMatch(/filtering|textureSampleLevel/);
  });
});
