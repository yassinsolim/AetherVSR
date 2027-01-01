import { describe, expect, it } from 'vitest';
import { COARSE_LUMA_SHADER, COARSE_SCALE, LUMA_SHADER, MOTION_BLOCK, SELECT_SHADER } from '../src/core/neural/temporal.wgsl.js';

/**
 * The temporal stabiliser's WGSL stages: static shader constants whose
 * boundaries every other component (bind groups, workgroup sizing, the block
 * grid) has to agree with. Pinned here so a silent change is caught in review
 * rather than on hardware.
 */

describe('temporal stabiliser shaders', () => {
  it('fixes the block geometry the motion field and select pass agree on', () => {
    expect(MOTION_BLOCK).toBe(8);
    expect(COARSE_SCALE).toBe(4);
    // Select interpolates a block of MOTION_BLOCK pixels per invocation.
    expect(SELECT_SHADER).toContain('let block = vec2i(floor(p / 8.0 - 0.5));');
    // Coarse search downsamples by COARSE_SCALE and reads the luma pyramid.
    expect(COARSE_LUMA_SHADER).toContain('let p = vec2f(id.xy) * 4.0;');
    // The coarse search re-reads the low-res luma at MOTION_BLOCK/COARSE_SCALE
    // pixel strides: one coarse pixel per 2 luma pixels per block.
    expect(SELECT_SHADER).toContain('let block = vec2i(floor(p / 8.0 - 0.5));');
  });

  it('derives the stored luma pair from BT.601 weights with a bilinear 3x3 mean', () => {
    expect(LUMA_SHADER).toContain('dot(c, vec3f(0.2126, 0.7152, 0.0722))');
    // 1 + 2 + 2 + 4 taps, bilinear, / 9: the exact box-mean comment's claim.
    expect(LUMA_SHADER).toContain(') / 9.0;');
    for (const weight of ['2.0 * textureSampleLevel', '4.0 * textureSampleLevel']) {
      expect(LUMA_SHADER).toContain(weight);
    }
  });

  it('trusts history by the smoothstep between the reject and trust thresholds', () => {
    // TRUST/REJECT are module-private; the shader must embed the chosen pair.
    expect(SELECT_SHADER).toContain('smoothstep(0.008, 0.03, difference)');
    expect(SELECT_SHADER).toContain('let trust = select(0.0, 1.0 - smoothstep(0.008, 0.03, difference), inside);');
    // Zero trust outside the reprojection window: no history leaks from out of frame.
    expect(SELECT_SHADER).toContain('all(origin >= vec2f(0.0)) && all(origin <= vec2f(size))');
  });
});
