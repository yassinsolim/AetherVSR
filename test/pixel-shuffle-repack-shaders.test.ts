import { describe, expect, it } from 'vitest';
import { buildPixelShuffleShader, pixelShuffleHeadChannelOrder } from '../src/bench/pixel-shuffle.wgsl.js';
import { buildRepackShader } from '../src/bench/repack.wgsl.js';

/**
 * The pixel-shuffle reconstruction kernel and the planar->grouped repack are
 * static WGSL emitters: their contracts live in the generated text. The channel
 * order helper is pure and pins the PyTorch head layout the shader reads.
 */
describe('pixel-shuffle shader', () => {
  it('writes one r×r block per invocation from one vec4 per colour', () => {
    const shader = buildPixelShuffleShader({ outChannels: 3, scale: 2, useF16: false, format: 'rgba8unorm' });
    expect(shader).toContain('activations[plane + i]');
    expect(shader).toContain('activations[2u * plane + i]');
    expect(shader).toContain('let lane = iy * 2u + ix;');
    // Sub-pixel addressing and alpha: the displayable pixel gets the clamped colour.
    expect(shader).toContain('textureStore(dst, vec2i(i32(x * 2u + ix), i32(y * 2u + iy))');
    expect(shader).toContain('clamp(c, vec4f(0.0), vec4f(1.0))');
    expect(shader).not.toContain('enable f16;');
  });

  it('enables f16 exactly for an f16 configuration and binds the requested storage format', () => {
    const f16 = buildPixelShuffleShader({ outChannels: 3, scale: 2, useF16: true, format: 'rgba16float' });
    expect(f16).toContain('enable f16;');
    expect(f16).toContain('vec4<f16>');
    expect(f16).toContain('texture_storage_2d<rgba16float, write>');
    const f32 = buildPixelShuffleShader({ outChannels: 3, scale: 2, useF16: false, format: 'rgba8unorm' });
    expect(f32).toContain('texture_storage_2d<rgba8unorm, write>');
    expect(f32).not.toContain('enable f16;');
  });

  it('rejects a channel count or scale the kernel does not implement', () => {
    expect(() => buildPixelShuffleShader({ outChannels: 4, scale: 2, useF16: false, format: 'rgba8unorm' }))
      .toThrow(/3 colour channels/);
    expect(() => buildPixelShuffleShader({ outChannels: 3, scale: 3, useF16: false, format: 'rgba8unorm' }))
      .toThrow(/scale 2/);
  });
});

describe('pixelShuffleHeadChannelOrder', () => {
  it('is the identity: PyTorch already orders the head group-major with the sub-pixel as the lane', () => {
    // c*r*r + i*r + j for C=3, r=2 is 0..11 in order.
    expect(pixelShuffleHeadChannelOrder(3, 2)).toEqual([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]);
  });

  it('permits other shapes and keeps the PyTorch formula', () => {
    // C=1, r=3: lane (i*3 + j) inside group c.
    expect(pixelShuffleHeadChannelOrder(1, 3)).toEqual([0, 1, 2, 3, 4, 5, 6, 7, 8]);
    expect(pixelShuffleHeadChannelOrder(2, 2)).toEqual([0, 1, 2, 3, 4, 5, 6, 7]);
  });
});

describe('repack shader', () => {
  it('gathers four channels one pixel-plane apart into one output vec4', () => {
    const shader = buildRepackShader({ channels: 16, useF16: false });
    expect(shader).toContain('const GROUPS: u32 = 4u;');
    expect(shader).toContain('let group = i / pixels;');
    expect(shader).toContain('let base = group * 4u * pixels + p;');
    for (const lane of ['planar[base]', 'planar[base + pixels]', 'planar[base + 2u * pixels]', 'planar[base + 3u * pixels]']) {
      expect(shader).toContain(lane);
    }
  });

  it('rejects channel counts that cannot fill whole vec4 groups', () => {
    expect(() => buildRepackShader({ channels: 6, useF16: false })).toThrow(/channels % 4/);
    expect(buildRepackShader({ channels: 4, useF16: true })).toContain('vec4<f16>');
  });
});
