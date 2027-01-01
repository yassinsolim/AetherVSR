import { describe, expect, it } from 'vitest';
import { buildIngestShader } from '../src/core/ingest/ingest.wgsl.js';
import { buildBlitShader } from '../src/core/neural/blit.wgsl.js';
import { buildRgbPackShader } from '../src/core/neural/rgb-pack.wgsl.js';

describe('ingest shader', () => {
  it('samples the external texture once and only at destination resolution', () => {
    const src = buildIngestShader();
    expect(src).toContain('texture_external');
    expect(src).toContain('textureSampleBaseClampToEdge');
    expect((src.match(/textureSampleBaseClampToEdge/g) ?? []).length).toBe(1);
    expect(src).toContain('vec4f(textureSampleBaseClampToEdge(srcTex, srcSampler, in.uv).rgb, 1.0)');
  });

  it('covers the viewport with the canonical oversized triangle and flips v for top-left origin', () => {
    const src = buildIngestShader();
    expect(src).toContain('vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0)');
    expect(src).toContain('(1.0 - xy.y) * 0.5');
  });
});

describe('blit shader', () => {
  it('records the target format in a comment and samples with a plain textureSample', () => {
    const src = buildBlitShader('rgba16float');
    expect(src).toContain('// target format: rgba16float');
    expect(src).toContain('textureSample(src, samp, in.uv)');
    expect(src).not.toContain('textureSampleLevel');
  });

  it('derives the oversized triangle from the vertex index, not a corner table', () => {
    const src = buildBlitShader('bgra8unorm');
    expect(src).toContain('vec2f(f32((index << 1u) & 2u), f32(index & 2u))');
    expect(src).not.toContain('corners');
  });
});

describe('rgb pack shader', () => {
  it('forces the fourth channel to zero instead of trusting the decoder alpha', () => {
    const f32 = buildRgbPackShader({ useF16: false });
    expect(f32).toContain('${T}(norm.b), ${T}(0.0)'.replace(/\$\{T\}/g, 'f32'));
    expect(f32).toContain('var src: texture_2d<f32>');
  });

  it('switches the element type and the f16 enable to the requested precision', () => {
    const f16 = buildRgbPackShader({ useF16: true });
    expect(f16).toContain('enable f16;');
    expect(f16).toContain('vec4<f16>');
    expect(buildRgbPackShader({ useF16: false })).not.toContain('enable f16');
  });

  it('normalises with mean and scale before the pack, guarding the tail bound', () => {
    const src = buildRgbPackShader({ useF16: false });
    expect(src).toContain('let norm = (raw - params.mean) * params.scale;');
    expect(src).toContain('if (i >= W * H)');
  });
});
