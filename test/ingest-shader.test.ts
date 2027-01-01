import { describe, expect, it } from 'vitest';
import { buildIngestShader } from '../src/core/ingest/ingest.wgsl.js';

/**
 * The external-texture ingest pass: its whole point is to pay external-texture
 * sampling exactly once, so every downstream pass reads a plain f32 texture.
 * The generated WGSL is static (no configuration), and these pins hold the
 * properties that make that claim true.
 */

describe('buildIngestShader', () => {
  it('binds exactly one external texture and one sampler', () => {
    const shader = buildIngestShader();
    expect(shader).toContain('@binding(0) var srcSampler: sampler;');
    expect(shader).toContain('@binding(1) var srcTex: texture_external;');
    // No storage or other textures: the pass is a pure conversion.
    expect(shader).not.toContain('texture_storage_2d');
    expect(shader).not.toContain('texture_2d<');
  });

  it('draws the oversized triangle with the y-flip into the uv', () => {
    const shader = buildIngestShader();
    expect(shader).toContain('array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0))');
    expect(shader).toContain('out.uv = vec2f((xy.x + 1.0) * 0.5, (1.0 - xy.y) * 0.5);');
  });

  it('samples 1:1 with the destination and writes opaque alpha', () => {
    const shader = buildIngestShader();
    // Base-clamp-to-edge, not plain textureSample: the clamp keeps edge
    // artefacts out of the measurement.
    expect(shader).toContain('textureSampleBaseClampToEdge(srcTex, srcSampler, in.uv).rgb');
    expect(shader).toContain('vec4f(textureSampleBaseClampToEdge(srcTex, srcSampler, in.uv).rgb, 1.0)');
  });
});
