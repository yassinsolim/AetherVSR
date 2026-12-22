import { buildIngestShader } from '../../src/core/ingest/ingest.wgsl.js';
import { buildBlitShader } from '../../src/core/neural/blit.wgsl.js';
import { buildBlockedConvShader } from '../../src/core/neural/conv.wgsl.js';
import { buildStemShader } from '../../src/core/neural/stem.wgsl.js';
import { buildUpsampleHeadShader } from '../../src/core/neural/upsample-head.wgsl.js';
import { buildBaselineShader } from '../../src/core/upscale/baseline.wgsl.js';
import type { FrameTextureKind } from '../../src/core/types.js';

/**
 * Compiles the upscaler shaders asynchronously before the stages need them.
 *
 * `BaselineScaler` and `NeuralUpscaler` create their pipelines synchronously in
 * `configure()`, during playback. With a cold shader cache that stalls video
 * presentation. Creating the same pipelines asynchronously first removes the
 * stall; the measurements are in ADR-0063.
 *
 * The descriptors must match the stages' own; `test/desktop-warmup.test.ts`
 * compares them. A mismatch costs the benefit, never correctness.
 */
export async function warmBaseline(device: GPUDevice, sourceKind: FrameTextureKind,
  targetFormat: GPUTextureFormat): Promise<void> {
  const layout = device.createBindGroupLayout({ entries: [
    { binding: 0, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
    sourceKind === 'external'
      ? { binding: 1, visibility: GPUShaderStage.FRAGMENT, externalTexture: {} }
      : { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '2d' } },
    { binding: 2, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
  ] });
  await render(device, buildBaselineShader(sourceKind, 'catmull-rom'), targetFormat,
    device.createPipelineLayout({ bindGroupLayouts: [layout] }));
}

export async function warmNeural(device: GPUDevice, targetFormat: GPUTextureFormat, channels: number): Promise<void> {
  const useF16 = device.features.has('shader-f16');
  const compute = (code: string) => device.createComputePipelineAsync({ layout: 'auto',
    compute: { module: device.createShaderModule({ code }), entryPoint: 'main' } });
  const ingestLayout = device.createBindGroupLayout({ entries: [
    { binding: 0, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
    { binding: 1, visibility: GPUShaderStage.FRAGMENT, externalTexture: {} },
  ] });
  await Promise.all([
    compute(buildStemShader({ outChannels: channels, blockX: 2, blockY: 2, tileX: 8, tileY: 8, useF16,
      activation: 'tanh', kernel: 5 })),
    compute(buildBlockedConvShader({ inChannels: channels, outChannels: channels, tileX: 8, tileY: 4,
      blockX: 2, blockY: 2, outBlock: channels, activation: 'tanh', useF16, residual: false,
      weightLayout: 'tap-major', packedOutput: true })),
    compute(buildUpsampleHeadShader({ inChannels: channels, scale: 2, useF16, format: 'rgba8unorm',
      blockX: 2, blockY: 4, tileX: 8, tileY: 4, globalResidual: true })),
    render(device, buildBlitShader(targetFormat), targetFormat, 'auto', 'vs', 'fs'),
    render(device, buildIngestShader(), 'rgba8unorm',
      device.createPipelineLayout({ bindGroupLayouts: [ingestLayout] })),
  ]);
}

function render(device: GPUDevice, code: string, format: GPUTextureFormat, layout: GPUPipelineLayout | 'auto',
  vertex = 'vs_main', fragment = 'fs_main'): Promise<GPURenderPipeline> {
  const module = device.createShaderModule({ code });
  return device.createRenderPipelineAsync({ layout, vertex: { module, entryPoint: vertex },
    fragment: { module, entryPoint: fragment, targets: [{ format }] }, primitive: { topology: 'triangle-list' } });
}
