import { describe, expect, it, vi } from 'vitest';
import { warmBaseline, warmNeural } from '../apps/desktop/gpu-warmup.js';
import type { PackedModel } from '../src/core/neural/model.js';
import type { FrameTextureKind, UpscalerConfig } from '../src/core/types.js';
import { BaselineScaler } from '../src/core/upscale/baseline-scaler.js';
import { NeuralUpscaler } from '../src/core/upscale/neural-upscaler.js';

vi.stubGlobal('GPUBufferUsage', { MAP_READ: 1, COPY_SRC: 4, COPY_DST: 8, UNIFORM: 0x40, STORAGE: 0x80, QUERY_RESOLVE: 0x200 });
vi.stubGlobal('GPUTextureUsage', { TEXTURE_BINDING: 4, STORAGE_BINDING: 8, RENDER_ATTACHMENT: 0x10 });
vi.stubGlobal('GPUShaderStage', { FRAGMENT: 2 });

// Descriptors resolve to plain data, so two pipelines compare equal exactly when
// their code, entry points, layouts and targets do. Labels do not affect caching.
function recorder(f16: boolean) {
  const pipelines: string[] = [];
  const plain = (descriptor: object) => ({ ...descriptor, label: undefined });
  const pipeline = (descriptor: object) => {
    pipelines.push(JSON.stringify(plain(descriptor)));
    return { getBindGroupLayout: () => ({}) };
  };
  const device = {
    features: new Set(f16 ? ['shader-f16'] : []), queue: { writeBuffer: () => undefined },
    createShaderModule: plain, createBindGroupLayout: plain, createPipelineLayout: plain,
    createRenderPipeline: pipeline, createComputePipeline: pipeline,
    createRenderPipelineAsync: (descriptor: object) => Promise.resolve(pipeline(descriptor)),
    createComputePipelineAsync: (descriptor: object) => Promise.resolve(pipeline(descriptor)),
    createBuffer: () => ({ destroy: () => undefined }), createSampler: () => ({}), createBindGroup: () => ({}),
    createTexture: () => ({ createView: () => ({}), destroy: () => undefined }),
  } as unknown as GPUDevice;
  return { device, pipelines };
}

const configuration = (device: GPUDevice, sourceKind: FrameTextureKind): UpscalerConfig => ({
  device, source: { width: 16, height: 16 }, target: { width: 32, height: 32 }, targetFormat: 'bgra8unorm', sourceKind,
  ...(sourceKind === 'sampled' ? { sampledSourceView: {} as GPUTextureView } : {}),
});

describe('desktop shader warm-up', () => {
  it.each(['external', 'sampled'] as const)('compiles the baseline pipeline the scaler creates (%s)', async sourceKind => {
    const stage = recorder(true), warm = recorder(true);
    new BaselineScaler('catmull-rom').configure(configuration(stage.device, sourceKind));
    await warmBaseline(warm.device, sourceKind, 'bgra8unorm');
    expect(warm.pipelines).toHaveLength(1);
    expect(warm.pipelines).toEqual(stage.pipelines);
  });

  it.each([
    ['external', true], ['external', false], ['sampled', true], ['sampled', false],
  ] as const)('compiles every neural pipeline the upscaler creates (%s, f16 %s)', async (sourceKind, f16) => {
    const weights = new Float32Array(16 * 16 * 25);
    const model = {
      features: 16, depth: 2,
      file: { architecture: 'aethersr-resizeconv', normalisation: { mean: [0, 0, 0], scale: [1, 1, 1] } },
      stemWeights: weights, stemBias: weights, bodyWeights: [weights, weights], bodyBias: [weights, weights],
      headWeights: weights, headBias: weights,
    } as unknown as PackedModel;
    const stage = recorder(f16), warm = recorder(f16);
    new NeuralUpscaler(model).configure(configuration(stage.device, sourceKind));
    await warmNeural(warm.device, 'bgra8unorm', model.features);
    expect(warm.pipelines).toHaveLength(5);
    expect([...warm.pipelines].sort()).toEqual([...new Set(stage.pipelines)].sort());
  });
});
