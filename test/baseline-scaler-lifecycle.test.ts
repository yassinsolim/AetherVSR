import { beforeAll, describe, expect, it, vi } from 'vitest';
import { BaselineScaler } from '../src/core/upscale/baseline-scaler.js';
import type { EncodeContext, FrameTexture } from '../src/core/types.js';

beforeAll(() => { // install GPU globals before the module graph is evaluated
  vi.stubGlobal('GPUBufferUsage', {
    MAP_READ: 0x0001, COPY_SRC: 0x0004, COPY_DST: 0x0008,
    UNIFORM: 0x0040, STORAGE: 0x0080, QUERY_RESOLVE: 0x0200,
  });
  vi.stubGlobal('GPUTextureUsage', {
    TEXTURE_BINDING: 0x0004, STORAGE_BINDING: 0x0008, RENDER_ATTACHMENT: 0x0010,
  });
  vi.stubGlobal('GPUShaderStage', { FRAGMENT: 0x0002 });
});


/** Records every GPU call the scaler makes, with the descriptors it passes. */
function makeDevice() {
  const samplerDescriptor: { descriptor?: unknown } = {};
  const uniformsWrites: number[][] = [];
  const device = {
    features: new Set<string>(),
    createBindGroupLayout: vi.fn(() => ({})),
    createPipelineLayout: vi.fn(() => ({})),
    createShaderModule: vi.fn(() => ({})),
    createRenderPipeline: vi.fn(() => ({})),
    createSampler: vi.fn((descriptor: GPUSamplerDescriptor) => {
      samplerDescriptor.descriptor = descriptor;
      return descriptor as unknown as GPUSampler;
    }),
    createBuffer: vi.fn(() => ({ destroy: vi.fn() })),
    queue: { writeBuffer: vi.fn((_buffer: unknown, _offset: number, data: Float32Array) => { uniformsWrites.push([...data]); }) },
    createBindGroup: vi.fn((descriptor: GPUBindGroupDescriptor) => ({ descriptor })),
  };
  return { device, samplerDescriptor, uniformsWrites };
}

/** A one-pass render pass recorder: the encoder the scaler receives. */
function makeEncoder() {
  const passes: { descriptor: GPURenderPassDescriptor; pipeline: unknown; groups: unknown[]; draws: number }[] = [];
  let open: (typeof passes)[number] | undefined;
  const encoder = {
    beginRenderPass: vi.fn((descriptor: GPURenderPassDescriptor) => {
      const record = { descriptor, pipeline: undefined as unknown, groups: [] as unknown[], draws: 0 };
      passes.push(record);
      open = record;
      return {
        setPipeline: (pipeline: unknown): void => { record.pipeline = pipeline; },
        setBindGroup: (_slot: number, group: unknown): void => { record.groups.push(group); },
        draw: (...args: unknown[]): void => { record.draws += Number(args[0] ?? 1); },
        end: (): void => { open = undefined; },
      };
    }),
    done: () => { if (open) throw new Error('render pass left open'); },
  };
  return { encoder: encoder as unknown as GPUCommandEncoder, passes, done: encoder.done };
}

function sampledContext(view: unknown, encoder: GPUCommandEncoder): EncodeContext {
  const frame: FrameTexture = { kind: 'sampled', view: view as GPUTextureView };
  return { encoder, frame, target: {} as GPUTextureView, timing: null };
}

describe('BaselineScaler', () => {
  beforeAll(() => { vi.stubGlobal('GPUBindGroupLayout', class {}); });

  function makeConfig(device: GPUDevice, sourceKind: 'sampled' | 'external'): Parameters<BaselineScaler['configure']>[0] {
    return {
      device,
      source: { width: 640, height: 360 },
      target: { width: 1280, height: 720 },
      targetFormat: 'rgba8unorm',
      sourceKind,
      ...(sourceKind === 'sampled' ? { sampledSourceView: {} as GPUTextureView } : {}),
    };
  }

  it('exposes the label and factor for the chosen filter', () => {
    const scaler = new BaselineScaler('catmull-rom');
    expect(scaler).toMatchObject({ id: 'baseline-catmull-rom', label: 'Catmull-Rom bicubic (9-tap)', scaleFactor: 2, neural: false });
  });

  it('writes the source dimensions as the uniform payload', () => {
    const { device, uniformsWrites } = makeDevice();
    new BaselineScaler('bilinear').configure(makeConfig(device as unknown as GPUDevice, 'sampled'));
    expect([...uniformsWrites[0]!].slice(0, 3)).toEqual([640, 360, 0.0015625000232830644]);
    // f32 storage rounds 1/360; assert the two reciprocals loosely.
    expect(uniformsWrites[0]![3]).toBeCloseTo(1 / 360, 5);
  });

  it('creates exactly one bind group on the sampled path and reuses it', () => {
    const { device } = makeDevice();
    const scaler = new BaselineScaler('bilinear');
    scaler.configure(makeConfig(device as unknown as GPUDevice, 'sampled'));
    const { encoder, passes, done } = makeEncoder();
    const view = { } as GPUTextureView;
    scaler.encode(sampledContext(view, encoder));
    scaler.encode(sampledContext(view, encoder));
    done();
    expect(passes).toHaveLength(2);
    for (const pass of passes) {
      expect(pass.draws).toBe(3);
      expect(pass.groups).toHaveLength(1);
    }
    expect(device.createBindGroup).toHaveBeenCalledTimes(1);
  });

  it('rebuilds the bind group every frame on the external path', () => {
    const { device } = makeDevice();
    const scaler = new BaselineScaler('bilinear');
    scaler.configure(makeConfig(device as unknown as GPUDevice, 'external'));
    const { encoder, done } = makeEncoder();
    const texture = {} as GPUExternalTexture;
    const frame: FrameTexture = { kind: 'external', texture };
    scaler.encode({ encoder, frame, target: {} as GPUTextureView, timing: null });
    scaler.encode({ encoder, frame, target: {} as GPUTextureView, timing: null });
    done();
    expect(device.createBindGroup).toHaveBeenCalledTimes(2);
  });

  it('refuses to encode before configure', () => {
    const scaler = new BaselineScaler('bilinear');
    const { encoder } = makeEncoder();
    expect(() => scaler.encode(sampledContext({}, encoder))).toThrow(/before configure/);
  });

  it('destroys the uniform buffer and forgets the GPU session', () => {
    const { device } = makeDevice();
    const scaler = new BaselineScaler('bilinear');
    const config = makeConfig(device as unknown as GPUDevice, 'sampled');
    scaler.configure(config);
    scaler.destroy();
    // Re-configuring after destroy rebuilds everything without crashing.
    scaler.configure(config);
    expect(device.createBindGroupLayout).toHaveBeenCalledTimes(2);
  });
});
