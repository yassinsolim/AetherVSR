import { beforeEach, afterEach, describe, expect, it, vi } from 'vitest';
import { TemporalStabiliser } from '../src/core/neural/temporal.js';
import { COARSE_SCALE, MOTION_BLOCK } from '../src/core/neural/temporal.wgsl.js';

interface RecordedTexture {
  readonly label: string;
  readonly width: number;
  readonly height: number;
  destroyed: boolean;
}

/** A recording device: one entry per texture, one per pipeline, in creation order. */
interface Recorder {
  readonly device: GPUDevice;
  readonly textures: readonly RecordedTexture[];
  readonly pipelines: readonly string[];
  readonly samplerCount: number;
}

function recorder(): Recorder {
  const textures: RecordedTexture[] = [];
  const pipelines: string[] = [];
  let samplerCreated = 0;
  const device = {
    createTexture: ({ label, size }: { label: string; size: { width: number; height: number } }) => {
      const texture: RecordedTexture = { label, width: size.width, height: size.height, destroyed: false };
      textures.push(texture);
      return { createView: () => ({ view: label }), destroy: () => { texture.destroyed = true; } };
    },
    createSampler: () => { samplerCreated++; return {}; },
    createShaderModule: ({ code }: { code: string }) => ({ code, getCompilationInfo: () => Promise.resolve({ messages: [] }) }),
    createComputePipeline: ({ label }: { label: string }) => {
      pipelines.push(label);
      return { label, getBindGroupLayout: () => ({}) };
    },
    createBindGroup: ({ label }: { label: string }) => ({ label }),
  };
  return {
    device: device as unknown as GPUDevice,
    textures, pipelines,
    get samplerCount(): number { return samplerCreated; },
  };
}

describe('TemporalStabiliser resources', () => {
  let stage: Recorder;
  const source = {} as GPUTextureView;
  const upscaled = {} as GPUTextureView;

  beforeEach(() => {
    vi.stubGlobal('GPUTextureUsage', { STORAGE_BINDING: 0x02, TEXTURE_BINDING: 0x04 });
    vi.stubGlobal('GPUBufferUsage', { MAP_READ: 0x0001, COPY_SRC: 0x0004, COPY_DST: 0x0008 });
    stage = recorder();
  });
  afterEach(() => { vi.unstubAllGlobals(); });

  it('sizes every texture from the source dimensions and accounts for all bytes', () => {
    const stabiliser = new TemporalStabiliser(stage.device, source, upscaled, { width: 1280, height: 720 });
    const blocksX = Math.ceil(1280 / MOTION_BLOCK);
    const blocksY = Math.ceil(720 / MOTION_BLOCK);
    const byLabel = (label: string) =>
      stage.textures.filter((texture) => texture.label === `aethervsr:nn:temporal:${label}`);
    // One texture per parity label (luma0/luma1, ...), one each of the
    // single-shot targets.
    expect(byLabel('luma0')).toHaveLength(1);
    expect(byLabel('luma1')).toHaveLength(1);
    expect(byLabel('history0')).toHaveLength(1);
    expect(byLabel('history1')).toHaveLength(1);
    expect(byLabel('coarse-motion')).toHaveLength(1);
    expect(byLabel('selected')).toHaveLength(1);
    expect(byLabel('coarse-luma0')[0]).toMatchObject({ width: 1280 / COARSE_SCALE, height: 720 / COARSE_SCALE });
    expect(byLabel('motion0')[0]).toMatchObject({ width: blocksX, height: blocksY });
    expect(byLabel('history0')[0]).toMatchObject({ width: 2560, height: 1440 });
    // rgba16float is 8 bytes per pixel: two full frames each for luma and
    // history, one selected frame, the coarse pyramid and the motion fields.
    const expectedPixels = 2 * (1280 * 720) + 2 * (320 * 180) + 2 * (blocksX * blocksY)
      + blocksX * blocksY + 1280 * 720 + 2 * (2560 * 1440);
    // Every texture is rgba16float: 8 bytes per pixel.
    expect(stabiliser.bytes).toBe(expectedPixels * 8);
  });

  it('creates one pipeline per stage in the documented order and returns alternating parity', () => {
    const stabiliser = new TemporalStabiliser(stage.device, source, upscaled, { width: 128, height: 64 });
    const encoder = {
      beginComputePass: () => ({
        setPipeline: () => {}, setBindGroup: () => {}, dispatchWorkgroups: () => {}, end: () => {},
      }),
    };
    const parities = [0, 1, 2].map(() => stabiliser.encode(encoder as unknown as GPUCommandEncoder));
    expect(parities).toEqual([0, 1, 0]);
    expect(stage.pipelines).toEqual([
      'aethervsr:nn:temporal:luma', 'aethervsr:nn:temporal:coarse-luma', 'aethervsr:nn:temporal:coarse-search',
      'aethervsr:nn:temporal:refine', 'aethervsr:nn:temporal:select', 'aethervsr:nn:temporal:resolve',
    ]);
    expect(stage.samplerCount).toBe(1);
  });

  it('destroy() releases every allocated texture exactly once', () => {
    const stabiliser = new TemporalStabiliser(stage.device, source, upscaled, { width: 64, height: 64 });
    expect(stage.textures.every((texture) => !texture.destroyed)).toBe(true);
    stabiliser.destroy();
    expect(stage.textures.every((texture) => texture.destroyed)).toBe(true);
    // A second destroy is idempotent: nothing owns these objects anymore.
    stabiliser.destroy();
    expect(stage.textures.every((texture) => texture.destroyed)).toBe(true);
  });
});
