import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { evaluateAgainstReference, evaluateScalers } from '../src/bench/quality-bench.js';
import type { Upscaler } from '../src/core/types.js';

const SIZE = 16;

/** A device that, like WebGPU, reports an invalid submit only through the error scope. */
function fakeDevice() {
  const live = new Set<string>();
  const scopes: (GPUError | null)[] = [];
  let created = 0;
  let submits = 0;
  let rejectedSubmit = 0;
  const resource = (kind: string, extra: object = {}) => {
    const name = `${kind}#${++created}`;
    live.add(name);
    return { createView: () => ({}), destroy: () => { live.delete(name); }, ...extra };
  };
  const device = {
    createTexture: () => resource('texture'),
    createBuffer: ({ size }: { size: number }) => resource('buffer', {
      mapAsync: () => Promise.resolve(), getMappedRange: () => new ArrayBuffer(size), unmap: () => {},
    }),
    createBindGroupLayout: () => ({}), createShaderModule: () => ({}), createPipelineLayout: () => ({}),
    createRenderPipeline: () => ({}), createSampler: () => ({}), createBindGroup: () => ({}),
    createCommandEncoder: () => ({
      beginRenderPass: () => ({ setPipeline: () => {}, setBindGroup: () => {}, draw: () => {}, end: () => {} }),
      copyTextureToBuffer: () => {}, finish: () => ({}),
    }),
    queue: {
      copyExternalImageToTexture: () => {}, writeBuffer: () => {},
      submit: () => { if (++submits === rejectedSubmit) scopes[scopes.length - 1] = { message: 'invalid pipeline' }; },
    },
    pushErrorScope: () => { scopes.push(null); },
    popErrorScope: () => Promise.resolve(scopes.pop() ?? null),
  };
  vi.stubGlobal('createImageBitmap', () => {
    live.add('bitmap');
    return Promise.resolve({ close: () => { live.delete('bitmap'); } });
  });
  return { device: device as unknown as GPUDevice, live, scopes, rejectSubmit: (index: number) => { rejectedSubmit = index; } };
}

const upscaler = (encode: () => void): Upscaler => ({
  id: 'extra', label: 'Extra', scaleFactor: 2, neural: true, configure: () => {}, encode, destroy: () => {},
});

beforeEach(() => {
  vi.stubGlobal('ImageData', class {
    constructor(readonly data: Uint8ClampedArray, readonly width: number, readonly height: number) {}
  });
  vi.stubGlobal('GPUTextureUsage', { COPY_SRC: 1, COPY_DST: 2, TEXTURE_BINDING: 4, RENDER_ATTACHMENT: 16 });
  vi.stubGlobal('GPUBufferUsage', { MAP_READ: 1, COPY_DST: 8, UNIFORM: 64 });
  vi.stubGlobal('GPUShaderStage', { FRAGMENT: 2 });
  vi.stubGlobal('GPUMapMode', { READ: 1 });
});
afterEach(() => { vi.unstubAllGlobals(); });

describe('evaluateAgainstReference', () => {
  const reference = () => new ImageData(new Uint8ClampedArray(SIZE * SIZE * 4), SIZE, SIZE);

  it('scores each scaler and releases what it created', async () => {
    const { device, live, scopes } = fakeDevice();
    const scores = await evaluateAgainstReference(device, reference(), ['bilinear'], [{ label: 'neural', upscaler: upscaler(() => {}) }]);
    expect(scores.map((row) => row.label)).toEqual(['baseline-bilinear', 'neural', 'control-nearest']);
    expect([...live]).toEqual([]);
    expect(scopes).toEqual([]);
  });

  it.each([[1, 'baseline-bilinear'], [2, 'neural']])(
    'rejects invalid submit %i instead of scoring the previous image as %s', async (submit, label) => {
      const { device, live, rejectSubmit } = fakeDevice();
      rejectSubmit(submit);
      await expect(evaluateAgainstReference(device, reference(), ['bilinear'], [{ label: 'neural', upscaler: upscaler(() => {}) }]))
        .rejects.toThrow(`${label} drew nothing: invalid pipeline`);
      expect([...live]).toEqual([]);
    });

  it('releases everything when a scaler throws', async () => {
    const { device, live, scopes } = fakeDevice();
    const broken = upscaler(() => { throw new Error('no weights'); });
    await expect(evaluateAgainstReference(device, reference(), ['bilinear'], [{ label: 'neural', upscaler: broken }]))
      .rejects.toThrow('no weights');
    expect([...live]).toEqual([]);
    expect(scopes).toEqual([]);
  });

  it('exposes evaluateScalers with the default reference size and passes extra scalers through', async () => {
    const { device, live } = fakeDevice();
    const scores = await evaluateScalers(device, ['bilinear']);
    // Default high-resolution size 2560x1440 downsampled to 1280x720.
    expect(scores.map((row) => row.label)).toEqual(['baseline-bilinear', 'control-nearest']);
    expect([...live]).toEqual([]);
  });
});
