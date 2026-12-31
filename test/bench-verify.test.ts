import { describe, expect, it, vi } from 'vitest';
import { BridgeBench } from '../src/bench/bridge-bench.js';
import { verifyChain } from '../src/bench/chain-verify.js';
import { verifyConv } from '../src/bench/conv-verify.js';
import { verifyStem } from '../src/bench/stem-verify.js';
import { buildSequenceResult } from '../src/bench/temporal-bench.js';

vi.stubGlobal('GPUBufferUsage', {
  MAP_READ: 0x0001, COPY_SRC: 0x0004, COPY_DST: 0x0008, UNIFORM: 0x0040, STORAGE: 0x0080,
});
vi.stubGlobal('GPUTextureUsage', { COPY_DST: 0x02, TEXTURE_BINDING: 0x04 });
vi.stubGlobal('GPUMapMode', { READ: 1 });

/** A device that accepts every command and whose readback is entirely NaN. */
function nanDevice(): GPUDevice {
  const pass = {
    setPipeline: () => {}, setBindGroup: () => {}, dispatchWorkgroups: () => {}, end: () => {},
  };
  return {
    queue: { writeBuffer: () => {}, writeTexture: () => {}, submit: () => {} },
    createBuffer: ({ size }: GPUBufferDescriptor) => ({
      mapAsync: () => Promise.resolve(),
      getMappedRange: () => new Float32Array(size / 4).fill(NaN).buffer,
      unmap: () => {},
      destroy: () => {},
    }),
    createTexture: () => ({ createView: () => ({}), destroy: () => {} }),
    createShaderModule: () => ({ getCompilationInfo: () => Promise.resolve({ messages: [] }) }),
    createComputePipeline: () => ({ getBindGroupLayout: () => ({}) }),
    createBindGroup: () => ({}),
    createCommandEncoder: () => ({
      beginComputePass: () => pass, copyBufferToBuffer: () => {}, finish: () => ({}),
    }),
    pushErrorScope: () => {},
    popErrorScope: () => Promise.resolve(null),
  } as unknown as GPUDevice;
}

describe('kernel verifiers', () => {
  // NaN fails every ordering comparison, so a maximum-error check alone reports
  // zero error for an output that contains no numbers at all.
  const shape = { width: 4, height: 4, tileX: 4, tileY: 4, blockX: 1, blockY: 1 } as const;

  it('fails a convolution whose output is NaN', async () => {
    const result = await verifyConv(nanDevice(), {
      ...shape, inChannels: 4, outChannels: 4, activation: 'relu', residual: false,
    });
    expect(result.diagnostics).toEqual([]);
    expect(result).toMatchObject({ passed: false, nonFinite: 64 });
  });

  it('fails a chain whose output is NaN', async () => {
    const result = await verifyChain(nanDevice(), {
      ...shape, channels: 4, layers: 2, mode: 'packed', activation: 'relu', outBlock: 4,
    });
    expect(result.diagnostics).toEqual([]);
    expect(result).toMatchObject({ passed: false, nonFinite: 64 });
  });

  it('fails a stem whose output is NaN', async () => {
    const result = await verifyStem(nanDevice(), { ...shape, outChannels: 4, activation: 'relu' });
    expect(result.diagnostics).toEqual([]);
    expect(result).toMatchObject({ passed: false, nonFinite: 64 });
  });
});

describe('BridgeBench.captureAndVerify', () => {
  it('stays usable after being called while the frame loop is stopped', async () => {
    const gpu = { device: nanDevice(), capabilities: { externalTexture: true } };
    const bench = new BridgeBench(
      gpu as unknown as ConstructorParameters<typeof BridgeBench>[0],
      { addEventListener: () => {} } as unknown as HTMLVideoElement,
      { format: 'rgba8unorm', outChannels: 4, useF16: false, blockX: 1, blockY: 1, tileX: 8, tileY: 8 },
    );
    await expect(bench.captureAndVerify()).rejects.toThrow('requires the frame loop to be running');
    await expect(bench.captureAndVerify()).rejects.toThrow('requires the frame loop to be running');
  });
});

describe('temporal bench notes', () => {
  it.each([
    { panPxPerFrame: 0.5, strideFrames: 1, fractional: false },
    { panPxPerFrame: 0.25, strideFrames: 2, fractional: true },
  ])('says why a $panPxPerFrame px pan at 2x is compared $strideFrames frame(s) apart', (pan) => {
    const result = buildSequenceResult(
      'bilinear', 'translating', [0, 1, 2].map(() => new Uint8Array(16 * 8 * 4)),
      { width: 8, height: 4, frameCount: 3, panPxPerFrame: pan.panPxPerFrame, zoomPerFrame: 0 },
      { width: 16, height: 8 },
    );
    expect(result.motionCompensated).toMatchObject({
      strideFrames: pan.strideFrames, shiftOutputPixels: { x: -1, y: 0 },
    });
    expect(result.notes.join(' ').includes('not an integer')).toBe(pan.fractional);
  });
});
