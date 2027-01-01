import { describe, expect, it, vi } from 'vitest';
import { verifyGolden, type GoldenResult } from '../src/bench/golden-verify.js';
import type { ModelFile } from '../src/core/neural/model.js';
import modelJson from '../public/models/aethersr-c16d2.json';
import goldenJson from '../public/models/golden-c16d2.json';

vi.stubGlobal('GPUBufferUsage', { MAP_READ: 0x0001, COPY_SRC: 0x0004, COPY_DST: 0x0008, UNIFORM: 0x0040, STORAGE: 0x0080 });
vi.stubGlobal('GPUTextureUsage', { STORAGE_BINDING: 0x02, TEXTURE_BINDING: 0x04, COPY_SRC: 0x08, COPY_DST: 0x10 });
vi.stubGlobal('GPUMapMode', { READ: 1 });

/** The committed production model and the vectors exported from exactly it. */
const model = modelJson as unknown as ModelFile;
const golden = goldenJson as unknown as Parameters<typeof verifyGolden>[2];
const PIXELS = 24 * 16;
const CHANNELS = 16;

/**
 * A device whose readbacks are recorded once and served in allocation order:
 * every stage readback and both output readbacks return the same reference
 * bytes, so the verifier re-reads the reference data it was handed. Create
 * buffers record their usage so the test can bind allocations to readbacks.
 */
function referenceDevice(reference: () => ArrayBuffer): GPUDevice {
  interface Recording {
    usage: number;
    size: number;
  }
  const buffers: Recording[] = [];
  const textures: { format?: string }[] = [];
  const pass = {
    setPipeline: () => {}, setBindGroup: () => {}, dispatchWorkgroups: () => {}, end: () => {},
  };
  const device = {
    queue: { writeBuffer: () => {}, writeTexture: () => {}, submit: () => {} },
    createBuffer: ({ size, usage }: GPUBufferDescriptor & { usage: number }) => {
      const record = { usage, size };
      buffers.push(record);
      return {
        mapAsync: () => Promise.resolve(),
        getMappedRange: () => reference(),
        unmap: () => {},
        destroy: () => {},
      };
    },
    createTexture: ({ format }: GPUTextureDescriptor) => {
      const record: { format?: string } = { format };
      textures.push(record);
      return { createView: () => ({}), destroy: () => {} };
    },
    createSampler: () => ({}),
    createShaderModule: () => ({ getCompilationInfo: () => Promise.resolve({ messages: [] }) }),
    createComputePipeline: () => ({ getBindGroupLayout: () => ({}) }),
    createBindGroup: () => ({}),
    createCommandEncoder: () => ({
      beginComputePass: () => pass, copyBufferToBuffer: () => {}, copyTextureToBuffer: () => {}, finish: () => ({}),
    }),
    pushErrorScope: () => {},
    popErrorScope: () => Promise.resolve(null),
  };
  return device as unknown as GPUDevice;
}

/** Float32 bytes repeating one value, sized for the largest readback. */
function repeat(value: number, count: number): ArrayBuffer {
  return new Float32Array(count).fill(value).buffer;
}

const uniform = () => repeat(0.5, 24576 / 4);
const device = referenceDevice(uniform);

describe('verifyGolden comparison semantics', () => {
  it('rejects vectors exported from different weights before touching the GPU', async () => {
    const other = { ...golden, modelSha256: '0'.repeat(64) } as typeof golden;
    await expect(verifyGolden(device, model, other, false)).rejects.toThrow(/exported from model sha256/);
  });

  it('compares every stage against the reference data the device returns', async () => {
    // With every readback equal to 0.5 and a reference also filled with 0.5,
    // the max error is exactly zero. A degenerate reference range fails the
    // stage on purpose: the verifier refuses to score a comparison that
    // cannot discriminate.
    const flat = { ...golden, stages: Object.fromEntries(
      Object.entries(golden.stages).map(([name, values]) => [name, values.map(() => 0.5)]),
    ), output: golden.output.map(() => 0.5) } as typeof golden;
    const result: GoldenResult = await verifyGolden(device, model, flat, false, 0.001, false);
    const names = result.stages.map(stage => stage.stage);
    expect(names).toEqual(['stem', 'body.0', 'body.1']);
    for (const stage of result.stages) {
      expect(stage.maxAbsError).toBe(0);
      expect(stage.passed).toBe(false);
      expect(stage.elements).toBe(PIXELS * CHANNELS);
      expect(stage.referenceRange).toEqual([0.5, 0.5]);
    }
  });

  it('tolerates a discriminating reference and passes when within tolerance', async () => {
    const varied = { ...golden, stages: Object.fromEntries(
      Object.entries(golden.stages).map(([name, values]) =>
        [name, values.map((_, index) => (index % 2 === 0 ? 0.4 : 0.6))]),
    ), output: golden.output.map(() => 0.5) } as typeof golden;
    const result = await verifyGolden(device, model, varied, false, 0.2, false);
    for (const stage of result.stages) {
      expect(stage.maxAbsError).toBeCloseTo(0.1, 12);
      expect(stage.referenceRange).toEqual([0.4, 0.6]);
      expect(stage.passed).toBe(true);
    }
  });

  it('rejects a truncated reference with an infinite maximum error', async () => {
    const truncated = { ...golden, stages: { ...golden.stages, stem: golden.stages.stem!.slice(0, 4) } } as typeof golden;
    const result = await verifyGolden(device, model, truncated, false, 0.001, false);
    const stem = result.stages.find(stage => stage.stage === 'stem');
    expect(stem).toBeDefined();
    expect(stem).toMatchObject({ maxAbsError: Number.POSITIVE_INFINITY, meanAbsError: Number.POSITIVE_INFINITY, elements: 0, passed: false });
  });
});
