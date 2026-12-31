import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { ChainBench, type ChainCase } from '../src/bench/chain-bench.js';
import { ConvBench, type ConvCase } from '../src/bench/conv-bench.js';
import { HeadBench, type HeadCase } from '../src/bench/head-bench.js';
import { probeOrt, type OrtProbeConfig } from '../src/bench/ort-bench.js';
import { measureRoofline } from '../src/bench/roofline.js';
import { StemBench, type StemCase } from '../src/bench/stem-bench.js';
import { buildBlockedConvShader } from '../src/core/neural/conv.wgsl.js';

const ort = vi.hoisted(() => {
  const wasm: { wasmPaths?: unknown } = {};
  return { env: { wasm, webgpu: {}, versions: { web: 'test' } }, create: vi.fn() };
});

vi.mock('onnxruntime-web/webgpu', () => ({
  env: ort.env,
  InferenceSession: { create: ort.create },
  Tensor: class {},
}));

interface FakePipeline {
  readonly code: string;
}

/** Records what a benchmark asks of the device. Every timed pass lasts the next of `spansNs`. */
function fakeDevice(spansNs: readonly number[]) {
  const live = new Set<object>();
  const dispatched: string[] = [];
  const bindings: { code: string; bound: number[] }[] = [];
  const state = { openErrorScopes: 0 };
  let timed = 0;
  const resource = <Extra extends object>(extra: Extra) => {
    const created = { ...extra, destroy: () => live.delete(created) };
    live.add(created);
    return created;
  };
  const device = {
    limits: { maxComputeWorkgroupStorageSize: 32768 },
    queue: {
      writeBuffer: () => {},
      writeTexture: () => {},
      submit: () => {},
      onSubmittedWorkDone: async () => {},
    },
    pushErrorScope: () => { state.openErrorScopes++; },
    popErrorScope: () => { state.openErrorScopes--; return Promise.resolve(null); },
    createBuffer: () => resource({
      mapAsync: async () => {},
      getMappedRange: () => new BigInt64Array([0n, BigInt(spansNs[timed++ % spansNs.length] as number)]).buffer,
      unmap: () => {},
    }),
    createTexture: () => resource({ createView: () => ({}) }),
    createQuerySet: () => resource({}),
    createShaderModule: ({ code }: { code: string }) => ({
      code, getCompilationInfo: () => Promise.resolve({ messages: [] }),
    }),
    createComputePipeline: ({ compute }: { compute: { module: { code: string } } }) => ({
      code: compute.module.code,
      getBindGroupLayout: () => ({ code: compute.module.code }),
    }),
    createBindGroup: ({ layout, entries }: { layout: { code: string }; entries: { binding: number }[] }) => {
      bindings.push({ code: layout.code, bound: entries.map((entry) => entry.binding) });
      return {};
    },
    createCommandEncoder: () => ({
      beginComputePass: () => {
        let pipeline: FakePipeline = { code: '' };
        return {
          setPipeline: (next: FakePipeline) => { pipeline = next; },
          setBindGroup: () => {},
          dispatchWorkgroups: () => { dispatched.push(pipeline.code); },
          end: () => {},
        };
      },
      resolveQuerySet: () => {},
      copyBufferToBuffer: () => {},
      finish: () => ({}),
    }),
  };
  return { device: device as unknown as GPUDevice, live, dispatched, bindings, state };
}

const chain: ChainCase = {
  label: 'chain', width: 16, height: 16, channels: 16, layers: 3, mode: 'packed', activation: 'relu',
  residual: false, useF16: false, tileX: 8, tileY: 8, blockX: 1, blockY: 1, outBlock: 16,
};
const stem: StemCase = {
  label: 'stem', width: 16, height: 16, outChannels: 16, mode: 'fused', format: 'rgba8unorm',
  useF16: false, blockX: 1, blockY: 1, tileX: 8, tileY: 8,
};
const head: HeadCase = {
  label: 'head', width: 16, height: 16, inChannels: 16, useF16: false, blockX: 2, blockY: 2, tileX: 8, tileY: 8,
};
const conv: ConvCase = {
  label: 'conv', width: 16, height: 16, inChannels: 16, outChannels: 16, tileX: 8, tileY: 8, blockX: 1,
  activation: 'relu', useF16: false, residual: false, variant: 'blocked', outBlock: 16, packedOutput: true,
};

beforeEach(() => {
  const flags = new Proxy({}, { get: () => 0 });
  for (const name of ['GPUBufferUsage', 'GPUTextureUsage', 'GPUMapMode']) vi.stubGlobal(name, flags);
});
afterEach(() => { vi.unstubAllGlobals(); });

describe('benchmark cases', () => {
  it('runs the residual kernel on every chain layer after the first', async () => {
    const gpu = fakeDevice([1_000_000]);
    const [result] = await new ChainBench(gpu.device, 1, 0).run([{ ...chain, residual: true }]);
    const shader = {
      inChannels: 16, outChannels: 16, tileX: 8, tileY: 8, blockX: 1, blockY: 1, outBlock: 16,
      activation: 'relu', useF16: false, weightLayout: 'tap-major', packedOutput: true,
    } as const;
    const plain = buildBlockedConvShader({ ...shader, residual: false });
    const residual = buildBlockedConvShader({ ...shader, residual: true });
    expect(plain).not.toBe(residual);
    expect(gpu.dispatched).toEqual([plain, residual, residual]);
    expect(result?.valid).toBe(true);
  });

  it('binds everything the global-residual head shader declares', async () => {
    const gpu = fakeDevice([1_000_000]);
    await new HeadBench(gpu.device, 1, 0).run([{ ...head, globalResidual: true }]);
    const [group] = gpu.bindings;
    const declared = [...(group?.code ?? '').matchAll(/@binding\((\d+)\)/g)].map((match) => Number(match[1]));
    expect(declared).toContain(5);
    expect(new Set(group?.bound)).toEqual(new Set(declared));
  });

  // Dropping the zero spans would report the median of the surviving samples.
  it('keeps zero-length spans in the median', async () => {
    const spans = [0, 0, 0, 5_000_000, 5_000_000];
    const [chainResult] = await new ChainBench(fakeDevice(spans).device, 5, 0).run([chain]);
    const [stemResult] = await new StemBench(fakeDevice(spans).device, 5, 0).run([stem]);
    const [headResult] = await new HeadBench(fakeDevice(spans).device, 5, 0).run([head]);
    for (const result of [chainResult, stemResult, headResult]) {
      expect(result).toMatchObject({ medianMs: 0, valid: false });
    }
  });

  it('reports no roofline throughput when the probe did not run', async () => {
    const results = await measureRoofline(fakeDevice([0, 0, 5_000_000]).device, false);
    expect(results.map((result) => result.diagnostics.length)).toEqual([1, 1]);
    expect(results[0]?.gbPerSecond).toBeNaN();
    expect(results[1]?.gflopPerSecond).toBeNaN();
  });

  it('invalidates options the selected kernel does not implement', async () => {
    const [twoPass] = await new StemBench(fakeDevice([1_000_000]).device, 1, 0).run([
      { ...stem, mode: 'two-pass', kernel: 5 },
    ]);
    const [matrix] = await new ConvBench(fakeDevice([1_000_000]).device, 0, 1, 0).run([
      { ...conv, variant: 'matrix', residual: true },
    ]);
    expect(twoPass).toMatchObject({ valid: false, diagnostics: [expect.stringContaining('3x3')] });
    expect(matrix).toMatchObject({ valid: false, diagnostics: [expect.stringContaining('residual')] });
  });

  it.each([
    ['chain', (device: GPUDevice) => new ChainBench(device, 1, 0).run([{ ...chain, channels: 6 }])],
    ['stem', (device: GPUDevice) => new StemBench(device, 1, 0).run([{ ...stem, kernel: 2 }])],
    ['head', (device: GPUDevice) => new HeadBench(device, 1, 0).run([{ ...head, inChannels: 6 }])],
    ['conv', (device: GPUDevice) => new ConvBench(device, 0, 1, 0).run([{ ...conv, inChannels: 6 }])],
  ])('leaves no error scope or resource behind when a %s case throws', async (_name, run) => {
    const gpu = fakeDevice([1_000_000]);
    await expect(run(gpu.device)).rejects.toThrow();
    expect(gpu.state.openErrorScopes).toBe(0);
    expect(gpu.live.size).toBe(0);
  });

  it('refuses a second ORT wasm build on the same page', async () => {
    ort.create.mockRejectedValue(new Error('no session in this test'));
    const config: OrtProbeConfig = {
      modelUrl: 'model.onnx', providers: ['webgpu'], channels: 1, width: 1, height: 1, iterations: 1,
      inputLocation: 'cpu', outputLocation: 'cpu', wasmVariant: 'asyncify',
    };
    await probeOrt(config);
    const loaded = ort.env.wasm.wasmPaths;
    const second = await probeOrt({ ...config, wasmVariant: 'jspi' });
    expect(second.error).toContain('asyncify runtime is already loaded');
    expect(ort.env.wasm.wasmPaths).toBe(loaded);
  });
});
