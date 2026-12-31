import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import { IngestBench } from '../src/bench/ingest-bench.js';
import type { GpuContext } from '../src/core/gpu/device.js';

vi.stubGlobal('GPUBufferUsage', { UNIFORM: 1, COPY_DST: 2 });
vi.stubGlobal('GPUTextureUsage', { RENDER_ATTACHMENT: 1, TEXTURE_BINDING: 2 });
vi.stubGlobal('GPUShaderStage', { FRAGMENT: 1 });
// The frame clock is chosen when the module loads, so this must run before the import.
vi.hoisted(() => { vi.stubGlobal('HTMLVideoElement', class { requestVideoFrameCallback() {} }); });

let bench: IngestBench;
let frame: VideoFrameRequestCallback;
let video: { videoWidth: number; videoHeight: number };

beforeEach(() => {
  const pass = { setPipeline() {}, setBindGroup() {}, draw() {}, end() {} };
  const texture = { createView: () => ({}), destroy() {} };
  const device = {
    queue: { writeBuffer() {}, submit() {} },
    createBuffer: () => ({ destroy() {} }),
    createTexture: () => texture,
    createSampler: () => ({}), createBindGroupLayout: () => ({}), createPipelineLayout: () => ({}),
    createShaderModule: () => ({}), createRenderPipeline: () => ({}), createBindGroup: () => ({}),
    importExternalTexture: () => ({}),
    createCommandEncoder: () => ({ beginRenderPass: () => pass, finish: () => ({}) }),
  };
  const gpu = {
    device,
    capabilities: { externalTexture: true, timestampQuery: false, preferredCanvasFormat: 'bgra8unorm' },
  } as unknown as GpuContext;
  const canvas = { width: 0, height: 0, getContext: () => ({ configure() {}, unconfigure() {}, getCurrentTexture: () => texture }) };
  const element = {
    videoWidth: 64, videoHeight: 36, readyState: 4,
    requestVideoFrameCallback: (callback: VideoFrameRequestCallback) => { frame = callback; return 1; },
    cancelVideoFrameCallback() {}, addEventListener() {}, removeEventListener() {},
  };
  video = element;
  bench = new IngestBench(gpu, element as unknown as HTMLVideoElement, canvas as unknown as HTMLCanvasElement,
    { mode: 'ingest', filter: 'bilinear', ingestFormat: 'rgba8unorm' });
  bench.start();
});
afterEach(() => { bench.destroy(); });

const present = (now: number): void => {
  frame(now, { width: video.videoWidth, height: video.videoHeight, mediaTime: now / 1000, presentedFrames: now } as VideoFrameCallbackMetadata);
};

it('reports unmeasured rates and GPU totals as NaN, never 0', () => {
  present(100);
  const stats = bench.stats(100);
  expect(stats.framesRendered).toBe(1);
  expect(stats.ingestPasses).toBe(1);
  expect(stats.meanRenderFps).toBeNaN();
  expect(stats.totalGpuMs).toBeNaN();
});

it('starts a new window when the clip changes resolution', () => {
  for (const now of [100, 200, 300]) present(now);
  expect(bench.stats(300)).toMatchObject({ framesRendered: 3, meanRenderFps: 10 });

  video.videoWidth = 128; video.videoHeight = 72;
  for (const now of [400, 420]) present(now);
  expect(bench.stats(420)).toMatchObject({
    sourceSize: { width: 128, height: 72 }, framesRendered: 2, ingestPasses: 2, elapsedMs: 20, meanRenderFps: 50,
  });
});
