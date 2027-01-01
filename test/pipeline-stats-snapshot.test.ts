import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { GpuContext } from '../src/core/gpu/device.js';
import { VideoPipeline } from '../src/core/pipeline.js';
import type { EncodeContext, FrameTextureKind, FrameTick, Size, Upscaler, UpscalerConfig } from '../src/core/types.js';

/**
 * The immutable `PipelineStats` snapshot: what a paused overlay or an exported
 * benchmark record reads. The hot path and teardown have their own files; this
 * one pins the accounting fields that only `stats()` exposes — skip counting,
 * elapsed-time brackets, and per-path decode latency visibility.
 */

const mocks = vi.hoisted(() => ({
  deliver: null as ((tick: FrameTick) => void) | null,
  running: false,
  quality: { totalVideoFrames: 0, droppedVideoFrames: 0, corruptedVideoFrames: 0 },
  sampledView: null as GPUTextureView | null,
}));

vi.mock('../src/core/acquisition/video-source.js', () => ({
  VideoFrameSource: class {
    readonly clock = 'rvfc';
    readonly loadGeneration = 0;
    get running() { return mocks.running; }
    quality() { return { ...mocks.quality }; }
    start(callback: (tick: FrameTick) => void) { mocks.deliver = callback; mocks.running = true; }
    stop() { mocks.running = false; }
    destroy() { this.stop(); mocks.deliver = null; }
  },
}));

vi.mock('../src/core/acquisition/frame-importer.js', () => ({
  FrameImporter: class {
    readonly kind: FrameTextureKind = 'sampled';
    readonly configure = (size: Size) => { mocks.sampledView ??= {} as GPUTextureView; void size; };
    get sampledView() { return mocks.sampledView; }
    readonly acquire = () => ({ kind: 'sampled', view: mocks.sampledView });
    readonly destroy = () => {};
  },
}));

vi.mock('../src/core/present/canvas-target.js', () => ({
  CanvasTarget: class {
    size: Size = { width: 0, height: 0 };
    configure(_device: GPUDevice, size: Size) { this.size = size; }
    currentView() { return {}; }
    readonly unconfigure = () => {};
  },
}));


function makeHarness() {
  const pending: (() => void)[] = [];
  const clock = { now: 10 };
  vi.spyOn(performance, 'now').mockImplementation(() => clock.now);
  const encoder = {
    resolveQuerySet: vi.fn(), copyBufferToBuffer: vi.fn(), finish: vi.fn(() => ({})),
  };
  const device = {
    createQuerySet: vi.fn(() => ({ destroy: vi.fn() })),
    createBuffer: vi.fn(() => ({
      mapAsync: () => new Promise<void>((resolve) => pending.push(resolve)),
      getMappedRange: () => new BigInt64Array([0n, 2_000_000n]).buffer,
      unmap: vi.fn(), destroy: vi.fn(),
    })),
    createCommandEncoder: vi.fn(() => encoder),
    queue: { submit: vi.fn() },
  };
  const upscaler: Upscaler = {
    id: 'first', label: 'First', neural: true, scaleFactor: 2,
    configure: vi.fn<(config: UpscalerConfig) => void>(),
    encode: vi.fn<(context: EncodeContext) => void>(),
    destroy: vi.fn(),
  };
  const gpu = {
    device, capabilities: { timestampQuery: true, externalTexture: false, preferredCanvasFormat: 'rgba8unorm' },
  } as unknown as GpuContext;
  const pipeline = new VideoPipeline(gpu, {} as HTMLVideoElement, {} as HTMLCanvasElement, upscaler);
  pipeline.start();
  return {
    pipeline, clock,
    emit: (tick: FrameTick) => {
      if (mocks.deliver === null) throw new Error('Frame source was not started');
      mocks.deliver(tick);
    },
    settle: async () => {
      while (pending.length > 0) {
        pending.shift()?.();
        await Promise.resolve();
        await Promise.resolve();
        await Promise.resolve();
      }
    },
  };
}

function tick(size: Size, now: number, presentedDelta = 1, decodeLatencyMs: number | null = null): FrameTick {
  return {
    now, mediaTime: now / 1000, size, presentedDelta,
    presentationTime: now - 2, expectedDisplayTime: now + 16, decodeLatencyMs,
  };
}

const SOURCE = { width: 320, height: 180 };

describe('PipelineStats snapshot accounting', () => {
  beforeEach(() => {
    mocks.running = false;
    mocks.sampledView = null;
    mocks.quality = { totalVideoFrames: 0, droppedVideoFrames: 0, corruptedVideoFrames: 0 };
    vi.stubGlobal('GPUBufferUsage', { COPY_SRC: 0x0004, COPY_DST: 0x0008, QUERY_RESOLVE: 0x0200, MAP_READ: 0x0001 });
    vi.stubGlobal('GPUMapMode', { READ: 0x0001 });
  });

  afterEach(() => {
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
  });

  it('counts skipped frames from presentedDelta and brackets elapsed time from the first frame', async () => {
    const { pipeline, emit, settle } = makeHarness();
    emit(tick(SOURCE, 100, 1));
    await settle();
    emit(tick(SOURCE, 116, 1));
    await settle();
    emit(tick(SOURCE, 132, 1));
    await settle();
    // elapsedMs measures from the first *completed* tick (100), not from reset.
    expect(pipeline.stats(140)).toMatchObject({
      running: true, clock: 'rvfc', framesRendered: 3, framesSkipped: 0, elapsedMs: 40,
    });
    emit(tick(SOURCE, 200, 3));
    await settle();
    expect(pipeline.stats(210)).toMatchObject({ framesRendered: 4, framesSkipped: 2, elapsedMs: 110 });
    pipeline.destroy();
  });

  it('reports decode latency only from ticks that carried one, without reading it as free', async () => {
    const { pipeline, emit, settle } = makeHarness();
    emit(tick(SOURCE, 100, 1, null));
    await settle();
    const beforeDecode = pipeline.stats(100);
    expect(beforeDecode.decodeLatencyMs).toBeNull();
    expect(beforeDecode.gpuPassMs).toMatchObject({ samples: 1 });
    emit(tick(SOURCE, 116, 1, 5));
    await settle();
    emit(tick(SOURCE, 132, 1, 7));
    await settle();
    const decode = pipeline.stats(132).decodeLatencyMs;
    expect(decode).toMatchObject({ mean: 6, p50: 6, p95: 6.9, max: 7, samples: 2 });
    pipeline.destroy();
  });

  it('reports the reset-baselined decoder counters and stage identity in the snapshot', async () => {
    // The mock reports lifetime totals that already include prior playback.
    mocks.quality = { totalVideoFrames: 10, droppedVideoFrames: 1, corruptedVideoFrames: 0 };
    const { pipeline, emit, settle } = makeHarness();
    emit(tick(SOURCE, 100));
    await settle();
    const stats = pipeline.stats(100);
    expect(stats).toMatchObject({
      upscalerId: 'first', upscalerLabel: 'First', neural: true, scaleFactor: 2,
      sourceSize: SOURCE, targetSize: { width: 640, height: 360 },
      // Without a reset the UA lifetime totals are reported raw.
      quality: { totalVideoFrames: 10, droppedVideoFrames: 1, corruptedVideoFrames: 0 },
    });
    // The element reports fresh counters after a reload; a rewind cannot read
    // as negative, and later growth counts only the new frames.
    mocks.quality = { totalVideoFrames: 14, droppedVideoFrames: 2, corruptedVideoFrames: 1 };
    emit(tick(SOURCE, 116));
    await settle();
    expect(pipeline.stats(116).quality).toEqual({
      totalVideoFrames: 14, droppedVideoFrames: 2, corruptedVideoFrames: 1,
    });
    pipeline.destroy();
  });
});
