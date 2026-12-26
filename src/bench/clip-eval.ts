/**
 * GPU half of the captured-clip evaluation. `tools/v2/evaluate.py` is the other
 * half: it decodes the clips, serves frames, and computes every metric.
 *
 * What is scored is the shipped WGSL running on a real device, not a port of
 * it. Pixels are read back here, which is forbidden in the frame loop and fine
 * in an offline evaluation.
 */

import { acquireGpu, watchDeviceFailures } from '../core/gpu/device.js';
import { loadModel } from '../core/neural/model.js';
import { BaselineScaler } from '../core/upscale/baseline-scaler.js';
import type { BaselineFilter } from '../core/upscale/baseline.wgsl.js';
import {
  NEURAL_OPTIONAL_FEATURES,
  NeuralUpscaler,
  type NeuralUpscalerOptions,
} from '../core/upscale/neural-upscaler.js';
import type { Size, Upscaler } from '../core/types.js';

interface Variant {
  readonly label: string;
  readonly baseline?: BaselineFilter;
  readonly neural?: Partial<NeuralUpscalerOptions>;
}

interface JobBase {
  readonly source: Size;
  readonly frames: number;
  readonly framesUrl: string;
  readonly variants: readonly Variant[];
}

type Job =
  | { readonly type: 'done' }
  | (JobBase & { readonly type: 'quality'; readonly id: string })
  | (JobBase & {
      readonly type: 'perf';
      readonly rounds: number;
      readonly warmup: number;
      readonly samples: number;
    });

const SCALE = 2;
const server = new URLSearchParams(location.search).get('server') ?? '';

async function post(path: string, body: BodyInit): Promise<void> {
  const response = await fetch(`${server}${path}`, { method: 'POST', body });
  if (!response.ok) throw new Error(`POST ${path}: ${response.status}`);
}

async function main(): Promise<void> {
  const { device, adapterReport } = await acquireGpu({ optionalFeatures: NEURAL_OPTIONAL_FEATURES });
  const failures: string[] = [];
  watchDeviceFailures(device, (message) => failures.push(message));
  const model = await loadModel('/models/aethersr-c16d2.json');
  await post('/hello', JSON.stringify({
    userAgent: navigator.userAgent,
    adapter: adapterReport,
    deviceFeatures: [...device.features].sort(),
  }));

  const build = (variant: Variant): Upscaler =>
    variant.baseline ? new BaselineScaler(variant.baseline) : new NeuralUpscaler(model, variant.neural);

  /** Every frame of the clip as its own texture, so no upload lands inside a timed span. */
  const loadFrames = async (job: JobBase, limit: number): Promise<GPUTexture> => {
    const bytes = await (await fetch(`${server}${job.framesUrl}`)).arrayBuffer();
    const layerBytes = job.source.width * job.source.height * 4;
    const layers = Math.min(limit, job.frames);
    const texture = device.createTexture({
      size: { ...job.source, depthOrArrayLayers: layers },
      format: 'rgba8unorm',
      usage: GPUTextureUsage.COPY_SRC | GPUTextureUsage.COPY_DST,
    });
    for (let i = 0; i < layers; i++) {
      device.queue.writeTexture(
        { texture, origin: { x: 0, y: 0, z: i } },
        bytes, { offset: i * layerBytes, bytesPerRow: job.source.width * 4 }, job.source,
      );
    }
    return texture;
  };

  const makeSource = (size: Size): GPUTexture => device.createTexture({
    size,
    format: 'rgba8unorm',
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
  });

  const quality = async (job: Extract<Job, { type: 'quality' }>): Promise<void> => {
    const target: Size = { width: job.source.width * SCALE, height: job.source.height * SCALE };
    const clip = await loadFrames(job, job.frames);
    const source = makeSource(job.source);
    const sourceView = source.createView();
    const output = device.createTexture({
      size: target,
      format: 'rgba8unorm',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
    });
    const outputView = output.createView();
    // 2560 * 4 is already a multiple of 256, WebGPU's row alignment.
    const bytesPerRow = target.width * 4;
    const readback = device.createBuffer({
      size: bytesPerRow * target.height,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    for (const variant of job.variants) {
      const upscaler = build(variant);
      upscaler.configure({
        device, source: job.source, target, targetFormat: 'rgba8unorm', sourceKind: 'sampled',
        sampledSourceView: sourceView,
      });
      for (let i = 0; i < job.frames; i++) {
        const encoder = device.createCommandEncoder();
        encoder.copyTextureToTexture({ texture: clip, origin: { x: 0, y: 0, z: i } }, { texture: source }, job.source);
        upscaler.encode({ encoder, frame: { kind: 'sampled', view: sourceView }, target: outputView, timing: null });
        encoder.copyTextureToBuffer({ texture: output }, { buffer: readback, bytesPerRow }, target);
        device.queue.submit([encoder.finish()]);
        await readback.mapAsync(GPUMapMode.READ);
        await post(`/frame?id=${job.id}&label=${encodeURIComponent(variant.label)}&i=${i}`,
          readback.getMappedRange().slice(0));
        readback.unmap();
      }
      upscaler.destroy();
    }
    readback.destroy();
    output.destroy();
    source.destroy();
    clip.destroy();
  };

  const perf = async (job: Extract<Job, { type: 'perf' }>): Promise<void> => {
    if (!device.features.has('timestamp-query')) throw new Error('timestamp-query is unavailable');
    const target: Size = { width: job.source.width * SCALE, height: job.source.height * SCALE };
    const layers = Math.min(8, job.frames);
    const clip = await loadFrames(job, layers);
    const source = makeSource(job.source);
    const sourceView = source.createView();
    const output = device.createTexture({
      size: target, format: 'bgra8unorm', usage: GPUTextureUsage.RENDER_ATTACHMENT,
    });
    const outputView = output.createView();
    const querySet = device.createQuerySet({ type: 'timestamp', count: 2 });
    const resolve = device.createBuffer({
      size: 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC,
    });
    const staging = device.createBuffer({
      size: 16 * job.samples, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    const upscalers = job.variants.map((variant) => {
      const upscaler = build(variant);
      upscaler.configure({
        device, source: job.source, target, targetFormat: 'bgra8unorm', sourceKind: 'sampled',
        sampledSourceView: sourceView,
      });
      return { label: variant.label, upscaler };
    });
    const rounds: Record<string, unknown>[] = [];
    for (let round = 0; round < job.rounds; round++) {
      // Rotate the order so no variant always inherits the same GPU clock state.
      for (let k = 0; k < upscalers.length; k++) {
        const entry = upscalers[(k + round) % upscalers.length];
        if (!entry) continue;
        const run = (n: number, record: boolean): void => {
          for (let i = 0; i < n; i++) {
            const encoder = device.createCommandEncoder();
            encoder.copyTextureToTexture(
              { texture: clip, origin: { x: 0, y: 0, z: i % layers } }, { texture: source }, job.source);
            entry.upscaler.encode({
              encoder, frame: { kind: 'sampled', view: sourceView }, target: outputView,
              timing: { querySet, beginIndex: 0, endIndex: 1 },
            });
            if (record) {
              encoder.resolveQuerySet(querySet, 0, 2, resolve, 0);
              encoder.copyBufferToBuffer(resolve, 0, staging, i * 16, 16);
            }
            device.queue.submit([encoder.finish()]);
          }
        };
        run(job.warmup, false);
        await device.queue.onSubmittedWorkDone();
        const wallStart = performance.now();
        run(job.samples, true);
        await device.queue.onSubmittedWorkDone();
        const wallMs = (performance.now() - wallStart) / job.samples;
        await staging.mapAsync(GPUMapMode.READ);
        const ticks = new BigInt64Array(staging.getMappedRange().slice(0));
        staging.unmap();
        const ms: number[] = [];
        for (let i = 0; i < job.samples; i++) {
          ms.push(Number((ticks[i * 2 + 1] ?? 0n) - (ticks[i * 2] ?? 0n)) / 1e6);
        }
        ms.sort((a, b) => a - b);
        const stages = entry.upscaler instanceof NeuralUpscaler ? entry.upscaler.stageTiming : null;
        if (entry.upscaler instanceof NeuralUpscaler) entry.upscaler.resetStageTiming();
        rounds.push({
          round, label: entry.label, p50: ms[Math.floor(ms.length / 2)], p95: ms[Math.floor(ms.length * 0.95)],
          wallPerFrameMs: wallMs, stages,
        });
      }
    }
    await post('/perf', JSON.stringify(rounds));
    for (const { upscaler } of upscalers) upscaler.destroy();
    for (const buffer of [resolve, staging]) buffer.destroy();
    querySet.destroy();
    for (const texture of [clip, source, output]) texture.destroy();
  };

  for (;;) {
    const job = await (await fetch(`${server}/job`)).json() as Job;
    if (job.type === 'done') break;
    if (job.type === 'quality') await quality(job);
    else await perf(job);
    if (failures.length > 0) throw new Error(failures.join('\n'));
    await post('/finished', '');
  }
}

main().catch((error: unknown) =>
  post('/error', error instanceof Error ? (error.stack ?? error.message) : String(error)));
