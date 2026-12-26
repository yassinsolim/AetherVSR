import type { Size } from '../types.js';
import {
  COARSE_LUMA_SHADER,
  COARSE_SCALE,
  COARSE_SEARCH_SHADER,
  LUMA_SHADER,
  MOTION_BLOCK,
  REFINE_SHADER,
  RESOLVE_SHADER,
  SELECT_SHADER,
} from './temporal.wgsl.js';

/** Bytes per pixel of `rgba16float`, the only format used here. */
const BYTES_PER_PIXEL = 8;

interface Step {
  readonly pipeline: GPUComputePipeline;
  /** One bind group per frame parity: the current and previous textures swap roles. */
  readonly groups: readonly [GPUBindGroup, GPUBindGroup];
  readonly dispatch: readonly [number, number];
}

/**
 * Motion-compensated temporal accumulation of the upscaled frames.
 *
 * It finds where each source pixel was in the previous frame, checks that the
 * two really match, and blends the upscaled result with its own history there.
 * Where they do not match, the new frame passes through untouched, so scene
 * cuts, seeks and uncovered background need no reset signal.
 *
 * Everything is allocated in the constructor; {@link encode} only records.
 */
export class TemporalStabiliser {
  readonly bytes: number;
  private readonly textures: GPUTexture[] = [];
  private readonly steps: readonly Step[];
  private readonly outputs: readonly [GPUTextureView, GPUTextureView];
  private parity: 0 | 1 = 0;

  constructor(
    device: GPUDevice,
    source: GPUTextureView,
    upscaled: GPUTextureView,
    size: Size,
  ) {
    const { width, height } = size;
    let bytes = 0;
    const texture = (label: string, w: number, h: number): GPUTextureView => {
      const created = device.createTexture({
        label: `aethervsr:nn:temporal:${label}`,
        size: { width: w, height: h },
        format: 'rgba16float',
        usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
      });
      this.textures.push(created);
      bytes += w * h * BYTES_PER_PIXEL;
      return created.createView();
    };
    const pair = (label: string, w: number, h: number): [GPUTextureView, GPUTextureView] =>
      [texture(`${label}0`, w, h), texture(`${label}1`, w, h)];

    const coarseW = Math.ceil(width / COARSE_SCALE);
    const coarseH = Math.ceil(height / COARSE_SCALE);
    const blocksX = Math.ceil(width / MOTION_BLOCK);
    const blocksY = Math.ceil(height / MOTION_BLOCK);
    const luma = pair('luma', width, height);
    const coarseLuma = pair('coarse-luma', coarseW, coarseH);
    const motion = pair('motion', blocksX, blocksY);
    const coarseMotion = texture('coarse-motion', blocksX, blocksY);
    const selected = texture('selected', width, height);
    const history = pair('history', width * 2, height * 2);
    this.outputs = history;
    this.bytes = bytes;

    const linear = device.createSampler({ magFilter: 'linear', minFilter: 'linear' });
    const step = (
      label: string,
      code: string,
      dispatch: readonly [number, number],
      resources: (now: 0 | 1, before: 0 | 1) => readonly GPUBindingResource[],
    ): Step => {
      const module = device.createShaderModule({ label: `aethervsr:nn:temporal:${label}`, code });
      const pipeline = device.createComputePipeline({
        label: `aethervsr:nn:temporal:${label}`,
        layout: 'auto',
        compute: { module, entryPoint: 'main' },
      });
      const group = (now: 0 | 1, before: 0 | 1): GPUBindGroup => device.createBindGroup({
        label: `aethervsr:nn:temporal:${label}`,
        layout: pipeline.getBindGroupLayout(0),
        entries: resources(now, before).map((resource, binding) => ({ binding, resource })),
      });
      return { pipeline, groups: [group(0, 1), group(1, 0)], dispatch };
    };

    this.steps = [
      step('luma', LUMA_SHADER, [Math.ceil(width / 8), Math.ceil(height / 8)],
        (now) => [source, linear, luma[now]]),
      step('coarse-luma', COARSE_LUMA_SHADER, [Math.ceil(coarseW / 8), Math.ceil(coarseH / 8)],
        (now) => [luma[now], linear, coarseLuma[now]]),
      step('coarse-search', COARSE_SEARCH_SHADER, [Math.ceil(blocksX / 8), Math.ceil(blocksY / 8)],
        (now, before) => [coarseLuma[now], coarseLuma[before], coarseMotion]),
      step('refine', REFINE_SHADER, [Math.ceil(blocksX / 8), Math.ceil(blocksY / 4)],
        (now, before) => [luma[now], luma[before], linear, coarseMotion, motion[before], motion[now]]),
      step('select', SELECT_SHADER, [Math.ceil(width / 8), Math.ceil(height / 8)],
        (now, before) => [luma[now], luma[before], linear, motion[now], selected]),
      step('resolve', RESOLVE_SHADER, [Math.ceil(width / 4), Math.ceil(height / 4)],
        (now, before) => [upscaled, history[before], linear, selected, history[now]]),
    ];
  }

  /** Both output views, indexed by the parity {@link encode} returns. */
  get outputViews(): readonly [GPUTextureView, GPUTextureView] {
    return this.outputs;
  }

  /** Records the pass and returns which output view holds this frame. */
  encode(encoder: GPUCommandEncoder): 0 | 1 {
    const now = this.parity;
    this.parity = now === 0 ? 1 : 0;
    const pass = encoder.beginComputePass({ label: 'aethervsr:nn:temporal' });
    for (const { pipeline, groups, dispatch } of this.steps) {
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, groups[now]);
      pass.dispatchWorkgroups(dispatch[0], dispatch[1]);
    }
    pass.end();
    return now;
  }

  destroy(): void {
    for (const texture of this.textures) texture.destroy();
  }
}
