import { describe, expect, it, vi } from 'vitest';
import type { GpuContext } from '../src/core/gpu/device.js';
import type { Aggregate, PipelineStats } from '../src/core/pipeline.js';
import { DiagnosticOverlay } from '../src/ui/overlay.js';

class FakeElement {
  className = '';
  textContent = '';
  readonly children: FakeElement[] = [];
  append(...nodes: FakeElement[]): void { this.children.push(...nodes); }
}

const gpu = {
  adapterReport: { vendor: 'test', architecture: 'test', device: '', description: '', fallbackAdapter: false },
  capabilities: { preferredCanvasFormat: 'bgra8unorm', maxTextureDimension2D: 8192, timestampQuery: true },
} as unknown as GpuContext;

const aggregate = (value: number, samples = 10): Aggregate =>
  ({ mean: value, p50: value, p95: value, max: value, samples });

const base: PipelineStats = {
  running: true, clock: 'rvfc', importPath: 'external', upscalerId: 'baseline', upscalerLabel: 'Baseline',
  neural: false, sourceSize: { width: 1280, height: 720 }, targetSize: { width: 2560, height: 1440 },
  scaleFactor: 2, sourceFps: 60, renderFps: 60, meanSourceFps: 60, meanRenderFps: 60, elapsedMs: 5000,
  framesRendered: 300, framesSkipped: 0,
  quality: { totalVideoFrames: 300, droppedVideoFrames: 0, corruptedVideoFrames: 0 },
  cpuFrameMs: aggregate(1), gpuPassMs: aggregate(2), callbackLatencyMs: aggregate(3), decodeLatencyMs: null,
};

function budgetRow(stats: PipelineStats): string {
  vi.stubGlobal('document', { createElement: () => new FakeElement() });
  vi.stubGlobal('HTMLVideoElement', class {
    static { Object.assign(this.prototype, { getVideoPlaybackQuality: () => base.quality }); }
  });
  try {
    const overlay = new DiagnosticOverlay(gpu);
    overlay.update(stats);
    const cells = (overlay.element as unknown as FakeElement).children[0]!.children as unknown as FakeElement[];
    for (let i = 0; i < cells.length; i += 2) {
      if (cells[i]!.textContent === '60hz budget') return cells[i + 1]!.textContent;
    }
    throw new Error('no budget row');
  } finally {
    vi.unstubAllGlobals();
  }
}

describe('the 60 Hz budget row', () => {
  it('computes the percentage from the whole-stage mean and names the measured pass', () => {
    // 2 ms of a 16.67 ms frame: 12.0%.
    expect(budgetRow(base)).toBe('12.0% of 16.67 ms · upscale render pass (whole stage)');
  });

  it('says the import copy is excluded on the sampled path', () => {
    const text = budgetRow({ ...base, importPath: 'sampled', gpuPassMs: aggregate(8) });
    expect(text).toContain('48.0%');
    expect(text).toContain('EXCLUDES import copy');
  });

  it('never quotes a percentage from an unmeasured pass', () => {
    expect(budgetRow({ ...base, gpuPassMs: null })).toBe('not measured');
    const zero = budgetRow({ ...base, gpuPassMs: aggregate(2, 0) });
    expect(zero).toBe('not measured');
  });
});
