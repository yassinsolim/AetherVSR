import { afterEach, describe, expect, it, vi } from 'vitest';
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

const aggregate = (value: number): Aggregate =>
  ({ mean: value, p50: value, p95: value, max: value, samples: 10 });

const measured: PipelineStats = {
  running: true, clock: 'rvfc', importPath: 'external', upscalerId: 'baseline', upscalerLabel: 'Baseline',
  neural: false, sourceSize: { width: 1280, height: 720 }, targetSize: { width: 2560, height: 1440 },
  scaleFactor: 2, sourceFps: 60, renderFps: 59, meanSourceFps: 58, meanRenderFps: 57, elapsedMs: 5000,
  framesRendered: 285, framesSkipped: 0,
  quality: { totalVideoFrames: 300, droppedVideoFrames: 0, corruptedVideoFrames: 0 },
  cpuFrameMs: aggregate(1), gpuPassMs: aggregate(2), callbackLatencyMs: aggregate(3), decodeLatencyMs: null,
};

function rows(stats: PipelineStats, qualityApi: boolean): Record<string, string> {
  vi.stubGlobal('document', { createElement: () => new FakeElement() });
  vi.stubGlobal('HTMLVideoElement', class {
    static { if (qualityApi) Object.assign(this.prototype, { getVideoPlaybackQuality: () => measured.quality }); }
  });
  const overlay = new DiagnosticOverlay(gpu);
  overlay.update(stats);
  const cells = (overlay.element as unknown as FakeElement).children[0]!.children;
  const result: Record<string, string> = {};
  for (let index = 0; index < cells.length; index += 2) result[cells[index]!.textContent] = cells[index + 1]!.textContent;
  return result;
}

afterEach(() => vi.unstubAllGlobals());

describe('overlay never presents an unmeasured metric as zero', () => {
  it('keeps real zeros when every API reported them', () => {
    const shown = rows(measured, true);
    expect(shown['decoder drops']).toBe('0 dropped / 300 decoded');
    expect(shown['skipped frames']).toBe('0');
    expect(shown['presented fps']).toBe('58.0 mean · 60.0 now');
    expect(shown['callback lag']).toContain('3.00 ms avg');
  });

  it('reports decoder counters as unmeasured without getVideoPlaybackQuality', () => {
    const shown = rows({ ...measured, quality: { totalVideoFrames: 0, droppedVideoFrames: 0, corruptedVideoFrames: 0 } }, false);
    expect(shown['decoder drops']).toMatch(/^not measured/);
    expect(shown['presented fps']).toBe('58.0 mean · 60.0 now');
  });

  it('reports callback lag as unmeasured on the rAF clock but keeps decoder-derived counts', () => {
    const shown = rows({ ...measured, clock: 'raf', callbackLatencyMs: aggregate(0) }, true);
    expect(shown['callback lag']).toMatch(/^not measured/);
    expect(shown['presented fps']).toBe('58.0 mean · 60.0 now');
  });

  it('reports presentation counts as unmeasured when rAF has no decoder total to derive them from', () => {
    const shown = rows({ ...measured, clock: 'raf', sourceFps: 0, meanSourceFps: 0 }, false);
    expect(shown['presented fps']).toMatch(/^not measured/);
    expect(shown['skipped frames']).toMatch(/^not measured/);
    expect(shown['rendered fps']).toContain('57.0 mean');
  });

  it('shows no mean rate before the measurement window opens', () => {
    const shown = rows({ ...measured, elapsedMs: 0, meanSourceFps: 0, meanRenderFps: 0, sourceFps: 0, renderFps: 0, framesRendered: 0 }, true);
    expect(shown['presented fps']).toMatch(/^n\/a mean/);
    expect(shown['rendered fps']).toMatch(/^n\/a mean/);
  });
});
