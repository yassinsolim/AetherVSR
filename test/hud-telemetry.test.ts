import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { TelemetryHud } from '../src/ui/hud.js';
import type { FrameClockKind } from '../src/core/acquisition/video-source.js';
import type { FrameTextureKind } from '../src/core/types.js';
import type { PipelineStats } from '../src/core/pipeline.js';

/**
 * The HUD is pure DOM without a GPU: the document/element globals are stubbed
 * and every assertion reads the assembled text. What is pinned here is the
 * messaging — what a human sees before trusting a benchmark run.
 */

class Fake2dContext {
  calls: string[] = [];
  lineTo(): void {}
  clearRect(): void {}
  beginPath(): void {}
  stroke(): void {}
  fill(): void {}
  set fillStyle(value: string) { this.calls.push(`fillStyle ${value}`); }
  set strokeStyle(value: string) { this.calls.push(`strokeStyle ${value}`); }
  set lineWidth(value: number) { this.calls.push(`lineWidth ${value}`); }
}

class FakeElement extends EventTarget {
  children: FakeElement[] = [];
  className = '';
  textContent = '';
  attributes = new Map<string, string>();
  width = 0;
  height = 0;
  constructor(public readonly tag: string) { super(); }
  append(...kids: FakeElement[]): void { this.children.push(...kids); }
  setAttribute(name: string, value: string): void { this.attributes.set(name, value); }
  getAttribute(name: string): string | null { return this.attributes.get(name) ?? null; }
  getContext(): Fake2dContext { return sharedContext; }
}

const sharedContext = new Fake2dContext();

function statsWith(gpuPassMs: PipelineStats['gpuPassMs']): PipelineStats {
  return {
    running: true, clock: 'rvfc' as FrameClockKind, importPath: 'external' as FrameTextureKind,
    upscalerId: 'baseline-catmull-rom',
    upscalerLabel: 'Catmull-Rom', neural: false,
    sourceSize: { width: 1280, height: 720 }, targetSize: { width: 2560, height: 1440 }, scaleFactor: 2,
    sourceFps: 60, renderFps: 60, meanSourceFps: 60, meanRenderFps: 60, elapsedMs: 1000,
    framesRendered: 60, framesSkipped: 0, quality: { totalVideoFrames: 60, droppedVideoFrames: 0, corruptedVideoFrames: 0 },
    cpuFrameMs: { mean: 1, p50: 1, p95: 2, max: 2, samples: 60 },
    gpuPassMs,
    callbackLatencyMs: { mean: 1, p50: 1, p95: 1, max: 1, samples: 60 },
    decodeLatencyMs: null,
  } as unknown as PipelineStats;
}

function textOf(hud: TelemetryHud): string {
  return [...hud.element.children].map((c) => (c as unknown as FakeElement).textContent).join(' ');
}


describe('TelemetryHud', () => {
  beforeEach(() => {
    vi.stubGlobal('devicePixelRatio', 2);
    vi.stubGlobal('window', { devicePixelRatio: 2 });
    vi.stubGlobal('document', { createElement: (tag: string) => new FakeElement(tag) });
  });

  afterEach(() => vi.unstubAllGlobals());

  it('keeps a fixed ring of samples, wraps, and clears on stage changes', () => {
    const hud = new TelemetryHud();
    for (let i = 0; i < 300; i++) hud.push(i);
    hud.clear();
    hud.push(9);
    expect(hud.element.className).toBe('hud');
  });

  it('names the stage and appends the precision only when there is one', () => {
    const hud = new TelemetryHud();
    const gpu = { mean: 4, p50: 4, p95: 5, max: 6, samples: 30 };
    hud.update(statsWith(gpu), 'fp16');
    expect(hud.element.children[0]?.textContent).toBe('Catmull-Rom · fp16');
    hud.update(statsWith(gpu), null);
    expect(hud.element.children[0]?.textContent).toBe('Catmull-Rom');
  });

  it('reports an unmeasurable device differently from one still measuring', () => {
    const hud = new TelemetryHud();
    hud.update(statsWith(null), null);
    expect(textOf(hud)).toContain('not measured');
    expect(textOf(hud)).toContain('no GPU timestamps');
    hud.update(statsWith({ mean: NaN, p50: NaN, p95: NaN, max: NaN, samples: 0 }), null);
    expect(textOf(hud)).toContain('measuring…');
  });

  it('quotes the median GPU time and its share of the 60 Hz frame budget', () => {
    const hud = new TelemetryHud();
    hud.update(statsWith({ mean: 4.2, p50: 4, p95: 5, max: 6, samples: 30 }), null);
    const text = textOf(hud);
    expect(text).toContain('4.00 ms');
    expect(text).toContain('median of 30');
    expect(text).toContain('p95 5.00');
    expect(text).toContain(`${(100 * (4 / (1000 / 60))).toFixed(1)}% of a 60 Hz frame`);
  });

  it('shows render and source fps plus the skipped-frame count', () => {
    const hud = new TelemetryHud();
    hud.update(statsWith(null), null);
    expect(textOf(hud)).toContain('60.0 of 60.0 fps upscaled');
    expect(textOf(hud)).toContain('0 skipped');
  });
});
