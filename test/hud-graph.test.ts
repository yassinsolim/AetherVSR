import { beforeEach, describe, expect, it, vi } from 'vitest';
import { TelemetryHud } from '../src/ui/hud.js';
import type { PipelineStats } from '../src/core/pipeline.js';

/**
 * The sparkline inside the HUD: the fake 2D context records every call so the
 * graph's height encoding (peak-relative milliseconds, filled to zero) can be
 * asserted from the recorded coordinates without a canvas.
 */

interface Point { x: number; y: number }

class RecordingContext {
  calls: string[] = [];
  points: Point[] = [];
  lineTo(x: number, y: number): void {
    this.calls.push('path');
    this.points.push({ x, y });
  }
  clearRect(): void {}
  beginPath(): void { this.calls.push('begin'); }
  stroke(): void { this.calls.push('stroke'); }
  fill(): void { this.calls.push('fill'); }
  set fillStyle(value: string) { this.calls.push(`fillStyle ${value}`); }
  set strokeStyle(value: string) { this.calls.push(`strokeStyle ${value}`); }
  set lineWidth(value: number) { this.calls.push(`lineWidth ${value}`); }
}

class FakeElement extends EventTarget {
  children: FakeElement[] = [];
  className = '';
  textContent = '';
  width = 0;
  height = 0;
  attributes = new Map<string, string>();
  constructor(public readonly tag: string) { super(); }
  append(...kids: FakeElement[]): void { this.children.push(...kids); }
  setAttribute(name: string, value: string): void { this.attributes.set(name, value); }
  getContext(): RecordingContext {
    const context = new RecordingContext();
    contexts.push(context);
    return context;
  }
}

const contexts: RecordingContext[] = [];

function statsWith(gpuPassMs: PipelineStats['gpuPassMs']): PipelineStats {
  return {
    running: true, clock: 'rvfc' as const, importPath: 'external' as const,
    upscalerId: 'baseline-bilinear', upscalerLabel: 'Bilinear', neural: false,
    sourceSize: { width: 1280, height: 720 }, targetSize: { width: 2560, height: 1440 }, scaleFactor: 2,
    sourceFps: 60, renderFps: 60, meanSourceFps: 60, meanRenderFps: 60, elapsedMs: 1000,
    framesRendered: 60, framesSkipped: 0, quality: { totalVideoFrames: 60, droppedVideoFrames: 0, corruptedVideoFrames: 0 },
    cpuFrameMs: { mean: 1, p50: 1, p95: 1, max: 1, samples: 60 },
    gpuPassMs,
    callbackLatencyMs: { mean: 1, p50: 1, p95: 1, max: 1, samples: 60 },
    decodeLatencyMs: null,
  };
}

describe('TelemetryHud sparkline', () => {
  beforeEach(() => {
    contexts.length = 0;
    vi.stubGlobal('devicePixelRatio', 1);
    vi.stubGlobal('window', { devicePixelRatio: 1 });
    vi.stubGlobal('document', { createElement: (tag: string) => new FakeElement(tag) });
  });

  it('rescales the graph to the peak sample and fills down to zero', () => {
    const hud = new TelemetryHud();
    hud.push(2); hud.push(8);
    hud.update(statsWith({ mean: 8, p50: 8, p95: 8, max: 8, samples: 2 }), null);
    const context = contexts[0]!;
    // 8 ms is the peak, so its point sits at 40 - (8/8)*38 - 1 = 1 px.
    expect(context.points).toContainEqual({ x: 220, y: 1 });
    expect(context.points).toContainEqual({ x: 220, y: 40 });
    expect(context.points).toContainEqual({ x: 220 - 220 / 159, y: 40 });
    expect(context.calls).toContain('fill');
    expect(context.calls).toContain(`fillStyle rgb(110 231 183 / 18%)`);
  });

  it('draws nothing for fewer than two samples and nothing for no context', () => {
    const hud = new TelemetryHud();
    hud.push(2);
    hud.update(statsWith(null), null);
    // One sample: the graph stays blank rather than drawing a misleading line.
    expect(contexts[0]!.calls.filter((call) => call === 'path')).toHaveLength(0);
  });

  it('keeps only the newest 160 samples in the drawn window', () => {
    const hud = new TelemetryHud();
    for (let i = 0; i < 165; i++) hud.push(i);
    hud.update(statsWith(null), null);
    // The ring holds the last 160 pushes (5..164). The oldest drawn value is
    // 5 ms at x=0, the newest is the 164 ms peak spanning the full width, and
    // the fill closes onto the bottom edge at both ends.
    const context = contexts[0]!;
    // 160 data points plus the two bottom fill points.
    expect(context.calls.filter((call) => call === 'path').length).toBe(162);
    const { points } = context;
    expect(points[0]).toEqual({ x: 0, y: 40 - (5 / 164) * 38 - 1 });
    expect(points[points.length - 2]).toEqual({ x: 220, y: 40 });
    expect(points[points.length - 1]).toEqual({ x: 0, y: 40 });
    expect(points.find((point) => point.x === 220 && point.y === 1)).toBeDefined();
  });
});
