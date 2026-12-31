import { FRAME_BUDGET_60HZ_MS } from '../core/metrics/stats.js';
import type { PipelineStats } from '../core/pipeline.js';

const HISTORY = 160;
const GRAPH_WIDTH = 220;
const GRAPH_HEIGHT = 40;

/**
 * Compact live readout: GPU time per frame with its recent history, frame rate
 * and dropped frames. The full table stays in `DiagnosticOverlay`.
 */
export class TelemetryHud {
  readonly element = document.createElement('section');
  private readonly time = document.createElement('strong');
  private readonly detail = document.createElement('span');
  private readonly stage = document.createElement('span');
  private readonly rate = document.createElement('span');
  private readonly graph = document.createElement('canvas');
  private readonly history = new Float32Array(HISTORY);
  private count = 0;

  constructor() {
    this.element.className = 'hud';
    this.element.setAttribute('aria-label', 'GPU telemetry');
    this.graph.className = 'hud-graph';
    this.graph.width = GRAPH_WIDTH * window.devicePixelRatio;
    this.graph.height = GRAPH_HEIGHT * window.devicePixelRatio;
    this.element.append(this.stage, this.time, this.detail, this.graph, this.rate);
  }

  /** Records one GPU timestamp sample. Called per frame, so it only stores. */
  push(ms: number): void {
    this.history[this.count++ % HISTORY] = ms;
  }

  /** Drops samples that belong to another stage or clip. */
  clear(): void {
    this.count = 0;
  }

  update(stats: PipelineStats, precision: string | null): void {
    const gpu = stats.gpuPassMs;
    this.stage.textContent = `${stats.upscalerLabel}${precision === null ? '' : ` · ${precision}`}`;
    if (gpu === null || gpu.samples === 0) {
      this.time.textContent = gpu === null ? 'not measured' : 'measuring…';
      this.detail.textContent = gpu === null ? 'this device has no GPU timestamps' : 'GPU time per frame';
    } else {
      this.time.textContent = `${gpu.p50.toFixed(2)} ms`;
      this.detail.textContent = `GPU per frame, median of ${gpu.samples} · p95 ${gpu.p95.toFixed(2)} · ` +
        `${((gpu.p50 / FRAME_BUDGET_60HZ_MS) * 100).toFixed(1)}% of a 60 Hz frame`;
    }
    this.rate.textContent = `${stats.renderFps.toFixed(1)} of ${stats.sourceFps.toFixed(1)} fps upscaled · ` +
      `${stats.framesSkipped} skipped`;
    this.draw();
  }

  private draw(): void {
    const context = this.graph.getContext('2d');
    if (!context) return;
    const { width, height } = this.graph;
    context.clearRect(0, 0, width, height);
    const shown = Math.min(this.count, HISTORY);
    if (shown < 2) return;
    let peak = 0;
    for (let i = 0; i < shown; i++) peak = Math.max(peak, this.history[i]!);
    context.beginPath();
    for (let i = 0; i < shown; i++) {
      const ms = this.history[(this.count - shown + i) % HISTORY]!;
      const x = ((HISTORY - shown + i) / (HISTORY - 1)) * width;
      context.lineTo(x, height - (ms / peak) * (height - 2) - 1);
    }
    context.lineWidth = window.devicePixelRatio * 1.5;
    context.strokeStyle = '#6ee7b7';
    context.stroke();
    // Fill down to zero so the height reads as milliseconds, not as an offset.
    context.lineTo(width, height);
    context.lineTo(((HISTORY - shown) / (HISTORY - 1)) * width, height);
    context.fillStyle = 'rgb(110 231 183 / 18%)';
    context.fill();
  }
}
