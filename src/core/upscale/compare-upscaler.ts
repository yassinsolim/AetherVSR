import type { CanvasTarget } from '../present/canvas-target.js';
import type { EncodeContext, Upscaler, UpscalerConfig } from '../types.js';

/**
 * Runs an upscaler and, while `enabled`, draws the same frame through a second
 * one into its own canvas.
 *
 * Both draws share one import and one submission, so the two canvases always
 * hold the same video frame. The reference draw carries no timing: the reported
 * GPU time stays that of the upscaler being shown.
 */
export class CompareUpscaler implements Upscaler {
  enabled = true;

  constructor(
    private readonly inner: Upscaler,
    private readonly reference: Upscaler,
    private readonly canvas: CanvasTarget,
  ) {}

  get id(): string { return this.inner.id; }
  get label(): string { return this.inner.label; }
  get scaleFactor(): number { return this.inner.scaleFactor; }
  get neural(): boolean { return this.inner.neural; }

  configure(config: UpscalerConfig): void {
    this.inner.configure(config);
    this.reference.configure(config);
    this.canvas.configure(config.device, config.target, config.targetFormat);
  }

  encode(context: EncodeContext): void {
    this.inner.encode(context);
    if (!this.enabled) return;
    this.reference.encode({ ...context, target: this.canvas.currentView(), timing: null });
  }

  destroy(): void {
    this.inner.destroy();
    this.reference.destroy();
  }
}
