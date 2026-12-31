import type { Size } from '../core/types.js';

/**
 * Before/after divider over two stacked canvases.
 *
 * The divider only clips the reference canvas in CSS, so it follows the pointer
 * without a GPU submission and keeps working while the video is paused. A native
 * range input receives the drag, which also gives touch and arrow-key control.
 */
export class SplitView {
  readonly reference = document.createElement('canvas');
  private readonly range = document.createElement('input');

  constructor(
    private readonly viewport: HTMLElement,
    private readonly viewer: HTMLElement,
    referenceLabel: string,
  ) {
    this.reference.className = 'reference';

    const divider = document.createElement('div');
    divider.className = 'divider';
    const before = document.createElement('span');
    before.className = 'side before';
    before.textContent = referenceLabel;
    const after = document.createElement('span');
    after.className = 'side after';
    after.textContent = 'AetherVSR neural';

    this.range.type = 'range';
    this.range.className = 'split-range';
    this.range.min = '0';
    this.range.max = '100';
    this.range.step = '0.1';
    this.range.value = '50';
    this.range.setAttribute('aria-label', `Divider between ${referenceLabel} and neural output, in percent`);
    this.range.addEventListener('input', () => this.viewer.style.setProperty('--split', `${this.range.value}%`));

    // The range precedes the divider so its focus ring can be drawn on the divider.
    this.viewer.append(this.reference, this.range, divider, before, after);
  }

  setVisible(visible: boolean): void {
    this.viewer.toggleAttribute('data-split', visible);
    this.range.disabled = !visible;
  }

  setOutputSize(size: Size): void {
    this.viewer.style.setProperty('--width', String(size.width));
    this.viewer.style.setProperty('--height', String(size.height));
  }

  /** `null` fits the output to the window; a number is screen pixels per output pixel. */
  setZoom(zoom: number | null): void {
    const { viewport, viewer } = this;
    const x = (viewport.scrollLeft + viewport.clientWidth / 2) / viewport.scrollWidth;
    const y = (viewport.scrollTop + viewport.clientHeight / 2) / viewport.scrollHeight;
    viewer.toggleAttribute('data-zoom', zoom !== null);
    // Above 1:1 the pixels themselves are the point; do not let CSS smooth them.
    viewer.toggleAttribute('data-pixels', zoom !== null && zoom > 1);
    viewer.style.setProperty('--zoom', String((zoom ?? 1) / window.devicePixelRatio));
    viewport.scrollLeft = x * viewport.scrollWidth - viewport.clientWidth / 2;
    viewport.scrollTop = y * viewport.scrollHeight - viewport.clientHeight / 2;
  }
}
