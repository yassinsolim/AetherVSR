import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { SplitView } from '../src/ui/split-view.js';

/**
 * SplitView is pure DOM without a GPU: document and element globals are
 * stubbed, and every assertion reads the assembled element tree — the same
 * pattern as the HUD telemetry tests.
 */

class FakeElement extends EventTarget {
  children: FakeElement[] = [];
  className = '';
  textContent = '';
  type = '';
  value = '';
  min = '';
  max = '';
  step = '';
  disabled = false;
  custom: Record<string, string> = {};
  readonly style = {
    setProperty: (name: string, value: string): void => { this.custom[name] = value; },
  };
  attributes = new Map<string, string>();
  constructor(public readonly tag: string) { super(); }
  append(...kids: FakeElement[]): void { this.children.push(...kids); }
  setAttribute(name: string, value: string): void { this.attributes.set(name, value); }
  getAttribute(name: string): string | null { return this.attributes.get(name) ?? null; }
  toggleAttribute(name: string, force?: boolean): boolean {
    const active = force ?? !this.attributes.has(name);
    if (active) this.attributes.set(name, '');
    else this.attributes.delete(name);
    return active;
  }
  hasAttribute(name: string): boolean { return this.attributes.has(name); }
}

/** The viewport and viewer pair SplitView mutates. */
function makeViewport(): FakeElement & { scrollLeft: number; scrollTop: number } {
  return Object.assign(new FakeElement('div'), { scrollLeft: 0, scrollTop: 0 });
}

function install(viewport: FakeElement, viewer: FakeElement): void {
  vi.stubGlobal('document', { createElement: (tag: string) => new FakeElement(tag) });
  vi.stubGlobal('window', { devicePixelRatio: 2 });
  viewport.append(viewer);
}

describe('SplitView', () => {
  let viewport: ReturnType<typeof makeViewport>;
  let viewer: FakeElement;

  beforeEach(() => {
    viewport = makeViewport();
    viewer = new FakeElement('div');
    install(viewport, viewer);
  });
  afterEach(() => vi.unstubAllGlobals());

  function build(): SplitView {
    // The fakes only model the properties SplitView touches; the cast belongs
    // here, once, at the boundary with the real constructor signature.
    return new SplitView(viewport as unknown as HTMLElement, viewer as unknown as HTMLElement, 'Reference');
  }

  /** The range input is the second child the constructor appends. */
  function rangeOf(): FakeElement {
    return viewer.children[1] as FakeElement;
  }

  it('labels and appends the reference canvas into the viewer', () => {
    const view = build();
    expect(view.reference.className).toBe('reference');
    expect(viewer.children[0]).toBe(view.reference);
    // The before/after labels are direct children of the viewer, flanking the
    // divider: reference canvas, range, divider, then the two labels.
    expect(viewer.children[3]?.textContent).toBe('Reference');
    expect(viewer.children[4]?.textContent).toBe('AetherVSR neural');
  });

  it('configures the range for a 0-100 percent split', () => {
    const view = build();
    const range = rangeOf();
    expect(range.type).toBe('range');
    expect(range.min).toBe('0');
    expect(range.max).toBe('100');
    expect(range.value).toBe('50');
    expect(range.getAttribute('aria-label')).toContain('Reference');
    view.setVisible(true);
    expect(viewer.hasAttribute('data-split')).toBe(true);
  });

  it('writes the split custom property as the handle moves', () => {
    build();
    const range = rangeOf();
    range.value = '37.5';
    range.dispatchEvent(new Event('input'));
    expect(viewer.custom['--split']).toBe('37.5%');
  });

  it('toggles the data-split attribute and disables the handle together', () => {
    const view = build();
    const range = rangeOf();
    view.setVisible(false);
    expect(viewer.hasAttribute('data-split')).toBe(false);
    expect(range.disabled).toBe(true);
    view.setVisible(true);
    expect(viewer.hasAttribute('data-split')).toBe(true);
    expect(range.disabled).toBe(false);
  });

  it('publishes the output size as custom properties', () => {
    const view = build();
    view.setOutputSize({ width: 2560, height: 1440 });
    expect(viewer.custom['--width']).toBe('2560');
    expect(viewer.custom['--height']).toBe('1440');
  });

  it('marks zoom above 1:1 as pixel-exact and scales by devicePixelRatio', () => {
    const view = build();
    view.setZoom(3);
    expect(viewer.hasAttribute('data-zoom')).toBe(true);
    expect(viewer.hasAttribute('data-pixels')).toBe(true);
    // devicePixelRatio is stubbed to 2.
    expect(viewer.custom['--zoom']).toBe('1.5');
    view.setZoom(null);
    expect(viewer.hasAttribute('data-zoom')).toBe(false);
    expect(viewer.hasAttribute('data-pixels')).toBe(false);
    // Still divided by devicePixelRatio: 1 CSS pixel.
    expect(viewer.custom['--zoom']).toBe('0.5');
  });
});
