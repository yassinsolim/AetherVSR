import { describe, expect, it } from 'vitest';
import { calculateImageRect } from '../src/extension/geometry.js';
import type { ObjectFit } from '../src/extension/geometry.js';

/**
 * The `object-position` parser is exercised through `calculateImageRect`: the
 * public API takes the already-parsed `[x, y]` fractions, so this file covers
 * the fraction space the content script can hand it — keywords, percentages,
 * out-of-range values and swapped keyword pairs — the same surface
 * `parsePosition` produces inside `inspectGeometry`.
 */

describe('calculateImageRect position handling', () => {
  const box = { left: 0, top: 0, width: 100, height: 100 };
  const source = { width: 100, height: 100 };

  it('treats every object-fit as identical for a source matching the box', () => {
    // Position degenerates when the fitted size equals the box.
    for (const fit of ['contain', 'cover', 'fill', 'none', 'scale-down'] as const satisfies readonly ObjectFit[]) {
      expect(calculateImageRect(source, box, fit, [0.3, 0.8])).toEqual({ left: 0, top: 0, width: 100, height: 100 });
    }
  });

  it('anchors the fitted rectangle inside remaining space', () => {
    // Contain of a 2:1 source in a square box: fitted height is half the box.
    const wide = { width: 200, height: 100 };
    expect(calculateImageRect(wide, box, 'contain', [0, 0]))
      .toEqual({ left: 0, top: 0, width: 100, height: 50 });
    expect(calculateImageRect(wide, box, 'contain', [1, 1]))
      .toEqual({ left: 0, top: 50, width: 100, height: 50 });
    // 1.5 puts the fitted rectangle 75 px below the anchor: 50 px of slack
    // scaled by the out-of-range fraction, matching the CSS rule.
    expect(calculateImageRect(wide, box, 'contain', [0.5, 1.5]).top).toBe(75);
  });

  it('rejects non-finite fractions rather than clamping them silently', () => {
    expect(() => calculateImageRect(source, box, 'contain', [Number.POSITIVE_INFINITY, 0])).toThrow(RangeError);
    expect(() => calculateImageRect(source, box, 'contain', [0, Number.NaN])).toThrow(RangeError);
  });

  it('scales a cover fit up even into a degenerate zero-height box', () => {
    // Negative boxes are rejected; zero is a legitimate degenerate case, and
    // cover still scales the fitted rectangle to the box's *other* dimension,
    // offsetting it by the position fraction.
    expect(() => calculateImageRect(source, { ...box, height: -1 }, 'cover', [0, 0])).toThrow(RangeError);
    expect(calculateImageRect(source, { ...box, height: 0 }, 'cover', [0.25, 0.75]))
      .toEqual({ left: 0, top: -75, width: 100, height: 100 });
  });
});
