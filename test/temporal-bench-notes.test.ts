import { describe, expect, it } from 'vitest';
import { buildSequenceResult } from '../src/bench/temporal-bench.js';

/**
 * The note text and motion-compensation contract of the temporal bench's
 * result builder, at zero GPU cost: the metrics are pure on fixed byte
 * patterns, so every branch of the note logic is observable directly.
 */

const LR = { width: 8, height: 4 };
const OUTPUT = { width: 16, height: 8 };

function blankFrames(count: number): Uint8Array[] {
  return Array.from({ length: count }, () => new Uint8Array(OUTPUT.width * OUTPUT.height * 4));
}

function sequence(config: { panPxPerFrame: number; zoomPerFrame?: number }, kind: 'static' | 'translating' | 'camera-motion') {
  return buildSequenceResult(
    'bilinear', kind, blankFrames(4),
    { width: LR.width, height: LR.height, frameCount: 4, panPxPerFrame: config.panPxPerFrame, zoomPerFrame: config.zoomPerFrame ?? 0 },
    OUTPUT,
  );
}

describe('buildSequenceResult notes and motion compensation', () => {
  it('marks the static sequence as the harness control with no motion compensation', () => {
    const result = sequence({ panPxPerFrame: 0 }, 'static');
    expect(result.motionCompensated).toBeNull();
    expect(result.notes.join(' ')).toContain('byte-identical');
    expect(result.notes.join(' ')).toContain('should be exactly zero');
  });

  it('compares consecutive frames when the pan is a whole output pixel at 2x', () => {
    // 0.5 LR px/frame * 2 = 1 output px/frame: stride 1 works.
    const result = sequence({ panPxPerFrame: 0.5 }, 'translating');
    expect(result.motionCompensated).toMatchObject({ strideFrames: 1, shiftOutputPixels: { x: -1, y: 0 } });
    expect(result.notes.join(' ')).toContain('a whole number of output pixels');
  });

  it('explains the strided comparison for a sub-pixel pan and compensates over the stride', () => {
    // 0.25 * 2 = 0.5 output px: stride 2 accumulates exactly one pixel.
    const result = sequence({ panPxPerFrame: 0.25 }, 'translating');
    expect(result.motionCompensated).toMatchObject({ strideFrames: 2, shiftOutputPixels: { x: -1, y: 0 } });
    expect(result.notes.join(' ')).toContain('not an integer');
    expect(result.notes.join(' ')).toContain('2 apart');
  });

  it('reports the missing integer stride rather than inventing one', () => {
    // 0.1 * 2 = 0.2 px/frame: 1/0.2 = 5 needs stride 5, but only 4 frames exist.
    const result = sequence({ panPxPerFrame: 0.1 }, 'translating');
    expect(result.motionCompensated).toBeNull();
    expect(result.notes.join(' ')).toContain('could not be measured');
  });

  it('declines motion compensation for camera motion and says why', () => {
    const result = sequence({ panPxPerFrame: 0.5, zoomPerFrame: 0.01 }, 'camera-motion');
    expect(result.motionCompensated).toBeNull();
    expect(result.notes.join(' ')).toContain('spatially varying zoom');
  });

  it('reports the zeroed control residual on a byte-identical static output', () => {
    const result = sequence({ panPxPerFrame: 0 }, 'static');
    expect(result.frameToFrame).toMatchObject({ meanAbsoluteLuma: 0, rmsLuma: 0 });
    expect(result.rawTemporalVariance.meanLumaVariance).toBe(0);
  });
});
