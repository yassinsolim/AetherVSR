import { describe, expect, it } from 'vitest';
import { TemporalVarianceAccumulator, type IntegerShift, type TemporalRegion } from '../src/bench/temporal.js';

/**
 * The online accumulator behind `temporalVariance` and the motion-compensated
 * path: its offset alignment, region validation and Welford numerics are the
 * parts the one-shot wrappers never exercise directly.
 */

const WIDTH = 4;
const HEIGHT = 4;

function makeFrame(width: number, height: number, value: (x: number, y: number) => number): Uint8Array {
  const frame = new Uint8Array(width * height * 4);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const v = value(x, y);
      const o = (y * width + x) * 4;
      // Equal R/G/B makes luma exactly `v` regardless of the BT.601 weights.
      frame[o] = v;
      frame[o + 1] = v;
      frame[o + 2] = v;
      frame[o + 3] = 255;
    }
  }
  return frame;
}

function rampFrame(width: number, height: number, originX = 0, originY = 0): Uint8Array {
  return makeFrame(width, height, (x, y) => (10 + (x + originX) * 5 + (y + originY) * 3) % 256);
}

describe('TemporalVarianceAccumulator', () => {
  it('accumulates the same variance regardless of streaming order', () => {
    const frames = [rampFrame(WIDTH, HEIGHT), rampFrame(WIDTH, HEIGHT, 1), rampFrame(WIDTH, HEIGHT, 2)];
    const streamed = new TemporalVarianceAccumulator(WIDTH, HEIGHT);
    for (const frame of frames) streamed.add(frame);
    const oneShot = new TemporalVarianceAccumulator(WIDTH, HEIGHT);
    for (const frame of [...frames].reverse()) oneShot.add(frame);
    expect(streamed.result().meanLumaVariance).toBeCloseTo(oneShot.result().meanLumaVariance, 12);
  });

  it('aligns a moving ramp with an integer offset to exactly zero variance', () => {
    // A 2-wide region leaves room for the +2 offset inside a 4-wide frame.
    const region: TemporalRegion = { x: 0, y: 0, width: 2, height: HEIGHT };
    const accumulator = new TemporalVarianceAccumulator(WIDTH, HEIGHT, region);
    const offsets: IntegerShift[] = [{ x: 0, y: 0 }, { x: 1, y: 0 }, { x: 2, y: 0 }];
    // Each frame is the same ramp pre-shifted, so sampling it at +i realigns it.
    offsets.forEach((offset, index) => accumulator.add(rampFrame(WIDTH, HEIGHT, -index), offset));
    expect(accumulator.result().meanLumaVariance).toBe(0);
  });

  it('scores only the chosen region and reports it back', () => {
    const region: TemporalRegion = { x: 1, y: 1, width: 2, height: 2 };
    const accumulator = new TemporalVarianceAccumulator(WIDTH, HEIGHT, region);
    accumulator.add(makeFrame(WIDTH, HEIGHT, () => 50));
    accumulator.add(makeFrame(WIDTH, HEIGHT, () => 58));
    const result = accumulator.result();
    expect(result.region).toEqual(region);
    expect(result.frames).toBe(2);
    // Every scored pixel alternates 50/58: population variance ((-4)^2 + 4^2) / 2.
    expect(result.meanLumaVariance).toBeCloseTo(16, 6);
  });

  it('rejects frames of the wrong size and out-of-frame offsets', () => {
    const accumulator = new TemporalVarianceAccumulator(WIDTH, HEIGHT);
    expect(() => accumulator.add(new Uint8Array(WIDTH * HEIGHT * 4 + 4))).toThrow(RangeError);
    expect(() => accumulator.add(rampFrame(WIDTH, HEIGHT), { x: WIDTH, y: 0 })).toThrow(RangeError);
  });

  it('requires the result after at least two frames and a sane region up front', () => {
    const accumulator = new TemporalVarianceAccumulator(WIDTH, HEIGHT);
    expect(() => accumulator.result()).toThrow(RangeError);
    expect(() => new TemporalVarianceAccumulator(WIDTH, HEIGHT, { x: WIDTH, y: 0, width: 2, height: 2 }))
      .toThrow(RangeError);
  });
});
