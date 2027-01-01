import { describe, expect, it, beforeAll, afterAll } from 'vitest';
import {
  generateTemporalSequence,
  DEFAULT_TEMPORAL_SEQUENCE_CONFIG,
  type TemporalSequenceConfig,
} from '../tools/temporal-sequences.js';

/**
 * The fake ImageData: the generator constructs one, so the missing browser
 * global is defined with the shape it actually uses — pixel bytes plus
 * dimensions.
 */
class ImageData {
  readonly colorSpace = 'srgb';
  constructor(readonly data: Uint8ClampedArray<ArrayBuffer>, readonly width: number, readonly height: number) {}
}
const previous = (globalThis as { ImageData?: unknown }).ImageData;
beforeAll(() => { (globalThis as { ImageData: unknown }).ImageData = ImageData; });
afterAll(() => {
  if (previous === undefined) delete (globalThis as { ImageData?: unknown }).ImageData;
  else (globalThis as { ImageData: unknown }).ImageData = previous;
});

/** A tiny config so the generator's O(pixels) loops stay fast in CI. */
const config: TemporalSequenceConfig = { frameCount: 4, width: 8, height: 6, panPxPerFrame: 0.25, zoomPerFrame: 0.01 };

describe('generateTemporalSequence', () => {
  it('produces the configured count and size, alpha opaque', () => {
    const frames = generateTemporalSequence('translating', config);
    expect(frames).toHaveLength(4);
    for (const frame of frames) {
      expect(frame.width).toBe(8);
      expect(frame.height).toBe(6);
      expect(frame.data.length).toBe(8 * 6 * 4);
      for (let i = 3; i < frame.data.length; i += 4) expect(frame.data[i]).toBe(255);
    }
  });

  it('is bit-for-bit deterministic for every kind', () => {
    for (const kind of ['static', 'translating', 'camera-motion'] as const) {
      const a = generateTemporalSequence(kind, config);
      const b = generateTemporalSequence(kind, config);
      for (let i = 0; i < a.length; i++) {
        expect([...a[i]!.data], `frame ${i}`).toEqual([...b[i]!.data]);
      }
    }
  });

  it('repeats the identical ImageData object for a static sequence', () => {
    // Same object, not merely equal bytes: the static control's input is then
    // guaranteed to hold no generator noise at all.
    const frames = generateTemporalSequence('static', config);
    expect(frames[0]).toBe(frames[3]);
  });

  it('panning moves content across frames while a static sequence never changes', () => {
    const pan = generateTemporalSequence('translating', config);
    const still = generateTemporalSequence('static', config);
    expect([...pan[0]!.data]).not.toEqual([...pan[1]!.data]);
    for (let i = 1; i < still.length; i++) {
      expect([...still[i]!.data]).toEqual([...still[0]!.data]);
    }
  });

  it('defaults match the documented Part P probe when config is omitted', () => {
    const frames = generateTemporalSequence('static');
    expect(frames).toHaveLength(DEFAULT_TEMPORAL_SEQUENCE_CONFIG.frameCount);
  });
});
