import { beforeAll, afterAll, describe, expect, it } from 'vitest';
import { compareToReference } from '../src/bench/compare.js';
import { deferred, delay } from '../src/bench/deferred.js';
import { boxDownsample2x, generateReference, score } from '../src/bench/quality.js';

/**
 * The fake ImageData: the quality helpers construct one, so the missing
 * browser global is defined with the shape they actually use.
 */
class FakeImageData {
  readonly colorSpace = 'srgb';
  constructor(readonly data: Uint8ClampedArray<ArrayBuffer>, readonly width: number, readonly height: number) {}
}
const previous = (globalThis as { ImageData?: unknown }).ImageData;
beforeAll(() => { (globalThis as { ImageData: unknown }).ImageData = FakeImageData; });
afterAll(() => {
  if (previous === undefined) delete (globalThis as { ImageData?: unknown }).ImageData;
  else (globalThis as { ImageData: unknown }).ImageData = previous;
});

describe('compareToReference', () => {
  it('reports zero error for identical data and the reference range', () => {
    const expected = new Float32Array([0.25, 0.5, 0.75, 0.1]);
    const result = compareToReference(new Float32Array([0.25, 0.5, 0.75, 0.1]), expected);
    expect(result).toMatchObject({ maxAbsError: 0, meanAbsError: 0, nonFinite: 0 });
    // The range belongs to the reference, not the output.
    expect(result.referenceRange[0]).toBeCloseTo(0.1, 7);
    expect(result.referenceRange[1]).toBeCloseTo(0.75, 7);
  });

  it('reports a constant offset exactly on every element', () => {
    const expected = new Float32Array([1, 1, 1, 1]);
    const result = compareToReference(new Float32Array([2, 2, 2, 2]), expected);
    expect(result.maxAbsError).toBeCloseTo(1, 7);
    expect(result.meanAbsError).toBeCloseTo(1, 7);
  });

  it('counts non-finite outputs instead of folding them into the maximum', () => {
    const actual = new Float32Array([1, NaN, 3]);
    const result = compareToReference(actual, new Float32Array([1, 2, 3]));
    expect(result.nonFinite).toBe(1);
  });

  it('counts a non-finite reference element the same way', () => {
    const result = compareToReference(new Float32Array([1, 2, 3]), new Float32Array([1, Infinity, 3]));
    expect(result.nonFinite).toBe(1);
    // The difference against infinity is itself infinite.
    expect(result.maxAbsError).toBe(Number.POSITIVE_INFINITY);
  });
});

describe('deferred and delay', () => {
  it('resolves the exposed promise through the resolver', async () => {
    const { promise, resolve } = deferred<number>();
    resolve(41);
    await expect(promise).resolves.toBe(41);
  });

  it('rejects with the reason given to the rejector', async () => {
    const { promise, reject } = deferred<string>();
    reject(new Error('disk full'));
    await expect(promise).rejects.toThrow('disk full');
  });

  it('stays pending until a resolver is called', async () => {
    const { promise } = deferred<number>();
    let settled = false;
    void promise.then(() => { settled = true; });
    await Promise.resolve();
    expect(settled).toBe(false);
  });

  it('delay resolves no earlier than requested', async () => {
    const start = Date.now();
    await delay(25);
    expect(Date.now() - start).toBeGreaterThanOrEqual(20);
  });
});

describe('generateReference', () => {
  it('fills every pixel with opaque, in-range colour', () => {
    const image = generateReference(64, 32);
    expect(image.width).toBe(64);
    expect(image.height).toBe(32);
    expect(image.data.length).toBe(64 * 32 * 4);
    for (let i = 3; i < image.data.length; i += 4) expect(image.data[i]).toBe(255);
  });

  it('is deterministic', () => {
    const a = generateReference(48, 16);
    const b = generateReference(48, 16);
    expect([...a.data]).toEqual([...b.data]);
  });
});

describe('boxDownsample2x', () => {
  it('halves the dimensions', () => {
    const down = boxDownsample2x(generateReference(64, 32));
    expect(down.width).toBe(32);
    expect(down.height).toBe(16);
  });

  it('is exact on a solid block', () => {
    const data = new Uint8ClampedArray(8 * 8 * 4);
    for (let i = 0; i < data.length; i += 4) {
      data[i] = 40;
      data[i + 1] = 90;
      data[i + 2] = 200;
      data[i + 3] = 255;
    }
    const down = boxDownsample2x(new FakeImageData(data, 8, 8));
    expect([...down.data.subarray(0, 4)]).toEqual([40, 90, 200, 255]);
  });

  it('averages each channel over its 2x2 block independently', () => {
    // Left column red, right column blue: every output pixel mixes them 50/50.
    const data = new Uint8ClampedArray(4 * 2 * 4);
    for (let y = 0; y < 2; y++) {
      for (let x = 0; x < 2; x++) {
        const o = (y * 2 + x) * 4;
        data[o] = x === 0 ? 200 : 0;
        data[o + 2] = x === 1 ? 120 : 0;
        data[o + 3] = 255;
      }
    }
    const down = boxDownsample2x(new FakeImageData(data, 2, 2));
    expect([...down.data.subarray(0, 4)]).toEqual([100, 0, 60, 255]);
  });
});

describe('score', () => {
  let reference: ReturnType<typeof generateReference>;
  beforeAll(() => { reference = generateReference(32, 32); });

  it('scores a perfect reconstruction at infinite PSNR and unit SSIM', () => {
    const result = score('ideal', reference, new Uint8Array(reference.data));
    expect(result.psnrLuma).toBe(Number.POSITIVE_INFINITY);
    expect(result.psnrRgb).toBe(Number.POSITIVE_INFINITY);
    expect(result.ssimLuma).toBeCloseTo(1, 12);
    expect(result).toMatchObject({ label: 'ideal', width: 32, height: 32 });
  });

  it('penalises a damaged reconstruction', () => {
    const damaged = new Uint8Array(reference.data);
    for (let i = 0; i < damaged.length; i += 4) damaged[i] = 255 - damaged[i]!;
    const result = score('damaged', reference, damaged);
    expect(result.psnrLuma).toBeLessThan(40);
    expect(result.ssimLuma).toBeLessThan(1);
    expect(result.psnrLuma).toBeGreaterThan(0);
  });
});
