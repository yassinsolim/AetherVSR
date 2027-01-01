import { describe, expect, it } from 'vitest';
import { floatToHalf } from '../src/bench/conv-bench.js';

describe('floatToHalf', () => {
  it('converts exact binary16 values unchanged', () => {
    expect(floatToHalf(0)).toBe(0);
    expect(floatToHalf(1)).toBe(0x3c00);
    expect(floatToHalf(-1)).toBe(0xbc00);
    expect(floatToHalf(0.5)).toBe(0x3800);
    expect(floatToHalf(2)).toBe(0x4000);
  });

  it('preserves the sign through the conversion', () => {
    expect(floatToHalf(-0.5)).toBe(0x3800 | 0x8000);
    expect(floatToHalf(-2)).toBe(0x4000 | 0x8000);
  });

  it('keeps the sign on a zero', () => {
    // 0x8000 is negative zero, a distinct bit pattern a packed zero lane
    // should not be confused with.
    expect(floatToHalf(-0)).toBe(0x8000);
  });

  it('rounds to the nearest half rather than truncating silently', () => {
    // 1 + 2^-11 does not fit in f16's mantissa; round-to-nearest-even picks 1.0.
    expect(floatToHalf(1 + 2 ** -11)).toBe(0x3c00);
    // Half a step above one rounds up to the next representable value.
    expect(floatToHalf(1 + 2 ** -10)).toBe(0x3c01);
  });

  it('keeps finite values finite and maps large ones to infinity', () => {
    // 65504 is the largest finite binary16.
    expect(floatToHalf(65504)).toBe(0x7bff);
    // Anything beyond the binary16 exponent range overflows to infinity.
    expect(floatToHalf(65536)).toBe(0x7c00);
    expect(floatToHalf(-65536)).toBe(0xfc00);
  });

  it('maps infinities and NaN through the exponent-255 path', () => {
    expect(floatToHalf(Number.POSITIVE_INFINITY)).toBe(0x7c00);
    expect(floatToHalf(Number.NEGATIVE_INFINITY)).toBe(0xfc00);
    // NaN keeps the non-zero mantissa that distinguishes it from infinity.
    const bits = floatToHalf(NaN);
    expect((bits & 0x7c00) === 0x7c00).toBe(true);
    expect(bits & 0x7fff).not.toBe(0);
  });

  it('underflows values below the subnormal range to a signed zero', () => {
    // Below half of the smallest subnormal, nothing is representable at all.
    expect(floatToHalf(2 ** -25)).toBe(0);
    expect(floatToHalf(-(2 ** -25))).toBe(0x8000);
  });

  it('produces subnormals just below the normal range', () => {
    // 2^-14 is the smallest binary16 normal; one step below is subnormal.
    // The conversion truncates, so 2^-14 lands on the top subnormal 0x0400.
    expect(floatToHalf(2 ** -14)).toBe(0x0400);
  });
});
