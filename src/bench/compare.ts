export interface ReferenceComparison {
  /** NaN elements never raise this; read it with `nonFinite`. */
  readonly maxAbsError: number;
  readonly meanAbsError: number;
  readonly referenceRange: readonly [number, number];
  /** Elements where the GPU output or the reference is NaN or infinite. */
  readonly nonFinite: number;
}

/**
 * Compares a GPU readback with its CPU reference, element by element.
 *
 * NaN fails every ordering comparison, so a plain `diff > max` skips it and an
 * output made entirely of NaN would report a maximum error of zero. Non-finite
 * elements are counted instead, and a caller must require `nonFinite === 0`
 * before calling the output correct.
 */
export function compareToReference(actual: Float32Array, expected: Float32Array): ReferenceComparison {
  let maxAbs = 0;
  let sumAbs = 0;
  let nonFinite = 0;
  let lo = Infinity;
  let hi = -Infinity;
  for (let i = 0; i < expected.length; i++) {
    const e = expected[i] as number;
    const diff = Math.abs((actual[i] as number) - e);
    if (!Number.isFinite(diff)) nonFinite++;
    if (diff > maxAbs) maxAbs = diff;
    sumAbs += diff;
    if (e < lo) lo = e;
    if (e > hi) hi = e;
  }
  return {
    maxAbsError: maxAbs,
    meanAbsError: sumAbs / expected.length,
    referenceRange: [lo, hi],
    nonFinite,
  };
}
