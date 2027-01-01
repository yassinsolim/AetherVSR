import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { packModel, weightBytes, type ModelFile } from '../src/core/neural/model.js';

/** The committed production model document: a real, full architecture. */
const file = JSON.parse(
  readFileSync(new URL('../models/m7-final/R3-seed12.json', import.meta.url), 'utf8'),
) as ModelFile;

describe('packModel against the committed production model', () => {
  const packed = packModel(file);

  it('accepts the shipped file and keeps its declared shape', () => {
    expect(packed.features).toBe(16);
    expect(packed.depth).toBe(2);
  });

  it('produces the exact tensor counts the architecture declares', () => {
    // Stem: 16 out channels * 25 taps (5x5) * 4 lanes per vec4.
    expect(packed.stemWeights.length).toBe(16 * 25 * 4);
    expect(packed.stemBias.length).toBe(16);
    // Two body layers, tap-major vec4 each: c*c*9 weights in 4-byte elements.
    expect(packed.bodyWeights).toHaveLength(2);
    expect(packed.bodyWeights[0]!.length).toBe(16 * 16 * 9 * 4 / 4);
    expect(packed.bodyBias).toHaveLength(2);
    // Head: folded from 3 colours * 16 channels * 9 taps into per-parity vec4s.
    expect(packed.headWeights.length).toBe(16 * 4 * 4 * 4);
    expect(packed.headBias.length).toBe(3);
  });

  it('packs the same weights regardless of the JSON key order', () => {
    const reordered: ModelFile = {
      ...file,
      weights: Object.fromEntries(Object.entries(file.weights).reverse()),
    };
    const second = packModel(reordered);
    expect([...second.stemWeights]).toEqual([...packed.stemWeights]);
    expect([...second.bodyWeights[0]!]).toEqual([...packed.bodyWeights[0]!]);
  });

  it('reports byte totals for f32 and f16', () => {
    // Every tensor length sums elements; f32 is 4 bytes per element.
    expect(weightBytes(packed, false)).toBe(weightBytes(packed, true) * 2);
  });
});

describe('packModel refusals', () => {
  it('rejects a foreign architecture before reading any tensor', () => {
    expect(() => packModel({ ...file, architecture: 'someone-elses-sr' })).toThrow(/architecture/);
  });

  it('rejects a version bump it has not been taught', () => {
    expect(() => packModel({ ...file, architectureVersion: file.architectureVersion + 1 })).toThrow(
      /architecture version/,
    );
  });

  it('rejects scales and channel widths it cannot run', () => {
    expect(() => packModel({ ...file, scale: 3 })).toThrow(/scale 2/);
    expect(() => packModel({ ...file, inChannels: 4 })).toThrow(/RGB/);
  });

  it('rejects a feature width that is not a vec4 multiple', () => {
    expect(() => packModel({ ...file, features: 6 })).toThrow(/multiple of 4/);
  });

  it('rejects a tensor whose declared shape disagrees with its length', () => {
    const short = { ...file, weights: { ...file.weights, 'stem.weight': file.weights['stem.weight']!.slice(1) } };
    expect(() => packModel(short)).toThrow(/1200 elements|expected/);
  });

  it('rejects a missing tensor by name', () => {
    const weights: Record<string, readonly number[]> = { ...file.weights };
    delete weights['stem.weight'];
    expect(() => packModel({ ...file, weights })).toThrow(/'stem\.weight'/);
  });
});
