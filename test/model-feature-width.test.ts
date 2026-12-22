import { describe, expect, it } from 'vitest';
import { packModel, type ModelFile } from '../src/core/neural/model.js';

function emptyModel(features: number): ModelFile {
  return {
    architecture: 'aethersr-resizeconv',
    architectureVersion: 2,
    scale: 2,
    inChannels: 3,
    outChannels: 3,
    features,
    depth: 0,
    normalisation: { mean: [0, 0, 0], scale: [1, 1, 1] },
    weights: { 'stem.weight': [], 'stem.bias': [], 'head.weight': [], 'head.bias': [0, 0, 0] },
  } as unknown as ModelFile;
}

describe('packModel feature width', () => {
  // Every tensor length is a multiple of the width, so a zero-width document is
  // self-consistent and only this check stands between it and zero-size buffers.
  it.each([0, -4])('rejects a width of %i', (features) => {
    expect(() => packModel(emptyModel(features))).toThrow(/positive multiple of 4/);
  });
});
