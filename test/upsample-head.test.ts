import { describe, expect, it } from 'vitest';
import { packUpsampleHeadWeights } from '../src/core/neural/upsample-head.wgsl.js';

const C = 4;
const W = 3;
const H = 3;

describe('folded 2x reconstruction head', () => {
  it('equals a nearest 2x upsample followed by a zero-padded 3x3 convolution', () => {
    // Distinct integers, so any swapped tap, lane, parity or colour changes the sum.
    const planar = Float32Array.from({ length: 3 * C * 9 }, (_, i) => ((i * 37) % 101) - 50);
    const feature = (x: number, y: number, c: number): number =>
      x < 0 || y < 0 || x >= W || y >= H ? 0 : ((x + y * W) * C + c) * 13 % 29;
    const folded = packUpsampleHeadWeights(planar, C);

    for (let oy = 0; oy < H * 2; oy++) {
      for (let ox = 0; ox < W * 2; ox++) {
        const parity = (oy & 1) * 2 + (ox & 1);
        for (let colour = 0; colour < 3; colour++) {
          let literal = 0;
          let compact = 0;
          for (let c = 0; c < C; c++) {
            for (let tap = 0; tap < 9; tap++) {
              const x = Math.floor((ox + (tap % 3) - 1) / 2);
              const y = Math.floor((oy + Math.floor(tap / 3) - 1) / 2);
              literal += (planar[(colour * C + c) * 9 + tap] ?? NaN) * feature(x, y, c);
            }
            for (let tap = 0; tap < 4; tap++) {
              const x = (ox >> 1) + (ox & 1) - 1 + (tap & 1);
              const y = (oy >> 1) + (oy & 1) - 1 + (tap >> 1);
              compact += (folded[(parity * 16 + tap * 4 + c) * 4 + colour] ?? NaN) * feature(x, y, c);
            }
          }
          expect(compact, `output ${ox},${oy} colour ${colour}`).toBe(literal);
        }
      }
    }
  });
});
