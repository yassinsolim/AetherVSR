import { describe, expect, it } from 'vitest';
import { neuralLimit, outputLimit } from '../apps/desktop/source-limits.js';

const limits = { maxTextureDimension2D: 8192, maxStorageBufferBindingSize: 134217728, maxBufferSize: 268435456 };

describe('desktop source limits', () => {
  it('allows a 2x output up to the texture limit in either direction', () => {
    expect(outputLimit({ width: 3840, height: 2160 }, limits)).toBeNull();
    expect(outputLimit({ width: 4096, height: 4096 }, limits)).toBeNull();
    expect(outputLimit({ width: 5120, height: 2880 }, limits)).toContain('8192 px');
    expect(outputLimit({ width: 2160, height: 4098 }, limits)).toContain('2160x4098');
  });

  it('allows neural activations up to the smaller of the binding and buffer limits', () => {
    expect(neuralLimit({ width: 2560, height: 1440 }, 16, true, limits)).toBeNull();
    expect(neuralLimit({ width: 2048, height: 2048 }, 16, true, limits)).toBeNull();
    expect(neuralLimit({ width: 2050, height: 2048 }, 16, true, limits)).toContain('128 MiB');
    expect(neuralLimit({ width: 2560, height: 1440 }, 16, false, limits)).toContain('225 MiB');
    expect(neuralLimit({ width: 3840, height: 2160 }, 16, true, limits)).toContain('254 MiB');
    expect(neuralLimit({ width: 1920, height: 1080 }, 16, true, { ...limits, maxBufferSize: 1 << 20 })).toContain('1 MiB');
  });
});
