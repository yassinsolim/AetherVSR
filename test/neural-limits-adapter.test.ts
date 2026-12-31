import { describe, expect, it } from 'vitest';
import { neuralStorageLimit } from '../src/core/upscale/neural-limits.js';
import { describeAdapter } from '../src/core/gpu/device.js';

describe('neuralStorageLimit', () => {
  const base = { width: 1920, height: 1080 };

  it('admits a binding comfortably under the reported limits', () => {
    expect(neuralStorageLimit(base, 3, false, { maxStorageBufferBindingSize: 2 ** 30, maxBufferSize: 2 ** 30 })).toBeNull();
  });

  it('rejects oversized f32 bindings with exact MiB accounting', () => {
    // 8K f32 RGBA needs 7680*4320*4 channels * 4 bytes, rounded to a 16-byte multiple: 507 MiB.
    const bytes = Math.ceil(7680 * 4320 * 4 * 4 / 16) * 16;
    const message = neuralStorageLimit({ width: 7680, height: 4320 }, 4, false,
      { maxStorageBufferBindingSize: 128 * 1024 * 1024, maxBufferSize: 128 * 1024 * 1024 });
    expect(message).toContain(`${Math.ceil(bytes / 2 ** 20)} MiB`);
    expect(message).toContain('128 MiB');
  });

  it('f16 halves the footprint and the smallest reported limit wins', () => {
    const limits = { maxStorageBufferBindingSize: 64 * 1024 * 1024, maxBufferSize: 32 * 1024 * 1024 };
    expect(neuralStorageLimit({ width: 1280, height: 720 }, 3, true, limits)).toBeNull();
    expect(neuralStorageLimit({ width: 3840, height: 2160 }, 3, true, limits)).toContain('32 MiB');
  });

  it('does not enforce limits the device did not report', () => {
    expect(neuralStorageLimit({ width: 7680, height: 4320 }, 4, false, {})).toBeNull();
  });
});

describe('describeAdapter', () => {
  it('joins the exposed fields and marks a software fallback', () => {
    expect(describeAdapter({
      vendor: 'amd', architecture: 'rdna3', device: '', description: 'Radeon',
      features: [], fallbackAdapter: false,
    })).toBe('amd / rdna3 / Radeon');
    expect(describeAdapter({
      vendor: 'llvmpipe', architecture: '', device: '', description: 'software',
      features: [], fallbackAdapter: true,
    })).toBe('llvmpipe / software (software fallback)');
  });

  it('reports masked adapters as not exposed rather than guessing', () => {
    expect(describeAdapter({ vendor: '', architecture: '', device: '', description: '', features: [], fallbackAdapter: false }))
      .toBe('not exposed by browser');
    // Whitespace-only fields do not count as exposure either.
    expect(describeAdapter({ vendor: '  ', architecture: '', device: '', description: '', features: [], fallbackAdapter: false }))
      .toBe('not exposed by browser');
  });
});
