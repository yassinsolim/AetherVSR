import { describe, expect, it, vi } from 'vitest';
import type { CanvasTarget } from '../src/core/present/canvas-target.js';
import type { EncodeContext, Upscaler } from '../src/core/types.js';
import { CompareUpscaler } from '../src/core/upscale/compare-upscaler.js';

const stage = () => ({
  id: 'stage', label: 'Stage', scaleFactor: 2, neural: true,
  configure: vi.fn(), encode: vi.fn<(context: EncodeContext) => void>(), destroy: vi.fn(),
}) satisfies Upscaler;

describe('CompareUpscaler', () => {
  it('draws the same frame to the reference canvas without touching the reported timing', () => {
    const inner = stage();
    const reference = stage();
    const referenceView = {} as GPUTextureView;
    const canvas = { configure: vi.fn(), currentView: () => referenceView } as unknown as CanvasTarget;
    const context = {
      encoder: {}, frame: { kind: 'sampled', view: {} }, target: {},
      timing: { querySet: {}, beginIndex: 0, endIndex: 1 },
    } as unknown as EncodeContext;
    const compare = new CompareUpscaler(inner, reference, canvas);

    compare.encode(context);
    expect(inner.encode.mock.calls[0]?.[0]).toBe(context);
    const drawn = reference.encode.mock.calls[0]?.[0];
    expect(drawn?.frame).toBe(context.frame);
    expect(drawn?.encoder).toBe(context.encoder);
    expect(drawn?.target).toBe(referenceView);
    expect(drawn?.timing).toBeNull();

    compare.enabled = false;
    compare.encode(context);
    expect(inner.encode).toHaveBeenCalledTimes(2);
    expect(reference.encode).toHaveBeenCalledTimes(1);
  });
});
