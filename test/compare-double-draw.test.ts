import { describe, expect, it, vi } from 'vitest';
import { CompareUpscaler } from '../src/core/upscale/compare-upscaler.js';
import type { CanvasTarget } from '../src/core/present/canvas-target.js';
import type { EncodeContext, Upscaler, UpscalerConfig } from '../src/core/types.js';

/** The double-draw wrapper is pure control flow; a stub for each call suffices. */
function recorder(id: string) {
  const calls: { configure: UpscalerConfig[]; encode: EncodeContext[]; destroyed: number } = {
    configure: [], encode: [], destroyed: 0,
  };
  const stage: Upscaler = {
    id, label: id, scaleFactor: 2, neural: false,
    configure: vi.fn((config: UpscalerConfig) => { calls.configure.push(config); }),
    encode: vi.fn((context: EncodeContext) => { calls.encode.push(context); }),
    destroy: vi.fn(() => { calls.destroyed += 1; }),
  };
  return { stage, calls };
}

describe('CompareUpscaler', () => {
  const config = {
    device: {} as GPUDevice,
    source: { width: 1280, height: 720 },
    target: { width: 2560, height: 1440 },
    targetFormat: 'bgra8unorm' as GPUTextureFormat,
    sourceKind: 'external' as const,
  } satisfies UpscalerConfig;
  const baseContext = { encoder: {} as GPUCommandEncoder, frame: { kind: 'external', texture: {} },
    target: {} as GPUTextureView, timing: null } as EncodeContext;

  it('configures both stages and the comparison canvas with the same config', () => {
    const inner = recorder('inner');
    const reference = recorder('reference');
    const canvas = { configure: vi.fn(), currentView: vi.fn(() => ({}) as GPUTextureView) };
    const compare = new CompareUpscaler(inner.stage, reference.stage, canvas as unknown as CanvasTarget);

    compare.configure(config);
    expect(inner.calls.configure).toEqual([config]);
    expect(reference.calls.configure).toEqual([config]);
    expect(canvas.configure).toHaveBeenCalledWith(config.device, config.target, config.targetFormat);
  });

  it('mirrors the inner stage into the comparison canvas with the comparison target and no timing', () => {
    const inner = recorder('inner');
    const reference = recorder('reference');
    const comparisonView = {} as GPUTextureView;
    const canvas = { configure: vi.fn(), currentView: vi.fn(() => comparisonView) };
    const compare = new CompareUpscaler(inner.stage, reference.stage, canvas as unknown as CanvasTarget);

    const timing = { querySet: {} as GPUQuerySet, beginIndex: 0, endIndex: 1 };
    compare.encode({ ...baseContext, timing });
    expect(inner.calls.encode[0]?.timing).toBe(timing);
    const referenceContext = reference.calls.encode[0];
    expect(referenceContext?.target).toBe(comparisonView);
    expect(referenceContext?.timing).toBe(null);
  });

  it('stays a plain passthrough while disabled and forwards destroy to both stages', () => {
    const inner = recorder('inner');
    const reference = recorder('reference');
    const canvas = { configure: vi.fn(), currentView: vi.fn() };
    const compare = new CompareUpscaler(inner.stage, reference.stage, canvas as unknown as CanvasTarget);

    compare.enabled = false;
    compare.encode(baseContext);
    expect(reference.calls.encode).toEqual([]);

    compare.destroy();
    expect(inner.calls.destroyed).toBe(1);
    expect(reference.calls.destroyed).toBe(1);
  });
});
