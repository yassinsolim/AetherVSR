import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { CanvasTarget } from '../src/core/present/canvas-target.js';

/**
 * CanvasTarget has exactly two behaviours that matter and neither is a WebGPU
 * call: it sizes the canvas to the *upscaled* pixels (never the CSS size), and
 * it reconfigures the swap chain only when something actually changed. Both
 * are pinned here against a stub context so the skip logic is testable
 * without a real GPU.
 */

interface ConfigCall {
  readonly device: unknown;
  readonly format: GPUTextureFormat;
  readonly size: { width: number; height: number };
}

/** A GPUCanvasContext that records configure/unconfigure instead of touching WebGPU. */
function recordingContext() {
  const calls: ConfigCall[] = [];
  const context = {
    configure: vi.fn((call: ConfigCall) => calls.push(call)),
    unconfigure: vi.fn(),
    getCurrentTexture: vi.fn(() => ({ createView: () => ({}) })),
  };
  return { context: context as unknown as GPUCanvasContext, calls };
}

function makeCanvas(context: GPUCanvasContext | null): HTMLCanvasElement & { getContext: ReturnType<typeof vi.fn> } {
  return {
    width: 0,
    height: 0,
    getContext: vi.fn(() => context),
  } as unknown as HTMLCanvasElement & { getContext: ReturnType<typeof vi.fn> };
}

describe('CanvasTarget', () => {
  beforeEach(() => {
    // `configure()` reads GPUTextureUsage.RENDER_ATTACHMENT; define it per test.
    vi.stubGlobal('GPUTextureUsage', { RENDER_ATTACHMENT: 0x10 });
  });

  afterEach(() => vi.unstubAllGlobals());

  it('refuses to construct without a WebGPU canvas context', () => {
    const canvas = makeCanvas(null);
    expect(() => new CanvasTarget(canvas)).toThrow(/getContext\('webgpu'\) returned null/);
  });

  it('sizes the canvas to the requested upscaled pixels and configures once', () => {
    const { context, calls } = recordingContext();
    const canvas = makeCanvas(context);
    const target = new CanvasTarget(canvas);

    target.configure({} as GPUDevice, { width: 2560, height: 1440 }, 'bgra8unorm');
    expect(canvas.width).toBe(2560);
    expect(canvas.height).toBe(1440);
    expect(calls).toHaveLength(1);
    expect(calls[0]?.format).toBe('bgra8unorm');
  });

  it('skips reconfiguration when nothing changed, but not when the format or size differs', () => {
    const { context, calls } = recordingContext();
    const canvas = makeCanvas(context);
    const target = new CanvasTarget(canvas);

    target.configure({} as GPUDevice, { width: 2560, height: 1440 }, 'bgra8unorm');
    target.configure({} as GPUDevice, { width: 2560, height: 1440 }, 'bgra8unorm');
    expect(calls).toHaveLength(1);

    target.configure({} as GPUDevice, { width: 1280, height: 720 }, 'bgra8unorm');
    target.configure({} as GPUDevice, { width: 1280, height: 720 }, 'rgba16float');
    expect(calls).toHaveLength(3);
    expect(calls[2]?.format).toBe('rgba16float');
  });

  it('reads the size back from the canvas and configures again after unconfigure', () => {
    const { context, calls } = recordingContext();
    const canvas = makeCanvas(context);
    const target = new CanvasTarget(canvas);
    expect(target.size).toEqual({ width: 0, height: 0 });

    target.configure({} as GPUDevice, { width: 320, height: 180 }, 'bgra8unorm');
    expect(target.size).toEqual({ width: 320, height: 180 });

    target.unconfigure();
    // After unconfigure the swap chain was released, so a same-size configure must run again.
    target.configure({} as GPUDevice, { width: 320, height: 180 }, 'bgra8unorm');
    expect(calls).toHaveLength(2);
  });
});
