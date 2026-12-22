import { afterEach, expect, it, vi } from 'vitest';
import { startCalibration } from '../src/bench/runtime-bench.js';

const fakes = vi.hoisted(() => ({
  destroyDevice: vi.fn(),
  destroyPipeline: vi.fn(),
  unwatch: vi.fn(),
}));

vi.mock('../src/core/gpu/device.js', () => ({
  acquireGpu: () => Promise.resolve({
    capabilities: { timestampQuery: true }, adapterReport: { fallbackAdapter: false },
    device: { destroy: fakes.destroyDevice },
  }),
  watchDeviceFailures: () => fakes.unwatch,
}));
vi.mock('../src/core/neural/model.js', () => ({ loadModel: () => Promise.resolve({ file: {} }) }));
vi.mock('../src/core/pipeline.js', () => ({
  VideoPipeline: class {
    readonly destroy = fakes.destroyPipeline;
  },
}));

class FakeElement extends EventTarget {
  readonly style = {};
  readonly error = { message: 'clip not decodable' };
  load(): void { this.dispatchEvent(new Event('error')); }
  pause(): void { /* nothing is playing */ }
}

/** An event target that remembers which listener types are still attached. */
class CountingTarget extends EventTarget {
  readonly attached = new Set<string>();
  override addEventListener(...args: Parameters<EventTarget['addEventListener']>): void {
    this.attached.add(args[0]);
    super.addEventListener(...args);
  }
  override removeEventListener(...args: Parameters<EventTarget['removeEventListener']>): void {
    this.attached.delete(args[0]);
    super.removeEventListener(...args);
  }
}

afterEach(() => { vi.unstubAllGlobals(); });

it('releases the device, pipeline and page hooks when the clip cannot be loaded', async () => {
  const page = Object.assign(new CountingTarget(), {
    createElement: () => new FakeElement(), body: { replaceChildren: () => undefined },
    visibilityState: 'visible', hasFocus: () => true,
  });
  const view = new CountingTarget();
  const cancelled = vi.fn();
  vi.stubGlobal('document', page);
  vi.stubGlobal('window', view);
  vi.stubGlobal('requestAnimationFrame', () => 7);
  vi.stubGlobal('cancelAnimationFrame', cancelled);

  await expect(startCalibration('broken.mp4', false)).rejects.toThrow('clip not decodable');

  expect(fakes.destroyPipeline).toHaveBeenCalledOnce();
  expect(fakes.destroyDevice).toHaveBeenCalledOnce();
  expect(fakes.unwatch).toHaveBeenCalledOnce();
  expect(cancelled).toHaveBeenCalledWith(7);
  expect([...page.attached, ...view.attached]).toEqual([]);
});
