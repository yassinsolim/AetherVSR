import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

const gpu = vi.hoisted(() => ({ acquire: vi.fn(), stop: vi.fn(), driverFail: vi.fn() }));
vi.mock('../src/core/gpu/device.js', () => ({ acquireGpu: gpu.acquire, watchDeviceFailures: () => () => {} }));
vi.mock('../src/core/pipeline.js', () => ({ VideoPipeline: class { stop = gpu.stop; destroy() {} } }));
vi.mock('../src/core/upscale/baseline-scaler.js', () => ({ BaselineScaler: class {} }));
vi.mock('../src/core/upscale/neural-upscaler.js', () => ({ NeuralUpscaler: class {}, NEURAL_OPTIONAL_FEATURES: [] }));
vi.mock('../src/core/neural/model.js', () => ({ loadModel: () => Promise.resolve({}) }));
vi.mock('../src/runtime.js', () => ({ RuntimeDriver: class {
  fail = gpu.driverFail; setNeuralFactory() {} syncActive() {} destroy() {} snapshot() { return {}; }
} }));

class Element extends EventTarget {
  textContent = ''; value = ''; ownerDocument = { location: { origin: 'chrome-extension://extension' } };
  requestFullscreen = vi.fn(() => Promise.reject(new TypeError('Permissions check failed')));
}
class Video extends Element {
  src = ''; srcObject: unknown = null; paused = true;
  play = vi.fn(() => { this.paused = false; return Promise.resolve(); });
  pause = vi.fn(() => { this.paused = true; });
  load = vi.fn();
  requestVideoFrameCallback = vi.fn(() => 1);
  cancelVideoFrameCallback = vi.fn();
  removeAttribute(name: string) { if (name === 'src') this.src = ''; }
}
type Player = { snapshot(): { failure: string | null; resources: { driver: number; objectUrl: number }; events: { type: string }[] };
  play(): Promise<void>; destroy(): unknown; setSource(url: string): Promise<void>; setBlob(bytes: number[]): Promise<void>;
  setStream(stream: unknown): void };

let video: Video, elements: Map<string, Element>, player: Player;
let revoked: string[];
const settle = async () => { for (let index = 0; index < 20; index++) await Promise.resolve(); };
const click = async (id: string) => { elements.get(id)!.dispatchEvent(new Event('click')); await settle(); };

beforeEach(async () => {
  vi.resetModules();
  gpu.acquire.mockReset().mockResolvedValue({ device: { destroy: vi.fn() }, capabilities: {} });
  gpu.stop.mockReset(); gpu.driverFail.mockReset();
  video = new Video(); elements = new Map([['source', video]]);
  vi.stubGlobal('document', { fullscreenElement: null, querySelector: (selector: string) => {
    const id = selector.slice(1);
    if (!elements.has(id)) elements.set(id, new Element());
    return elements.get(id);
  } });
  vi.stubGlobal('location', { origin: 'chrome-extension://extension', href: 'chrome-extension://extension/player.html', search: '' });
  vi.stubGlobal('isSecureContext', true);
  vi.stubGlobal('window', new EventTarget());
  revoked = [];
  let created = 0;
  vi.spyOn(URL, 'createObjectURL').mockImplementation(() => `blob:${++created}`);
  vi.spyOn(URL, 'revokeObjectURL').mockImplementation(url => { revoked.push(url); });
  await import('../tools/m1010/player');
  player = (globalThis as unknown as { m1010: Player }).m1010;
});
afterEach(() => {
  vi.restoreAllMocks(); vi.unstubAllGlobals();
  Reflect.deleteProperty(globalThis, 'm1010'); Reflect.deleteProperty(globalThis, 'aethervsrRuntime');
});

describe('research player refusals', () => {
  it('plays after a refused play request', async () => {
    video.play.mockRejectedValueOnce(new DOMException('interrupted by pause()', 'AbortError'));
    await click('play');
    expect(elements.get('status')!.textContent).toContain('interrupted by pause()');
    expect(player.snapshot().failure).toBeNull();
    await click('play');
    expect(player.snapshot().resources.driver).toBe(1);
    expect(video.paused).toBe(false);
  });
  it('keeps the pipeline running when fullscreen is refused', async () => {
    await click('play'); await click('fullscreen');
    expect(elements.get('status')!.textContent).toContain('Permissions check failed');
    expect(player.snapshot().failure).toBeNull();
    expect(gpu.stop).not.toHaveBeenCalled(); expect(gpu.driverFail).not.toHaveBeenCalled();
  });
  it('keeps a GPU initialization failure terminal', async () => {
    gpu.acquire.mockRejectedValue(new Error('no adapter'));
    await click('play');
    expect(player.snapshot().failure).toContain('no adapter');
    await expect(player.play()).rejects.toThrow('no adapter');
  });
});

describe('research player blob ownership', () => {
  it.each([
    ['URL', () => player.setSource('https://media.example/clip.mp4')],
    ['stream', () => { player.setStream({ getTracks: () => [] }); }],
  ] as const)('releases the blob when a %s replaces it', async (_kind, replace) => {
    await player.setBlob([1]); expect(player.snapshot().resources.objectUrl).toBe(1);
    await replace();
    expect(revoked).toEqual(['blob:1']); expect(player.snapshot().resources.objectUrl).toBe(0);
    player.destroy(); expect(revoked).toEqual(['blob:1']);
  });
  it('releases only the previous blob when another blob replaces it', async () => {
    await player.setBlob([1]); await player.setBlob([2]);
    expect(revoked).toEqual(['blob:1']); expect(video.src).toBe('blob:2');
  });
});
