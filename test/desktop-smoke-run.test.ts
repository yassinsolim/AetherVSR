import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

const mocks = vi.hoisted(() => ({ acquire: vi.fn(), loadModel: vi.fn(), pipelines: 0 }));
vi.mock('../src/core/gpu/device.js', () => ({ acquireGpu: mocks.acquire, watchDeviceFailures: () => () => {} }));
vi.mock('../src/core/pipeline.js', () => ({ VideoPipeline: class { error = null; currentUpscaler = { neural: false }; constructor() { mocks.pipelines++; } destroy() {} } }));
vi.mock('../src/core/upscale/baseline-scaler.js', () => ({ BaselineScaler: class {} }));
vi.mock('../src/core/upscale/neural-upscaler.js', () => ({ NeuralUpscaler: class {}, NEURAL_OPTIONAL_FEATURES: [] }));
vi.mock('../src/core/neural/model.js', () => ({ loadModel: mocks.loadModel }));
vi.mock('../src/core/acquisition/frame-importer.js', () => ({ FrameImporter: class {} }));
vi.mock('../src/runtime.js', () => ({ RuntimeDriver: class { setNeuralFactory() {} syncActive() {} destroy() {} } }));

const context = () => ({ device: { destroy: vi.fn(), pushErrorScope: vi.fn(), popErrorScope: () => Promise.resolve(null) },
  capabilities: { timestampQuery: true, externalTexture: true }, adapterReport: { fallbackAdapter: false } });
const settle = async () => { for (let index = 0; index < 20; index++) await Promise.resolve(); };

let file: EventTarget & { files: Blob[] }, run: () => Promise<unknown>;
const choose = () => { file.files = [new Blob(['video'])]; file.dispatchEvent(new Event('change')); };

beforeEach(async () => {
  vi.resetModules(); vi.useFakeTimers();
  mocks.pipelines = 0; mocks.acquire.mockReset(); mocks.loadModel.mockReset().mockResolvedValue({});
  file = Object.assign(new EventTarget(), { files: [] });
  const elements: Record<string, unknown> = { 'input[type=file]': file, output: { value: '' }, button: new EventTarget(), canvas: {},
    video: { readyState: 2, src: '', pause: vi.fn(), load: vi.fn(), play: () => Promise.resolve() } };
  vi.stubGlobal('document', { querySelector: (selector: string) => elements[selector] });
  vi.stubGlobal('window', new EventTarget());
  vi.spyOn(URL, 'createObjectURL').mockReturnValue('blob:video'); vi.spyOn(URL, 'revokeObjectURL').mockImplementation(() => {});
  await import('../apps/desktop/smoke');
  run = (window as unknown as { m11Smoke: { run: typeof run } }).m11Smoke.run;
  choose();
});
afterEach(() => { expect(vi.getTimerCount()).toBe(0); vi.useRealTimers(); vi.restoreAllMocks(); vi.unstubAllGlobals(); });

describe('desktop WebGPU check ownership', () => {
  it('refuses a second check while one owns the canvas, then allows another', async () => {
    const gpu = context(); mocks.acquire.mockResolvedValue(gpu); mocks.loadModel.mockRejectedValue(new Error('model missing'));
    const first = expect(run()).rejects.toThrow('model missing');
    await expect(run()).rejects.toThrow('already running');
    await first;
    expect(mocks.acquire).toHaveBeenCalledTimes(1);
    await expect(run()).rejects.toThrow('model missing');
  });
  it('releases a device that arrives after the video changed', async () => {
    const gpu = context(); let deliver!: (value: unknown) => void;
    mocks.acquire.mockReturnValue(new Promise(resolve => { deliver = resolve; }));
    const result = expect(run()).rejects.toThrow('Local video changed');
    choose(); deliver(gpu); await result;
    expect(gpu.device.destroy).toHaveBeenCalled(); expect(mocks.loadModel).not.toHaveBeenCalled();
  });
  it('builds no pipeline on the destroyed device when the video changes during model load', async () => {
    const gpu = context(); mocks.acquire.mockResolvedValue(gpu); let deliver!: (value: unknown) => void;
    mocks.loadModel.mockReturnValue(new Promise(resolve => { deliver = resolve; }));
    const result = expect(run()).rejects.toThrow('Local video changed');
    await settle(); choose(); expect(gpu.device.destroy).toHaveBeenCalled();
    deliver({}); await result;
    expect(mocks.pipelines).toBe(0);
  });
  it('stops waiting for timestamps as soon as the video changes', async () => {
    mocks.acquire.mockResolvedValue(context());
    const result = expect(run()).rejects.toThrow('Local video changed');
    await settle(); expect(mocks.pipelines).toBe(1);
    choose(); await vi.advanceTimersByTimeAsync(50); await result;
  });
});
