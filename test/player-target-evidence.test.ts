import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

const session = '12345678-1234-1234-1234-123456789abc', sourceOrigin = 'http://127.0.0.1:5204';
type Targets = { begin(): number; start(id: string, ticket: number): Promise<unknown>; stop(): void;
  apply(kind: 'crop' | 'restriction'): Promise<{ outcome: string; error?: string }>; snapshot(): Record<string, unknown> };

let page: EventTarget & { opener: { postMessage(): void } }, targets: Targets;
let resolveCrop: () => void, rejectCrop: (error: Error) => void;

beforeEach(async () => {
  vi.resetModules();
  const opener = { postMessage: vi.fn() };
  page = Object.assign(new EventTarget(), { opener });
  const track = { readyState: 'live', stop: vi.fn(), getSettings: () => ({ width: 320 }),
    cropTo: () => new Promise<void>((resolve, reject) => { resolveCrop = resolve; rejectCrop = reject; }) };
  const stream = { getTracks: () => [track], getVideoTracks: () => [track] };
  const video = { srcObject: null, play: () => Promise.resolve() };
  vi.stubGlobal('window', page);
  vi.stubGlobal('location', { origin: 'chrome-extension://extension', search: `?${new URLSearchParams({ source: sourceOrigin, session }).toString()}` });
  vi.stubGlobal('document', { querySelector: (selector: string) => selector === 'video' ? video : { textContent: '' }, getElementById: () => new EventTarget() });
  vi.stubGlobal('navigator', { mediaDevices: { getUserMedia: () => Promise.resolve(stream) } });
  await import('../tools/m1010/target');
  targets = (globalThis as unknown as { m1010Targets: Targets }).m1010Targets;
  page.dispatchEvent(Object.assign(new Event('message'), { origin: sourceOrigin, source: opener,
    data: { type: 'targets', session, crop: {}, restriction: {}, errors: [] } }));
  await targets.start('first', targets.begin());
});
afterEach(() => { vi.unstubAllGlobals(); Reflect.deleteProperty(globalThis, 'm1010Targets'); });

describe('crop evidence after cancellation', () => {
  it.each(['resolves', 'rejects'] as const)('records nothing for the next capture when the cancelled crop %s', async outcome => {
    const cancelled = expect(targets.apply('crop')).rejects.toThrow(/cancelled/);
    await targets.start('second', targets.begin());
    if (outcome === 'resolves') resolveCrop(); else rejectCrop(new Error('track ended'));
    await cancelled;
    expect(targets.snapshot()).not.toHaveProperty('crop');
  });
  it('still records a platform rejection of a live capture as unsupported', async () => {
    const applied = targets.apply('crop');
    rejectCrop(new Error('NotSupported'));
    await expect(applied).resolves.toMatchObject({ outcome: 'UNSUPPORTED_SAFE', error: 'Error: NotSupported' });
    expect(targets.snapshot()).toHaveProperty('crop.outcome', 'UNSUPPORTED_SAFE');
  });
});
