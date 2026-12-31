import { afterEach, expect, it, vi } from 'vitest';

afterEach(() => {
  vi.unstubAllGlobals();
  Reflect.deleteProperty(globalThis, '__M1010_BROKER_TRACE__'); Reflect.deleteProperty(globalThis, '__M1010_RESEARCH_SELECT__');
});

it('drops the session and closes the blank tab when the acquisition page cannot open', async () => {
  vi.resetModules();
  const origin = 'chrome-extension://extension', event = () => ({ addListener: vi.fn() });
  const source = { ownerId: '12345678-1234-4123-8123-123456789abc', generation: 1, url: 'http://127.0.0.1:5204/same/A.mp4', protected: false };
  const messages = event(), remove = vi.fn(() => Promise.resolve());
  vi.stubGlobal('__M1010_AGENT__', { select: () => source, read: () => source, stop: vi.fn() });
  vi.stubGlobal('chrome', {
    runtime: { id: 'extension', getURL: (path: string) => `${origin}/${path}`, onMessage: messages, onConnect: event(), sendMessage: () => Promise.resolve() },
    tabs: { get: (id: number) => Promise.resolve({ id, url: 'http://127.0.0.1:5204/fixture' }), create: () => Promise.resolve({ id: 22 }),
      update: () => Promise.reject(new Error('Tabs cannot be edited right now')), remove, onUpdated: event(), onRemoved: event() },
    scripting: { executeScript: async (details: { files?: string[]; func?: (this: void, ...args: unknown[]) => unknown; args?: unknown[] }) =>
      details.files ? [] : [{ frameId: 0, documentId: 'selected', result: await details.func!(...(details.args ?? [])) }] },
    permissions: { contains: () => Promise.resolve(true), onRemoved: event() },
  });
  await import('../tools/m1010/broker');
  const select = (globalThis as unknown as { __M1010_RESEARCH_SELECT__: (tabId: number) => Promise<unknown> }).__M1010_RESEARCH_SELECT__;

  await expect(select(11)).rejects.toThrow('Tabs cannot be edited right now');
  expect(remove).toHaveBeenCalledExactlyOnceWith(22);
  const deliver = messages.addListener.mock.calls[0]![0] as (message: unknown, sender: unknown, respond: () => void) => boolean;
  expect(deliver({ type: 'acquire.info', navigationType: 'navigate' }, { id: 'extension', url: `${origin}/acquire.html`, origin,
    frameId: 0, documentId: 'player', tab: { id: 22 } }, vi.fn())).toBe(false);
});
