import { runInNewContext } from 'node:vm';
import { build } from 'esbuild';
import { beforeAll, describe, expect, it, vi } from 'vitest';
import { deferred } from '../src/bench/deferred.js';

const ID = 'a'.repeat(32);
const ORIGIN = `chrome-extension://${ID}`;
type Listener = (message: unknown, sender: unknown, respond: (value: unknown) => void) => boolean;

let code: string;
beforeAll(async () => {
  const bundle = await build({ entryPoints: ['tools/m1010/worker.ts'], bundle: true, write: false, format: 'iife', logLevel: 'silent' });
  code = bundle.outputFiles[0]!.text;
});

function browser() {
  let listeners: Listener[] = [];
  let selected = { id: 11, windowId: 1 };
  const event = () => ({ addListener: () => {} });
  const create = vi.fn((options: { url: string }) => Promise.resolve({ id: 22, url: options.url }));
  const activate = vi.fn<(id: number, properties: object) => Promise<object>>((id) => Promise.resolve({ id, windowId: id * 10 }));
  const focus = vi.fn<(id: number, properties: object) => Promise<object>>((id) => Promise.resolve({ id }));
  const chrome = {
    runtime: { id: ID, getURL: (path: string) => `${ORIGIN}/${path}`, onConnect: event(),
      onMessage: { addListener: (listener: Listener) => { listeners.push(listener); } } },
    tabs: { query: () => Promise.resolve([selected]), create, update: activate, onUpdated: event(), onRemoved: event() },
    windows: { create, update: focus },
    permissions: { onRemoved: event() }, storage: { session: {} },
  };
  const start = () => { listeners = []; runInNewContext(code, { chrome, URL }); };
  const send = (message: object, url: string) => {
    const { promise, resolve } = deferred<unknown>();
    const kept = listeners.map((listener) => listener(message, { id: ID, url }, resolve)).includes(true);
    if (!kept) resolve('no answer');
    return promise;
  };
  start();
  return {
    activate, focus, restart: start,
    select: (id: number) => { selected = { id, windowId: 1 }; },
    open: async (surface: 'tab' | 'window') => {
      await send({ type: 'research.open', surface }, `${ORIGIN}/launcher.html`);
      return create.mock.lastCall![0].url;
    },
    back: (player: string) => send({ type: 'research.return' }, player),
  };
}

describe('research player return', () => {
  it('returns to the source tab after the service worker restarts', async () => {
    const page = browser();
    const player = await page.open('tab');
    page.restart();
    expect(await page.back(player)).toEqual({ ok: true });
    expect(page.activate).toHaveBeenCalledExactlyOnceWith(11, { active: true });
  });

  it('returns each player to its own source tab', async () => {
    const page = browser();
    const first = await page.open('tab');
    page.select(12);
    const second = await page.open('tab');
    await page.back(first);
    await page.back(second);
    expect(page.activate.mock.calls.map(([id]) => id)).toEqual([11, 12]);
  });

  it('raises the window that holds the source tab', async () => {
    const page = browser();
    expect(await page.back(await page.open('window'))).toEqual({ ok: true });
    expect(page.focus).toHaveBeenCalledExactlyOnceWith(110, { focused: true });
  });

  it('reports a player that was opened without a source tab', async () => {
    const page = browser();
    expect(await page.back(`${ORIGIN}/player.html?mode=neural`)).toEqual({ ok: false, error: 'No selected source tab' });
    expect(page.activate).not.toHaveBeenCalled();
  });
});
