import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

type Snapshot = { info: { permission: string } | null; events: { type: string; value: unknown }[] };
type Acquire = { refresh(): Promise<unknown>; snapshot(): Snapshot };
type Permissions = { origins?: string[]; permissions?: string[] };

class Control extends EventTarget {
  textContent = ''; disabled = false; muted = false;
  pause() {}
  load() {}
  removeAttribute() {}
  requestVideoFrameCallback() { return 1; }
  cancelVideoFrameCallback() {}
}

const selection = (host: string) => ({
  source: { ownerId: 'video', generation: 1, url: `https://${host}/clip.mp4`, protected: false, sourceClass: 'progressive' },
  selection: null, sourceTabId: 12, playerTabId: 13, playerDocumentId: 'player-doc', permission: `https://${host}/*` });
/** The broker connection, which confirms the binding as soon as the page listens. */
const connect = () => ({
  onMessage: { addListener: (listener: (message: unknown) => void) => {
    queueMicrotask(() => { listener({ type: 'acquire.bound', playerTabId: 13, playerDocumentId: 'player-doc', ownerId: 'video', generation: 1 }); });
  }, removeListener: () => {} },
  onDisconnect: { addListener: () => {}, removeListener: () => {} }, disconnect: () => {} });

let page: EventTarget, controls: Map<string, Control>, acquire: Acquire, host: string;
const request = vi.fn<(permissions: Permissions) => Promise<boolean>>();
const remove = vi.fn<(permissions: Permissions) => Promise<boolean>>();
const settle = async () => { for (let turn = 0; turn < 30; turn++) await Promise.resolve(); };
const click = (id: string) => { controls.get(id)!.dispatchEvent(new Event('click')); };
const evidence = (type: string) => acquire.snapshot().events.filter(event => event.type === type).map(event => event.value);

beforeEach(async () => {
  vi.resetModules();
  request.mockReset(); remove.mockReset();
  page = new EventTarget(); controls = new Map(); host = 'first.example';
  const control = (id: string) => {
    if (!controls.has(id)) controls.set(id, new Control());
    return controls.get(id)!;
  };
  vi.stubGlobal('document', { querySelector: (selector: string) => control(selector.slice(1)), getElementById: control });
  vi.stubGlobal('window', page);
  vi.stubGlobal('chrome', {
    runtime: { id: 'extension', getURL: (path: string) => `chrome-extension://extension/${path}`,
      sendMessage: vi.fn(() => Promise.resolve({ ok: true, value: selection(host) })), connect,
      onMessage: { addListener: vi.fn(), removeListener: vi.fn() } },
    permissions: { request, remove } });
  await import('../tools/m1010/acquire');
  acquire = (globalThis as unknown as { m1010Acquire: Acquire }).m1010Acquire;
  await settle();
});
afterEach(async () => {
  page.dispatchEvent(new Event('pagehide'));
  await settle();
  vi.unstubAllGlobals();
  Reflect.deleteProperty(globalThis, 'm1010Acquire');
});

describe('acquisition permission evidence', () => {
  it('names the origin that was requested, not the one selected when the prompt closes', async () => {
    let grant!: (granted: boolean) => void;
    request.mockReturnValue(new Promise(resolve => { grant = resolve; }));
    click('origin');
    host = 'second.example';
    await acquire.refresh();
    expect(acquire.snapshot().info?.permission).toBe('https://second.example/*');
    grant(true);
    await settle();
    expect(request).toHaveBeenCalledWith({ origins: ['https://first.example/*'] });
    expect(evidence('origin-permission')).toEqual([{ pattern: 'https://first.example/*', granted: true }]);
  });

  it('records a failed origin revocation instead of losing it', async () => {
    // A bare thenable that rejects only through its handler: without one the failure would be an unhandled rejection.
    remove.mockReturnValue({ then: (_resolve: unknown, reject?: (error: Error) => void) => { reject?.(new Error('Required permission')); } } as unknown as Promise<boolean>);
    click('revoke-origin');
    await settle();
    expect(remove).toHaveBeenCalledWith({ origins: ['https://first.example/*'] });
    expect(evidence('permission-error')).toEqual(['Error: Required permission']);
    expect(evidence('origin-revoked')).toEqual([]);
  });
});
