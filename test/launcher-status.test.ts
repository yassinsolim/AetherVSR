import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

class Control extends EventTarget { textContent = ''; }

let controls: Record<string, Control>;
const sendMessage = vi.fn<(message: unknown) => Promise<unknown>>();
const settle = async () => { for (let turn = 0; turn < 10; turn++) await Promise.resolve(); };
// Rejects only through a supplied handler, so a missing one is a failed assertion rather than a process-level rejection.
const failing = (message: string) => ({ then: (_resolve: unknown, reject?: (error: Error) => void) => { reject?.(new Error(message)); } }) as unknown as Promise<unknown>;

beforeEach(async () => {
  vi.resetModules(); sendMessage.mockReset();
  controls = Object.fromEntries(['tab', 'window', 'acquire', 'status'].map(id => [id, new Control()]));
  vi.stubGlobal('document', { getElementById: (id: string) => controls[id] ?? null });
  vi.stubGlobal('chrome', { runtime: { sendMessage } });
  // @ts-expect-error The launcher is a classic page script without exports.
  await import('../tools/m1010/launcher');
});
afterEach(() => { vi.unstubAllGlobals(); });

describe('research launcher status', () => {
  it.each(['acquire', 'tab', 'window'])('replaces the previous status when the %s request fails', async id => {
    sendMessage.mockResolvedValueOnce({ ok: true });
    controls[id]!.dispatchEvent(new Event('click'));
    await settle();
    expect(controls['status']!.textContent).toBe('{"ok":true}');
    sendMessage.mockReturnValueOnce(failing('Receiving end does not exist'));
    controls[id]!.dispatchEvent(new Event('click'));
    await settle();
    expect(controls['status']!.textContent).toBe('Error: Receiving end does not exist');
  });
});
