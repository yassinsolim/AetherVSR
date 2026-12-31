import { EventEmitter } from 'node:events';
import { existsSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { afterEach, beforeEach, expect, it, vi } from 'vitest';

class Child extends EventEmitter {
  exitCode: number | null = null;
  signalCode: string | null = null;
  kill = vi.fn((signal: string) => {
    this.signalCode = signal;
    queueMicrotask(() => this.emit('exit', null, signal));
    return true;
  });
}
interface App { process(): Child; close(): Promise<void> }
// The tool ships no type declarations, so a literal import would not compile.
const path = '../tools/m13/qualify.mjs';
const { closeCapture } = await import(path) as {
  closeCapture: (app: App | undefined, profile: string, milliseconds?: number) => Promise<string>;
};

let profile: string;
beforeEach(() => {
  profile = mkdtempSync(join(tmpdir(), 'metal-qualify-'));
  writeFileSync(join(profile, 'Preferences'), '{}');
});
afterEach(() => { rmSync(profile, { recursive: true, force: true }); });

it('kills an Electron capture that never closes and removes its profile', async () => {
  const child = new Child();
  const outcome = await closeCapture({ process: () => child, close: () => new Promise(() => {}) }, profile, 20);
  expect(child.kill).toHaveBeenCalledWith('SIGKILL');
  expect(outcome).toMatch(/^app close failed: .*no exit within 20 ms/);
  expect(existsSync(profile)).toBe(false);
});

it('does not signal a capture that closed by itself', async () => {
  const child = new Child();
  await expect(closeCapture({ process: () => child, close: () => Promise.resolve() }, profile)).resolves.toBe('app closed');
  expect(child.kill).not.toHaveBeenCalled();
  expect(existsSync(profile)).toBe(false);
});

it('removes the profile when the launch itself failed', async () => {
  await expect(closeCapture(undefined, profile)).resolves.toBe('no app launched');
  expect(existsSync(profile)).toBe(false);
});
