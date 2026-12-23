import type * as Crypto from 'node:crypto';
import { existsSync, mkdirSync, mkdtempSync, rmSync } from 'node:fs';
import type * as Fs from 'node:fs';
import { join, resolve } from 'node:path';
import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import type { Mock } from 'vitest';

interface Report { verdict: string; errors: string[] }
interface ParityTool { run: (options: { testBuild: boolean; forceCopy: boolean; out: string }) => Promise<Report> }
interface Resource { close(): Promise<void>; [key: string]: unknown }

const sourceSha = '8d81acbe164da1d62b7d0d02a3cc66915c96e8aa90d45cac34d818fc33df1d4a';
const openExtension = vi.hoisted(() => vi.fn<() => Promise<Resource>>());

// The 720p clip is a local, untracked asset, so only its bytes are faked.
vi.mock('node:fs', async original => {
  const fs = await original<typeof Fs>();
  const read = (path: string, ...rest: []): unknown =>
    String(path).endsWith('720p60.mp4') ? 'clip' : fs.readFileSync(path, ...rest);
  return { ...fs, readFileSync: read };
});
vi.mock('node:crypto', async original => {
  const crypto = await original<typeof Crypto>();
  const create = (algorithm: string): unknown => ({
    update: (bytes: string | Buffer) => ({
      digest: () => bytes === 'clip' ? sourceSha : crypto.createHash(algorithm).update(bytes).digest('hex'),
    }),
  });
  return { ...crypto, createHash: create };
});
vi.mock('../tools/m10-browser.mjs', () => ({
  verifyBuild: () => ({ commit: 'same' }),
  bounded: (operation: Promise<unknown>) => operation,
  until: vi.fn(),
  openExtension,
}));
vi.mock('../tools/m10-performance.mjs', () => ({
  harnessServer: () => Promise.resolve({ origin: 'http://localhost', owned: true, pins: {}, close: () => Promise.resolve() }),
}));
vi.mock('../tools/m10-fixtures.mjs', () => ({
  startFixtures: () => Promise.resolve({ url: 'http://localhost', evidence: { sha256: sourceSha }, close: () => Promise.resolve() }),
}));

let parent: string;
let interrupt: () => void;
let exit: Mock<() => void>;

beforeEach(() => {
  mkdirSync('.cache/m1010', { recursive: true });
  parent = mkdtempSync(resolve('.cache/m1010/parity-teardown-'));
  exit = vi.fn();
  vi.spyOn(process, 'exit').mockImplementation(exit as unknown as typeof process.exit);
  vi.spyOn(console, 'log').mockImplementation(() => {});
  const once = process.once.bind(process);
  vi.spyOn(process, 'once').mockImplementation(((event: string, listener: () => void) => {
    if (event === 'SIGINT') { interrupt = listener; return process; }
    return event === 'SIGTERM' ? process : once(event as 'exit', listener);
  }) as typeof process.once);
});
afterEach(() => {
  vi.restoreAllMocks();
  rmSync(parent, { recursive: true, force: true });
});

/** Lets every already-runnable continuation run. */
const turn = (): Promise<void> => new Promise(done => { setImmediate(done); });

const start = async (): Promise<{ running: Promise<Report>; result: string }> => {
  // The tool ships no type declarations, so a literal import would not compile.
  const path = '../tools/m10-output-parity.mjs';
  const { run } = await import(path) as ParityTool;
  const out = join(parent, 'run');
  return { running: run({ testBuild: false, forceCopy: false, out }), result: join(out, 'result.json') };
};

it('resolves an interrupted run only after its evidence is written', async () => {
  let failPage: (error: Error) => void = () => {};
  const page = new Promise<never>((_, reject) => { failPage = reject; });
  const newPage = vi.fn(() => page);
  let closed = (): void => {};
  const closing = new Promise<void>(done => { closed = done; });
  openExtension.mockResolvedValue({ context: { newPage }, close: () => closing });
  const { running, result } = await start();
  await vi.waitFor(() => { expect(newPage).toHaveBeenCalled(); });

  interrupt();
  failPage(new Error('Browser closing'));
  let resolved = false;
  void running.then(() => { resolved = true; });
  await turn();
  expect(resolved).toBe(false);
  closed();

  await expect(running).resolves.toMatchObject({ verdict: 'FAIL' });
  expect(existsSync(result)).toBe(true);
});

it('closes a browser that was still launching before an interrupt exits', async () => {
  let launched: (resource: Resource) => void = () => {};
  openExtension.mockReturnValue(new Promise<Resource>(done => { launched = done; }));
  const close = vi.fn(() => Promise.resolve());
  const { running } = await start();
  await vi.waitFor(() => { expect(openExtension).toHaveBeenCalled(); });

  interrupt();
  await turn();
  expect(exit).not.toHaveBeenCalled();
  launched({ close });

  await running;
  expect(close).toHaveBeenCalledOnce();
  await vi.waitFor(() => { expect(exit).toHaveBeenCalledWith(1); });
});
