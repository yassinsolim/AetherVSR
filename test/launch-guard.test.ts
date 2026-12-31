import { expect, it, vi } from 'vitest';

interface Resource { close(): Promise<void> }
interface Guard {
  launch(create: () => Promise<Resource>, label: string, wait: (pending: Promise<Resource>) => Promise<Resource>): Promise<Resource>;
  settled(): Promise<unknown>;
}
// The tool ships no type declarations, so a literal import would not compile.
const path = '../tools/launch-guard.mjs';
const { launchGuard } = await import(path) as { launchGuard: (stopping: () => boolean) => Guard };

it('returns a launched resource open', async () => {
  const resource = { close: vi.fn(() => Promise.resolve()) };
  const guard = launchGuard(() => false);
  await expect(guard.launch(() => Promise.resolve(resource), 'browser', pending => pending)).resolves.toBe(resource);
  await guard.settled();
  expect(resource.close).not.toHaveBeenCalled();
});

it('stays unsettled until a launch abandoned at its deadline has been closed', async () => {
  let arrive: (resource: Resource) => void = () => {};
  let closed = (): void => {};
  const close = vi.fn(() => new Promise<void>(done => { closed = done; }));
  const guard = launchGuard(() => false);
  await expect(guard.launch(() => new Promise(done => { arrive = done; }), 'browser',
    () => Promise.reject(new Error('deadline')))).rejects.toThrow('deadline');

  let settled = false;
  const waiting = guard.settled().then(() => { settled = true; });
  arrive({ close });
  await vi.waitFor(() => { expect(close).toHaveBeenCalledOnce(); });
  expect(settled).toBe(false);
  closed();
  await waiting;
});

it('settles when a launch fails', async () => {
  const guard = launchGuard(() => true);
  await expect(guard.launch(() => Promise.reject(new Error('no browser')), 'browser', pending => pending)).rejects.toThrow('no browser');
  await guard.settled();
});
