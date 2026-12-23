import { execFileSync, spawnSync } from 'node:child_process';
import { existsSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { expect, it } from 'vitest';

const ROOT = fileURLToPath(new URL('../', import.meta.url));
const run = (source: string): void => {
  execFileSync(process.execPath, ['--input-type=module', '-e', `
    import assert from 'node:assert/strict';
    import { resolve } from 'node:path';
    import { closeThenSave, insideDirectory } from './tools/m10-performance.mjs';
    ${source}
  `], { cwd: ROOT, encoding: 'utf8' });
};

it('closes later resources and saves the report when an earlier close rejects', () => { run(`
  const events = [], report = { completion: 'CAPTURED' };
  const browser = { close: async () => { events.push('browser'); throw new Error('browser gone'); } };
  const server = { close: async () => { events.push('server'); } };
  await assert.rejects(closeThenSave([browser, undefined, server], report, () => events.push(JSON.stringify(report))), /browser gone/);
  assert.deepEqual(events, ['browser', 'server',
    JSON.stringify({ completion: 'UNVERIFIED', cleanupErrors: ['Error: browser gone'] })]);

  // The run's own error is the one the caller must see, so a cleanup failure is only recorded.
  const failed = { error: 'Error: capture failed' };
  await closeThenSave([browser], failed, () => {});
  assert.deepEqual(failed, { error: 'Error: capture failed', cleanupErrors: ['Error: browser gone'] });
`); });

it('accepts only paths below the evidence directory', () => { run(`
  assert(insideDirectory('.cache', '.cache/run-01'));
  assert(insideDirectory('.cache', '.cache/..run/a'));
  for (const path of ['.cache', '.cache/../escape', '.cache-other/run']) assert(!insideDirectory('.cache', path), path);
  if (process.platform === 'win32') {
    const drive = resolve('.')[0].toUpperCase() === 'Z' ? 'Y' : 'Z';
    assert(!insideDirectory('.cache', drive + ':/run-01'), 'another drive');
  }
`); });

it('rejects a manual study prefix outside its cache before it opens a browser', () => {
  const result = spawnSync(process.execPath, ['tools/m1010/manual.mjs', '.cache/m1010/../m1010-escape'],
    { cwd: ROOT, encoding: 'utf8', input: '' });
  expect(result.status).toBe(1);
  expect(result.stderr).toContain('Use a new output prefix inside .cache/m1010');
  expect(existsSync(new URL('../.cache/m1010-escape.json', import.meta.url))).toBe(false);
});
