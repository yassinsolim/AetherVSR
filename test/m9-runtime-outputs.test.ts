import { spawnSync } from 'node:child_process';
import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { gunzipSync } from 'node:zlib';
import { build } from 'esbuild';
import { afterEach, beforeAll, beforeEach, describe, expect, it } from 'vitest';

// The runner needs macOS, Playwright and a GPU; only those boundaries are replaced. Its file handling is real.
const BROWSER = `
  const measured = { samples: [{ ms: 1 }], frames: [[0, 0, 0, 2]], events: [], errors: [],
    stats: { meanSourceFps: 30, meanRenderFps: 30, framesSkipped: 0, quality: { droppedVideoFrames: 0 } },
    environment: { focus: true, visibility: 'visible' } };
  export const chromium = { async launch() {
    console.log('LAUNCHED');
    return { version: () => 'stub', async close() {}, async newPage() { return { on() {}, async goto() {}, async bringToFront() {},
      async evaluate() { return { startup: {}, measured }; }, async screenshot() {}, async close() {} }; } };
  } };`;
const COMMANDS = `
  export function execFileSync(command, args) {
    if (command === 'system_profiler') return JSON.stringify({ SPHardwareDataType: [], SPDisplaysDataType: [] });
    if (command === 'git' && args[0] === 'ls-files') return args.includes('--others') ? '' : 'tools/m9-runtime.mjs';
    return 'stub';
  }`;

let runner = '', directory = '';
beforeAll(async () => {
  const result = await build({ entryPoints: ['tools/m9-runtime.mjs'], bundle: true, write: false, format: 'esm', platform: 'node',
    external: ['/src/bench/runtime-bench.ts'], plugins: [{ name: 'boundaries', setup(builder) {
      builder.onResolve({ filter: /playwright\/index\.mjs$/ }, () => ({ path: 'browser', namespace: 'stub' }));
      builder.onResolve({ filter: /^node:child_process$/ }, () => ({ path: 'commands', namespace: 'stub' }));
      builder.onLoad({ filter: /.*/, namespace: 'stub' }, ({ path }) => ({ contents: path === 'browser' ? BROWSER : COMMANDS }));
    } }] });
  runner = result.outputFiles[0]!.text;
});
beforeEach(() => { directory = mkdtempSync(join(tmpdir(), 'm9-runtime-')); });
afterEach(() => { rmSync(directory, { recursive: true, force: true }); });

const output = (name: string) => join(directory, `run-${name}.json.gz`);
function measure(names: string[]) {
  const cases = join(directory, 'cases.json'), script = join(directory, 'runner.mjs');
  writeFileSync(script, runner);
  writeFileSync(cases, JSON.stringify(names.map(name => ({ name, clip: '/models/aethersr-c16d2.json', durationMs: 1 }))));
  return spawnSync(process.execPath, [script, cases, join(directory, 'run')], { encoding: 'utf8' });
}

describe('M9 runtime runner outputs', () => {
  it('refuses an existing later output before measuring anything', () => {
    writeFileSync(output('second'), 'earlier evidence');
    const run = measure(['first', 'second']);
    expect(run.status).not.toBe(0);
    expect(run.stderr).toContain(`Refusing to overwrite ${output('second')}`);
    expect(run.stdout).not.toContain('LAUNCHED');
    expect(existsSync(output('first'))).toBe(false);
    expect(readFileSync(output('second'), 'utf8')).toBe('earlier evidence');
  });

  it('refuses two cases with one output before measuring anything', () => {
    const run = measure(['same', 'same']);
    expect(run.status).not.toBe(0);
    expect(run.stderr).toContain(`Refusing to overwrite ${output('same')}`);
    expect(run.stdout).not.toContain('LAUNCHED');
    expect(existsSync(output('same'))).toBe(false);
  });

  it('writes every distinct case', () => {
    const run = measure(['first', 'second']);
    expect(run.stderr).toBe('');
    expect(run.status).toBe(0);
    for (const name of ['first', 'second']) {
      const artifact = JSON.parse(gunzipSync(readFileSync(output(name))).toString()) as { config: { name: string }; valid: boolean };
      expect(artifact).toMatchObject({ config: { name }, valid: true });
    }
  });
});
