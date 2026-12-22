import { spawnSync } from 'node:child_process';
import { existsSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { afterEach, beforeEach, describe, expect, it } from 'vitest';

// The research tools drive a real Chrome, so each one runs here in its own process
// with only its direct imports replaced.
const repo = fileURLToPath(new URL('../', import.meta.url));
const tool = (name: string) => new URL(`../tools/${name}`, import.meta.url).href;
const dataModule = (source: string) => `data:text/javascript,${encodeURIComponent(source)}`;

let folder = '';
beforeEach(() => { folder = mkdtempSync(join(tmpdir(), 'aethervsr-tool-test-')); });
afterEach(() => { rmSync(folder, { recursive: true, force: true }); });

/** Runs node with `stubs` standing in for modules imported directly by `parent`. */
function node(parent: string, stubs: Record<string, string>, args: string[], env: Record<string, string> = {}) {
  const urls = Object.fromEntries(Object.entries(stubs).map(([name, source]) => [name, dataModule(source)]));
  const hooks = dataModule(`
    import { registerHooks } from 'node:module';
    const stubs = ${JSON.stringify(urls)};
    registerHooks({ resolve(specifier, context, next) {
      return context.parentURL === ${JSON.stringify(tool(parent))} && Object.hasOwn(stubs, specifier)
        ? { url: stubs[specifier], shortCircuit: true } : next(specifier, context);
    } });
  `);
  return spawnSync(process.execPath, ['--import', hooks, ...args], {
    cwd: repo, encoding: 'utf8', timeout: 60000,
    env: { ...process.env, TMP: folder, TEMP: folder, TMPDIR: folder, ...env },
  });
}

const script = (source: string) => ['--input-type=module', '-e', source];

describe('native Chrome sessions', () => {
  const playwright = {
    '../.cache/m9/node_modules/playwright/index.mjs': `
      export const chromium = { connectOverCDP: async () => ({ contexts: () => [{}], close: async () => {} }) };`,
  };
  const lockedProfile = {
    'node:fs': `
      export const { mkdirSync, mkdtempSync } = process.getBuiltinModule('node:fs');
      export const rmSync = () => { throw new Error('EBUSY: profile locked'); };`,
    'node:fs/promises': `export const rm = async () => { throw new Error('EBUSY: profile locked'); };`,
  };
  const runningChrome = {
    'node:child_process': `
      const { spawn: start } = process.getBuiltinModule('node:child_process');
      export const spawn = (file, args, options) => start(process.execPath,
        ['-e', 'console.error("DevTools listening on ws://127.0.0.1/x"); setInterval(() => {}, 1000)'], options);`,
  };
  // Node rejects Chrome's switches, so this is a browser that exits during launch.
  const failingChrome = { M9_CHROME_EXECUTABLE_PATH: process.execPath };
  const launch = (options: string) => script(`
    import { openNativeChrome } from ${JSON.stringify(tool('m9-browser.mjs'))};
    try { const native = await openNativeChrome([], ${options}); await native.close(); console.log('closed'); }
    catch (error) { console.log(error.message); }`);

  it('keeps the launch error when the profile cannot be removed', () => {
    const result = node('m9-browser.mjs', { ...playwright, ...lockedProfile }, launch('{}'), failingChrome);
    expect(result.stdout.trim()).toMatch(/^Native Chrome exited: \d+$/);
    expect(result.stderr).toContain(folder);
  });

  it('closes when the profile cannot be removed, so the caller can still write its report', () => {
    const result = node('m9-browser.mjs', { ...playwright, ...lockedProfile, ...runningChrome }, launch('{}'),
      failingChrome);
    expect(result.stdout.trim()).toBe('closed');
    expect(result.stderr).toContain(folder);
  });

  it('removes a temporary profile and keeps a persistent one', () => {
    const persistent = join(folder, 'persistent');
    mkdirSync(persistent);
    writeFileSync(join(persistent, 'consent'), 'granted');
    const stubs = { ...playwright, ...runningChrome };
    for (const chrome of [stubs, playwright]) {
      node('m9-browser.mjs', chrome, launch('{}'), failingChrome);
      node('m9-browser.mjs', chrome, launch(JSON.stringify({ profileDirectory: persistent })), failingChrome);
    }
    expect(readdirSync(folder)).toEqual(['persistent']);
    expect(readFileSync(join(persistent, 'consent'), 'utf8')).toBe('granted');
  });
});

describe('research command exit status', () => {
  const final = (verdict: string) => node('m105-final.mjs', {
    './m10-performance.mjs': `
      export const parseCases = () => {}, summarizeCapture = () => {};
      export const runPerformance = async () => ({ results: [
        { case: { id: 'one' }, completion: 'VALID', diagnostics: { verdict: 'PASS' } },
        { case: { id: 'two' }, completion: 'VALID', diagnostics: { verdict: '${verdict}' } }] });`,
  }, ['tools/m105-final.mjs', 'cases.json', 'prefix']);

  it('fails the final acceptance when one trial misses its gates', () => {
    expect(final('PASS').status).toBe(0);
    const failed = final('FAIL');
    expect(JSON.parse(failed.stdout)).toHaveLength(2);
    expect(failed.status).toBe(1);
  });

  const accounting = (prefix: string, stimuli: string) => node('m105-accounting.mjs', {
    './m10-fixtures.mjs': `
      export const sha256 = () => 'hash';
      export const startFixtures = async () => ({ evidence: {}, url: 'http://fixture/', close: async () => {} });`,
    './m10-performance.mjs': `
      export const installVideoObserver = () => {}, installRuntimeRecorder = () => {}, validateCapture = () => {};
      export const summarizeCapture = () => ({}), distribution = () => null, counterDelta = () => null;`,
    './m9-browser.mjs': `
      let launches = 0;
      export async function openNativeChrome() {
        const stimuli = launches++ ? ${stimuli} : [];
        const raw = { runtime: { frames: [] }, video: { opening: {}, closing: {}, rows: [] },
          scheduling: { overflow: false, started: 0, ended: 12000, opening: {}, closing: {}, raf: [], tasks: [], stimuli } };
        const page = { on() {}, async addInitScript() {}, async goto() {}, async bringToFront() {}, async waitForFunction() {},
          async evaluate(run) {
            const source = String(run);
            if (source.includes('screen.width')) return { width: 1512, height: 982, dpr: 2, x: 40, y: 40 };
            if (source.includes('innerWidth')) return { width: 1200, height: 760 };
            if (source.includes('video.rows')) return raw;
          } };
        const send = async () => ({ windowId: 1, bounds: { left: 40, top: 40, width: 1200, height: 760 } });
        return { context: { newPage: async () => page, newCDPSession: async () => ({ send, detach: async () => {} }) },
          close: async () => {} };
      }`,
  }, ['tools/m105-accounting.mjs', join(folder, prefix)]);

  it('fails the counter probe when a capture is not valid', () => {
    const stalls = [[3000, 50], [6000, 100], [9000, 200]]
      .map(([at, ms]) => ({ requestedAtMs: at, requestedMs: ms, at, ended: at! + ms! }));
    expect(accounting('valid', JSON.stringify(stalls)).status).toBe(0);
    const failed = accounting('missing', '[]');
    const report = JSON.parse(readFileSync(join(folder, 'missing.json'), 'utf8')) as { results: { verdict: string }[] };
    expect(report.results.map((row) => row.verdict)).toEqual(['VALID', 'UNVERIFIED']);
    expect(failed.status).toBe(1);
  });
});

describe('interrupted journeys', () => {
  it('records the running journey as unverified and starts no other', () => {
    const harness = ['tools/m10-journeys.mjs', 'tools/m10-browser.mjs', 'tools/m10-fixtures.mjs',
      'tools/m10-fixtures/index.html', 'tools/m9-browser.mjs'];
    mkdirSync(join(folder, 'tools/m10-fixtures'), { recursive: true });
    for (const name of harness) writeFileSync(join(folder, name), '');
    const output = join(folder, 'journeys.json');
    const result = node('m10-journeys.mjs', {
      './m10-fixtures.mjs': `
        export { CASES } from ${JSON.stringify(tool('m10-fixtures.mjs'))};
        export const ROOT = ${JSON.stringify(folder)}, sha256 = () => 'a'.repeat(64);
        export const startFixtures = async () => ({ evidence: {}, url: 'http://fixture/', requests: [], close: async () => {} });`,
      './m10-browser.mjs': `
        export * from ${JSON.stringify(tool('m10-browser.mjs'))};
        export const verifyBuild = () => ({ provenanceSha256: 'build', provenance: {} });
        export async function openExtension() {
          // Playwright rejects the pending navigation once the interrupt closes the browser.
          let disconnect;
          const page = { on() {}, isClosed: () => true, goto: () => new Promise((_, reject) => {
            disconnect = () => reject(new Error('Target page, context or browser has been closed'));
            setImmediate(() => process.emit('SIGINT'));
          }) };
          let opened;
          // Chrome takes a while to exit, so the journey sees the rejection before the process ends.
          const close = async () => { disconnect?.(); for (let turn = 0; turn < 20; turn++) await new Promise(setImmediate); };
          return { extensionId: 'x', close,
            context: { setDefaultTimeout() {}, setDefaultNavigationTimeout() {}, off() {},
              on: (_, listener) => { opened = listener; }, newPage: async () => { opened(page); return page; } } };
        }`,
    }, ['tools/m10-journeys.mjs', output]);
    expect(existsSync(output), result.stderr).toBe(true);
    const report = JSON.parse(readFileSync(output, 'utf8')) as {
      verdict: string; completion: string; journeys: { verdict: string; error: string }[];
    };
    expect(report.journeys).toEqual([expect.objectContaining({ verdict: 'UNVERIFIED', error: 'Interrupted: signal' })]);
    expect(report).toMatchObject({ verdict: 'UNVERIFIED', completion: 'INTERRUPTED' });
    expect(result.status).not.toBe(0);
  });
});

describe('transition selection', () => {
  it.each([
    ["{ only: ['scroll-one', 'scrol-228'] }", 'Unknown transition: scrol-228'],
    ['{ only: [] }', 'No transition selected'],
    ['{ repeats: 0 }', 'repeats must be a positive integer'],
    ["{ only: ['scroll-one'], repeats: 1 }", 'browser needed'],
  ])('checks %s before any browser work', (options, message) => {
    const result = node('m107-presentation.mjs', {
      './m10-browser.mjs': `
        export const openExtension = () => {}, until = () => {};
        export const verifyBuild = () => { throw new Error('browser needed'); };`,
      './m10-fixtures.mjs': `export const ROOT = ${JSON.stringify(folder)}, sha256 = () => 'hash';`,
    }, script(`
      import { runTransitions } from ${JSON.stringify(tool('m107-presentation.mjs'))};
      const prefix = ${JSON.stringify(join(folder, '.cache/m107/run'))};
      await runTransitions(prefix, ${options}).then(() => console.log('ran'), error => console.log(error.message));`));
    expect(result.stdout.trim(), result.stderr).toBe(message);
  });
});
