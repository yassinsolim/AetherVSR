import { execFileSync } from 'node:child_process';
import { it } from 'vitest';

const run = (source: string): void => {
  execFileSync(process.execPath, ['--input-type=module', '-e', `
    import assert from 'node:assert/strict';
    import { summarizeCosts } from './tools/m107-performance.mjs';
    import { summarizeCase } from './tools/m108-architecture.mjs';
    ${source}
  `], { cwd: new URL('../', import.meta.url), encoding: 'utf8' });
};

it('reports a missing or reset cost counter as null, not as a zero or partial rate', () => { run(`
  const reading = at => ({ at, callbacks: at / 10, presented: at / 10, gaps: 0, quality: { total: at / 10, dropped: 0 } });
  const runtime = frames => ({ session: { framesPresented: frames, framesRendered: frames, gpu: {} }, controller: {}, actualTier: 'neural' });
  const status = (refreshCalls, discoveryMs) => ({ details: {
    attachment: { infrastructure: { refreshCalls, geometryTotalMs: refreshCalls } }, infrastructure: { discoveryMs, geometryMs: discoveryMs } } });
  const summary = (opening, closing) => summarizeCosts({
    native: { opening: reading(0), closing: reading(2000), rows: [], raf: [], mode: 'native' },
    cost: { opening: { runtime: runtime(0), status: opening, attempts: 0 }, closing: { runtime: runtime(120), status: closing, attempts: 120 },
      frames: [], geometry: [], guard: [], visibility: [], states: [], mutation: null } });
  const measured = summary(status(10, 4), status(30, 8));
  assert.equal(measured.refreshCallsPerSecond, 10);
  assert.equal(measured.infrastructureMsPerSecond, 14);
  const reset = summary(status(10, 4), status(5, 8));
  assert.equal(reset.refreshCallsPerSecond, null);
  assert.equal(reset.infrastructureMsPerSecond, null);
  const missing = summary(status(10, undefined), status(30, undefined));
  assert.equal(missing.refreshCallsPerSecond, 10);
  assert.equal(missing.infrastructureMsPerSecond, null);
`); });

it('does not call a case correct when no action was exercised', () => { run(`
  const row = { at: 100, reason: 'render', boundary: true, stale: false, visible: true, tetherError: 0, semantic: [],
    focused: true, visibility: 'visible', expected: { visible: true } };
  assert.equal(summarizeCase({ overflow: false, rows: [row] }, []).verdict, 'UNVERIFIED_RECOVERY');
`); });
