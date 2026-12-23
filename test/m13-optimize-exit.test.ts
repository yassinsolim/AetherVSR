import { execFileSync } from 'node:child_process';
import { it } from 'vitest';

const run = (source: string): void => {
  execFileSync(process.execPath, ['--input-type=module', '-e', `
    import assert from 'node:assert/strict';
    import * as optimize from './tools/m13/optimize.mjs';
    import { analyze } from './tools/m13/playback.mjs';
    ${source}
  `], { cwd: new URL('../', import.meta.url), encoding: 'utf8' });
};

it('exits nonzero after a failed sweep or a rejected backend', () => { run(`
  assert.equal(optimize.runExitCode({ outcome: 'FAIL' }), 1);
  assert.equal(optimize.runExitCode({ outcome: 'PASS', verdict: 'METAL REALTIME BACKEND NOT QUALIFIED' }), 1);
  assert.equal(optimize.runExitCode({ outcome: 'PASS' }), 0);
  for (const verdict of ['QUALIFIED', 'PARTIAL']) assert.equal(optimize.runExitCode({ verdict: 'METAL REALTIME BACKEND ' + verdict }), 0);
`); });

it('replays a failure whose native output cannot be parsed as the unsafe failure that was recorded', () => { run(`
  const { replayClassification } = optimize, failed = { exitCode: 1, expired: false, signal: null };
  const unsafe = { outcome: 'FAIL', unsafe: true };
  assert.deepEqual(replayClassification(failed, '{"outcome":', ''), unsafe);
  assert.deepEqual(replayClassification(failed, '{"outcome":"FAIL","error":"mismatch"}', '{"phase":'), unsafe);
  assert.deepEqual(replayClassification(failed, '{"outcome":"FAIL","error":"mismatch"}', null), { outcome: 'FAIL', unsafe: false });
  const deferred = JSON.stringify({ outcome: 'NOT_STARTED', began: false, thermalState: 1 });
  assert.deepEqual(replayClassification(failed, deferred, '{"phase":"preflight","thermalState":1}\\n'), { outcome: 'NOT_STARTED', unsafe: false });
  assert.deepEqual(replayClassification(failed, deferred, '{"phase":"preflight","thermalState":2}\\n'), unsafe);
  assert.throws(() => replayClassification({ exitCode: 0, expired: false, signal: null }, null, null), /requires successful inspection/);
`); });

it('reports unmeasured playback age drift as null, not zero', () => { run(`
  const rows = [{ kind: 'measurement-start', host: 15 }, { kind: 'measurement-end', host: 75 }];
  const report = analyze(rows, { outcome: 'FAIL', cleanup: {} }, 60, 60, 'neural');
  assert.equal(report.outcome, 'FAIL');
  assert.equal(report.first20Age.p50, null);
  assert.equal(report.ageMedianDriftMS, null);
`); });
