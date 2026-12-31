import { describe, expect, it } from 'vitest';
import { execFileSync } from 'node:child_process';

function check(name: string, source: string) {
  const result = execFileSync(process.execPath, ['--input-type=module', '-e', `
    import assert from 'node:assert/strict';
    import fs, { rmSync, writeFileSync } from 'node:fs';
    import { createHash } from 'node:crypto';
    import { syncBuiltinESMExports } from 'node:module';
    import { relative, resolve } from 'node:path';
    import { openCheckpoint } from './tools/m1010/checkpoint.mjs';
    const directory = '.cache/m1010/${name}-' + process.pid;
    const pin = { studyVersion: 'test', sourceCommit: 'a'.repeat(40), browserExecutableSha256: 'b'.repeat(64) };
    const evidence = (path, bytes) => ({ path, bytes: bytes.length, sha256: createHash('sha256').update(bytes).digest('hex') });
    try {
      const study = openCheckpoint(directory, pin);
      ${source}
    } finally { rmSync(directory, { recursive: true, force: true }); }
    console.log('checked');
  `], { cwd: new URL('../', import.meta.url), encoding: 'utf8', timeout: 60000 });
  expect(result.trim()).toBe('checked');
}

describe('M10.10 checkpoint publication', () => {
  it('records the failure, and still resumes, when a result carries a bad raw reference', () => check('bad-reference', `
    const reference = evidence('frame.rgba', Buffer.from([1, 2, 3, 255]));
    writeFileSync(directory + '/frame.rgba', Buffer.from([9, 9, 9, 255]));
    study.begin('R1');
    assert.throws(() => study.complete('R1', { pixels: reference }), /raw artifact changed/);
    // This is what study.mjs does in its catch block.
    study.complete('R1', { outcome: 'UNRESOLVED' });
    assert.deepEqual(openCheckpoint(directory, pin).read('R1'), { outcome: 'UNRESOLVED' });
  `));

  it('resumes after the disk fills while an artifact is being written', () => check('partial-write', `
    study.begin('R1');
    const write = fs.writeFileSync;
    fs.writeFileSync = (path, value, options) => {
      write(path, String(value).slice(0, 20), options);
      throw Object.assign(new Error('no space left on device'), { code: 'ENOSPC' });
    };
    syncBuiltinESMExports();
    assert.throws(() => study.complete('R1', { outcome: 'SUPPORTED' }), { code: 'ENOSPC' });
    fs.writeFileSync = write;
    syncBuiltinESMExports();
    const resumed = openCheckpoint(directory, pin);
    assert.equal(resumed.has('R1'), false);
    resumed.begin('R1');
    resumed.complete('R1', { outcome: 'SUPPORTED' });
    assert(openCheckpoint(directory, pin).has('R1'));
  `));

  it('rejects an experiment ID that would name the checkpoint file before starting it', () => check('reserved-id', `
    for (const id of ['state', 'State']) assert.throws(() => study.begin(id), /Invalid experiment ID/);
    assert.equal(openCheckpoint(directory, pin).snapshot().activeExperimentId, null);
  `));

  it('never overwrites an artifact that appears while an experiment is running', () => check('no-overwrite', `
    study.begin('R1');
    writeFileSync(directory + '/R1.json', 'retained');
    assert.throws(() => study.complete('R1', { outcome: 'SUPPORTED' }));
    assert.equal(fs.readFileSync(directory + '/R1.json', 'utf8'), 'retained');
    assert.equal(study.has('R1'), false);
  `));

  it('verifies repository-relative references written with native separators', () => check('native-separators', `
    const bytes = Buffer.from([1, 2, 3, 255]), path = resolve(directory, 'frame.rgba');
    writeFileSync(path, bytes);
    study.begin('R1');
    study.complete('R1', { pixels: evidence(relative(process.cwd(), path), bytes) });
    assert(openCheckpoint(directory, pin).has('R1'));
  `));
});
