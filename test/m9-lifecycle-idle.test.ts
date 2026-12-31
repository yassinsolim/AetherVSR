import { spawnSync } from 'node:child_process';
import { mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';

/**
 * Runs the real script against a fake process table. Every other subprocess
 * throws, so a scan that finds no conflict stops at the source fingerprint,
 * before any browser is loaded or launched.
 */
function scan(command: string): string[] {
  const directory = mkdtempSync(join(tmpdir(), 'm9-lifecycle-idle-'));
  try {
    const output = join(directory, 'report.json');
    const preload = `import cp from 'node:child_process';import{syncBuiltinESMExports}from'node:module';
      cp.execFileSync=file=>{if(file==='ps')return ${JSON.stringify(`  999999 1 ${command}\n`)};throw new Error('scan passed')};
      syncBuiltinESMExports();`;
    const result = spawnSync(process.execPath, ['--import', `data:text/javascript,${encodeURIComponent(preload)}`,
      'tools/m9-lifecycle.mjs', output, '--run', '--code-clean-gate=passed', '--calibration-idle'],
    { cwd: new URL('../', import.meta.url), encoding: 'utf8', timeout: 20000 });
    expect(result.status, result.stderr).toBe(1);
    const report = JSON.parse(readFileSync(output, 'utf8')) as { errors: { message: string }[] };
    return report.errors.map(error => error.message);
  } finally { rmSync(directory, { recursive: true, force: true }); }
}

describe('m9 lifecycle idle gate', () => {
  it.each(['runtime', 'live', 'output-parity'])('refuses to start beside a running m9-%s', name => {
    expect(scan(`node tools/m9-${name}.mjs cases.json out`)[0]).toMatch(/Concurrent M9 .*999999/);
  });

  it('does not treat an unrelated process as a conflict', () => {
    expect(scan('node tools/m9-replay.mjs trace.json')[0]).toBe('scan passed');
  });
});
