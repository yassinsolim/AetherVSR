import { describe, expect, it } from 'vitest';
import { execFileSync } from 'node:child_process';

describe('M13 build evidence paths', () => {
  it('accepts files inside the build directory on every platform and rejects escapes', () => {
    const result = execFileSync(process.execPath, ['--input-type=module', '-e', `
      import assert from 'node:assert/strict';
      import { join } from 'node:path';
      import { buildFilePath } from './tools/m13/report.mjs';
      const directory = '.cache/m12/m13-a-webgpu-app';
      assert.equal(buildFilePath(directory, 'assets/app.js'), join(directory, 'assets', 'app.js'));
      for (const file of ['../m13-a-webgpu-app-other/app.js', '../../secret', '.']) {
        assert.throws(() => buildFilePath(directory, file), /outside its build directory/);
      }
      console.log('checked');
    `], { cwd: new URL('../', import.meta.url), encoding: 'utf8', timeout: 60000 });
    expect(result.trim()).toBe('checked');
  });
});
