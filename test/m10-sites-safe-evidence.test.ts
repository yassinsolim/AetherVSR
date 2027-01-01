import { execFileSync } from 'node:child_process';
import { describe, expect, it } from 'vitest';

/**
 * `safeEvidence` is the last defence between page-controlled strings and the
 * evidence files a research session publishes: every URL inside it is reduced
 * to its origin, so a hostile page cannot smuggle tokens through its own
 * evidence snapshot. The function lives in a Playwright script, so it is
 * exercised in a plain node child rather than imported directly.
 */
function check(source: string): void {
  const result = execFileSync(process.execPath, ['--input-type=module', '-e', `
    import assert from 'node:assert/strict';
    import { safeEvidence } from './tools/m10-sites.mjs';
    ${source}
    console.log('ok');
  `], { cwd: new URL('../', import.meta.url), encoding: 'utf8', timeout: 30000 });
  expect(result.trim()).toBe('ok');
}

describe('safeEvidence URL redaction', () => {
  it('reduces every URL to its origin while keeping chrome-extension addresses whole', () => check(`
    assert.equal(safeEvidence('played at https://media.example.com/watch?v=secret'), 'played at https://media.example.com/[redacted]');
    assert.equal(safeEvidence('blob:https://origin.test/uuid and file:///etc/passwd'), 'https://origin.test/[redacted] and file:/[redacted]');
    assert.equal(safeEvidence('chrome-extension://abc/js/content.js'), 'chrome-extension://abc/js/content.js');
    assert.equal(safeEvidence('http://user:pw@host.test/'), 'http://host.test/[redacted]');
    assert.equal(safeEvidence('data:text/html,<script>'), 'data:/[redacted]<script>');
    assert.equal(safeEvidence('https://host.test/path?query=1#frag'), 'https://host.test/[redacted]');
    assert.equal(safeEvidence('https://bare-origin.test'), 'https://bare-origin.test');
    assert.equal(safeEvidence('nested frames https://a.test/x'), 'nested frames https://a.test/[redacted]');
  `));

  it('walks nested structures, caps strings and leaves non-string leaves untouched', () => check(`
    const nested = safeEvidence({ url: 'https://page.test/a/b', frames: ['https://a.test/x', 404, null], nested: { deep: 'https://y.test/z' } });
    assert.deepEqual(nested, { url: 'https://page.test/[redacted]', frames: ['https://a.test/[redacted]', 404, null], nested: { deep: 'https://y.test/[redacted]' } });
    assert.equal(safeEvidence(12), 12);
    assert.equal(safeEvidence(null), null);
    const long = 'https://a.test/'.padEnd(3000, 'x');
    assert.ok(safeEvidence('prefix ' + long).length <= 2048);
    assert.ok(safeEvidence('prefix ' + long).startsWith('prefix https://a.test/'));
  `));
});
