import { build } from 'esbuild';
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { resolve, relative, join, sep } from 'node:path';
import { fileURLToPath, URL } from 'node:url';
import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import assert from 'node:assert/strict';
import { verifyProductionModel } from '../../tools/build-extension.mjs';

const ROOT = fileURLToPath(new URL('../../', import.meta.url));
const hash = bytes => createHash('sha256').update(bytes).digest('hex');
export async function buildDesktop({ diagnostic = false, stageGolden = false, outdir = 'dist-desktop', renderer = 'apps/desktop/renderer.ts' } = {}) {
  const output = resolve(ROOT, outdir);
  const evidence = ['.cache/m11', '.cache/m12'].some(root => output.startsWith(resolve(ROOT, root) + sep));
  assert(evidence || output === resolve(ROOT, 'dist-desktop'));
  const model = readFileSync(join(ROOT, 'public/models/aethersr-c16d2.json')); verifyProductionModel(model);
  const artifacts = new Map([['index.html', readFileSync(join(ROOT, renderer.endsWith('/smoke.ts') ? 'apps/desktop/smoke.html' : renderer.endsWith('/stage-golden.ts') ? 'apps/desktop/stage-golden.html' : 'apps/desktop/index.html'))],
    ['player.css', readFileSync(join(ROOT, 'apps/desktop/player.css'))], ['models/production.json', model],
    ['package.json', Buffer.from(JSON.stringify({ name: 'aethervsr-desktop', version: '0.1.0', main: 'main.cjs', private: true }))]]);
  if (stageGolden) artifacts.set('models/golden-c16d2.json', readFileSync(join(ROOT, 'public/models/golden-c16d2.json')));
  const inputs = new Set();
  for (const [entry, name, platform, format] of [['apps/desktop/main.ts', 'main.cjs', 'node', 'cjs'], [renderer, 'renderer.js', 'browser', 'esm']]) {
    const result = await build({ absWorkingDir: ROOT, entryPoints: [entry], bundle: true, write: false, metafile: true,
      minifySyntax: true,
      platform, format, target: platform === 'node' ? 'node22' : 'chrome144', outfile: join(output, name),
      external: platform === 'node' ? ['electron'] : [], loader: { '.wgsl': 'text' },
    define: { __DESKTOP_DIAGNOSTIC__: String(diagnostic), __DESKTOP_STAGE_GOLDEN__: String(stageGolden), 'import.meta.env.DEV': 'false', 'import.meta.env.PROD': 'true' } });
    assert.equal(result.outputFiles.length, 1);
    if (platform === 'browser') assert(Object.values(result.metafile.outputs).every(value => value.imports.length === 0));
    for (const path of Object.keys(result.metafile.inputs)) inputs.add(path);
    artifacts.set(name, Buffer.from(result.outputFiles[0].contents));
  }
  const files = Object.fromEntries([...artifacts].sort(([left], [right]) => left.localeCompare(right)).map(([name, bytes]) => [name, { bytes: bytes.length, sha256: hash(bytes) }]));
  const provenance = { generator: 'aethervsr-desktop', diagnostic, sourceCommit: execFileSync('git', ['rev-parse', 'HEAD'], { cwd: ROOT, encoding: 'utf8' }).trim(),
    sourceDirty: execFileSync('git', ['status', '--porcelain'], { cwd: ROOT, encoding: 'utf8' }).trim() !== '',
    electron: JSON.parse(readFileSync(join(ROOT, 'node_modules/electron/package.json'))).version, modelSha256: hash(model),
    inputs: [...inputs].sort(), files, payloadSha256: hash(JSON.stringify(files)), bytes: [...artifacts.values()].reduce((sum, value) => sum + value.length, 0) };
  artifacts.set('build-provenance.json', Buffer.from(JSON.stringify(provenance, null, 2) + '\n'));
  for (const [name, bytes] of artifacts) { const path = join(output, name); mkdirSync(resolve(path, '..'), { recursive: true }); writeFileSync(path, bytes); }
  return { directory: relative(ROOT, output), provenance };
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  assert.equal(process.argv.length, 2, 'Use the buildDesktop API for explicit diagnostic builds');
  console.log(JSON.stringify(await buildDesktop(), null, 2));
}