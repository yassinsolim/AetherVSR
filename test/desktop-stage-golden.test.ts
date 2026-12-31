import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import golden from '../public/models/golden-c16d2.json';

const mocks = vi.hoisted(() => ({ acquireGpu: vi.fn(), verifyGolden: vi.fn() }));
vi.mock('../src/core/gpu/device.js', () => ({ acquireGpu: mocks.acquireGpu }));
vi.mock('../src/bench/golden-verify.js', () => ({ verifyGolden: mocks.verifyGolden }));

const destroy = vi.fn();
const output = { value: 'pending' };

async function run(options: { fallbackAdapter?: boolean; ok?: boolean; sha256?: string } = {}): Promise<{ outcome: string; error?: string }> {
  mocks.acquireGpu.mockResolvedValue({
    device: { features: new Set<string>(), destroy },
    adapterReport: { fallbackAdapter: options.fallbackAdapter ?? false },
    capabilities: { reportedLimits: {}, externalTexture: true, timestampQuery: false },
  });
  vi.stubGlobal('fetch', () => Promise.resolve({ ok: options.ok ?? true, status: 404,
    json: () => Promise.resolve({ sha256: options.sha256 ?? golden.modelSha256 }) }));
  // The page runs at module load, so each case must load it after its stubs exist.
  await import('../apps/desktop/stage-golden.js');
  await vi.waitFor(() => expect(output.value).not.toBe('pending'));
  return JSON.parse(output.value) as { outcome: string; error?: string };
}

beforeEach(() => {
  vi.resetModules();
  output.value = 'pending';
  destroy.mockReset();
  mocks.verifyGolden.mockReset().mockResolvedValue({ passed: true });
  vi.stubGlobal('__DESKTOP_STAGE_GOLDEN__', true);
  vi.stubGlobal('document', { querySelector: () => output });
});
afterEach(() => vi.unstubAllGlobals());

describe('desktop stage golden releases its GPU device', () => {
  it('after a pass', async () => {
    expect((await run()).outcome).toBe('PASS');
    expect(destroy).toHaveBeenCalledTimes(1);
  });

  it.each([
    ['a software adapter', { fallbackAdapter: true }, 'Software WebGPU adapter rejected'],
    ['a failed model request', { ok: false }, 'Model request failed: 404'],
    ['a model identity mismatch', { sha256: 'other' }, 'Golden/model SHA mismatch'],
  ])('after %s', async (_name, options, message) => {
    const report = await run(options);
    expect(report.outcome).toBe('FAIL');
    expect(report.error).toContain(message);
    expect(destroy).toHaveBeenCalledTimes(1);
  });

  it('after verification throws', async () => {
    mocks.verifyGolden.mockRejectedValue(new Error('device lost'));
    expect((await run()).error).toContain('device lost');
    expect(destroy).toHaveBeenCalledTimes(1);
  });
});
