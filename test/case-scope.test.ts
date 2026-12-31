import { describe, expect, it, vi } from 'vitest';
import { CaseScope, withCaseScope } from '../src/bench/case-scope.js';

/** A GPUDevice stand-in that records scopes instead of talking to a driver. */
function fakeDevice() {
  const order: string[] = [];
  return {
    order,
    pushErrorScope: vi.fn((filter: GPUErrorFilter) => { order.push(`push:${filter}`); }),
    popErrorScope: vi.fn(() => {
      order.push('pop');
      return Promise.resolve(null);
    }),
  } as unknown as GPUDevice & { order: string[] };
}

describe('CaseScope', () => {
  it('destroys owned resources and drains open error scopes on release', async () => {
    const device = fakeDevice();
    const scope = new CaseScope(device);
    scope.own({ destroy: () => device.order.push('destroy:a') });
    scope.own({ destroy: () => device.order.push('destroy:b') });
    scope.pushErrorScope('validation');
    scope.pushErrorScope('out-of-memory');
    await scope.release();
    expect(device.order).toEqual(['push:validation', 'push:out-of-memory', 'destroy:a', 'destroy:b', 'pop', 'pop']);
  });

  it('survives a pop that rejects on a lost device and still drains the rest', async () => {
    const device = fakeDevice();
    let pops = 0;
    device.popErrorScope = vi.fn(() => {
      pops++;
      return pops === 1 ? Promise.reject(new Error('device lost')) : Promise.resolve(null);
    }) as typeof device.popErrorScope;
    const scope = new CaseScope(device);
    scope.pushErrorScope('validation');
    scope.pushErrorScope('validation');
    await expect(scope.release()).resolves.toBeUndefined();
    expect(pops).toBe(2);
  });
});

describe('withCaseScope', () => {
  it('releases everything even when the body throws, and rethrows the case error', async () => {
    const device = fakeDevice();
    const boom = new Error('shader builder rejected the case');
    await expect(withCaseScope(device, async (scope) => {
      scope.own({ destroy: () => device.order.push('destroy') });
      scope.pushErrorScope('validation');
      throw boom;
    })).rejects.toBe(boom);
    expect(device.order).toEqual(['push:validation', 'destroy', 'pop']);
  });

  it('hands back the body result after release', async () => {
    const device = fakeDevice();
    await expect(withCaseScope(device, (scope) => {
      scope.own({ destroy: () => undefined });
      return Promise.resolve('result');
    })).resolves.toBe('result');
  });
});
