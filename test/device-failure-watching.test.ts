import { beforeAll, describe, expect, it, vi } from 'vitest';
import { deferred } from '../src/bench/deferred.js';
import { watchDeviceFailures } from '../src/core/gpu/device.js';

/**
 * Device failure watching: these are the two events the runtime must not miss
 * (an uncaptured validation error and a lost device), and the only way a user
 * gets a diagnosis rather than a frozen canvas. `device.lost` resolves in
 * production, so the watcher's promise path is driven with a real promise
 * settled by the test rather than a timer.
 */

function makeLossyDevice() {
  const listeners = new Map<string, ((event: Event) => void)[]>();
  const { promise, resolve } = deferred<{ reason: string; message: string }>();
  return {
    listeners,
    // `GPUDeviceLostInfo` is structurally just these two fields; keep the fake
    // free of @webgpu/types internals that eslint cannot resolve.
    lost: promise as Promise<GPUDeviceLostInfo>,
    settleLost: (info: { reason: string; message: string }): void => { resolve(info); },
    addEventListener: (type: string, listener: (event: Event) => void): void => {
      listeners.set(type, [...(listeners.get(type) ?? []), listener]);
    },
    removeEventListener: (type: string, listener: (event: Event) => void): void => {
      listeners.set(type, (listeners.get(type) ?? []).filter((kept) => kept !== listener));
    },
    emit(type: string, event: Event): void {
      for (const listener of listeners.get(type) ?? []) listener(event);
    },
  };
}

/** Builds the uncaptured-error event the DOM spec defines (not in lib.dom). */
function uncapturedErrorEvent(message: string): Event & { error?: unknown } {
  const event = new Event('uncapturederror') as Event & { error?: unknown };
  event.error = { message };
  return event;
}

describe('watchDeviceFailures', () => {
  beforeAll(() => { vi.stubGlobal('GPUValidationError', class GPUValidationError extends Error {}); });
  it('reports an uncaptured validation error with its message', () => {
    const device = makeLossyDevice();
    const messages: string[] = [];
    watchDeviceFailures(device as unknown as GPUDevice, (message) => messages.push(message));
    const event = new Event('uncapturederror') as Event & { error?: unknown };
    event.error = new GPUValidationError('bad bind group');
    device.emit('uncapturederror', event);
    expect(messages).toEqual(['WebGPU validation error: bad bind group']);
  });

  it('classifies non-validation uncaptured errors as uncaptured', () => {
    const device = makeLossyDevice();
    const messages: string[] = [];
    watchDeviceFailures(device as unknown as GPUDevice, (message) => messages.push(message));
    device.emit('uncapturederror', uncapturedErrorEvent('mystery failure'));
    expect(messages).toEqual(['WebGPU uncaptured error: mystery failure']);
  });

  it('reports device loss with reason and message, then detaches', async () => {
    const device = makeLossyDevice();
    const messages: string[] = [];
    const remove = watchDeviceFailures(device as unknown as GPUDevice, (message) => messages.push(message));
    // Reproduce the loss path: the fake's `lost` promise resolves like a real
    // one would, and two microtask turns later the watcher must have reported
    // the loss and the disposer must stop the uncapturederror reporting.
    device.settleLost({ reason: 'destroyed', message: 'destroyed by user' });
    await Promise.resolve();
    await Promise.resolve();
    expect(messages).toContain('WebGPU device lost (destroyed): destroyed by user');
    remove();
    device.emit('uncapturederror', uncapturedErrorEvent('after detach'));
    expect(messages).toHaveLength(1);
  });

  it('tolerates a device without an Error-shaped uncaptured error', () => {
    const device = makeLossyDevice();
    const messages: string[] = [];
    watchDeviceFailures(device as unknown as GPUDevice, (message) => messages.push(message));
    const event = new Event('uncapturederror');
    device.emit('uncapturederror', event);
    expect(messages).toEqual(['WebGPU uncaptured error (see console)']);
  });

  it('stops reporting after being disposed', () => {
    const device = makeLossyDevice();
    const messages: string[] = [];
    const remove = watchDeviceFailures(device as unknown as GPUDevice, (message) => messages.push(message));
    remove();
    device.emit('uncapturederror', uncapturedErrorEvent('late'));
    expect(messages).toEqual([]);
  });
});
