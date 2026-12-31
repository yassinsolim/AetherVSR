import type { Size } from '../types.js';

/**
 * Why the neural activations for `source` cannot be one storage binding on this
 * device, or null when they can.
 *
 * An oversized binding is not an exception: it surfaces later as an uncaptured
 * validation error that takes the whole enhancement down, although the baseline
 * would have kept working. A limit the device did not report is not enforced.
 */
export function neuralStorageLimit(source: Size, channels: number, useF16: boolean,
  limits: Readonly<Record<string, number>>): string | null {
  const bytes = Math.ceil(source.width * source.height * channels * (useF16 ? 2 : 4) / 16) * 16;
  const available = Math.min(limits['maxStorageBufferBindingSize'] ?? Infinity, limits['maxBufferSize'] ?? Infinity);
  return bytes > available ? `${source.width}x${source.height} needs ${Math.ceil(bytes / 2 ** 20)} MiB per neural buffer; ` +
    `this device allows ${Math.floor(available / 2 ** 20)} MiB` : null;
}
