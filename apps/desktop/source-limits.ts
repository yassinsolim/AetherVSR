import type { Size } from '../../src/core/types.js';

type Limits = Pick<GPUSupportedLimits, 'maxTextureDimension2D' | 'maxStorageBufferBindingSize' | 'maxBufferSize'>;

/** Why the 2x output cannot be a texture on this device, or null when it can. */
export function outputLimit(source: Size, limits: Limits): string | null {
  if (Math.max(source.width, source.height) * 2 <= limits.maxTextureDimension2D) return null;
  return `2x output of ${source.width}x${source.height} exceeds the ${limits.maxTextureDimension2D} px texture limit`;
}

/** Why the neural activations cannot be one storage binding on this device, or null when they can. */
export function neuralLimit(source: Size, channels: number, useF16: boolean, limits: Limits): string | null {
  const bytes = source.width * source.height * channels * (useF16 ? 2 : 4);
  const available = Math.min(limits.maxStorageBufferBindingSize, limits.maxBufferSize);
  if (bytes <= available) return null;
  const neededMiB = Math.ceil(bytes / 2 ** 20);
  const availableMiB = Math.floor(available / 2 ** 20);
  return `${source.width}x${source.height} needs ${neededMiB} MiB per buffer; the limit is ${availableMiB} MiB`;
}
