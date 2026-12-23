import { expect, it, vi } from 'vitest';
import { verifyPixelShuffle } from '../src/bench/shuffle-verify.js';

vi.stubGlobal('GPUBufferUsage', { STORAGE: 1, COPY_DST: 2, UNIFORM: 4, MAP_READ: 8 });
vi.stubGlobal('GPUTextureUsage', { STORAGE_BINDING: 1, COPY_SRC: 2 });
vi.stubGlobal('GPUMapMode', { READ: 1 });

/** A device whose 1x1 shuffle is exactly right: lane = y * 2 + x, even channels clamp to 1, odd to 0. */
function correctDevice(): GPUDevice {
  const image = new Uint8Array(512);
  for (let y = 0; y < 2; y++) for (let x = 0; x < 2; x++) for (let colour = 0; colour < 3; colour++) {
    image[y * 256 + x * 4 + colour] = (y * 2 + x) % 2 === 0 ? 255 : 0;
  }
  const pass = { setPipeline() {}, setBindGroup() {}, dispatchWorkgroups() {}, end() {} };
  return {
    queue: { writeBuffer() {}, submit() {} },
    createBuffer: () => ({ mapAsync: () => Promise.resolve(), getMappedRange: () => image.buffer, unmap() {}, destroy() {} }),
    createTexture: () => ({ createView: () => ({}), destroy() {} }),
    createShaderModule: () => ({ getCompilationInfo: () => Promise.resolve({ messages: [] }) }),
    createComputePipeline: () => ({ getBindGroupLayout: () => ({}) }),
    createBindGroup: () => ({}),
    createCommandEncoder: () => ({ beginComputePass: () => pass, copyTextureToBuffer() {}, finish: () => ({}) }),
    pushErrorScope() {},
    popErrorScope: () => Promise.resolve(null),
  } as unknown as GPUDevice;
}

it('passes a correct shuffle that it can tell from a transposed one', async () => {
  await expect(verifyPixelShuffle(correctDevice(), { width: 1, height: 1 }))
    .resolves.toMatchObject({ passed: true, detectsTransposition: true, maxAbsError: 0 });
});

it('does not pass when the tolerance is too loose to reject a transposed layout', async () => {
  await expect(verifyPixelShuffle(correctDevice(), { width: 1, height: 1 }, 0.3))
    .resolves.toMatchObject({ passed: false, detectsTransposition: false });
});
