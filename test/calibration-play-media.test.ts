import { createContext, Script } from 'node:vm';
import { build } from 'esbuild';
import { beforeAll, describe, expect, it } from 'vitest';

let bundle = '';
beforeAll(async () => {
  const result = await build({ entryPoints: ['tools/m1010r/calibration.ts'], bundle: true, write: false, format: 'iife', logLevel: 'silent' });
  bundle = result.outputFiles[0]!.text;
});

class Element extends EventTarget {
  pause() {}
  load() {}
  removeAttribute() {}
}

/** Loads the calibration page for one query string and presses its Play button. */
function playedMedia(search: string): unknown {
  const elements = new Map<string, Element>();
  const document = Object.assign(new EventTarget(), { baseURI: 'https://fixture.test/calibration.html', visibilityState: 'visible',
    hasFocus: () => true,
    getElementById: (id: string) => {
      if (!elements.has(id)) elements.set(id, new Element());
      return elements.get(id);
    } });
  const page: { m1010rCalibration?: { snapshot(): { options: { fps: number; mediaUrl: string } } } } = {};
  const window = Object.assign(new EventTarget(), { isSecureContext: true, setTimeout, clearTimeout }, page);
  const types = Object.fromEntries(['HTMLElement', 'HTMLVideoElement', 'HTMLCanvasElement', 'HTMLOutputElement', 'HTMLButtonElement', 'HTMLInputElement']
    .map(name => [name, Element]));
  new Script(bundle).runInContext(createContext({ ...types, window, document, location: { search }, performance, URL, URLSearchParams,
    AbortController, AbortSignal, structuredClone, setTimeout, clearTimeout, navigator: {} }));
  elements.get('play')!.dispatchEvent(new Event('click'));
  return window.m1010rCalibration?.snapshot().options;
}

describe('calibration Play button', () => {
  it('plays the clip that matches the PCM reference of the requested rate', () => {
    expect(playedMedia('?fps=60')).toEqual({ fps: 60, mediaUrl: 'media/replay-60.mp4' });
    expect(playedMedia('')).toEqual({ fps: 30, mediaUrl: 'media/replay-30.mp4' });
  });

  it('keeps an explicit media URL', () => {
    expect(playedMedia('?fps=60&media=other.mp4')).toEqual({ fps: 60, mediaUrl: 'other.mp4' });
  });
});
