import { describe, expect, it } from 'vitest';
import type { DesktopSnapshot } from '../apps/desktop/session.js';
import { formatTime, parsePreferences, statusText } from '../apps/desktop/view.js';

const snapshot = (changes: Partial<DesktopSnapshot>) => ({
  state: 'playing', name: 'clip.mp4', error: null, pending: false, ready: true, recovering: false,
  neuralIssue: null, mode: 'auto', runtime: null, video: { width: 1280, height: 720, paused: false },
  ...changes,
}) as DesktopSnapshot;

describe('desktop view', () => {
  it('shows hours only for media of an hour or longer', () => {
    expect([0, 59.9, 61, 3599, 3600, 36_125].map(formatTime)).toEqual(['0:00', '0:59', '1:01', '59:59', '1:00:00', '10:02:05']);
    expect([null, Number.NaN, Number.POSITIVE_INFINITY].map(formatTime)).toEqual(['--:--', '--:--', '--:--']);
  });

  it('blames enhancement only when enhancement is what failed', () => {
    expect(statusText(snapshot({ state: 'error', error: 'cannot decode', ready: false }))).toBe('Playback error: cannot decode');
    expect(statusText(snapshot({ state: 'unavailable', error: 'device lost', ready: false }))).toBe('Enhancement unavailable: device lost');
    expect(statusText(snapshot({ state: 'unavailable', error: 'device lost', ready: false, recovering: true }))).toBe('Restarting enhancement: device lost');
  });

  it('says why the baseline is showing unless the user chose it', () => {
    expect(statusText(snapshot({ neuralIssue: 'too large' }))).toBe('Baseline 2x | 1280x720 | Neural unavailable: too large');
    expect(statusText(snapshot({ neuralIssue: 'too large', mode: 'baseline' }))).toBe('Baseline 2x | 1280x720');
  });

  it('restores valid preferences and drops invalid ones field by field', () => {
    const saved = { volume: 0, muted: true, mode: 'baseline' };
    expect(parsePreferences(JSON.stringify(saved))).toEqual(saved);
    expect(parsePreferences('{"volume":4,"muted":"yes","mode":"neural"}')).toEqual({ volume: 1, muted: false, mode: 'neural' });
    for (const bad of [null, '', '{', 'null', '7', '[]']) expect(parsePreferences(bad)).toEqual({ volume: 1, muted: false, mode: 'auto' });
  });
});
