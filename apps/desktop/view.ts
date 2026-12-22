import type { RuntimeMode } from '../../src/core/upscale/runtime-controller.js';
import type { DesktopSnapshot } from './session.js';

export interface Preferences { volume: number; muted: boolean; mode: RuntimeMode }

export function formatTime(value: number | null): string {
  if (value === null || !Number.isFinite(value)) return '--:--';
  const whole = Math.floor(Math.max(0, value));
  const hours = Math.floor(whole / 3600), minutes = Math.floor(whole / 60) % 60;
  const seconds = String(whole % 60).padStart(2, '0');
  return hours > 0 ? `${hours}:${String(minutes).padStart(2, '0')}:${seconds}` : `${minutes}:${seconds}`;
}

export function statusText(snapshot: DesktopSnapshot): string {
  const { error, video } = snapshot;
  if (snapshot.recovering) return `Restarting enhancement: ${error}`;
  if (snapshot.state === 'unavailable') return `Enhancement unavailable: ${error}`;
  if (error !== null) return `Playback error: ${error}`;
  if (snapshot.name === null) return 'No file selected';
  if (snapshot.pending) return 'Preparing enhancement';
  if (!snapshot.ready) return video.paused ? 'Paused' : 'Original video';
  if (snapshot.runtime?.actualTier === 'neural') return `Neural 2x | ${video.width}x${video.height}`;
  const issue = snapshot.neuralIssue !== null && snapshot.mode !== 'baseline' ? ` | Neural unavailable: ${snapshot.neuralIssue}` : '';
  return `Baseline 2x | ${video.width}x${video.height}${issue}`;
}

/** Reads saved preferences. Each missing or invalid field falls back to its default on its own. */
export function parsePreferences(saved: string | null): Preferences {
  let value: Partial<Record<keyof Preferences, unknown>> = {};
  try { value = Object(JSON.parse(saved ?? '{}')) as typeof value; } catch { /* Not JSON: use the defaults. */ }
  const { volume, muted, mode } = value;
  return {
    volume: typeof volume === 'number' && volume >= 0 && volume <= 1 ? volume : 1,
    muted: muted === true,
    mode: mode === 'neural' || mode === 'baseline' ? mode : 'auto',
  };
}
