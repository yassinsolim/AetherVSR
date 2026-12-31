import { createElement, FolderOpen, Play, Pause, Volume2, VolumeX, Maximize, Minimize, Activity } from 'lucide';
import { DesktopSession, type DesktopSnapshot } from './session.js';
import { formatTime, parsePreferences, statusText, type Preferences } from './view.js';
import type { RuntimeMode } from '../../src/core/upscale/runtime-controller.js';
import { DesktopDiagnostics } from '../../tools/m11/renderer-diagnostics.js';

declare const __DESKTOP_DIAGNOSTIC__: boolean;

const video = document.querySelector<HTMLVideoElement>('#source')!;
const canvas = document.querySelector<HTMLCanvasElement>('#output')!;
const file = document.querySelector<HTMLInputElement>('#file')!;
const open = document.querySelector<HTMLButtonElement>('#open')!;
const toggle = document.querySelector<HTMLButtonElement>('#play')!;
const mute = document.querySelector<HTMLButtonElement>('#mute')!;
const fullscreen = document.querySelector<HTMLButtonElement>('#fullscreen')!;
const seek = document.querySelector<HTMLInputElement>('#seek')!;
const volume = document.querySelector<HTMLInputElement>('#volume')!;
const mode = document.querySelector<HTMLSelectElement>('#mode')!;
const telemetry = document.querySelector<HTMLButtonElement>('#telemetry-toggle')!;
const details = document.querySelector<HTMLOutputElement>('#telemetry')!;
const status = document.querySelector<HTMLOutputElement>('#status')!;
const title = document.querySelector<HTMLElement>('#filename')!;
const clock = document.querySelector<HTMLOutputElement>('#clock')!;
const empty = document.querySelector<HTMLElement>('#empty')!;
const root = document.querySelector<HTMLElement>('#player')!;
let session: DesktopSession;
let showTelemetry = false;
let scrubbing = false;
/** A failed user action. It stays visible until the next one, because every render rewrites the status. */
let notice: string | null = null;

function icon(button: HTMLButtonElement, symbol: typeof Play, label: string): void {
  const current = button.querySelector('svg'); current?.remove();
  button.prepend(createElement(symbol, { width: 18, height: 18, 'aria-hidden': 'true' }));
  button.setAttribute('aria-label', label); button.title = label;
}
function render(snapshot: DesktopSnapshot): void {
  title.textContent = snapshot.name ?? 'AetherVSR Desktop';
  empty.hidden = snapshot.name !== null;
  toggle.disabled = snapshot.name === null;
  seek.disabled = snapshot.video.duration === null;
  seek.max = String(snapshot.video.duration ?? 0);
  if (!scrubbing) seek.value = String(snapshot.video.time);
  clock.value = `${formatTime(snapshot.video.time)} / ${formatTime(snapshot.video.duration)}`;
  volume.value = String(snapshot.video.volume);
  mode.value = snapshot.mode;
  if (toggle.dataset['paused'] !== String(snapshot.video.paused)) {
    icon(toggle, snapshot.video.paused ? Play : Pause, snapshot.video.paused ? 'Play' : 'Pause');
    toggle.dataset['paused'] = String(snapshot.video.paused);
  }
  const silent = snapshot.video.muted || snapshot.video.volume === 0;
  if (mute.dataset['muted'] !== String(silent)) { icon(mute, silent ? VolumeX : Volume2, silent ? 'Unmute' : 'Mute'); mute.dataset['muted'] = String(silent); }
  mute.setAttribute('aria-pressed', String(silent));
  status.value = notice ?? statusText(snapshot);
  details.hidden = !showTelemetry;
  if (!showTelemetry) return;
  const stats = session.runtime?.pipeline.stats(performance.now());
  details.value = stats ? `${stats.sourceSize.width}x${stats.sourceSize.height} -> ${stats.targetSize.width}x${stats.targetSize.height} | rendered ${stats.meanRenderFps?.toFixed(1) ?? 'not measured'} FPS | GPU p95 ${stats.gpuPassMs?.p95.toFixed(2) ?? 'not measured'} ms`
    : 'GPU timing not measured';
}
const fail = (error: unknown) => { notice = String(error); status.value = notice; };
const PREFERENCES = 'aethervsr.preferences';
function savePreferences(): void {
  const preferences: Preferences = { volume: video.volume, muted: video.muted, mode: mode.value as RuntimeMode };
  localStorage.setItem(PREFERENCES, JSON.stringify(preferences));
}
const diagnostics = __DESKTOP_DIAGNOSTIC__ ? new DesktopDiagnostics(video, canvas) : null;
session = new DesktopSession(video, canvas, { ...diagnostics?.options(), onChange: render });
diagnostics?.bind(() => session);
icon(open, FolderOpen, 'Open file'); icon(toggle, Play, 'Play'); icon(mute, Volume2, 'Mute');
icon(fullscreen, Maximize, 'Fullscreen'); icon(telemetry, Activity, 'Show telemetry');
for (const action of ['click', 'change', 'input']) root.addEventListener(action, () => { notice = null; }, true);
open.addEventListener('click', () => file.click());
file.addEventListener('change', () => { const selected = file.files?.[0]; if (selected) { session.load(selected); render(session.snapshot()); } file.value = ''; });
// The snapshot already reports a failed play.
toggle.addEventListener('click', () => { if (video.paused) void session.play().catch(() => undefined); else session.pause(); });
mute.addEventListener('click', () => {
  const silent = video.muted || video.volume === 0;
  if (video.volume === 0) session.setVolume(1);
  session.setMuted(!silent);
  savePreferences();
});
volume.addEventListener('input', () => { session.setVolume(volume.valueAsNumber); savePreferences(); });
seek.addEventListener('pointerdown', () => { scrubbing = true; });
seek.addEventListener('change', () => { scrubbing = false; try { session.seek(seek.valueAsNumber); } catch (error) { fail(error); } });
// 'change' does not fire when the thumb is released where it was pressed.
for (const release of ['pointerup', 'pointercancel', 'blur']) seek.addEventListener(release, () => { scrubbing = false; });
mode.addEventListener('change', () => { session.setMode(mode.value as RuntimeMode); savePreferences(); });
fullscreen.addEventListener('click', () => { void (document.fullscreenElement ? document.exitFullscreen() : root.requestFullscreen()).catch(fail); });
document.addEventListener('fullscreenchange', () => icon(fullscreen, document.fullscreenElement ? Minimize : Maximize, document.fullscreenElement ? 'Exit fullscreen' : 'Fullscreen'));
telemetry.addEventListener('click', () => { showTelemetry = !showTelemetry; telemetry.setAttribute('aria-pressed', String(showTelemetry)); render(session.snapshot()); });
video.addEventListener('timeupdate', () => render(session.snapshot()));
document.addEventListener('keydown', event => {
  // Buttons and the mode list already give Space a meaning of their own.
  if (event.code !== 'Space' || event.target instanceof HTMLButtonElement || event.target instanceof HTMLSelectElement) return;
  event.preventDefault();
  if (!event.repeat) toggle.click();
});
const interval = setInterval(() => { if (showTelemetry) render(session.snapshot()); }, 1000);
window.addEventListener('pagehide', () => { clearInterval(interval); session.destroy(); });
const preferences = parsePreferences(localStorage.getItem(PREFERENCES));
session.setVolume(preferences.volume); session.setMuted(preferences.muted); session.setMode(preferences.mode);
render(session.snapshot());

if (__DESKTOP_DIAGNOSTIC__) {
  Object.defineProperty(window, 'aethervsrRuntime', { get: () => ({ driver: session.runtime }) });
  Object.assign(window, { m11Desktop: { session: () => session, video, canvas, diagnostics,
    replace(options: { forceCopy?: boolean; observe?: boolean } = {}) {
      session.destroy(); session = new DesktopSession(video, canvas, { ...diagnostics?.options(options.observe),
        ...(options.forceCopy === undefined ? {} : { forceCopy: options.forceCopy }), onChange: render }); return session;
    } } });
}