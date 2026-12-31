import { describe, expect, it } from 'vitest';
import { BudgetGuard, type BudgetDecision } from '../src/core/upscale/budget-guard.js';
import { SampleWindow, summarise } from '../src/core/metrics/stats.js';

/** Falls back by feeding n over-budget samples; returns the now of the fallback. */
function forceFallback(guard: BudgetGuard, ms: number, startMs = 0, stepMs = 16.67) {
  let now = startMs;
  while (guard.current === 'neural') {
    now += stepMs;
    guard.record(ms, now);
  }
  return now;
}

describe('BudgetGuard probe scheduling boundaries', () => {
  it('the probe that starts early waits for the whole backoff', () => {
    const guard = new BudgetGuard({ window: 2, dwell: 1, probeBackoffMs: 500 });
    const fellAt = forceFallback(guard, 14);
    const early = guard.tick(fellAt + 499.9);
    expect(early.changed).toBe(false);
    expect(early.state).toBe('fallback');
    const onTime = guard.tick(fellAt + 500.1);
    expect(onTime.changed).toBe(true);
    expect(onTime.state).toBe('neural');
    expect(guard.isProbing).toBe(true);
  });

  it('a probe in progress ignores tick calls that arrive while it runs', () => {
    const guard = new BudgetGuard({ window: 2, dwell: 1, probeBackoffMs: 10 });
    const fellAt = forceFallback(guard, 14);
    expect(guard.tick(fellAt + 10).changed).toBe(true);
    // While probing, tick cannot reset the counters that the probe needs.
    const during = guard.tick(fellAt + 20);
    expect(during.changed).toBe(false);
    expect(guard.isProbing).toBe(true);
  });

  it('a probe that is plainly over budget falls back after the dwell and doubles its backoff', () => {
    const guard = new BudgetGuard({ window: 2, dwell: 2, probeBackoffMs: 40, maxProbeBackoffMs: 40_000 });
    let now = forceFallback(guard, 14);
    now += 40;
    expect(guard.tick(now).changed).toBe(true); // probe starts
    let failed: BudgetDecision | null = null;
    for (let i = 0; i < 6 && !failed; i++) { // dwell 2: two consecutive over-budget windows
      now += 16.67;
      const d = guard.record(14, now);
      if (d.changed) failed = d;
    }
    expect(failed!.state).toBe('fallback');
    // Backoff doubled: the next probe waits 80 ms, not 40.
    expect(guard.tick(now + 39.9).changed).toBe(false);
    expect(guard.tick(now + 80.1).changed).toBe(true);
  });

  it('the backoff ceiling stops the doubling', () => {
    const guard = new BudgetGuard({ window: 2, dwell: 1, probeBackoffMs: 1_000, maxProbeBackoffMs: 4_000 });
    let now = 0;
    for (let round = 0; round < 5; round++) {
      now = forceFallback(guard, 14, now);
      now += 4_000; // past every possible backoff
      expect(guard.tick(now).changed).toBe(true); // the probe starts no matter how far the backoff grew
      now += 16.67;
      guard.record(14, now);
      now += 16.67;
      guard.record(14, now);
    }
    expect(guard.current).toBe('fallback');
  });
});

describe('summarise', () => {
  it('reports the NaN aggregate for an empty window rather than confident zeros', () => {
    const a = summarise(new SampleWindow(4));
    expect(a.samples).toBe(0);
    expect(a.mean).toBeNaN();
    expect(a.p50).toBeNaN();
    expect(a.p95).toBeNaN();
    expect(a.max).toBeNaN();
  });

  it('reads percentiles, mean and max off a populated window', () => {
    const w = new SampleWindow(8);
    for (const v of [1, 1, 1, 1, 2, 3, 100, 200]) w.push(v);
    const a = summarise(w);
    expect(a.samples).toBe(8);
    expect(a.max).toBe(200);
    expect(a.p50).toBe(1.5); // even count: the median interpolates between the two middle samples
    expect(a.p95).toBeGreaterThan(100);
    expect(a.mean).toBeCloseTo(309 / 8, 12);
  });
});
