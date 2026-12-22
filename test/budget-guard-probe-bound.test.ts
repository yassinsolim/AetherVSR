import { describe, expect, it } from 'vitest';
import { BudgetGuard } from '../src/core/upscale/budget-guard.js';

/** Drives a fresh guard into fallback and on into its first probe. */
function probingGuard(probePatience: number): { guard: BudgetGuard; now: number } {
  const guard = new BudgetGuard({ window: 1, dwell: 2, probePatience, probeBackoffMs: 50 });
  let now = 0;
  while (guard.current === 'neural') guard.record(14, (now += 16));
  now += 50;
  expect(guard.tick(now)).toMatchObject({ state: 'neural', changed: true, probing: true });
  return { guard, now };
}

describe('BudgetGuard probe patience', () => {
  it('ends a probe that alternates between over budget and recovered', () => {
    const { guard, now } = probingGuard(5);
    let misses = 0;
    let t = now;
    // 12 ms is over failMs, 5 ms is under recoverMs: neither ever holds for dwell.
    for (let i = 0; i < 100 && guard.current === 'neural'; i++) {
      const over = i % 2 === 0;
      if (over) misses++;
      guard.record(over ? 12 : 5, (t += 16));
    }
    expect(guard.current).toBe('fallback');
    expect(misses).toBe(5);
    // An abandoned probe doubles the backoff like any other failed probe.
    expect(guard.tick(t + 99).changed).toBe(false);
    expect(guard.tick(t + 100).changed).toBe(true);
  });

  it('counts over-budget and in-between evaluations against the same allowance', () => {
    const { guard, now } = probingGuard(4);
    let t = now;
    for (const ms of [12, 8.5, 12]) {
      expect(guard.record(ms, (t += 16)).changed).toBe(false);
    }
    expect(guard.record(8.5, (t += 16))).toMatchObject({ state: 'fallback', changed: true });
  });

  it('does not spend patience outside a probe', () => {
    const guard = new BudgetGuard({ window: 1, dwell: 2, probePatience: 2 });
    for (let i = 0; i < 20; i++) guard.record(i % 2 === 0 ? 12 : 5, i * 16);
    expect(guard.current).toBe('neural');
  });
});
