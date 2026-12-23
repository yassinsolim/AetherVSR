/**
 * Tracks launches so a teardown that starts while one is in flight can wait for
 * it. A resource that arrives after `stopping()` turns true is closed, never
 * returned; without waiting on `settled()`, `process.exit` would orphan it.
 */
export function launchGuard(stopping) {
  const inFlight = new Set();
  return {
    /** `wait` applies the caller's deadline to the launch. */
    async launch(create, label, wait) {
      let abandoned = false;
      const pending = Promise.resolve().then(create).then(async resource => {
        if (abandoned || stopping()) { await resource.close(); throw new Error(`Late ${label} closed`); }
        return resource;
      });
      const settled = pending.then(() => {}, () => {}).then(() => { inFlight.delete(settled); });
      inFlight.add(settled);
      try { return await wait(pending); } catch (error) { abandoned = true; throw error; }
    },
    settled: () => Promise.all(inFlight),
  };
}
