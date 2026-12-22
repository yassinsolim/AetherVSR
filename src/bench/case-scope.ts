/**
 * What one benchmark case holds on the shared device: its GPU resources and its
 * open error scopes.
 *
 * Sweeps deliberately include configurations a shader builder rejects by
 * throwing. An error scope left open by such a case keeps capturing validation
 * errors on the device long after it, so a later failure is never reported.
 */
export class CaseScope {
  private readonly owned: { destroy(): void }[] = [];
  private openErrorScopes = 0;

  constructor(private readonly device: GPUDevice) {}

  /** Registers a resource for destruction when the case ends, however it ends. */
  own<Resource extends { destroy(): void }>(resource: Resource): Resource {
    this.owned.push(resource);
    return resource;
  }

  pushErrorScope(filter: GPUErrorFilter): void {
    this.device.pushErrorScope(filter);
    this.openErrorScopes++;
  }

  popErrorScope(): Promise<GPUError | null> {
    this.openErrorScopes--;
    return this.device.popErrorScope();
  }

  async release(): Promise<void> {
    for (const resource of this.owned) resource.destroy();
    this.owned.length = 0;
    // Popping rejects on a lost device. The case's own error is the useful one.
    while (this.openErrorScopes > 0) await this.popErrorScope().catch(() => null);
  }
}

/** Runs one case and releases everything it registered, including when it throws. */
export async function withCaseScope<Result>(
  device: GPUDevice,
  body: (scope: CaseScope) => Promise<Result>,
): Promise<Result> {
  const scope = new CaseScope(device);
  try {
    return await body(scope);
  } finally {
    await scope.release();
  }
}
