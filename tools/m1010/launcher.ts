function send(message: Record<string, string>): void {
  const status = document.getElementById('status')!;
  void chrome.runtime.sendMessage(message).then((result: unknown) => { status.textContent = JSON.stringify(result); },
    (error: unknown) => { status.textContent = String(error); });
}

document.getElementById('acquire')!.addEventListener('click', () => { send({ type: 'research.acquire' }); });
for (const type of ['tab', 'window']) document.getElementById(type)!.addEventListener('click', () => { send({ type: 'research.open', surface: type }); });