import './broker.js';

// The player's URL names the tab to return to. A service worker loses its
// variables whenever Chrome stops it, and one variable cannot serve two players.
chrome.runtime.onMessage.addListener((message: unknown, sender, sendResponse) => {
  if (sender.id !== chrome.runtime.id || sender.url !== chrome.runtime.getURL('launcher.html')) return false;
  if (!message || typeof message !== 'object' || !('type' in message) || message.type !== 'research.open' ||
    !('surface' in message) || !['tab', 'window'].includes(String(message.surface))) return false;
  void (async () => {
    const selected = (await chrome.tabs.query({ active: true, currentWindow: true }))[0];
    const player = new URL(chrome.runtime.getURL('player.html'));
    if (selected?.id !== undefined) player.searchParams.set('source', String(selected.id));
    const url = player.href;
    if (message.surface === 'window') return chrome.windows.create({ url, type: 'popup', width: 1000, height: 760 });
    return chrome.tabs.create({ url });
  })().then(result => sendResponse(result ? { ok: true, id: result.id } : { ok: false, error: 'Player surface was not created' }), error => sendResponse({ ok: false, error: String(error) }));
  return true;
});
chrome.runtime.onMessage.addListener((message: unknown, sender, sendResponse) => {
  if (sender.id !== chrome.runtime.id || !sender.url || sender.url.split('?')[0] !== chrome.runtime.getURL('player.html') ||
    !message || typeof message !== 'object' || !('type' in message) || message.type !== 'research.return') return false;
  const source = /^\d+$/.exec(new URL(sender.url).searchParams.get('source') ?? '');
  if (!source) { sendResponse({ ok: false, error: 'No selected source tab' }); return false; }
  void (async () => {
    const tab = await chrome.tabs.update(Number(source[0]), { active: true });
    // Activating a tab does not raise its window, which the window player hides.
    if (tab) await chrome.windows.update(tab.windowId, { focused: true });
  })().then(() => sendResponse({ ok: true }), error => sendResponse({ ok: false, error: String(error) }));
  return true;
});