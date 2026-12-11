// Service worker: before a top-level navigation completes, ask the local API about the URL.
// If the verdict is "phishing", redirect the tab to a warning page (the user can still proceed).
const API = "http://localhost:8000/check-url";
const allowOnce = new Set();          // URLs the user chose to open anyway (this session)

chrome.webNavigation.onBeforeNavigate.addListener(async (details) => {
  if (details.frameId !== 0) return;                       // only top-level pages
  const url = details.url;
  if (!/^https?:/.test(url) || url.startsWith(API) || allowOnce.has(url)) return;
  try {
    const res = await fetch(API, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ url })
    });
    if (!res.ok) return;                                   // fail open if the API is down
    const r = await res.json();
    if (r.verdict === "phishing") {
      const warn = chrome.runtime.getURL("warning.html") +
        `?u=${encodeURIComponent(url)}&p=${r.probability}&why=${encodeURIComponent((r.reasons || []).join(" | "))}`;
      chrome.tabs.update(details.tabId, { url: warn });
    }
  } catch (e) {
    console.warn("Phishing URL Guard: API not reachable", e);
  }
});

chrome.runtime.onMessage.addListener((msg) => {
  if (msg && msg.type === "allow-once" && msg.url) allowOnce.add(msg.url);
});
