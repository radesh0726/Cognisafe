const API_URL = "http://127.0.0.1:8000";
const MAX_HISTORY = 50;

const BADGES = {
  SAFE: { text: "OK", color: "#22c55e" },
  SUSPICIOUS: { text: "!", color: "#eab308" },
  MALICIOUS: { text: "X", color: "#ef4444" },
  UNVERIFIED: { text: "?", color: "#9ca3af" },
  ERROR: { text: "-", color: "#6b7280" },
};

function isScannable(url) {
  if (!url || !/^https?:\/\//i.test(url)) return false;
  try {
    const host = new URL(url).hostname;
    return host !== "127.0.0.1" && host !== "localhost";
  } catch (error) {
    return false;
  }
}

// Only the address without its query part is stored, to protect privacy.
function safeLabel(url) {
  const parsed = new URL(url);
  return parsed.origin + parsed.pathname;
}

async function scanUrl(url) {
  const response = await fetch(`${API_URL}/api/scan/url`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ url: url }),
  });
  if (!response.ok) throw new Error("status " + response.status);
  return response.json();
}

async function saveHistory(entry) {
  const data = await chrome.storage.local.get("history");
  const history = data.history || [];
  history.unshift(entry);
  await chrome.storage.local.set({ history: history.slice(0, MAX_HISTORY) });
}

async function handleTab(tabId, url) {
  if (!isScannable(url)) return;

  const label = safeLabel(url);
  const stored = await chrome.storage.local.get("tab_" + tabId);
  const previous = stored["tab_" + tabId];
  if (previous && previous.url === label && !previous.error) return;

  let entry;
  try {
    const result = await scanUrl(url);
    entry = {
      url: label,
      verdict: String(result.verdict || "UNVERIFIED").toUpperCase(),
      risk_score: result.risk_score,
      reasons: (result.reasons || []).slice(0, 3),
      recommended_action: result.recommended_action || "",
      time: new Date().toISOString(),
      error: null,
    };
  } catch (error) {
    entry = {
      url: label,
      verdict: "ERROR",
      risk_score: null,
      reasons: [],
      recommended_action: "",
      time: new Date().toISOString(),
      error: "COGNISAFE backend is not reachable. Is it running?",
    };
  }

  await chrome.storage.local.set({ ["tab_" + tabId]: entry });

  const badge = BADGES[entry.verdict] || BADGES.UNVERIFIED;
  chrome.action.setBadgeText({ tabId: tabId, text: badge.text });
  chrome.action.setBadgeBackgroundColor({ tabId: tabId, color: badge.color });

  if (entry.verdict === "SUSPICIOUS" || entry.verdict === "MALICIOUS") {
    chrome.notifications.create({
      type: "basic",
      iconUrl: "icon.png",
      title: "COGNISAFE: " + entry.verdict,
      message: (entry.reasons[0] || entry.recommended_action || "Be careful on this page.").slice(0, 200),
    });
  }

  if (!entry.error) await saveHistory(entry);
}

chrome.tabs.onUpdated.addListener((tabId, changeInfo, tab) => {
  if (changeInfo.status === "complete") handleTab(tabId, tab.url);
});

chrome.tabs.onRemoved.addListener((tabId) => {
  chrome.storage.local.remove("tab_" + tabId);
});