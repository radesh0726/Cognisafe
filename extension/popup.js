const COLORS = {
  SAFE: "#22c55e",
  SUSPICIOUS: "#eab308",
  MALICIOUS: "#ef4444",
  UNVERIFIED: "#9ca3af",
  ERROR: "#6b7280",
};

function show(entry) {
  const color = COLORS[entry.verdict] || COLORS.UNVERIFIED;
  const box = document.getElementById("verdict");
  const word = document.getElementById("verdict-word");
  box.style.borderColor = color;
  word.style.color = color;
  word.textContent = entry.verdict === "ERROR" ? "NOT CHECKED" : entry.verdict;
  document.getElementById("score").textContent =
    entry.risk_score !== null && entry.risk_score !== undefined ? "Risk score: " + entry.risk_score + "/100" : "";
  document.getElementById("url").textContent = entry.url || "";
  document.getElementById("action").textContent = entry.error || entry.recommended_action || "";

  const list = document.getElementById("reasons");
  list.textContent = "";
  (entry.reasons || []).forEach((reason) => {
    const li = document.createElement("li");
    li.textContent = reason;
    list.appendChild(li);
  });
}

async function start() {
  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
  const stored = tab ? await chrome.storage.local.get("tab_" + tab.id) : {};
  const entry = stored["tab_" + (tab ? tab.id : "")];

  if (entry) {
    show(entry);
  } else {
    document.getElementById("verdict-word").textContent = "NO RESULT";
    document.getElementById("action").textContent =
      "This page has not been scanned. Reload it, or open a normal http/https page.";
  }

  const data = await chrome.storage.local.get("history");
  const box = document.getElementById("history");
  (data.history || []).slice(0, 8).forEach((item) => {
    const row = document.createElement("div");
    row.className = "item";
    row.textContent = item.verdict + " - " + item.url;
    row.style.color = COLORS[item.verdict] || "#e6edf7";
    box.appendChild(row);
  });
  if (!(data.history || []).length) box.textContent = "Nothing yet.";
}

start();