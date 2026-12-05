(function () {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const lowConf = parseFloat(document.body.dataset.lowConf || "60");
  let chosen = null;
  let lastScannerId = null;
  let scannerPolled = false;   // true after the first poll has completed

  function el(tag, cls, text) {
    const e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text !== undefined) e.textContent = text;
    return e;
  }

  // ---------- result card ----------
  function renderResult(box, data, fresh) {
    box.replaceChildren();
    if (!data || data.error) {
      box.appendChild(el("div", "err", (data && data.error) || "Something went wrong."));
      return;
    }
    const wrap = el("div", fresh ? "fresh" : "");
    const big = el("div", "big");
    big.appendChild(el("span", "group", data.predicted));
    big.appendChild(el("span", "conf", data.confidence + "% confidence"));
    wrap.appendChild(big);
    if (data.low_confidence) {
      wrap.appendChild(el("div", "flag",
        "Low confidence (below " + lowConf + "%). The model is not sure about this image, so do not rely on this result."));
    }
    data.top3.forEach(function (t) {
      const bar = el("div", "bar");
      const fill = el("div", "fill", t.label + ": " + t.probability + "%");
      fill.style.width = Math.max(t.probability, 12) + "%";
      bar.appendChild(fill);
      wrap.appendChild(bar);
    });
    wrap.appendChild(el("div", "meta", new Date(data.created).toLocaleString() + " · " + data.source));
    box.appendChild(wrap);
  }

  // ---------- upload ----------
  const drop = $("drop"), fileInput = $("file"), preview = $("preview");

  function refreshButton() { $("predict").disabled = !(chosen && $("consent").checked); }

  function setFile(f) {
    if (!f) return;
    if (!f.type.startsWith("image/")) { renderResult($("result"), { error: "Please choose an image file." }); return; }
    chosen = f;
    preview.src = URL.createObjectURL(f);
    preview.hidden = false;
    $("drop-text").textContent = f.name;
    $("result").replaceChildren();
    refreshButton();
  }

  drop.addEventListener("click", function () { fileInput.click(); });
  drop.addEventListener("keydown", function (e) { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); fileInput.click(); } });
  fileInput.addEventListener("change", function () { setFile(fileInput.files[0]); });
  ["dragenter", "dragover"].forEach(function (ev) {
    drop.addEventListener(ev, function (e) { e.preventDefault(); drop.classList.add("over"); });
  });
  ["dragleave", "drop"].forEach(function (ev) {
    drop.addEventListener(ev, function (e) { e.preventDefault(); drop.classList.remove("over"); });
  });
  drop.addEventListener("drop", function (e) { setFile(e.dataTransfer.files[0]); });
  $("consent").addEventListener("change", refreshButton);

  $("predict").addEventListener("click", async function () {
    const box = $("result");
    box.replaceChildren(el("span", "spinner"), document.createTextNode("Analysing..."));
    $("predict").disabled = true;
    const form = new FormData();
    form.append("image", chosen);
    form.append("source", "upload");
    form.append("consent", "yes");
    try {
      const res = await fetch("/api/predict", { method: "POST", body: form });
      const data = await res.json();
      renderResult(box, data, true);
      loadHistory();
    } catch (e) {
      renderResult(box, { error: "Could not reach the server." });
    }
    refreshButton();
  });

  // ---------- history ----------
  async function loadHistory() {
    try {
      const rows = await (await fetch("/api/history?limit=15")).json();
      const body = $("history");
      body.replaceChildren();
      if (!rows.length) {
        const tr = el("tr"); const td = el("td", "empty", "No predictions yet."); td.colSpan = 5;
        tr.appendChild(td); body.appendChild(tr); return;
      }
      rows.forEach(function (r) {
        const tr = el("tr");
        tr.appendChild(el("td", "", new Date(r.created).toLocaleString()));
        const src = el("td"); src.appendChild(el("span", "tag", r.source)); tr.appendChild(src);
        tr.appendChild(el("td", "", r.predicted + (r.low_confidence ? " (low)" : "")));
        tr.appendChild(el("td", "", r.confidence + "%"));
        const second = r.top3[1];
        tr.appendChild(el("td", "", second ? second.label + " " + second.probability + "%" : "-"));
        body.appendChild(tr);
      });
    } catch (e) { /* offline: leave table as is */ }
  }

  $("clear").addEventListener("click", async function () {
    if (!confirm("Delete all saved predictions?")) return;
    await fetch("/api/history/clear", { method: "POST" });
    loadHistory();
  });

  // ---------- live scanner ----------
  async function pollScanner() {
    try {
      const data = await (await fetch("/api/latest?source=scanner")).json();
      const wasFirstPoll = !scannerPolled;
      scannerPolled = true;
      if (data && data.id && data.id !== lastScannerId) {
        const first = wasFirstPoll;
        lastScannerId = data.id;
        $("scanner-hint").textContent = first ? "Most recent scanner capture:" : "New scan received.";
        renderResult($("scanner-result"), data, !first);
        if (!first) loadHistory();
      }
    } catch (e) { /* server briefly unavailable */ }
  }

  loadHistory();
  pollScanner();
  setInterval(pollScanner, 2000);
})();
