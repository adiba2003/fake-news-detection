(() => {
  const HISTORY_KEY = "verilens_recent_checks_v1";
  const THEME_KEY = "verilens_theme";
  const GAUGE_CIRC = 2 * Math.PI * 50;

  let cachedSamples = [];
  let sampleCursor = { real: 0, fake: 0 };
  let lastBatchResults = [];
  let metricsLoaded = false;

  const $ = (sel) => document.querySelector(sel);
  const $$ = (sel) => Array.from(document.querySelectorAll(sel));

  // Theme
  const savedTheme = localStorage.getItem(THEME_KEY) || "light";
  applyTheme(savedTheme);

  function applyTheme(theme) {
    document.documentElement.setAttribute("data-theme", theme);
    localStorage.setItem(THEME_KEY, theme);
    const moon = $("#theme-icon-moon");
    const sun = $("#theme-icon-sun");
    if (theme === "dark") {
      moon.classList.add("hidden");
      sun.classList.remove("hidden");
    } else {
      moon.classList.remove("hidden");
      sun.classList.add("hidden");
    }
  }

  $("#theme-toggle").addEventListener("click", () => {
    const next = document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark";
    applyTheme(next);
  });

  // Tabs
  $$(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.tab;
      $$(".tab-btn").forEach((b) => {
        const active = b === btn;
        b.classList.toggle("active", active);
        b.setAttribute("aria-selected", String(active));
      });
      $$(".tab-panel").forEach((panel) => {
        panel.classList.toggle("active", panel.id === `tab-${target}`);
      });
      if (target === "metrics" && !metricsLoaded) {
        loadMetrics();
      }
    });
  });

  // Word counter
  const titleInput = $("#article-title");
  const textInput = $("#article-text");
  const wordCounter = $("#live-word-count");

  function updateWordCount() {
    const text = `${titleInput.value} ${textInput.value}`.trim();
    const count = text ? text.split(/\s+/).length : 0;
    wordCounter.textContent = `${count} word${count === 1 ? "" : "s"}`;
  }
  titleInput.addEventListener("input", updateWordCount);
  textInput.addEventListener("input", updateWordCount);

  // Samples
  fetch("/api/samples")
    .then((r) => r.json())
    .then((d) => {
      cachedSamples = d.samples || [];
    })
    .catch(() => {});

  $$("[data-sample-type]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const kind = btn.dataset.sampleType.toUpperCase();
      const matching = cachedSamples.filter((s) => s.ground_truth === kind);
      if (!matching.length) return;
      const idx = sampleCursor[btn.dataset.sampleType] % matching.length;
      sampleCursor[btn.dataset.sampleType] = idx + 1;
      const sample = matching[idx];
      titleInput.value = sample.title || "";
      textInput.value = sample.text || "";
      updateWordCount();
      runPrediction();
    });
  });

  $("#clear-input-btn").addEventListener("click", () => {
    titleInput.value = "";
    textInput.value = "";
    updateWordCount();
    $("#predict-error").classList.add("hidden");
  });

  // Predict form
  $("#predict-form").addEventListener("submit", (e) => {
    e.preventDefault();
    runPrediction();
  });

  async function runPrediction() {
    const errBox = $("#predict-error");
    const btn = $("#analyze-btn");
    const spinner = btn.querySelector(".spinner");
    const label = btn.querySelector(".btn-label");

    errBox.classList.add("hidden");
    btn.disabled = true;
    spinner.classList.remove("hidden");
    label.textContent = "Analyzing...";

    try {
      const res = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          title: titleInput.value.trim(),
          text: textInput.value.trim(),
        }),
      });
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.error || "Prediction failed.");
      }
      renderResult(data);
      saveHistory({
        title: titleInput.value.trim() || textInput.value.trim().slice(0, 72),
        verdict: data.verdict,
        fake_probability: data.fake_probability,
        real_probability: data.real_probability,
        timestamp: new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }),
      });
    } catch (err) {
      errBox.textContent = err.message;
      errBox.classList.remove("hidden");
    } finally {
      btn.disabled = false;
      spinner.classList.add("hidden");
      label.textContent = "Analyze Credibility";
    }
  }

  function renderResult(data) {
    $("#empty-result").classList.add("hidden");
    $("#result-content").classList.remove("hidden");

    const card = $("#verdict-card");
    const badge = $("#verdict-badge");
    const gauge = $("#gauge-fill");

    card.classList.remove("is-real", "is-fake", "is-uncertain");
    badge.classList.remove("real", "fake", "uncertain");

    let cls = "uncertain";
    let color = "var(--warn)";
    let headline = "Mixed linguistic signals — verify manually.";

    if (data.verdict === "LIKELY REAL") {
      cls = "real";
      color = "var(--real)";
      headline = "Language resembles verified reporting.";
    } else if (data.verdict === "LIKELY FAKE") {
      cls = "fake";
      color = "var(--fake)";
      headline = "Language shows strong fake-news signals.";
    }

    card.classList.add(`is-${cls}`);
    badge.classList.add(cls);
    badge.textContent = data.verdict;
    $("#verdict-headline").textContent = headline;
    $("#verdict-meta").textContent = `Model: ${data.model_name} · ${data.confidence_band} confidence · ${data.cleaned_token_count} analyzed tokens`;

    const pct = Math.round(data.confidence * 100);
    $("#gauge-pct").textContent = `${pct}%`;
    gauge.style.stroke = color;
    gauge.style.strokeDashoffset = String(GAUGE_CIRC * (1 - data.confidence));

    const realPct = (data.real_probability * 100).toFixed(1);
    const fakePct = (data.fake_probability * 100).toFixed(1);
    $("#real-bar").style.width = `${realPct}%`;
    $("#fake-bar").style.width = `${fakePct}%`;
    $("#real-pct").textContent = `${realPct}%`;
    $("#fake-pct").textContent = `${fakePct}%`;

    const warnBox = $("#warnings-box");
    if (data.warnings && data.warnings.length) {
      warnBox.innerHTML = data.warnings.map((w) => `<p>⚠ ${escapeHtml(w)}</p>`).join("");
      warnBox.classList.remove("hidden");
    } else {
      warnBox.classList.add("hidden");
    }

    renderSignals("#real-signals", data.real_signals || [], "real");
    renderSignals("#fake-signals", data.fake_signals || [], "fake");
    renderStyle(data.style_features || {});
  }

  function renderSignals(selector, items, kind) {
    const container = $(selector);
    if (!items.length) {
      container.innerHTML = `<p class="muted small">No strong ${kind} tokens found.</p>`;
      return;
    }
    const maxVal = Math.max(...items.map((i) => i.contribution), 0.0001);
    container.innerHTML = items
      .map((item) => {
        const width = Math.max(8, Math.round((item.contribution / maxVal) * 100));
        return `
          <div class="signal-item">
            <div class="signal-item-head">
              <span class="signal-term">${escapeHtml(item.term)}</span>
              <span class="signal-score">${item.contribution.toFixed(3)}</span>
            </div>
            <div class="signal-bar-track">
              <div class="signal-bar-fill ${kind}" style="width:${width}%"></div>
            </div>
          </div>`;
      })
      .join("");
  }

  function renderStyle(sf) {
    const grid = $("#style-grid");
    const stats = [
      { label: "Sensationalism", val: `${sf.sensationalism_score ?? 0}/100` },
      { label: "Word Count", val: sf.word_count ?? 0 },
      { label: "ALL-CAPS Words", val: sf.all_caps_words ?? 0 },
      { label: "Exclamations (!)", val: sf.exclamation_count ?? 0 },
    ];
    grid.innerHTML = stats
      .map(
        (s) => `
        <div class="style-stat">
          <span class="style-stat-label">${s.label}</span>
          <span class="style-stat-val">${s.val}</span>
        </div>`
      )
      .join("");

    const cb = $("#clickbait-box");
    const cues = sf.clickbait_cues || [];
    if (cues.length) {
      cb.innerHTML =
        `Clickbait / hype cues detected: ` +
        cues.map((c) => `<span class="cue-pill">${escapeHtml(c)}</span>`).join("");
      cb.classList.remove("hidden");
    } else {
      cb.classList.add("hidden");
    }
  }

  // History
  function loadHistory() {
    try {
      return JSON.parse(localStorage.getItem(HISTORY_KEY) || "[]");
    } catch {
      return [];
    }
  }

  function saveHistory(entry) {
    const list = [entry, ...loadHistory()].slice(0, 8);
    localStorage.setItem(HISTORY_KEY, JSON.stringify(list));
    renderHistory();
  }

  function renderHistory() {
    const list = loadHistory();
    const card = $("#history-card");
    const container = $("#history-list");
    if (!list.length) {
      card.classList.add("hidden");
      return;
    }
    card.classList.remove("hidden");
    container.innerHTML = list
      .map((item) => {
        const cls = item.verdict === "LIKELY REAL" ? "real" : item.verdict === "LIKELY FAKE" ? "fake" : "uncertain";
        return `
          <div class="history-row">
            <span class="history-title">${escapeHtml(item.title)}</span>
            <span class="verdict-badge ${cls}">${escapeHtml(item.verdict)}</span>
            <span class="mono-meta">${Math.round(item.fake_probability * 100)}% fake</span>
            <span class="muted small">${escapeHtml(item.timestamp)}</span>
          </div>`;
      })
      .join("");
  }

  $("#clear-history-btn").addEventListener("click", () => {
    localStorage.removeItem(HISTORY_KEY);
    renderHistory();
  });

  renderHistory();

  // Batch check
  const csvInput = $("#csv-file-input");
  const csvLabel = $("#csv-file-label");
  const dropzone = $("#csv-dropzone");

  csvInput.addEventListener("change", () => {
    csvLabel.textContent = csvInput.files[0] ? csvInput.files[0].name : "Choose a CSV file";
  });

  ["dragenter", "dragover"].forEach((ev) => {
    dropzone.addEventListener(ev, (e) => {
      e.preventDefault();
      dropzone.classList.add("dragover");
    });
  });
  ["dragleave", "drop"].forEach((ev) => {
    dropzone.addEventListener(ev, (e) => {
      e.preventDefault();
      dropzone.classList.remove("dragover");
    });
  });
  dropzone.addEventListener("drop", (e) => {
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      csvInput.files = e.dataTransfer.files;
      csvLabel.textContent = e.dataTransfer.files[0].name;
    }
  });

  $("#batch-text-btn").addEventListener("click", async () => {
    const raw = $("#batch-textarea").value.trim();
    if (!raw) {
      showBatchError("Please paste at least one headline or paragraph.");
      return;
    }
    await runBatchRequest({
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ items: raw }),
    });
  });

  $("#batch-csv-btn").addEventListener("click", async () => {
    if (!csvInput.files || !csvInput.files[0]) {
      showBatchError("Please select a CSV file first.");
      return;
    }
    const fd = new FormData();
    fd.append("file", csvInput.files[0]);
    await runBatchRequest({ method: "POST", body: fd });
  });

  function showBatchError(msg) {
    const box = $("#batch-error");
    box.textContent = msg;
    box.classList.remove("hidden");
  }

  async function runBatchRequest(options) {
    $("#batch-error").classList.add("hidden");
    try {
      const res = await fetch("/api/batch", options);
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Batch prediction failed.");
      lastBatchResults = data.results || [];
      renderBatchResults(data);
    } catch (err) {
      showBatchError(err.message);
    }
  }

  function renderBatchResults(data) {
    const s = data.summary;
    $("#batch-results-card").classList.remove("hidden");
    $("#batch-summary-line").textContent =
      `Processed ${s.total} rows (${s.ok} succeeded): ${s.real_count} REAL · ${s.fake_count} FAKE · ${s.uncertain_count} uncertain`;

    $("#batch-tbody").innerHTML = (data.results || [])
      .map((r, i) => {
        const excerpt = r.title ? `${r.title} — ${r.preview}` : r.preview;
        if (r.status !== "ok") {
          return `
            <tr>
              <td>${i + 1}</td>
              <td>${escapeHtml(excerpt)}</td>
              <td colspan="4" class="muted small">Skipped: ${escapeHtml(r.error)}</td>
            </tr>`;
        }
        const cls = r.verdict === "LIKELY REAL" ? "real" : r.verdict === "LIKELY FAKE" ? "fake" : "uncertain";
        const topSignal =
          r.label === "FAKE"
            ? r.fake_signals?.[0]?.term || "—"
            : r.real_signals?.[0]?.term || "—";
        return `
          <tr>
            <td>${i + 1}</td>
            <td>${escapeHtml(excerpt)}</td>
            <td><span class="verdict-badge ${cls}">${escapeHtml(r.verdict)}</span></td>
            <td class="mono-meta">${(r.real_probability * 100).toFixed(1)}%</td>
            <td class="mono-meta">${(r.fake_probability * 100).toFixed(1)}%</td>
            <td><code>${escapeHtml(topSignal)}</code></td>
          </tr>`;
      })
      .join("");
  }

  $("#export-csv-btn").addEventListener("click", () => {
    if (!lastBatchResults.length) return;
    const header = ["index", "title", "preview", "verdict", "label", "real_probability", "fake_probability"];
    const rows = lastBatchResults.map((r) =>
      header.map((k) => `"${String(r[k] ?? "").replace(/"/g, '""')}"`).join(",")
    );
    const blob = new Blob([[header.join(","), ...rows].join("\n")], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "fake_news_batch_results.csv";
    a.click();
    URL.revokeObjectURL(url);
  });

  // Metrics tab
  async function loadMetrics() {
    try {
      const res = await fetch("/api/metrics");
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Unable to load metrics.");
      metricsLoaded = true;
      renderMetrics(data);
    } catch (err) {
      $("#metrics-loading").textContent = err.message;
    }
  }

  function renderMetrics(data) {
    $("#metrics-loading").classList.add("hidden");
    $("#metrics-content").classList.remove("hidden");
    $("#header-model-name").textContent = data.best_model_name;
    $("#metrics-trained-at").textContent = `Trained ${data.trained_at}`;

    const best = data.models.find((m) => m.name === data.best_model_name) || data.models[0];
    const ds = data.dataset_summary;

    const kpis = [
      { label: "Best Model", value: best.name.replace(" (Calibrated)", ""), sub: `${data.vocabulary_size.toLocaleString()} TF-IDF n-grams` },
      { label: "Test F1-Score", value: `${(best.test_f1 * 100).toFixed(2)}%`, sub: `95% CI: ${(best.test_f1_ci95[0] * 100).toFixed(1)}–${(best.test_f1_ci95[1] * 100).toFixed(1)}%` },
      { label: "ROC-AUC", value: `${(best.test_roc_auc * 100).toFixed(2)}%`, sub: `PR-AUC: ${(best.test_pr_auc * 100).toFixed(2)}%` },
      { label: "Unique Articles", value: ds.final_rows.toLocaleString(), sub: `${ds.train_rows} train · ${ds.test_rows} test` },
    ];
    $("#metrics-kpi-grid").innerHTML = kpis
      .map(
        (k) => `
        <div class="kpi-card">
          <div class="kpi-label">${escapeHtml(k.label)}</div>
          <div class="kpi-value">${escapeHtml(String(k.value))}</div>
          <div class="kpi-sub">${escapeHtml(k.sub)}</div>
        </div>`
      )
      .join("");

    $("#models-tbody").innerHTML = data.models
      .map((m) => {
        const isWin = m.name === data.best_model_name;
        return `
          <tr class="${isWin ? "winner-row" : ""}">
            <td>${escapeHtml(m.name)}${isWin ? " ★" : ""}</td>
            <td class="mono-meta">${m.cv_f1_mean.toFixed(4)} ± ${m.cv_f1_std.toFixed(4)}</td>
            <td class="mono-meta">${m.test_accuracy.toFixed(4)}</td>
            <td class="mono-meta">${m.test_precision.toFixed(4)}</td>
            <td class="mono-meta">${m.test_recall.toFixed(4)}</td>
            <td class="mono-meta">${m.test_f1.toFixed(4)} [${m.test_f1_ci95[0].toFixed(3)}, ${m.test_f1_ci95[1].toFixed(3)}]</td>
            <td class="mono-meta">${m.test_roc_auc.toFixed(4)}</td>
            <td class="mono-meta">${m.test_pr_auc.toFixed(4)}</td>
            <td class="mono-meta">${m.model_size_mb.toFixed(2)} MB</td>
            <td class="mono-meta">${m.inference_ms_per_article.toFixed(3)} ms</td>
          </tr>`;
      })
      .join("");

    $("#slice-tbody").innerHTML = (data.slice_analysis || [])
      .map(
        (s) => `
        <tr>
          <td>${escapeHtml(s.slice)}</td>
          <td class="mono-meta">${s.count}</td>
          <td class="mono-meta">${s.accuracy.toFixed(4)}</td>
          <td class="mono-meta">${s.f1.toFixed(4)}</td>
          <td class="mono-meta">${s.roc_auc !== null ? s.roc_auc.toFixed(4) : "—"}</td>
        </tr>`
      )
      .join("");

    const auditItems = [
      ["Raw Rows", ds.raw_rows.toLocaleString()],
      ["Final Clean Rows", ds.final_rows.toLocaleString()],
      ["REAL Articles", ds.real_count.toLocaleString()],
      ["FAKE Articles", ds.fake_count.toLocaleString()],
      ["Duplicates Dropped", ds.dropped_duplicate_rows.toLocaleString()],
      ["Avg Words / Article", ds.avg_word_count],
      ["Missing Titles", ds.missing_title_before],
      ["Missing Texts", ds.missing_text_before],
    ];
    $("#dataset-audit-grid").innerHTML = auditItems
      .map(
        ([label, val]) => `
        <div class="style-stat">
          <span class="style-stat-label">${label}</span>
          <span class="style-stat-val">${val}</span>
        </div>`
      )
      .join("");
  }

  // Lightbox
  const lightbox = $("#lightbox");
  const lightboxImg = $("#lightbox-img");
  $$(".chart-card").forEach((card) => {
    card.addEventListener("click", () => {
      lightboxImg.src = card.dataset.zoomSrc;
      lightbox.classList.remove("hidden");
    });
  });
  $("#lightbox-close").addEventListener("click", () => lightbox.classList.add("hidden"));
  lightbox.addEventListener("click", (e) => {
    if (e.target === lightbox) lightbox.classList.add("hidden");
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") lightbox.classList.add("hidden");
  });

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }
})();
