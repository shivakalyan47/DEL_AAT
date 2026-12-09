const els = {
  statusBadge: document.getElementById("statusBadge"),
  deviceBadge: document.getElementById("deviceBadge"),
  setupAlert: document.getElementById("setupAlert"),
  setupErrorText: document.getElementById("setupErrorText"),
  reloadBtn: document.getElementById("reloadBtn"),
  predictForm: document.getElementById("predictForm"),
  dropZone: document.getElementById("dropZone"),
  imageInput: document.getElementById("imageInput"),
  dropPlaceholder: document.getElementById("dropPlaceholder"),
  previewWrapper: document.getElementById("previewWrapper"),
  imagePreview: document.getElementById("imagePreview"),
  fileNameLabel: document.getElementById("fileNameLabel"),
  imageDimsLabel: document.getElementById("imageDimsLabel"),
  groundTruthInput: document.getElementById("groundTruthInput"),
  predictBtn: document.getElementById("predictBtn"),
  clearBtn: document.getElementById("clearBtn"),
  trocrParams: document.getElementById("trocrParams"),
  crnnParams: document.getElementById("crnnParams"),
  modelDirLabel: document.getElementById("modelDirLabel"),
  resultsSection: document.getElementById("resultsSection"),
  winnerBanner: document.getElementById("winnerBanner"),
  trocrLatency: document.getElementById("trocrLatency"),
  crnnLatency: document.getElementById("crnnLatency"),
  trocrPredText: document.getElementById("trocrPredText"),
  crnnPredText: document.getElementById("crnnPredText"),
  trocrMetricsBox: document.getElementById("trocrMetricsBox"),
  crnnMetricsBox: document.getElementById("crnnMetricsBox"),
  trocrCharAcc: document.getElementById("trocrCharAcc"),
  crnnCharAcc: document.getElementById("crnnCharAcc"),
  trocrAccBar: document.getElementById("trocrAccBar"),
  crnnAccBar: document.getElementById("crnnAccBar"),
  trocrCer: document.getElementById("trocrCer"),
  crnnCer: document.getElementById("crnnCer"),
  trocrWer: document.getElementById("trocrWer"),
  crnnWer: document.getElementById("crnnWer"),
  trocrExact: document.getElementById("trocrExact"),
  crnnExact: document.getElementById("crnnExact"),
  trocrDiff: document.getElementById("trocrDiff"),
  crnnDiff: document.getElementById("crnnDiff"),
  trocrPrepImg: document.getElementById("trocrPrepImg"),
  crnnPrepImg: document.getElementById("crnnPrepImg"),
  historySection: document.getElementById("historySection"),
  historyBody: document.getElementById("historyBody"),
  clearHistoryBtn: document.getElementById("clearHistoryBtn"),
  benchmarkSection: document.getElementById("benchmarkSection"),
  benchmarkPartitionLabel: document.getElementById("benchmarkPartitionLabel"),
  benchmarkBody: document.getElementById("benchmarkBody"),
};

let selectedFile = null;
let backendLoaded = false;

function formatNumber(n) {
  return typeof n === "number" ? n.toLocaleString() : "—";
}

function escapeHtml(str) {
  return String(str)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function renderDiff(container, ops) {
  container.innerHTML = "";
  if (!ops || ops.length === 0) {
    container.textContent = "—";
    return;
  }
  for (const op of ops) {
    const span = document.createElement("span");
    if (op.op === "equal") {
      span.className = "diff-eq";
      span.textContent = op.text;
    } else if (op.op === "replace") {
      span.className = "diff-rep";
      span.textContent = op.text || "∅";
      span.title = `Expected "${op.expected}", got "${op.text}"`;
    } else if (op.op === "insert") {
      span.className = "diff-ins";
      span.textContent = op.text;
      span.title = `Extra character "${op.text}"`;
    } else if (op.op === "delete") {
      span.className = "diff-del";
      span.textContent = op.expected;
      span.title = `Missing character "${op.expected}"`;
    }
    container.appendChild(span);
  }
}

async function fetchStatus() {
  try {
    const res = await fetch("/api/status");
    const data = await res.json();
    backendLoaded = Boolean(data.loaded);

    els.deviceBadge.textContent = `Device: ${String(data.device || "cpu").toUpperCase()}`;
    els.trocrParams.textContent = formatNumber(data.trocr?.total_params);
    els.crnnParams.textContent = formatNumber(data.crnn?.total_params);
    els.modelDirLabel.textContent = data.model_dir || "Not found";

    if (backendLoaded) {
      els.statusBadge.textContent = "Models Ready";
      els.statusBadge.className = "pill pill-ok";
      els.setupAlert.classList.add("hidden");
    } else {
      els.statusBadge.textContent = "Models Not Loaded";
      els.statusBadge.className = "pill pill-error";
      els.setupErrorText.textContent = data.error || "Deliverables folder not found.";
      els.setupAlert.classList.remove("hidden");
    }

    if (Array.isArray(data.comparison_rows) && data.comparison_rows.length > 0) {
      els.benchmarkBody.innerHTML = data.comparison_rows
        .map(
          (row) => `
          <tr>
            <td>${escapeHtml(row.Metric ?? "")}</td>
            <td>${escapeHtml(row.TrOCR ?? "")}</td>
            <td>${escapeHtml(row.CRNN ?? "")}</td>
          </tr>`
        )
        .join("");
      if (data.run_config) {
        els.benchmarkPartitionLabel.textContent =
          `Train ${data.run_config.train_n} / Val ${data.run_config.val_n} / Test ${data.run_config.test_n} (seed=${data.run_config.seed})`;
      }
      els.benchmarkSection.classList.remove("hidden");
    }
    updatePredictButtonState();
  } catch (err) {
    els.statusBadge.textContent = "Backend Offline";
    els.statusBadge.className = "pill pill-error";
    els.setupErrorText.textContent =
      "Cannot reach local FastAPI server. Start it with: python webapp/server.py";
    els.setupAlert.classList.remove("hidden");
  }
}

function updatePredictButtonState() {
  els.predictBtn.disabled = !(selectedFile && backendLoaded);
}

function setSelectedFile(file) {
  if (!file) return;
  selectedFile = file;
  els.fileNameLabel.textContent = file.name;

  const reader = new FileReader();
  reader.onload = (e) => {
    els.imagePreview.src = e.target.result;
    els.imagePreview.onload = () => {
      els.imageDimsLabel.textContent = `${els.imagePreview.naturalWidth} × ${els.imagePreview.naturalHeight}px`;
    };
    els.dropPlaceholder.classList.add("hidden");
    els.previewWrapper.classList.remove("hidden");
  };
  reader.readAsDataURL(file);
  updatePredictButtonState();
}

function clearForm() {
  selectedFile = null;
  els.imageInput.value = "";
  els.groundTruthInput.value = "";
  els.dropPlaceholder.classList.remove("hidden");
  els.previewWrapper.classList.add("hidden");
  els.resultsSection.classList.add("hidden");
  updatePredictButtonState();
}

function populateModelCard(prefix, modelData, hasGt) {
  const predEl = els[`${prefix}PredText`];
  const latEl = els[`${prefix}Latency`];
  const boxEl = els[`${prefix}MetricsBox`];

  predEl.textContent = modelData.prediction || "(empty)";
  latEl.textContent = `${modelData.latency_ms.toFixed(1)} ms`;

  if (hasGt && modelData.metrics) {
    const m = modelData.metrics;
    els[`${prefix}CharAcc`].textContent = `${m.char_accuracy_pct.toFixed(2)}%`;
    els[`${prefix}AccBar`].style.width = `${Math.min(100, Math.max(0, m.char_accuracy_pct))}%`;
    els[`${prefix}Cer`].textContent = `${m.cer_pct.toFixed(2)}%`;
    els[`${prefix}Wer`].textContent = `${m.wer_pct.toFixed(2)}%`;

    const exactEl = els[`${prefix}Exact`];
    exactEl.textContent = m.exact_match ? "Yes (100%)" : "No";
    exactEl.className = m.exact_match ? "match-yes" : "match-no";

    renderDiff(els[`${prefix}Diff`], m.diff);
    boxEl.classList.remove("hidden");
  } else {
    boxEl.classList.add("hidden");
  }
}

function appendHistoryRow(fileName, data) {
  const gt = data.comparison.has_ground_truth ? data.comparison.ground_truth : "—";
  const trAcc = data.trocr.metrics
    ? `${data.trocr.metrics.char_accuracy_pct.toFixed(1)}% (CER ${data.trocr.metrics.cer_pct.toFixed(1)}%)`
    : `${data.trocr.latency_ms.toFixed(0)} ms`;
  const crAcc = data.crnn.metrics
    ? `${data.crnn.metrics.char_accuracy_pct.toFixed(1)}% (CER ${data.crnn.metrics.cer_pct.toFixed(1)}%)`
    : `${data.crnn.latency_ms.toFixed(0)} ms`;

  const tr = document.createElement("tr");
  tr.innerHTML = `
    <td>${escapeHtml(fileName)}</td>
    <td class="kannada-text">${escapeHtml(gt)}</td>
    <td class="kannada-text">${escapeHtml(data.trocr.prediction || "—")}</td>
    <td class="kannada-text">${escapeHtml(data.crnn.prediction || "—")}</td>
    <td>${escapeHtml(trAcc)}</td>
    <td>${escapeHtml(crAcc)}</td>
    <td>${escapeHtml(data.comparison.faster_model)}</td>
  `;
  els.historyBody.prepend(tr);
  els.historySection.classList.remove("hidden");
}

els.imageInput.addEventListener("change", (e) => {
  if (e.target.files?.[0]) setSelectedFile(e.target.files[0]);
});

els.dropZone.addEventListener("dragover", (e) => {
  e.preventDefault();
  els.dropZone.classList.add("drag-over");
});

els.dropZone.addEventListener("dragleave", () => {
  els.dropZone.classList.remove("drag-over");
});

els.dropZone.addEventListener("drop", (e) => {
  e.preventDefault();
  els.dropZone.classList.remove("drag-over");
  const file = e.dataTransfer?.files?.[0];
  if (file) setSelectedFile(file);
});

els.clearBtn.addEventListener("click", clearForm);

els.clearHistoryBtn.addEventListener("click", () => {
  els.historyBody.innerHTML = "";
  els.historySection.classList.add("hidden");
});

els.reloadBtn.addEventListener("click", async () => {
  els.reloadBtn.disabled = true;
  await fetch("/api/reload", { method: "POST" });
  await fetchStatus();
  els.reloadBtn.disabled = false;
});

document.querySelectorAll(".btn-copy").forEach((btn) => {
  btn.addEventListener("click", async () => {
    const target = document.getElementById(btn.dataset.copyTarget);
    if (!target) return;
    await navigator.clipboard.writeText(target.textContent || "");
    const old = btn.textContent;
    btn.textContent = "Copied!";
    setTimeout(() => (btn.textContent = old), 1200);
  });
});

els.predictForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  if (!selectedFile || !backendLoaded) return;

  els.predictBtn.disabled = true;
  els.predictBtn.textContent = "Running TrOCR & CRNN...";

  try {
    const fd = new FormData();
    fd.append("image", selectedFile);
    fd.append("ground_truth", els.groundTruthInput.value || "");

    const res = await fetch("/api/predict", { method: "POST", body: fd });
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.detail || "Prediction request failed");
    }

    const hasGt = Boolean(data.comparison?.has_ground_truth);
    populateModelCard("trocr", data.trocr, hasGt);
    populateModelCard("crnn", data.crnn, hasGt);

    els.trocrPrepImg.src = data.image_info.trocr_preview;
    els.crnnPrepImg.src = data.image_info.crnn_preview;

    if (hasGt) {
      const winner = data.comparison.accuracy_winner;
      const winText =
        winner === "Tie"
          ? `Tie on accuracy (both achieved ${data.trocr.metrics.char_accuracy_pct.toFixed(2)}% character accuracy).`
          : `Higher Accuracy: ${winner}`;
      els.winnerBanner.textContent = `${winText} | Faster Inference: ${data.comparison.faster_model} | Models Agree: ${
        data.comparison.models_agree ? "Yes" : "No"
      }`;
      els.winnerBanner.classList.remove("hidden");
    } else {
      els.winnerBanner.textContent = `Faster Inference: ${data.comparison.faster_model} | Models Agree: ${
        data.comparison.models_agree ? "Yes" : "No"
      } (Enter Original Text above to compute CER / WER / Exact Accuracy)`;
      els.winnerBanner.classList.remove("hidden");
    }

    els.resultsSection.classList.remove("hidden");
    appendHistoryRow(selectedFile.name, data);
  } catch (err) {
    alert(`Error: ${err.message}`);
  } finally {
    els.predictBtn.textContent = "Run Both Models & Compare";
    updatePredictButtonState();
  }
});

fetchStatus();
