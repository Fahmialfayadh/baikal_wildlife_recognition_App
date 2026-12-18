const dropzone = document.getElementById("dropzone");
const fileInput = document.getElementById("fileInput");
const uploadGallery = document.getElementById("uploadGallery");
const predictBtn = document.getElementById("predictBtn");
const clearBtn = document.getElementById("clearBtn");
const errorBanner = document.getElementById("errorBanner");
const examplesBtn = document.getElementById("examplesBtn");
const examplesDialog = document.getElementById("examplesDialog");
const examplesGrid = document.getElementById("examplesGrid");
const examplesClose = document.getElementById("examplesClose");

const loadingSkeleton = document.getElementById("loadingSkeleton");
const loadingMessage = document.getElementById("loadingMessage");
const stageResults = document.getElementById("stageResults");
const probList = document.getElementById("probList");
const summaryTable = document.getElementById("summaryTable");
const framesList = document.getElementById("framesList");
const resultTabs = document.getElementById("resultTabs");

const howToggle = document.getElementById("howToggle");
const howDrawer = document.getElementById("howDrawer");
const stageDetailPane = document.getElementById("stageDetailPane");
const rulesSearch = document.getElementById("rulesSearch");
const rulesTableBody = document.getElementById("rulesTableBody");

const configState = { routing: "auto", aggregation: "fuzzy", lite: "false" };
let selectedFiles = [];
let pipelineData = null;
let cachedRules = [];
let activeStage = 0;
let activePillFilter = "";
let currentResultData = null;
let activeResultMode = "ensemble";

const RESULT_MODELS = [
  { id: "M2a ConvNeXtV2", label: "M2a · ConvNeXtV2" },
  { id: "M2b DINOv2", label: "M2b · DINOv2" },
  { id: "M1 XGBoost", label: "M1 · XGBoost" },
];

const EXAMPLE_IMAGES = [
  {
    id: "bear",
    species: "Bear",
    filename: "bear-example.webp",
    src: "/assets/bear.webp",
  },
  {
    id: "deer",
    species: "Deer",
    filename: "deer-example.jpeg",
    src: "/assets/deer.jpeg",
  },
  {
    id: "hare",
    species: "Hare",
    filename: "hare-example.jpeg",
    src: "/assets/images.jpeg",
    note: "Simulasi salah tebak · triage kritis",
  },
  {
    id: "lynx",
    species: "Lynx",
    filename: "lynx-example.jpg",
    src: "/assets/lynx.jpg",
  },
  {
    id: "wolf",
    species: "Wolf",
    filename: "wolf-example.png",
    src: "/assets/wolf.png",
  },
];

function formatSpecies(name) {
  return String(name || "").replace(/_/g, " ");
}

function renderExampleGallery() {
  examplesGrid.replaceChildren();
  EXAMPLE_IMAGES.forEach((example) => {
    const card = document.createElement("button");
    card.type = "button";
    card.className = "example-card";
    card.dataset.exampleId = example.id;
    card.setAttribute("aria-label", `Pilih template ${example.species}`);

    const image = document.createElement("img");
    image.src = example.src;
    image.alt = `Contoh foto ${example.species}`;
    image.loading = "lazy";

    const content = document.createElement("span");
    content.className = "example-card-content";
    const title = document.createElement("strong");
    title.textContent = example.species;
    content.appendChild(title);
    if (example.note) {
      const note = document.createElement("span");
      note.className = "example-card-note";
      note.textContent = example.note;
      content.appendChild(note);
    }
    const action = document.createElement("span");
    action.className = "example-card-action";
    action.textContent = "Pilih template";
    content.appendChild(action);
    card.append(image, content);
    examplesGrid.appendChild(card);
  });
}

async function addExampleImage(example, button) {
  button.disabled = true;
  button.setAttribute("aria-busy", "true");
  try {
    const response = await fetch(example.src);
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const blob = await response.blob();
    selectedFiles.push(new File([blob], example.filename, {
      type: blob.type || "application/octet-stream",
    }));
    renderUploadGallery();
    examplesDialog.close();
  } catch (error) {
    errorBanner.textContent = `Gambar contoh tidak dapat dimuat: ${error.message}`;
    errorBanner.hidden = false;
    examplesDialog.close();
  } finally {
    button.disabled = false;
    button.removeAttribute("aria-busy");
  }
}

examplesBtn.addEventListener("click", () => {
  renderExampleGallery();
  examplesDialog.showModal();
});

examplesClose.addEventListener("click", () => examplesDialog.close());

examplesGrid.addEventListener("click", (event) => {
  const button = event.target.closest("[data-example-id]");
  if (!button) return;
  const example = EXAMPLE_IMAGES.find((item) => item.id === button.dataset.exampleId);
  if (example) addExampleImage(example, button);
});

resultTabs.addEventListener("click", (event) => {
  const tab = event.target.closest("[data-result-mode]");
  if (!tab || !currentResultData) return;
  activeResultMode = tab.dataset.resultMode;
  renderResultTabs(currentResultData);
  renderResultOverview(currentResultData, activeResultMode);
  Array.from(resultTabs.querySelectorAll('[role="tab"]'))
    .find((item) => item.dataset.resultMode === activeResultMode)
    .focus({ preventScroll: true });
});

resultTabs.addEventListener("keydown", (event) => {
  const keys = ["ArrowLeft", "ArrowRight", "Home", "End"];
  if (!keys.includes(event.key)) return;

  const tabs = Array.from(resultTabs.querySelectorAll('[role="tab"]'));
  const currentIndex = tabs.indexOf(document.activeElement);
  if (currentIndex < 0 || tabs.length === 0) return;

  event.preventDefault();
  const nextIndex = event.key === "Home"
    ? 0
    : event.key === "End"
      ? tabs.length - 1
      : (currentIndex + (event.key === "ArrowRight" ? 1 : -1) + tabs.length) % tabs.length;
  tabs[nextIndex].focus();
  tabs[nextIndex].click();
});

// Progressive disclosure drawer toggle
howToggle.addEventListener("click", () => {
  const opening = !howDrawer.classList.contains("is-open");
  howDrawer.classList.toggle("is-open", opening);
  howDrawer.setAttribute("aria-hidden", String(!opening));
  howToggle.setAttribute("aria-expanded", String(opening));
  if (opening) {
    if (!pipelineData) loadPipelineInfo();
    setTimeout(() => {
      howToggle.scrollIntoView({ behavior: "smooth", block: "start" });
    }, 120);
  }
});

// Segmented controls
document.querySelectorAll(".seg-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    const group = btn.dataset.group;
    configState[group] = btn.dataset.value;
    document.querySelectorAll(`.seg-btn[data-group="${group}"]`).forEach((b) => {
      b.setAttribute("aria-pressed", String(b === btn));
    });
  });
});

// On-demand tooltips
document.querySelectorAll(".info-btn").forEach((btn) => {
  btn.addEventListener("click", (e) => {
    e.stopPropagation();
    const wrap = btn.closest(".info-wrap");
    const willOpen = !wrap.classList.contains("open");
    document.querySelectorAll(".info-wrap.open").forEach((el) => {
      el.classList.remove("open");
      el.querySelector(".info-btn").setAttribute("aria-expanded", "false");
    });
    if (willOpen) {
      wrap.classList.add("open");
      btn.setAttribute("aria-expanded", "true");
    }
  });
});

document.addEventListener("click", () => {
  document.querySelectorAll(".info-wrap.open").forEach((el) => {
    el.classList.remove("open");
    el.querySelector(".info-btn").setAttribute("aria-expanded", "false");
  });
});

document.addEventListener("keydown", (e) => {
  if (e.key === "Escape") {
    document.querySelectorAll(".info-wrap.open").forEach((el) => {
      el.classList.remove("open");
      el.querySelector(".info-btn").setAttribute("aria-expanded", "false");
    });
  }
});

// Upload gallery
function renderUploadGallery() {
  uploadGallery.innerHTML = "";
  examplesBtn.textContent = selectedFiles.length ? "Tambah template" : "Lihat template";
  if (selectedFiles.length === 0) {
    dropzone.hidden = false;
    uploadGallery.hidden = true;
    predictBtn.disabled = true;
    return;
  }

  dropzone.hidden = true;
  uploadGallery.hidden = false;
  predictBtn.disabled = false;

  selectedFiles.forEach((file, idx) => {
    const tile = document.createElement("div");
    tile.className = "upload-tile";
    tile.style.setProperty("--i", String(idx));

    const img = document.createElement("img");
    img.alt = file.name;
    const url = URL.createObjectURL(file);
    img.src = url;

    const meta = document.createElement("div");
    meta.className = "upload-tile-meta";

    const nameSpan = document.createElement("span");
    nameSpan.className = "upload-tile-name";
    nameSpan.textContent = file.name;

    const dimSpan = document.createElement("span");
    dimSpan.textContent = `${Math.round(file.size / 1024)} KB`;

    img.onload = () => {
      dimSpan.textContent = `${img.naturalWidth}×${img.naturalHeight}`;
      URL.revokeObjectURL(url);
    };

    const rmBtn = document.createElement("button");
    rmBtn.type = "button";
    rmBtn.className = "tile-remove";
    rmBtn.setAttribute("aria-label", `Hapus ${file.name}`);
    rmBtn.textContent = "×";
    rmBtn.addEventListener("click", () => {
      selectedFiles.splice(idx, 1);
      renderUploadGallery();
    });

    meta.appendChild(nameSpan);
    meta.appendChild(dimSpan);
    tile.appendChild(img);
    tile.appendChild(meta);
    tile.appendChild(rmBtn);
    uploadGallery.appendChild(tile);
  });

  const addTile = document.createElement("button");
  addTile.type = "button";
  addTile.className = "upload-add-tile";
  addTile.textContent = "+ Tambah Frame";
  addTile.addEventListener("click", () => fileInput.click());
  uploadGallery.appendChild(addTile);
}

function addFiles(files) {
  const incoming = Array.from(files || []).filter(
    (f) => f.type.startsWith("image/") || /\.(jpe?g|png|webp)$/i.test(f.name)
  );
  if (incoming.length === 0) return;
  selectedFiles = selectedFiles.concat(incoming);
  renderUploadGallery();
}

dropzone.addEventListener("click", () => fileInput.click());
dropzone.addEventListener("keydown", (e) => {
  if (e.key === "Enter" || e.key === " ") {
    e.preventDefault();
    fileInput.click();
  }
});
fileInput.addEventListener("change", (e) => {
  addFiles(e.target.files);
  fileInput.value = "";
});
dropzone.addEventListener("dragover", (e) => {
  e.preventDefault();
  dropzone.classList.add("dragover");
});
dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
dropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropzone.classList.remove("dragover");
  addFiles(e.dataTransfer.files);
});

clearBtn.addEventListener("click", () => {
  selectedFiles = [];
  renderUploadGallery();
  errorBanner.hidden = true;
  loadingSkeleton.hidden = true;
  stageResults.hidden = true;
});

predictBtn.addEventListener("click", async () => {
  if (selectedFiles.length === 0) return;
  errorBanner.hidden = true;
  stageResults.hidden = true;
  loadingSkeleton.hidden = false;
  loadingMessage.textContent = "Mengirim gambar dan menyiapkan inferensi...";
  predictBtn.disabled = true;

  const form = new FormData();
  selectedFiles.forEach((f) => form.append("files", f));
  form.append("routing_mode", configState.routing);
  form.append("aggregation_mode", configState.aggregation);
  form.append("lite_mode", configState.lite);

  try {
    const resp = await fetch("/api/predict/stream", { method: "POST", body: form });
    if (!resp.ok || !resp.body) {
      const text = await resp.text();
      let detail = text;
      try { detail = JSON.parse(text).detail || text; } catch { /* plain text */ }
      const error = new Error(detail || `Server mengembalikan HTTP ${resp.status}.`);
      error.status = resp.status;
      throw error;
    }
    const reader = resp.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    let finished = false;
    const processEventLine = (line) => {
      if (!line.trim()) return;
      const event = JSON.parse(line);
      if (event.type === "status") {
        loadingMessage.textContent = event.message || "Inferensi sedang diproses...";
      } else if (event.type === "result") {
        renderResults(event.data);
        finished = true;
      } else if (event.type === "error") {
        const error = new Error(event.detail || `Server mengembalikan HTTP ${event.status}.`);
        error.status = event.status;
        throw error;
      }
    };

    while (!finished) {
      const { value, done } = await reader.read();
      if (done) {
        buffer += decoder.decode();
        processEventLine(buffer);
        break;
      }
      buffer += decoder.decode(value, { stream: true });
      let newline;
      while ((newline = buffer.indexOf("\n")) >= 0) {
        const line = buffer.slice(0, newline).trim();
        buffer = buffer.slice(newline + 1);
        processEventLine(line);
        if (finished) break;
      }
    }
    if (!finished) throw new Error("Koneksi ke server terputus sebelum hasil diterima.");
  } catch (err) {
    loadingSkeleton.hidden = true;
    const authAdvice = "Authenticate with a Hugging Face token for more quota";
    const authAdviceIndex = err.message.indexOf(authAdvice);
    if (err.status === 429 && authAdviceIndex >= 0) {
      const quotaMessage = err.message.slice(0, authAdviceIndex).trim();
      const loginLink = document.createElement("a");
      loginLink.href = "/login/huggingface?_target_url=/";
      loginLink.target = "_blank";
      loginLink.rel = "noopener";
      loginLink.textContent = "Masuk dengan HF (opsional), lalu coba lagi";
      errorBanner.replaceChildren(
        document.createTextNode(`${quotaMessage} `),
        loginLink,
      );
    } else {
      errorBanner.textContent = err.message;
    }
    errorBanner.hidden = false;
  } finally {
    predictBtn.disabled = selectedFiles.length === 0;
  }
});

function formatStatusBadge(status) {
  const s = String(status || "").toUpperCase();
  if (s === "AUTO_ACCEPT" || s.includes("LOLOS") || s.includes("TINGGI")) {
    return { label: s === "AUTO_ACCEPT" ? "Lolos Otomatis" : status, cls: "badge-ok" };
  }
  if (s === "STANDARD_REVIEW" || s.includes("TINJAU") || s.includes("STANDAR")) {
    return { label: s === "STANDARD_REVIEW" ? "Tinjau Standar" : status, cls: "badge-warn" };
  }
  if (s === "CRITICAL_REVIEW" || s.includes("KRITIS") || s.includes("MANUAL")) {
    return { label: s === "CRITICAL_REVIEW" ? "Kritis" : status, cls: "badge-crit" };
  }
  return { label: status, cls: "" };
}

function getAvailableResultModels(data) {
  if (!data.frames.length) return [];
  return RESULT_MODELS.filter((model) =>
    data.frames.every((frame) => frame.model_votes?.[model.id]?.probs)
  );
}

function getModelDistribution(data, modelId) {
  const firstFrameProbs = data.frames[0].model_votes[modelId].probs;
  const classes = Object.keys(firstFrameProbs);
  const distribution = classes.map((className) => ({
    class: className,
    prob: data.frames.reduce(
      (sum, frame) => sum + frame.model_votes[modelId].probs[className],
      0
    ) / data.frames.length,
  }));
  const total = distribution.reduce((sum, item) => sum + item.prob, 0);

  if (!(total > 0)) throw new Error(`Probabilitas ${modelId} tidak valid.`);
  return distribution
    .map((item) => ({ ...item, prob: item.prob / total }))
    .sort((a, b) => b.prob - a.prob);
}

function renderResultTabs(data) {
  const modes = [
    { id: "ensemble", label: "Ensemble" },
    ...getAvailableResultModels(data).map((model) => model),
  ];
  resultTabs.replaceChildren();

  modes.forEach((mode) => {
    const tab = document.createElement("button");
    tab.type = "button";
    tab.className = "result-tab";
    tab.id = `result-tab-${mode.id.replace(/[^a-z0-9]+/gi, "-").toLowerCase()}`;
    tab.dataset.resultMode = mode.id;
    tab.setAttribute("role", "tab");
    tab.setAttribute("aria-controls", "analysisPanel");
    tab.setAttribute("aria-selected", String(mode.id === activeResultMode));
    tab.tabIndex = mode.id === activeResultMode ? 0 : -1;
    tab.textContent = mode.label;
    resultTabs.appendChild(tab);
  });

  document.getElementById("analysisPanel").setAttribute(
    "aria-labelledby",
    resultTabs.querySelector('[aria-selected="true"]').id
  );
}

function renderResultOverview(data, mode) {
  const isEnsemble = mode === "ensemble";
  const selectedModel = RESULT_MODELS.find((model) => model.id === mode);
  const probabilities = isEnsemble
    ? data.class_probabilities
    : getModelDistribution(data, mode);
  const prediction = probabilities[0];

  document.getElementById("focalSpecies").textContent = formatSpecies(prediction.class);
  document.getElementById("focalConf").textContent = `${(prediction.prob * 100).toFixed(2)}%`;

  const statusLabel = document.getElementById("focalStatusLabel");
  statusLabel.textContent = isEnsemble ? "Status Triage" : "Ringkasan Model";
  const statusEl = document.getElementById("focalStatus");
  statusEl.replaceChildren();
  const badge = document.createElement("span");
  if (isEnsemble) {
    const stInfo = formatStatusBadge(data.status);
    badge.className = `badge ${stInfo.cls}`;
    badge.textContent = data.triage_score !== null
      ? `${stInfo.label} (${data.triage_score.toFixed(1)})`
      : stInfo.label;
  } else {
    badge.className = "badge";
    badge.textContent = "Rata-rata per frame";
  }
  statusEl.appendChild(badge);

  document.getElementById("focalAgreeLabel").textContent = isEnsemble
    ? "Konsensus Model"
    : "Model ditampilkan";
  document.getElementById("focalAgree").textContent = isEnsemble
    ? data.models_agree ? "Sepakat" : "Berbeda"
    : selectedModel.label;

  probList.replaceChildren();
  probabilities.forEach((item, idx) => {
    const scale = Math.max(0, Math.min(1, item.prob));
    const row = document.createElement("div");
    row.className = idx === 0 ? "prob-row top-class" : "prob-row";
    row.innerHTML = `
      <span class="prob-label">${formatSpecies(item.class)}</span>
      <div class="prob-track"><div class="prob-fill" style="transform: scaleX(${scale})"></div></div>
      <span class="prob-pct">${(item.prob * 100).toFixed(2)}%</span>
    `;
    probList.appendChild(row);
  });

  const summaryRows = [["Jumlah frame", `${data.frames.length} frame`]];
  if (isEnsemble) {
    summaryRows.push([
      "Agregasi aktif",
      data.aggregation_mode === "fuzzy" ? "TSK–AdaBoost.R2" : "Simple Average",
    ]);
    if (data.aggregation_mode === "fuzzy" && data.stage3_baseline) {
      const baseline = data.stage3_baseline;
      summaryRows.push([
        "Pembanding Simple Avg",
        `${formatSpecies(baseline.pred_class)} (${(baseline.confidence * 100).toFixed(2)}%)`,
      ]);
    }
    if (data.triage_score !== null) {
      summaryRows.push(["Skor triage", data.triage_score.toFixed(2)]);
      summaryRows.push(["Mean reliability (w_fuzzy)", data.mean_reliability.toFixed(4)]);
    }
    summaryRows.push([
      "Model aktif",
      data.lite_mode ? "Mode Ringan (M2a)" : "Ensemble (M2a, M2b, M1)",
    ]);
  } else {
    summaryRows.push(["Model ditampilkan", selectedModel.label]);
    summaryRows.push(["Ringkasan burst", "Rata-rata probabilitas per frame"]);
  }
  summaryRows.push(["Detektor Stage 1", data.detector_used ? "MDV6-yolov10-e" : "Tidak digunakan"]);
  if (isEnsemble) {
    summaryRows.push(["Spesies langka", data.is_rare_species ? "Ya" : "Tidak"]);
  }

  summaryTable.innerHTML = summaryRows
    .map(([key, value]) => `<tr><td>${key}</td><td>${value}</td></tr>`)
    .join("");
}

function renderResults(data) {
  loadingSkeleton.hidden = true;
  stageResults.hidden = false;
  currentResultData = data;
  activeResultMode = "ensemble";
  renderResultTabs(data);
  renderResultOverview(data, activeResultMode);
  document.getElementById("focalLatency").textContent = `${data.latency_ms} ms`;

  framesList.innerHTML = "";
  data.frames.forEach((frame, idx) => {
    const votesRows = Object.entries(frame.model_votes)
      .map(([name, v]) => `<tr><td>${name}</td><td>${formatSpecies(v.pred_class)} (${(v.confidence * 100).toFixed(1)}%)</td></tr>`)
      .join("");

    const fuzzyRows = frame.fuzzy
      ? `
        <tr><td>Reliabilitas (w_fuzzy)</td><td>${frame.fuzzy.w_fuzzy.toFixed(4)}</td></tr>
        <tr><td>Margin DL / XGBoost</td><td>${frame.fuzzy.margin_dl.toFixed(3)} / ${frame.fuzzy.margin_xgb.toFixed(3)}</td></tr>
        <tr><td>Cosine similarity</td><td>${frame.fuzzy.cosine_sim.toFixed(4)}</td></tr>
      `
      : "";

    const detRow = frame.path === "Path_A"
      ? `<tr><td>Skor deteksi</td><td>${frame.det_conf.toFixed(3)} (${frame.num_detections} objek)</td></tr>`
      : "";

    const q = frame.quality || {};
    const qualityRows = `
      <tr><td>Dimensi asli</td><td>${frame.image_size ? frame.image_size.join("×") : "-"}</td></tr>
      <tr><td>Spektrum / Luminans</td><td>${q.is_ir_grayscale ? "IR Grayscale" : "RGB"} (${q.mean_luminance ?? "-"})</td></tr>
      <tr><td>Ketajaman / Kontras</td><td>${q.laplacian_sharpness ?? "-"} / ${q.local_contrast ?? "-"}</td></tr>
    `;

    const routeLabel = frame.path === "Path_A" ? "Crop otomatis" : "Full frame";
    const cropCaption = frame.path === "Path_A"
      ? "Area satwa + margin 18% (384×384)"
      : "Full frame; strip timestamp bawah dipangkas (384×384)";

    const rowEl = document.createElement("article");
    rowEl.className = "frame-row";
    rowEl.style.setProperty("--i", String(idx));
    rowEl.innerHTML = `
      <div class="frame-visual-pair">
        <figure class="visual-figure">
          <img src="${frame.preview_data_url}" alt="Citra asli ${frame.filename}" />
          <figcaption>Citra asli${frame.box ? " dengan kotak deteksi" : ""}</figcaption>
        </figure>
        <figure class="visual-figure crop-img">
          <img src="${frame.crop_data_url}" alt="Input crop model ${frame.filename}" />
          <figcaption>${cropCaption}</figcaption>
        </figure>
      </div>
      <div>
        <div class="frame-detail-head">
          <span class="frame-title">${frame.filename}</span>
          <span class="badge">${routeLabel}</span>
        </div>
        <div class="frame-pred-line">${formatSpecies(frame.pred_class)} (${(frame.confidence * 100).toFixed(2)}%)</div>
        <table class="kv-table">
          ${detRow}
          ${fuzzyRows}
          ${votesRows}
          ${qualityRows}
        </table>
      </div>
    `;
    framesList.appendChild(rowEl);
  });

  stageResults.scrollIntoView({ behavior: "smooth", block: "start" });
}

function buildStageVisual(stageIdx, d) {
  if (stageIdx === 0) {
    const feats = (d.preprocess.tabular_features || []).map((f) => `<span class="chip">${f}</span>`).join("");
    return `
      <div class="visual-stage-box">
        <div class="visual-stage-label">Skema Routing Dual-Path (${d.models.detector})</div>
        <svg class="chart-svg" viewBox="0 0 520 200" role="img" aria-label="Diagram alur deteksi MegaDetector V6 ke crop otomatis dan full frame">
          <!-- Input frame -->
          <rect x="8" y="64" width="96" height="72" rx="6" fill="#ffffff" stroke="#171717" stroke-width="1.5"/>
          <text x="56" y="96" text-anchor="middle" font-size="11" font-weight="600" fill="#171717">Frame Burst</text>
          <text x="56" y="112" text-anchor="middle" font-size="9.5" fill="#737373">Citra asli RGB/IR</text>

          <!-- Arrow to detector -->
          <line x1="104" y1="100" x2="144" y2="100" stroke="#737373" stroke-width="1.4"/>
          <polygon points="144,96 152,100 144,104" fill="#737373"/>

          <!-- Gate -->
          <rect x="152" y="68" width="112" height="64" rx="6" fill="#171717"/>
          <text x="208" y="96" text-anchor="middle" font-size="10.5" font-weight="600" fill="#ffffff">MegaDetector V6</text>
          <text x="208" y="113" text-anchor="middle" font-size="9.5" fill="#d4d4d4">conf &ge; ${d.preprocess.route_conf_floor}</text>

          <!-- Upper branch (Path A) -->
          <path d="M 264 88 C 292 88, 292 48, 322 48" fill="none" stroke="#15803d" stroke-width="1.5"/>
          <polygon points="322,44 330,48 322,52" fill="#15803d"/>
          <text x="295" y="42" text-anchor="middle" font-size="9.5" font-weight="600" fill="#15803d">Lolos</text>

          <rect x="330" y="14" width="182" height="70" rx="6" fill="#ffffff" stroke="#15803d" stroke-width="1.4"/>
          <rect x="342" y="26" width="44" height="44" rx="3" fill="#f5f5f5" stroke="#d4d4d4"/>
          <rect x="350" y="34" width="28" height="28" rx="2" fill="none" stroke="#15803d" stroke-dasharray="3 2" stroke-width="1.4"/>
          <text x="396" y="39" font-size="11" font-weight="600" fill="#15803d">Crop Otomatis</text>
          <text x="396" y="55" font-size="9.5" fill="#525252">Area satwa +${(d.preprocess.path_a_margin * 100).toFixed(0)}% margin</text>
          <text x="396" y="69" font-size="9.5" fill="#525252">Letterbox ${d.preprocess.output_size}×${d.preprocess.output_size}</text>

          <!-- Lower branch (Path B) -->
          <path d="M 264 112 C 292 112, 292 152, 322 152" fill="none" stroke="#737373" stroke-width="1.5"/>
          <polygon points="322,148 330,152 322,156" fill="#737373"/>
          <text x="295" y="168" text-anchor="middle" font-size="9.5" fill="#525252">Fallback</text>

          <rect x="330" y="116" width="182" height="70" rx="6" fill="#ffffff" stroke="#a3a3a3" stroke-width="1.4"/>
          <rect x="342" y="128" width="44" height="44" rx="3" fill="#f5f5f5" stroke="#a3a3a3"/>
          <rect x="342" y="162" width="44" height="10" fill="#e5e5e5"/>
          <line x1="342" y1="162" x2="386" y2="162" stroke="#737373" stroke-dasharray="2 2"/>
          <text x="396" y="141" font-size="11" font-weight="600" fill="#171717">Full Frame</text>
          <text x="396" y="157" font-size="9.5" fill="#525252">Strip timestamp −${(d.preprocess.path_b_bottom_strip * 100).toFixed(0)}%</text>
          <text x="396" y="171" font-size="9.5" fill="#525252">Letterbox ${d.preprocess.output_size}×${d.preprocess.output_size}</text>
        </svg>
        <div>
          <div class="visual-stage-label" style="margin-bottom: 6px;">10 Fitur Kualitas &amp; Geometri untuk XGBoost</div>
          <div class="chip-row">${feats}</div>
        </div>
      </div>
    `;
  }

  if (stageIdx === 1) {
    return `
      <div class="visual-stage-box">
        <div class="visual-stage-label">Arsitektur Ensemble Heterogen &amp; Kalibrasi Suhu</div>
        <svg class="chart-svg" viewBox="0 0 520 220" role="img" aria-label="Diagram ensemble M2a ConvNeXtV2, M2b DINOv2, M1 XGBoost dan temperature scaling">
          <!-- M2a -->
          <rect x="10" y="14" width="240" height="54" rx="6" fill="#ffffff" stroke="#171717" stroke-width="1.3"/>
          <text x="22" y="36" font-size="11.5" font-weight="600" fill="#171717">M2a · ConvNeXt-V2-Tiny</text>
          <text x="22" y="53" font-size="9.5" fill="#525252">CNN Dual-Path · Input ${d.models.m2a_convnext.img_size}×${d.models.m2a_convnext.img_size} · &tau; = ${d.models.m2a_convnext.tau}</text>

          <!-- M2b -->
          <rect x="10" y="82" width="240" height="54" rx="6" fill="#ffffff" stroke="#171717" stroke-width="1.3"/>
          <text x="22" y="104" font-size="11.5" font-weight="600" fill="#171717">M2b · DINOv2-Base</text>
          <text x="22" y="121" font-size="9.5" fill="#525252">ViT Dual-Path · Input ${d.models.m2b_dinov2.img_size}×${d.models.m2b_dinov2.img_size} · &tau; = ${d.models.m2b_dinov2.tau}</text>

          <!-- M1 -->
          <rect x="10" y="150" width="240" height="54" rx="6" fill="#ffffff" stroke="#737373" stroke-width="1.3"/>
          <text x="22" y="172" font-size="11.5" font-weight="600" fill="#171717">M1 · XGBoost (${d.models.m1_xgboost.n_estimators} trees)</text>
          <text x="22" y="189" font-size="9.5" fill="#525252">PCA-${d.models.m1_xgboost.pca_components} Embedding DINOv2 + 10 Fitur Tabular</text>

          <!-- Lines M2a + M2b -> Temp Scaling -->
          <path d="M 250 41 C 280 41, 280 74, 308 74" fill="none" stroke="#171717" stroke-width="1.3"/>
          <path d="M 250 109 C 280 109, 280 74, 308 74" fill="none" stroke="#171717" stroke-width="1.3"/>
          <polygon points="308,70 316,74 308,78" fill="#171717"/>

          <!-- Temperature Box -->
          <rect x="316" y="40" width="194" height="68" rx="6" fill="#171717"/>
          <text x="413" y="64" text-anchor="middle" font-size="11" font-weight="600" fill="#ffffff">Temperature Scaling</text>
          <text x="413" y="82" text-anchor="middle" font-size="10" fill="#d4d4d4">T_A = ${d.calibration.temperature_a} · T_B = ${d.calibration.temperature_b}</text>
          <text x="413" y="98" text-anchor="middle" font-size="9.5" fill="#a3a3a3">Keluaran terkalibrasi P_dl</text>

          <!-- Line M1 -> P_xgb -->
          <line x1="250" y1="177" x2="308" y2="177" stroke="#737373" stroke-width="1.3"/>
          <polygon points="308,173 316,177 308,181" fill="#737373"/>

          <rect x="316" y="150" width="194" height="54" rx="6" fill="#ffffff" stroke="#737373" stroke-width="1.3"/>
          <text x="413" y="173" text-anchor="middle" font-size="11" font-weight="600" fill="#171717">Probabilitas Non-Neural</text>
          <text x="413" y="190" text-anchor="middle" font-size="9.5" fill="#525252">Keluaran terkalibrasi P_xgb</text>
        </svg>
      </div>
    `;
  }

  if (stageIdx === 2) {
    return `
      <div class="visual-stage-box">
        <div class="visual-stage-label">Fusi Adaptif Margin Per Frame</div>
        <div class="math-row">
          <span class="math-expr">
            <var>P</var><sub>fused</sub> = <var>&gamma;</var> &middot; <var>P</var><sub>DL</sub> + (1 &minus; <var>&gamma;</var>) &middot; <var>P</var><sub>XGB</sub>
          </span>
          <span class="math-expr">
            <var>&gamma;</var> =
            <span class="math-frac">
              <span class="math-frac-num"><var>m</var><sub>DL</sub></span>
              <span class="math-frac-den"><var>m</var><sub>DL</sub> + <var>m</var><sub>XGB</sub></span>
            </span>
          </span>
        </div>

        <div class="visual-stage-label" style="margin-top: 4px;">Himpunan Keanggotaan Gaussian (3 MF per Fitur: &mu; = 0,15 · 0,50 · 0,85, &sigma; = ${d.fuzzy.sigma_init})</div>
        <svg class="chart-svg" viewBox="0 0 500 156" role="img" aria-label="Kurva tiga fungsi keanggotaan Gaussian Low, Medium, dan High">
          <line x1="44" y1="122" x2="472" y2="122" stroke="#a3a3a3" stroke-width="1"/>
          <line x1="44" y1="18" x2="44" y2="122" stroke="#d4d4d4" stroke-width="1"/>

          <!-- Low Gaussian centered at x=0.15 -> px=108 -->
          <path d="M 44 48 C 68 24, 90 18, 108 18 C 136 18, 174 58, 224 102 C 254 116, 286 121, 326 122" fill="none" stroke="#737373" stroke-width="2"/>
          <text x="108" y="13" text-anchor="middle" font-size="10.5" font-weight="600" fill="#525252">Low (0,15)</text>

          <!-- Medium Gaussian centered at x=0.50 -> px=258 -->
          <path d="M 86 121 C 142 118, 184 82, 218 42 C 236 24, 248 18, 258 18 C 268 18, 280 24, 298 42 C 332 82, 374 118, 430 121" fill="none" stroke="#171717" stroke-width="2"/>
          <text x="258" y="13" text-anchor="middle" font-size="10.5" font-weight="600" fill="#171717">Medium (0,50)</text>

          <!-- High Gaussian centered at x=0.85 -> px=408 -->
          <path d="M 190 122 C 230 121, 262 116, 292 102 C 342 58, 380 18, 408 18 C 426 18, 448 24, 472 48" fill="none" stroke="#15803d" stroke-width="2"/>
          <text x="408" y="13" text-anchor="middle" font-size="10.5" font-weight="600" fill="#15803d">High (0,85)</text>

          <!-- Ticks -->
          <text x="44" y="138" text-anchor="middle" font-size="10" fill="#737373">0,0</text>
          <text x="258" y="138" text-anchor="middle" font-size="10" fill="#737373">0,5</text>
          <text x="472" y="138" text-anchor="middle" font-size="10" fill="#737373">1,0</text>
          <text x="258" y="152" text-anchor="middle" font-size="10" fill="#525252">Domain fitur ternormalisasi (margin_dl, margin_xgb, cosine_sim)</text>
        </svg>
      </div>
    `;
  }

  // Stage 3 (Langkah 4): 27 -> 18 Rule Matrix + Typeset Equations + Triage Visual Gauge
  const selectedMap = new Map((d.fuzzy.star_rules || []).map((r) => [r.rule_id, r.rank]));
  const cellsHtml = Array.from({ length: 27 }, (_, id) => {
    const rank = selectedMap.get(id);
    let cls = "rule-cell";
    if (rank && rank <= 3) cls += " top-star";
    else if (rank) cls += " active";
    const tip = rank ? `Rule #${id} (Rank ${rank})` : `Rule #${id} (Dieliminasi)`;
    return `<div class="${cls}" title="${tip}">R${id}</div>`;
  }).join("");

  return `
    <div class="visual-stage-box">
      <div class="math-row">
        <span class="math-expr">
          <var>&alpha;</var><sub>t</sub> = ln
          <span class="math-frac">
            <span class="math-frac-num">1</span>
            <span class="math-frac-den"><var>&beta;</var><sub>t</sub></span>
          </span>
        </span>
        <span class="math-expr">
          <var>S</var> = 100 &times; (1 &minus; <span class="math-bar"><var>w</var></span><sub>fuzzy</sub>)
        </span>
      </div>

      <div class="rule-matrix-wrap">
        <div class="visual-stage-label">Matriks Seleksi 27 Aturan TSK menjadi ${d.fuzzy.selected_rules_count} Star Rules Aktif (AdaBoost.R2)</div>
        <div class="rule-matrix">${cellsHtml}</div>
        <div class="rule-matrix-legend">
          <span class="legend-item"><span class="legend-swatch" style="background: var(--best);"></span>Top 3 Star Rules</span>
          <span class="legend-item"><span class="legend-swatch" style="background: var(--ink);"></span>Terpilih (${d.fuzzy.selected_rules_count - 3} aturan)</span>
          <span class="legend-item"><span class="legend-swatch" style="background: var(--surface-2); border: 1px solid var(--border);"></span>Tereliminasi (${27 - d.fuzzy.selected_rules_count} aturan, &epsilon; &ge; 0,5)</span>
        </div>
      </div>

      <div class="triage-gauge">
        <div class="visual-stage-label">Spektrum Keputusan Triage Kurator (Skor 0–100)</div>
        <div class="triage-bar" role="img" aria-label="Spektrum skor triage: 0 sampai 30 lolos otomatis, 30 sampai 65 tinjau standar, 65 sampai 100 kritis">
          <div class="triage-seg-ok"></div>
          <div class="triage-seg-warn"></div>
          <div class="triage-seg-crit"></div>
        </div>
        <div class="triage-ticks">
          <div class="triage-tick-cell"><span>0</span><span>${d.calibration.triage_standard_threshold}</span></div>
          <div class="triage-tick-cell"><span></span><span>${d.calibration.triage_critical_threshold}</span></div>
          <div class="triage-tick-cell"><span></span><span>100</span></div>
        </div>
        <div class="triage-zones">
          <div><span class="triage-zone-tag triage-zone-ok">Lolos Otomatis</span>&lt; ${d.calibration.triage_standard_threshold}</div>
          <div><span class="triage-zone-tag triage-zone-warn">Tinjau Standar</span>${d.calibration.triage_standard_threshold}–${d.calibration.triage_critical_threshold}</div>
          <div><span class="triage-zone-tag triage-zone-crit">Kritis</span>&ge; ${d.calibration.triage_critical_threshold}</div>
        </div>
      </div>
    </div>
  `;
}

function renderStageDetail(stageIdx) {
  if (!pipelineData) return;
  const d = pipelineData;

  const stages = [
    {
      title: "Deteksi Satwa & Routing Dua Jalur",
      paragraphs: [
        "Setiap frame yang diunggah dipindai oleh MegaDetector V6. Jika objek satwa terdeteksi pada skor minimal 0,15, area satwa dipotong otomatis dengan margin 18% lalu di-letterbox ke 384×384.",
        "Jika tidak ada deteksi yang memenuhi ambang, sistem tetap memproses full frame setelah memangkas 10% strip timestamp bawah. Sepuluh fitur kualitas citra dan geometri ROI juga diekstrak."
      ]
    },
    {
      title: "Ensemble Tiga Model & Kalibrasi Suhu",
      paragraphs: [
        "Tiga model heterogen menghasilkan probabilitas per frame secara komplementer: ConvNeXt-V2-Tiny menangkap tekstur lokal, DINOv2-Base menangkap konteks global self-supervised, dan XGBoost mengolah embedding beku DINOv2 (PCA-128) bersama 10 fitur kualitas citra.",
        "Logit deep learning dikalibrasi menggunakan temperature scaling terpisah untuk frame yang diproses lewat crop otomatis dan full frame agar probabilitas tidak overconfident sebelum masuk ke tahap fusi."
      ]
    },
    {
      title: "Fusi Adaptif Margin & Himpunan Gaussian",
      paragraphs: [
        "Probabilitas deep learning dan XGBoost digabungkan secara dinamis per frame menurut rasio margin relatifnya, sehingga model yang lebih tegas pada frame tersebut memegang porsi suara lebih besar.",
        "Secara bersamaan, tiga sinyal keandalan (margin deep learning, margin XGBoost, dan kesepakatan kosinus) dinormalisasi ke [0, 1] dan dipetakan ke tiga fungsi keanggotaan Gaussian (Low, Medium, High)."
      ]
    },
    {
      title: "TSK Orde Pertama, Seleksi AdaBoost.R2, & Triage",
      paragraphs: [
        "Model TSK orde pertama membentuk 27 aturan beserta konsekuen linearnya melalui Ridge Least Squares (&lambda; = 0,01) pada partisi validasi. Setelah itu, AdaBoost.R2 memperlakukan tiap aturan sebagai weak learner: memilih aturan dengan error berbobot distribusi sampel D<sub>t</sub> dan firing strength terendah, lalu memberi bobot suara &alpha;<sub>t</sub> hingga tersisa 18 star rules aktif.",
        "Keluaran 18 aturan tersebut membentuk bobot reliabilitas frame w<sub>fuzzy</sub> untuk pooling burst berbobot (batas bawah 0,05) sekaligus skor triage S pada rentang 0–100."
      ]
    }
  ];

  const item = stages[stageIdx];
  stageDetailPane.innerHTML = `
    <div class="stage-narrative">
      <h3>${item.title}</h3>
      ${item.paragraphs.map((p) => `<p>${p}</p>`).join("")}
    </div>
    ${buildStageVisual(stageIdx, d)}
  `;
}

document.querySelectorAll(".stage-tab").forEach((tab) => {
  tab.addEventListener("click", () => {
    activeStage = Number(tab.dataset.stage);
    document.querySelectorAll(".stage-tab").forEach((t) => {
      t.setAttribute("aria-selected", String(t === tab));
    });
    renderStageDetail(activeStage);
  });
});

function formatPremise(text) {
  const cleaned = String(text || "").replace(/^IF\s+/i, "");
  const clauses = cleaned.split(/\s+AND\s+/i);
  return clauses
    .map((clause) => {
      const match = clause.trim().match(/^([a-z_]+)\s+IS\s+(Low|Medium|High)$/i);
      if (!match) return `<span class="premise-clause">${clause}</span>`;
      const [, feat, level] = match;
      const lvlLower = level.toLowerCase();
      return `<span class="premise-clause"><span class="premise-feat">${feat}</span><span class="premise-lvl premise-lvl-${lvlLower}">${level}</span></span>`;
    })
    .join("");
}

function formatConsequent(coeffs) {
  if (!Array.isArray(coeffs) || coeffs.length < 4) return "";
  const [c0, c1, c2, c3] = coeffs;
  const terms = [
    [c1, "<var>m</var><sub>DL</sub>"],
    [c2, "<var>m</var><sub>XGB</sub>"],
    [c3, "<var>cos</var>"],
  ];
  let expr = `${c0 < 0 ? "&minus;" : ""}${Math.abs(c0).toFixed(3)}`;
  terms.forEach(([val, sym]) => {
    const sign = val < 0 ? " &minus; " : " + ";
    expr += `${sign}${Math.abs(val).toFixed(3)}&thinsp;${sym}`;
  });
  return `<div class="consequent-line"><span class="consequent-tag">THEN</span><span class="math-expr consequent-math"><var>y</var><sub>r</sub> = ${expr}</span></div>`;
}

function renderRulesTable() {
  const q = rulesSearch.value.trim().toLowerCase();
  const maxVote = Math.max(...cachedRules.map((r) => r.voting_strength), 1);

  const filtered = cachedRules.filter((r) => {
    const matchPill = !activePillFilter || r.premise_text.includes(activePillFilter);
    const matchQuery = !q || r.premise_text.toLowerCase().includes(q) || String(r.rule_id).includes(q);
    return matchPill && matchQuery;
  });

  rulesTableBody.innerHTML = filtered
    .map((r) => {
      const ratio = Math.max(0, Math.min(1, r.voting_strength / maxVote));
      const rowClass = r.rank <= 3 ? "top-rule" : "";
      return `
        <tr class="${rowClass}">
          <td class="num sticky-col">#${r.rank}</td>
          <td class="num rule-id-cell">R${r.rule_id}</td>
          <td class="premise-cell">
            <div class="premise-line">${formatPremise(r.premise_text)}</div>
            ${formatConsequent(r.consequent)}
          </td>
          <td class="num">${r.weighted_error.toFixed(4)}</td>
          <td class="num">${r.beta.toFixed(4)}</td>
          <td class="num">
            <div class="strength-cell">
              <div class="strength-track"><div class="strength-fill" style="transform: scaleX(${ratio})"></div></div>
              <span>${r.voting_strength.toFixed(4)}</span>
            </div>
          </td>
        </tr>
      `;
    })
    .join("");
}

document.querySelectorAll(".pill-btn").forEach((pill) => {
  pill.addEventListener("click", () => {
    activePillFilter = pill.dataset.filter;
    document.querySelectorAll(".pill-btn").forEach((p) => {
      p.setAttribute("aria-pressed", String(p === pill));
    });
    renderRulesTable();
  });
});

rulesSearch.addEventListener("input", renderRulesTable);

async function loadPipelineInfo() {
  try {
    const resp = await fetch("/api/pipeline");
    if (!resp.ok) throw new Error("Gagal memuat metadata pipeline.");
    pipelineData = await resp.json();
    cachedRules = pipelineData.fuzzy.star_rules || [];
    renderStageDetail(activeStage);
    renderRulesTable();
  } catch (err) {
    stageDetailPane.innerHTML = `<div class="error-banner">${err.message}</div>`;
  }
}
