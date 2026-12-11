const drawCanvas = document.getElementById("drawCanvas");
const ctx = drawCanvas.getContext("2d");

const inkCanvas = document.createElement("canvas");
inkCanvas.width = drawCanvas.width;
inkCanvas.height = drawCanvas.height;
const inkCtx = inkCanvas.getContext("2d");

const previewCanvas = document.getElementById("previewCanvas");
const previewCtx = previewCanvas.getContext("2d");

const netCanvas = document.getElementById("netCanvas");
const netCtx = netCanvas.getContext("2d");

const colorButtons = document.querySelectorAll(".swatch");
const brushSizeInput = document.getElementById("brushSize");
const brushSizeValue = document.getElementById("brushSizeValue");
const toolSelect = document.getElementById("toolSelect");
const clearBtn = document.getElementById("clearBtn");
const submitBtn = document.getElementById("submitBtn");
const undoBtn = document.getElementById("undoBtn");
const redoBtn = document.getElementById("redoBtn");
const vizModeBtn = document.getElementById("vizModeBtn");
const resetZoomBtn = document.getElementById("resetZoomBtn");
const replayAnimBtn = document.getElementById("replayAnimBtn");
const modeDigitBtn = document.getElementById("modeDigitBtn");
const modeAlnumBtn = document.getElementById("modeAlnumBtn");
const modeFull62Btn = document.getElementById("modeFull62Btn");
const archTag = document.getElementById("archTag");
const topbarDesc = document.getElementById("topbarDesc");
const topbarRules = document.getElementById("topbarRules");
const guessOutput = document.getElementById("guessOutput");
const strokeMeta = document.getElementById("strokeMeta");
const activeZoneNote = document.getElementById("activeZoneNote");
const sequenceStripWrap = document.getElementById("sequenceStripWrap");
const sequenceStrip = document.getElementById("sequenceStrip");
const previewHeading = document.getElementById("previewHeading");
const probHeading = document.getElementById("probHeading");
const probBars = document.getElementById("probBars");
const mathAllSteps = document.getElementById("mathAllSteps");
const thinkingStatus = document.getElementById("thinkingStatus");

const GRID_SIZE = 16;

// Single-digit centered square (x: 110..450, y: 0..340)
const ACTIVE_SIZE = Math.min(drawCanvas.width, drawCanvas.height); // 340
const ACTIVE_X = (drawCanvas.width - ACTIVE_SIZE) / 2; // 110
const ACTIVE_Y = (drawCanvas.height - ACTIVE_SIZE) / 2; // 0

const MIN_ZOOM = 1.0;
const MAX_ZOOM = 4.5;

const VIZ_MODE_STORAGE_KEY = "handwriting_nn_viz_mode";
const VIZ_MODES = [
  { id: "realtime", label: "View: Real-Time", className: "" },
  { id: "textbook", label: "View: Textbook", className: "mode-textbook" },
  { id: "full", label: "View: Full Mesh", className: "mode-full" },
];

const TOOL_PRESETS = {
  pen: { sizeScale: 1.0, alpha: 1.0, composite: "source-over", pressureSensitive: false },
  brush: { sizeScale: 1.2, alpha: 0.92, composite: "source-over", pressureSensitive: true },
  eraser: { sizeScale: 1.9, alpha: 1.0, composite: "destination-out", pressureSensitive: false },
};

let recognitionMode = "digit"; // "digit" | "alnum"
const modelCache = {
  digit: null,
  alnum: null,
  full62: null,
};

let currentTool = toolSelect.value || "pen";
let currentColor = "#0f172a";
let baseBrushSize = Number(brushSizeInput.value) || 12;
let isDrawing = false;
let strokeCount = 0;
let lastPointerType = "none";
let lastPoint = null;
let hoverPoint = null;
let hoverPressure = 0.5;

const MAX_HISTORY_STEPS = 40;
let undoStack = []; // [{ imageData, strokeCount }]
let redoStack = []; // [{ imageData, strokeCount }]

function syncHistoryButtons() {
  undoBtn.disabled = undoStack.length === 0;
  redoBtn.disabled = redoStack.length === 0;
}

function pushUndoSnapshot() {
  const snapshot = {
    imageData: inkCtx.getImageData(0, 0, inkCanvas.width, inkCanvas.height),
    strokeCount,
  };
  undoStack.push(snapshot);
  if (undoStack.length > MAX_HISTORY_STEPS) {
    undoStack.shift();
  }
  redoStack = [];
  syncHistoryButtons();
}

function undoLastStroke() {
  if (undoStack.length === 0 || isDrawing) return;
  redoStack.push({
    imageData: inkCtx.getImageData(0, 0, inkCanvas.width, inkCanvas.height),
    strokeCount,
  });

  const prev = undoStack.pop();
  inkCtx.putImageData(prev.imageData, 0, 0);
  strokeCount = prev.strokeCount;
  updateMeta();
  syncHistoryButtons();
  redrawDisplayCanvas();
}

function redoLastStroke() {
  if (redoStack.length === 0 || isDrawing) return;
  undoStack.push({
    imageData: inkCtx.getImageData(0, 0, inkCanvas.width, inkCanvas.height),
    strokeCount,
  });

  const next = redoStack.pop();
  inkCtx.putImageData(next.imageData, 0, 0);
  strokeCount = next.strokeCount;
  updateMeta();
  syncHistoryButtons();
  redrawDisplayCanvas();
}

let lastRun = null;
let lastSegments = []; // [{ box, isSpace, run, index }]
let selectedSegmentIdx = -1;
let currentWaveProgress = 1;
let animFrameId = null;

let currentVizMode = loadSavedVizMode();
let fullMeshCache = null;

// Network visualizer zoom & pan state
let netZoom = 1.0;
let netPanX = 0.0;
let netPanY = 0.0;
let isNetDragging = false;
let lastNetDragPt = null;
const activeNetPointers = new Map();
let pinchStartDist = null;
let pinchStartMid = null;

inkCtx.lineCap = "round";
inkCtx.lineJoin = "round";

// Lightweight common English letter-pair context prior (case-insensitive mapping to 62-class labels)
const COMMON_NEXT_LETTERS = {
  A: "NTDLRSCI",
  B: "EALORUYI",
  C: "AOHLETRI",
  D: "EAIORUYS",
  E: "NRSDTLAM",
  F: "ORLAEIU",
  G: "HEAORUIL",
  H: "EAIOURYT",
  I: "NSTLCOER",
  J: "OUAEI",
  K: "EILNAS",
  L: "EAIOUYLD",
  M: "AEIOUPBY",
  N: "DGTEASOI",
  O: "NRUFTLMW",
  P: "ROLAEIUH",
  Q: "U",
  R: "EOAITSUY",
  S: "TEHIOAUL",
  T: "HREIOAUL",
  U: "NRTSLCPE",
  V: "EAIOLU",
  W: "AHIEORLN",
  X: "PTCEAI",
  Y: "SOETANL",
  Z: "EAIOLU",
};

function getContextBonus(prevChar, candChar, nextChar) {
  let bonus = 0;
  const candUpper = String(candChar || "").toUpperCase();

  if (prevChar) {
    const prevUpper = String(prevChar).toUpperCase();
    const expectedNext = COMMON_NEXT_LETTERS[prevUpper] || "";
    const rank = expectedNext.indexOf(candUpper);
    if (rank !== -1) {
      bonus += 0.22 * (1 - rank / (expectedNext.length + 1));
    }
  }

  if (nextChar) {
    const nextUpper = String(nextChar).toUpperCase();
    const expectedAfterCand = COMMON_NEXT_LETTERS[candUpper] || "";
    if (expectedAfterCand.includes(nextUpper)) {
      bonus += 0.14;
    }
  }

  return bonus;
}

function applySequenceContextRescoring(segments, labels) {
  // Collect indices of real character segments within each word run
  const charIndices = segments
    .map((seg, idx) => (!seg.isSpace && seg.run ? idx : -1))
    .filter((idx) => idx !== -1);

  if (charIndices.length <= 1) return;

  charIndices.forEach((segIdx, posInSeq) => {
    const seg = segments[segIdx];
    const prevSeg = posInSeq > 0 ? segments[charIndices[posInSeq - 1]] : null;
    const nextSeg = posInSeq < charIndices.length - 1 ? segments[charIndices[posInSeq + 1]] : null;

    // Only apply neighbor context if separated by a space token or adjacent within a word
    const prevIdx = charIndices[posInSeq - 1];
    const nextIdx = charIndices[posInSeq + 1];
    const prevChar =
      prevSeg && prevIdx === segIdx - 1 ? prevSeg.run.ranked[0].label : null;
    const nextChar =
      nextSeg && nextIdx === segIdx + 1 ? nextSeg.run.ranked[0].label : null;

    const rawProbs = seg.run.probs;
    const alpha = 0.85; // visual log-prob weight
    const beta = 0.45;  // sequence context weight

    const rescoredLogits = rawProbs.map((p, idx) => {
      const lbl = labels[idx];
      const visLogP = Math.log(Math.max(p, 1e-7));
      const ctxBonus = getContextBonus(prevChar, lbl, nextChar);
      return alpha * visLogP + beta * ctxBonus;
    });

    const ctxProbs = softmax(rescoredLogits);
    const ranked = ctxProbs
      .map((prob, idx) => ({
        label: labels[idx],
        prob,
        visProb: rawProbs[idx],
        logit: rescoredLogits[idx],
        idx,
      }))
      .sort((a, b) => b.prob - a.prob);

    seg.run.visualRanked = seg.run.ranked;
    seg.run.probs = ctxProbs;
    seg.run.ranked = ranked;
    seg.run.usedContext = Boolean(prevChar || nextChar);
  });
}

function getActiveModel() {
  return modelCache[recognitionMode];
}

function loadSavedVizMode() {
  try {
    const saved = localStorage.getItem(VIZ_MODE_STORAGE_KEY);
    if (VIZ_MODES.some((m) => m.id === saved)) return saved;
  } catch (_) {}
  return "realtime";
}

function saveVizMode(modeId) {
  try {
    localStorage.setItem(VIZ_MODE_STORAGE_KEY, modeId);
  } catch (_) {}
}

function syncVizModeButton() {
  const cfg = VIZ_MODES.find((m) => m.id === currentVizMode) || VIZ_MODES[0];
  vizModeBtn.textContent = cfg.label;
  vizModeBtn.classList.remove("mode-textbook", "mode-full");
  if (cfg.className) vizModeBtn.classList.add(cfg.className);
}

function syncNetCanvasResolution() {
  const rect = netCanvas.getBoundingClientRect();
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const cssW = Math.max(280, Math.round(rect.width || 380));
  const cssH = Math.max(150, Math.round(rect.height || 250));
  const targetW = Math.round(cssW * dpr);
  const targetH = Math.round(cssH * dpr);

  if (netCanvas.width !== targetW || netCanvas.height !== targetH) {
    netCanvas.width = targetW;
    netCanvas.height = targetH;
    fullMeshCache = null;
    clampNetPan();
    drawNetworkScene(lastRun, currentWaveProgress);
  }
}

function renderLatex(texString) {
  if (window.katex && typeof window.katex.renderToString === "function") {
    try {
      return window.katex.renderToString(texString, { throwOnError: true, strict: false });
    } catch (_) {
      return `<span class="katex-fallback">${texString}</span>`;
    }
  }
  return `<span class="katex-fallback">${texString}</span>`;
}

function renderInlineMath(htmlString) {
  if (!window.katex || typeof window.katex.renderToString !== "function") {
    return htmlString;
  }
  return htmlString.replace(/\$([^$\n]+?)\$/g, (_, tex) => {
    try {
      const rendered = window.katex.renderToString(tex, { throwOnError: true, strict: false });
      return `<span class="inline-math">${rendered}</span>`;
    } catch (_) {
      return `$${tex}$`;
    }
  });
}

window.addEventListener("load", () => {
  if (lastRun && getActiveModel()) {
    renderAllSteps(lastRun);
  }
});

function getEffectiveBrushSize(pointerType, pressure) {
  const preset = TOOL_PRESETS[currentTool];
  const base = Math.max(2, baseBrushSize * preset.sizeScale);
  if (preset.pressureSensitive && pointerType === "pen" && typeof pressure === "number" && pressure > 0) {
    const clamped = Math.max(0.05, Math.min(1, pressure));
    return base * (0.4 + clamped * 1.5);
  }
  return base;
}

function redrawDisplayCanvas() {
  ctx.clearRect(0, 0, drawCanvas.width, drawCanvas.height);
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(0, 0, drawCanvas.width, drawCanvas.height);
  ctx.drawImage(inkCanvas, 0, 0);

  ctx.save();
  if (recognitionMode === "digit") {
    ctx.fillStyle = "rgba(15, 23, 42, 0.22)";
    ctx.fillRect(0, 0, ACTIVE_X, drawCanvas.height);
    ctx.fillRect(ACTIVE_X + ACTIVE_SIZE, 0, drawCanvas.width - (ACTIVE_X + ACTIVE_SIZE), drawCanvas.height);

    ctx.setLineDash([6, 5]);
    ctx.strokeStyle = "rgba(2, 132, 199, 0.75)";
    ctx.lineWidth = 1.5;
    ctx.strokeRect(ACTIVE_X + 0.75, ACTIVE_Y + 0.75, ACTIVE_SIZE - 1.5, ACTIVE_SIZE - 1.5);
  } else {
    // Full-canvas writing guide for multi-character sequences
    ctx.setLineDash([5, 5]);
    ctx.strokeStyle = "rgba(2, 132, 199, 0.45)";
    ctx.lineWidth = 1.25;
    ctx.strokeRect(8, 8, drawCanvas.width - 16, drawCanvas.height - 16);

    // Subtle baseline guide
    ctx.beginPath();
    ctx.moveTo(20, drawCanvas.height * 0.74);
    ctx.lineTo(drawCanvas.width - 20, drawCanvas.height * 0.74);
    ctx.strokeStyle = "rgba(148, 163, 184, 0.35)";
    ctx.stroke();

    // Draw detected character bounding boxes if available
    ctx.setLineDash([]);
    lastSegments.forEach((seg, idx) => {
      if (seg.isSpace || !seg.box) return;
      const isSelected = idx === selectedSegmentIdx;
      const { minX, minY, maxX, maxY } = seg.box;
      ctx.strokeStyle = isSelected ? "#0284c7" : "#16a34a";
      ctx.lineWidth = isSelected ? 2.2 : 1.5;
      ctx.strokeRect(minX - 3, minY - 3, maxX - minX + 6, maxY - minY + 6);

      const tag = seg.run ? seg.run.ranked[0].label : "?";
      ctx.font = "bold 12px ui-monospace, monospace";
      ctx.fillStyle = isSelected ? "#0284c7" : "#15803d";
      ctx.fillText(tag, minX - 2, Math.max(14, minY - 6));
    });
  }
  ctx.restore();

  if (hoverPoint) {
    const radius = getEffectiveBrushSize(lastPointerType, hoverPressure) / 2;
    ctx.save();
    ctx.beginPath();
    ctx.arc(hoverPoint.x, hoverPoint.y, Math.max(2, radius), 0, Math.PI * 2);
    ctx.lineWidth = 1.5;
    ctx.strokeStyle =
      currentTool === "eraser" ? "rgba(220, 38, 38, 0.9)" : "rgba(2, 132, 199, 0.9)";
    ctx.fillStyle =
      currentTool === "eraser" ? "rgba(248, 113, 113, 0.14)" : "rgba(56, 189, 248, 0.12)";
    ctx.fill();
    ctx.stroke();
    ctx.restore();
  }
}

async function ensureModelLoaded(mode) {
  if (modelCache[mode]) return modelCache[mode];

  const modelUrls = {
    digit: "./model/weights.json",
    alnum: "./model/alnum_weights.json",
    full62: "./model/full62_weights.json",
  };
  const url = modelUrls[mode];
  if (!url) throw new Error(`Unknown recognition mode: ${mode}`);

  const res = await fetch(url, { cache: "no-store" });
  if (!res.ok) throw new Error(`HTTP ${res.status} loading ${url}`);
  const data = await res.json();
  modelCache[mode] = data;
  return data;
}

function updateArchTag() {
  const m = getActiveModel();
  if (m && m.b1 && m.b2 && m.b3) {
    archTag.textContent = `256→${m.b1.length}→${m.b2.length}→${m.b3.length}`;
  } else {
    archTag.textContent = recognitionMode === "digit" ? "256→1024→512→10" : "256→1024→512→36";
  }
}

async function switchRecognitionMode(newMode) {
  if (recognitionMode === newMode && getActiveModel()) return;
  recognitionMode = newMode;

  modeDigitBtn.classList.toggle("active", newMode === "digit");
  modeAlnumBtn.classList.toggle("active", newMode === "alnum");
  if (modeFull62Btn) {
    modeFull62Btn.classList.toggle("active", newMode === "full62");
    modeFull62Btn.addEventListener("click", () => switchRecognitionMode("full62"));
  }
  
  if (newMode === "digit") {
    topbarDesc.innerHTML =
      'Draw a single digit (<strong>0–9</strong>) inside the highlighted <strong>center square</strong> of the canvas, then click <strong>Submit</strong>. Non-digits or messy strokes are flagged as a <strong>doodle or scribble</strong>.';
    topbarRules.innerHTML =
      "<strong>Rules &amp; Limits:</strong> Use bold strokes so details survive 16×16 scaling · Outer left/right margins are outside the active square and ignored.";
    activeZoneNote.textContent = `Active zone: center ${ACTIVE_SIZE}×${ACTIVE_SIZE} square`;
    sequenceStripWrap.classList.add("hidden");
  } else if (newMode === "alnum") {
    topbarDesc.innerHTML =
      'Write one or more characters (<strong>0–9, A–Z</strong>) left-to-right anywhere inside the canvas, then click <strong>Submit</strong>. Leave small gaps between characters and larger gaps between words.';
    topbarRules.innerHTML =
      "<strong>Phase 2A (36 Classes):</strong> Digits 0–9 + Uppercase A–Z · Click any detected character card below to inspect its pathways and math.";
    activeZoneNote.textContent = `Active zone: full ${drawCanvas.width}×${drawCanvas.height} canvas`;
  } else {
    topbarDesc.innerHTML =
      'Write characters or words (<strong>0–9, A–Z, a–z</strong>) left-to-right across the canvas, then click <strong>Submit</strong>. Neighboring letters are scored with sequence context to resolve close lookalikes.';
    topbarRules.innerHTML =
      "<strong>Phase 2B (62 Classes + Context):</strong> Digits 0–9, Uppercase A–Z, Lowercase a–z · Visual MLP probabilities combined with neighbor context priors.";
    activeZoneNote.textContent = `Active zone: full ${drawCanvas.width}×${drawCanvas.height} canvas`;
  }

  resetInspector();
  redrawDisplayCanvas();
  updateArchTag();

  guessOutput.innerHTML =
    newMode === "digit"
      ? "Loading digit weights…"
      : newMode === "alnum"
      ? "Loading 36-class (0–9, A–Z) weights…"
      : "Loading 62-class (0–9, A–Z, a–z) weights…";

  try {
    await ensureModelLoaded(newMode);
    updateArchTag();
    guessOutput.innerHTML =
      newMode === "digit"
        ? 'Model ready — draw a digit (<strong>0–9</strong>) in the center square and click <strong>Submit</strong>.'
        : newMode === "alnum"
        ? '36-class model ready — write characters (<strong>0–9, A–Z</strong>) left-to-right and click <strong>Submit</strong>.'
        : '62-class + context model ready — write characters or words (<strong>0–9, A–Z, a–z</strong>) and click <strong>Submit</strong>.';
  } catch (err) {
    console.error(err);
    guessOutput.innerHTML =
      newMode === "full62"
        ? '<strong>62-class model not found:</strong> Run <code>python train_full62.py</code> (or <code>--fast</code>) to generate <code>model/full62_weights.json</code>.'
        : newMode === "alnum"
        ? '<strong>36-class model not found:</strong> Run <code>python train_alnum.py</code> first to generate <code>model/alnum_weights.json</code>.'
        : '<strong>Model not loaded:</strong> Make sure <code>model/weights.json</code> exists.';
  }
}

function applyInkStyle(pointerType, pressure) {
  const preset = TOOL_PRESETS[currentTool];
  inkCtx.globalCompositeOperation = preset.composite;
  inkCtx.globalAlpha = preset.alpha;
  inkCtx.strokeStyle = currentColor;
  inkCtx.lineWidth = getEffectiveBrushSize(pointerType, pressure);
}

function getCanvasCoords(canvasEl, event) {
  const rect = canvasEl.getBoundingClientRect();
  const scaleX = canvasEl.width / Math.max(1, rect.width);
  const scaleY = canvasEl.height / Math.max(1, rect.height);
  return {
    x: (event.clientX - rect.left) * scaleX,
    y: (event.clientY - rect.top) * scaleY,
  };
}

function clampNetPan() {
  const w = netCanvas.width;
  const h = netCanvas.height;
  const maxPanX = Math.max(0, w * netZoom * 0.65);
  const maxPanY = Math.max(0, h * netZoom * 0.65);
  netPanX = Math.max(-maxPanX, Math.min(maxPanX, netPanX));
  netPanY = Math.max(-maxPanY, Math.min(maxPanY, netPanY));
}

function syncResetZoomButton() {
  const hasTransform =
    Math.abs(netZoom - 1.0) > 0.005 || Math.abs(netPanX) > 0.5 || Math.abs(netPanY) > 0.5;
  resetZoomBtn.disabled = !hasTransform;
}

function resetNetView() {
  netZoom = 1.0;
  netPanX = 0.0;
  netPanY = 0.0;
  isNetDragging = false;
  lastNetDragPt = null;
  pinchStartDist = null;
  pinchStartMid = null;
  netCanvas.classList.remove("grabbing");
  syncResetZoomButton();
  drawNetworkScene(lastRun, currentWaveProgress);
}

function zoomNetAt(anchorX, anchorY, zoomFactor) {
  const prevZoom = netZoom;
  const nextZoom = Math.max(MIN_ZOOM, Math.min(MAX_ZOOM, prevZoom * zoomFactor));
  if (Math.abs(nextZoom - prevZoom) < 1e-5) return;

  const worldX = (anchorX - netPanX) / prevZoom;
  const worldY = (anchorY - netPanY) / prevZoom;

  netZoom = nextZoom;
  netPanX = anchorX - worldX * nextZoom;
  netPanY = anchorY - worldY * nextZoom;

  if (netZoom <= MIN_ZOOM + 0.001) {
    netZoom = MIN_ZOOM;
    netPanX = 0;
    netPanY = 0;
  } else {
    clampNetPan();
  }

  syncResetZoomButton();
  drawNetworkScene(lastRun, currentWaveProgress);
}

function updateMeta() {
  strokeMeta.textContent = `Strokes: ${strokeCount} · Input: ${lastPointerType}`;
}

function cancelAnimation() {
  if (animFrameId !== null) {
    cancelAnimationFrame(animFrameId);
    animFrameId = null;
  }
}

function resetInspector() {
  cancelAnimation();
  lastRun = null;
  lastSegments = [];
  selectedSegmentIdx = -1;
  currentWaveProgress = 1;
  replayAnimBtn.disabled = true;
  sequenceStripWrap.classList.add("hidden");
  sequenceStrip.innerHTML = "";
  guessOutput.classList.remove("doodle");
  thinkingStatus.textContent = "Idle — draw in the canvas and click Submit.";
  probBars.innerHTML = '<span class="muted-copy">No prediction yet.</span>';
  mathAllSteps.innerHTML = `
    <p class="muted-copy">
      Submit a character or word to view all four steps with LaTeX formulas and code.
    </p>
  `;
  resetNetView();
  netCtx.clearRect(0, 0, netCanvas.width, netCanvas.height);
}

function clearCanvas() {
  inkCtx.save();
  inkCtx.globalCompositeOperation = "source-over";
  inkCtx.globalAlpha = 1.0;
  inkCtx.clearRect(0, 0, inkCanvas.width, inkCanvas.height);
  inkCtx.restore();

  previewCtx.clearRect(0, 0, previewCanvas.width, previewCanvas.height);
  strokeCount = 0;
  undoStack = [];
  redoStack = [];
  syncHistoryButtons();
  lastPointerType = "none";
  lastPoint = null;
  updateMeta();
  resetInspector();
  redrawDisplayCanvas();

  guessOutput.innerHTML =
    recognitionMode === "digit"
      ? 'Cleared. Draw a single digit (<strong>0–9</strong>) in the center square and click <strong>Submit</strong>.'
      : 'Cleared. Write characters (<strong>0–9, A–Z</strong>) left-to-right and click <strong>Submit</strong>.';
}

modeDigitBtn.addEventListener("click", () => switchRecognitionMode("digit"));
modeAlnumBtn.addEventListener("click", () => switchRecognitionMode("alnum"));

colorButtons.forEach((btn) => {
  btn.addEventListener("click", () => {
    colorButtons.forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    currentColor = btn.dataset.color;

    if (currentTool === "eraser") {
      currentTool = "pen";
      toolSelect.value = "pen";
    }
    redrawDisplayCanvas();
  });
});

brushSizeInput.addEventListener("input", () => {
  baseBrushSize = Number(brushSizeInput.value) || 12;
  brushSizeValue.textContent = `${baseBrushSize}px`;
  redrawDisplayCanvas();
});

toolSelect.addEventListener("change", () => {
  currentTool = toolSelect.value;
  redrawDisplayCanvas();
});

vizModeBtn.addEventListener("click", () => {
  const idx = VIZ_MODES.findIndex((m) => m.id === currentVizMode);
  const next = VIZ_MODES[(idx + 1) % VIZ_MODES.length];
  currentVizMode = next.id;
  saveVizMode(currentVizMode);
  syncVizModeButton();

  if (lastRun) {
    playThinkingAnimation(lastRun, () => {
      const modeName = next.label.replace("View: ", "");
      thinkingStatus.textContent = `Done (${modeName}) — ${lastRun.a1.filter((v) => v > 0).length}/${lastRun.a1.length} H1 & ${lastRun.a2.filter((v) => v > 0).length}/${lastRun.a2.length} H2 active.`;
    });
  } else {
    drawNetworkScene(null, 1);
  }
});

resetZoomBtn.addEventListener("click", resetNetView);

// ---------- NETWORK VISUALIZER ZOOM & PAN ----------
netCanvas.addEventListener(
  "wheel",
  (event) => {
    event.preventDefault();
    const pt = getCanvasCoords(netCanvas, event);
    const factor = event.deltaY < 0 ? 1.15 : 1 / 1.15;
    zoomNetAt(pt.x, pt.y, factor);
  },
  { passive: false }
);

function getPinchMetrics() {
  const pts = Array.from(activeNetPointers.values());
  if (pts.length < 2) return null;
  const [p1, p2] = pts;
  return {
    dist: Math.max(1, Math.hypot(p2.x - p1.x, p2.y - p1.y)),
    midX: (p1.x + p2.x) / 2,
    midY: (p1.y + p2.y) / 2,
  };
}

netCanvas.addEventListener("pointerdown", (event) => {
  if (event.pointerType === "mouse" && event.button !== 0) return;
  event.preventDefault();
  netCanvas.setPointerCapture(event.pointerId);
  const pt = getCanvasCoords(netCanvas, event);
  activeNetPointers.set(event.pointerId, pt);

  if (activeNetPointers.size >= 2) {
    isNetDragging = false;
    lastNetDragPt = null;
    const metrics = getPinchMetrics();
    if (metrics) {
      pinchStartDist = metrics.dist;
      pinchStartMid = { x: metrics.midX, y: metrics.midY };
    }
  } else {
    isNetDragging = true;
    lastNetDragPt = pt;
    netCanvas.classList.add("grabbing");
  }
});

netCanvas.addEventListener("pointermove", (event) => {
  if (!activeNetPointers.has(event.pointerId)) return;
  event.preventDefault();

  const pt = getCanvasCoords(netCanvas, event);
  activeNetPointers.set(event.pointerId, pt);

  if (activeNetPointers.size >= 2) {
    const metrics = getPinchMetrics();
    if (!metrics) return;
    if (!pinchStartDist || !pinchStartMid) {
      pinchStartDist = metrics.dist;
      pinchStartMid = { x: metrics.midX, y: metrics.midY };
      return;
    }

    const scaleRatio = metrics.dist / pinchStartDist;
    const panDeltaX = metrics.midX - pinchStartMid.x;
    const panDeltaY = metrics.midY - pinchStartMid.y;

    if (Math.abs(scaleRatio - 1) > 0.005) zoomNetAt(metrics.midX, metrics.midY, scaleRatio);
    if (Math.abs(panDeltaX) > 0.2 || Math.abs(panDeltaY) > 0.2) {
      netPanX += panDeltaX;
      netPanY += panDeltaY;
      clampNetPan();
      syncResetZoomButton();
      drawNetworkScene(lastRun, currentWaveProgress);
    }

    pinchStartDist = metrics.dist;
    pinchStartMid = { x: metrics.midX, y: metrics.midY };
    return;
  }

  if (isNetDragging && lastNetDragPt && netZoom > MIN_ZOOM + 0.001) {
    netPanX += pt.x - lastNetDragPt.x;
    netPanY += pt.y - lastNetDragPt.y;
    clampNetPan();
    syncResetZoomButton();
    drawNetworkScene(lastRun, currentWaveProgress);
  }
  lastNetDragPt = pt;
});

function handleNetPointerEnd(event) {
  if (netCanvas.hasPointerCapture(event.pointerId)) {
    netCanvas.releasePointerCapture(event.pointerId);
  }
  activeNetPointers.delete(event.pointerId);
  if (activeNetPointers.size < 2) {
    pinchStartDist = null;
    pinchStartMid = null;
  }
  if (activeNetPointers.size === 1) {
    const remaining = Array.from(activeNetPointers.values())[0];
    lastNetDragPt = { ...remaining };
    isNetDragging = true;
  } else if (activeNetPointers.size === 0) {
    isNetDragging = false;
    lastNetDragPt = null;
    netCanvas.classList.remove("grabbing");
  }
}

netCanvas.addEventListener("pointerup", handleNetPointerEnd);
netCanvas.addEventListener("pointercancel", handleNetPointerEnd);

// ---------- DRAWING CANVAS POINTER EVENTS ----------
drawCanvas.addEventListener("pointerdown", (event) => {
  event.preventDefault();
  drawCanvas.setPointerCapture(event.pointerId);

  pushUndoSnapshot();
  isDrawing = true;
  lastPointerType = event.pointerType || "unknown";
  hoverPressure = event.pressure > 0 ? event.pressure : 0.5;
  strokeCount += 1;
  updateMeta();

  applyInkStyle(event.pointerType, event.pressure);
  lastPoint = getCanvasCoords(drawCanvas, event);
  hoverPoint = lastPoint;

  inkCtx.beginPath();
  inkCtx.arc(lastPoint.x, lastPoint.y, inkCtx.lineWidth / 2, 0, Math.PI * 2);
  if (currentTool === "eraser") {
    inkCtx.save();
    inkCtx.globalCompositeOperation = "destination-out";
    inkCtx.globalAlpha = 1;
    inkCtx.fill();
    inkCtx.restore();
  } else {
    inkCtx.save();
    inkCtx.globalAlpha = TOOL_PRESETS[currentTool].alpha;
    inkCtx.fillStyle = currentColor;
    inkCtx.fill();
    inkCtx.restore();
  }

  redrawDisplayCanvas();
});

drawCanvas.addEventListener("pointermove", (event) => {
  const pt = getCanvasCoords(drawCanvas, event);
  if (event.pointerType) lastPointerType = event.pointerType;
  if (event.pressure > 0) hoverPressure = event.pressure;
  hoverPoint = pt;

  if (!isDrawing) {
    redrawDisplayCanvas();
    return;
  }

  event.preventDefault();
  applyInkStyle(event.pointerType, event.pressure);

  inkCtx.beginPath();
  inkCtx.moveTo(lastPoint.x, lastPoint.y);
  inkCtx.lineTo(pt.x, pt.y);
  inkCtx.stroke();

  lastPoint = pt;
  redrawDisplayCanvas();
});

function stopDrawing(event) {
  if (event && drawCanvas.hasPointerCapture(event.pointerId)) {
    drawCanvas.releasePointerCapture(event.pointerId);
  }
  if (!isDrawing) return;
  isDrawing = false;
  lastPoint = null;
  if (event && event.pointerType === "touch") hoverPoint = null;
  redrawDisplayCanvas();
}

drawCanvas.addEventListener("pointerup", stopDrawing);
drawCanvas.addEventListener("pointercancel", stopDrawing);
drawCanvas.addEventListener("pointerleave", () => {
  if (!isDrawing) {
    hoverPoint = null;
    redrawDisplayCanvas();
  }
});

// ---------- NORMALIZATION & MULTI-CHARACTER SEGMENTATION ----------
function extractRegion16x16(srcX, srcY, srcW, srcH, padPx = 16) {
  const regionCanvas = document.createElement("canvas");
  regionCanvas.width = srcW;
  regionCanvas.height = srcH;
  const rCtx = regionCanvas.getContext("2d");
  rCtx.fillStyle = "#ffffff";
  rCtx.fillRect(0, 0, srcW, srcH);
  rCtx.drawImage(inkCanvas, srcX, srcY, srcW, srcH, 0, 0, srcW, srcH);

  const data = rCtx.getImageData(0, 0, srcW, srcH).data;
  let minX = srcW;
  let minY = srcH;
  let maxX = -1;
  let maxY = -1;

  for (let y = 0; y < srcH; y++) {
    for (let x = 0; x < srcW; x++) {
      const idx = (y * srcW + x) * 4;
      const lum = (0.299 * data[idx] + 0.587 * data[idx + 1] + 0.114 * data[idx + 2]) / 255;
      if (lum < 0.86) {
        if (x < minX) minX = x;
        if (y < minY) minY = y;
        if (x > maxX) maxX = x;
        if (y > maxY) maxY = y;
      }
    }
  }

  if (maxX < minX || maxY < minY) {
    return { grid: new Array(GRID_SIZE * GRID_SIZE).fill(0), inkSum: 0 };
  }

  minX = Math.max(0, minX - padPx);
  minY = Math.max(0, minY - padPx);
  maxX = Math.min(srcW - 1, maxX + padPx);
  maxY = Math.min(srcH - 1, maxY + padPx);

  const boxW = Math.max(1, maxX - minX + 1);
  const boxH = Math.max(1, maxY - minY + 1);

  const scaled = document.createElement("canvas");
  scaled.width = GRID_SIZE;
  scaled.height = GRID_SIZE;
  const sCtx = scaled.getContext("2d");
  sCtx.fillStyle = "#ffffff";
  sCtx.fillRect(0, 0, GRID_SIZE, GRID_SIZE);

  const targetBox = 12;
  const scale = Math.min(targetBox / boxW, targetBox / boxH);
  const drawW = boxW * scale;
  const drawH = boxH * scale;
  const startX = (GRID_SIZE - drawW) / 2;
  const startY = (GRID_SIZE - drawH) / 2;

  sCtx.drawImage(regionCanvas, minX, minY, boxW, boxH, startX, startY, drawW, drawH);

  const rawData = sCtx.getImageData(0, 0, GRID_SIZE, GRID_SIZE).data;
  const rawGrid = new Array(GRID_SIZE * GRID_SIZE).fill(0);

  let totalMass = 0;
  let weightedX = 0;
  let weightedY = 0;

  for (let y = 0; y < GRID_SIZE; y++) {
    for (let x = 0; x < GRID_SIZE; x++) {
      const idx = (y * GRID_SIZE + x) * 4;
      const lum =
        (0.299 * rawData[idx] + 0.587 * rawData[idx + 1] + 0.114 * rawData[idx + 2]) / 255;
      const darkness = Math.max(0, Math.min(1, Math.pow(1 - lum, 0.78)));
      const pIdx = y * GRID_SIZE + x;
      rawGrid[pIdx] = darkness;

      totalMass += darkness;
      weightedX += x * darkness;
      weightedY += y * darkness;
    }
  }

  const centeredGrid = new Array(GRID_SIZE * GRID_SIZE).fill(0);
  if (totalMass > 0) {
    const cx = weightedX / totalMass;
    const cy = weightedY / totalMass;
    const shiftX = Math.round(7.5 - cx);
    const shiftY = Math.round(7.5 - cy);

    for (let y = 0; y < GRID_SIZE; y++) {
      for (let x = 0; x < GRID_SIZE; x++) {
        const nx = x + shiftX;
        const ny = y + shiftY;
        if (nx >= 0 && nx < GRID_SIZE && ny >= 0 && ny < GRID_SIZE) {
          centeredGrid[ny * GRID_SIZE + nx] = rawGrid[y * GRID_SIZE + x];
        }
      }
    }
  }

  const peak = Math.max(...centeredGrid, 0);
  let inkSum = 0;
  const grid = centeredGrid.map((v) => {
    const norm = peak > 0 ? v / peak : 0;
    inkSum += norm;
    return norm;
  });

  return { grid, inkSum };
}

function renderPreview16x16(grid) {
  previewCtx.clearRect(0, 0, previewCanvas.width, previewCanvas.height);
  const cellW = previewCanvas.width / GRID_SIZE;
  const cellH = previewCanvas.height / GRID_SIZE;

  for (let row = 0; row < GRID_SIZE; row++) {
    for (let col = 0; col < GRID_SIZE; col++) {
      const val = grid[row * GRID_SIZE + col];
      const shade = Math.round(val * 255);
      previewCtx.fillStyle = `rgb(${shade}, ${shade}, ${shade})`;
      previewCtx.fillRect(col * cellW, row * cellH, cellW, cellH);
    }
  }
}

/**
 * Finds connected ink components across the full canvas, merges vertically stacked /
 * horizontally overlapping strokes (e.g. broken crossbars), sorts left-to-right,
 * and inserts space tokens when horizontal gaps exceed 0.55x average character width.
 */
function segmentCharactersOnCanvas() {
  const w = inkCanvas.width;
  const h = inkCanvas.height;
  const imgData = inkCtx.getImageData(0, 0, w, h).data;

  // 2x downsampled mask for fast connected-component labeling
  const step = 2;
  const gw = Math.floor(w / step);
  const gh = Math.floor(h / step);
  const mask = new Uint8Array(gw * gh);
  const visited = new Uint8Array(gw * gh);

  for (let gy = 0; gy < gh; gy++) {
    for (let gx = 0; gx < gw; gx++) {
      const idx = (gy * step * w + gx * step) * 4;
      const alpha = imgData[idx + 3];
      if (alpha > 40) {
        mask[gy * gw + gx] = 1;
      }
    }
  }

  const rawBoxes = [];
  const stackX = new Int32Array(gw * gh);
  const stackY = new Int32Array(gw * gh);

  for (let y = 0; y < gh; y++) {
    for (let x = 0; x < gw; x++) {
      const start = y * gw + x;
      if (!mask[start] || visited[start]) continue;

      let top = 0;
      stackX[top] = x;
      stackY[top] = y;
      visited[start] = 1;

      let minX = x;
      let maxX = x;
      let minY = y;
      let maxY = y;
      let count = 0;

      while (top >= 0) {
        const cx = stackX[top];
        const cy = stackY[top];
        top -= 1;
        count += 1;

        if (cx < minX) minX = cx;
        if (cx > maxX) maxX = cx;
        if (cy < minY) minY = cy;
        if (cy > maxY) maxY = cy;

        for (let dy = -1; dy <= 1; dy++) {
          const ny = cy + dy;
          if (ny < 0 || ny >= gh) continue;
          for (let dx = -1; dx <= 1; dx++) {
            const nx = cx + dx;
            if (nx < 0 || nx >= gw) continue;
            const nIdx = ny * gw + nx;
            if (mask[nIdx] && !visited[nIdx]) {
              visited[nIdx] = 1;
              top += 1;
              stackX[top] = nx;
              stackY[top] = ny;
            }
          }
        }
      }

      // Ignore tiny stray specks (< 6 grid pixels)
      if (count >= 6) {
        rawBoxes.push({
          minX: minX * step,
          minY: minY * step,
          maxX: (maxX + 1) * step,
          maxY: (maxY + 1) * step,
        });
      }
    }
  }

  if (rawBoxes.length === 0) return [];

  rawBoxes.sort((a, b) => a.minX - b.minX);

  // Merge components that strongly overlap horizontally (multi-stroke characters like H, A, T, E)
  const merged = [];
  for (const box of rawBoxes) {
    if (merged.length === 0) {
      merged.push({ ...box });
      continue;
    }
    const prev = merged[merged.length - 1];
    const overlapX = Math.min(prev.maxX, box.maxX) - Math.max(prev.minX, box.minX);
    const minW = Math.min(prev.maxX - prev.minX, box.maxX - box.minX);
    if (minW > 0 && overlapX / minW > 0.48) {
      prev.minX = Math.min(prev.minX, box.minX);
      prev.minY = Math.min(prev.minY, box.minY);
      prev.maxX = Math.max(prev.maxX, box.maxX);
      prev.maxY = Math.max(prev.maxY, box.maxY);
    } else {
      merged.push({ ...box });
    }
  }

  const avgWidth =
    merged.reduce((acc, b) => acc + (b.maxX - b.minX), 0) / Math.max(1, merged.length);
  const spaceGapThreshold = Math.max(24, avgWidth * 0.58);

  const tokens = [];
  merged.forEach((box, idx) => {
    if (idx > 0) {
      const gap = box.minX - merged[idx - 1].maxX;
      if (gap > spaceGapThreshold) {
        tokens.push({ isSpace: true });
      }
    }
    tokens.push({ isSpace: false, box });
  });

  return tokens;
}

function relu(z) {
  return z > 0 ? z : 0;
}

function softmax(logits) {
  const maxVal = Math.max(...logits);
  const exps = logits.map((v) => Math.exp(v - maxVal));
  const sum = exps.reduce((acc, v) => acc + v, 0);
  return exps.map((v) => v / sum);
}

function predictForward(x, weights) {
  const { W1, b1, W2, b2, W3, b3, labels } = weights;
  const h1Dim = b1.length;
  const h2Dim = b2.length;
  const outDim = b3.length;

  const z1 = new Array(h1Dim).fill(0);
  const a1 = new Array(h1Dim).fill(0);
  for (let j = 0; j < h1Dim; j++) {
    let sum = b1[j];
    for (let i = 0; i < x.length; i++) {
      sum += x[i] * W1[i][j];
    }
    z1[j] = sum;
    a1[j] = relu(sum);
  }

  const z2 = new Array(h2Dim).fill(0);
  const a2 = new Array(h2Dim).fill(0);
  for (let k = 0; k < h2Dim; k++) {
    let sum = b2[k];
    for (let j = 0; j < h1Dim; j++) {
      sum += a1[j] * W2[j][k];
    }
    z2[k] = sum;
    a2[k] = relu(sum);
  }

  const logits = new Array(outDim).fill(0);
  for (let m = 0; m < outDim; m++) {
    let sum = b3[m];
    for (let k = 0; k < h2Dim; k++) {
      sum += a2[k] * W3[k][m];
    }
    logits[m] = sum;
  }

  const probs = softmax(logits);
  const ranked = probs
    .map((prob, idx) => ({ label: labels[idx], prob, logit: logits[idx], idx }))
    .sort((a, b) => b.prob - a.prob);

  return { x, z1, a1, z2, a2, logits, probs, ranked };
}

function classifyWithDoodleGuard(inkSum, forwardResult) {
  const { ranked } = forwardResult;
  const top1 = ranked[0];
  const top2 = ranked[1];
  const margin = top1.prob - top2.prob;

  if (inkSum < 4.5 || inkSum > 130) {
    return {
      isDoodle: true,
      reason: `Ink mass (${inkSum.toFixed(1)}) looks like a scribble or doodle rather than a digit.`,
    };
  }

  if (top1.prob < 0.48 || margin < 0.16) {
    return {
      isDoodle: true,
      reason: `Uncertain shape (${(top1.prob * 100).toFixed(1)}% top, ${(margin * 100).toFixed(1)}% margin over "${top2.label}").`,
    };
  }

  return { isDoodle: false };
}

function renderProbBars(forwardResult, labels, topLabel, isDoodle) {
  probBars.innerHTML = "";
  const { probs, ranked } = forwardResult;

  // For 10 classes show all 10; for 36 classes show top 10 ranked probabilities cleanly
  const itemsToShow =
    labels.length <= 12
      ? probs.map((p, idx) => ({ label: labels[idx], prob: p }))
      : ranked.slice(0, 10);

  probHeading.textContent =
    labels.length <= 12 ? "Class Probabilities" : "Top 10 Class Probabilities (of 36)";

  itemsToShow.forEach(({ label, prob }) => {
    const pct = (prob * 100).toFixed(1);
    const isTop = !isDoodle && label === topLabel;
    const row = document.createElement("div");
    row.className = "prob-row";
    row.innerHTML = `
      <span>${label}</span>
      <div class="prob-track">
        <div class="prob-fill ${isTop ? "top" : ""}" style="width: ${pct}%"></div>
      </div>
      <span>${pct}%</span>
    `;
    probBars.appendChild(row);
  });
}

function evenlySpacedY(count, topPad, bottomPad, height) {
  if (count <= 1) return [height / 2];
  const usable = height - topPad - bottomPad;
  return Array.from({ length: count }, (_, idx) => topPad + (idx / (count - 1)) * usable);
}

function bucketActivations(arr, buckets) {
  if (arr.length <= buckets) return arr.slice();
  const out = new Array(buckets).fill(0);
  const chunkSize = arr.length / buckets;
  for (let b = 0; b < buckets; b++) {
    const start = Math.floor(b * chunkSize);
    const end = Math.max(start + 1, Math.floor((b + 1) * chunkSize));
    let sum = 0;
    for (let i = start; i < end; i++) sum += arr[i];
    out[b] = sum / (end - start);
  }
  return out;
}

function getFullMeshBackgroundCache(cssW, cssH, dpr, h1Len, h2Len, outLen, layout) {
  const key = `${cssW}x${cssH}@${dpr}:${h1Len}-${h2Len}-${outLen}`;
  if (fullMeshCache && fullMeshCache.key === key) return fullMeshCache.canvas;

  const off = document.createElement("canvas");
  off.width = Math.round(cssW * dpr);
  off.height = Math.round(cssH * dpr);
  const octx = off.getContext("2d");
  octx.setTransform(dpr, 0, 0, dpr, 0, 0);

  const { inputCenterX, h1X, h2X, outX, gridBox, h1Ys, h2Ys, outYs } = layout;

  octx.lineWidth = 0.45;
  octx.strokeStyle = "rgba(148, 163, 184, 0.045)";

  for (let i = 0; i < 256; i += 4) {
    const row = Math.floor(i / GRID_SIZE);
    const col = i % GRID_SIZE;
    const ix = inputCenterX - gridBox / 2 + ((col + 0.5) / GRID_SIZE) * gridBox;
    const iy = cssH / 2 - gridBox / 2 + ((row + 0.5) / GRID_SIZE) * gridBox;
    for (let j = 0; j < h1Len; j += 2) {
      octx.beginPath();
      octx.moveTo(ix, iy);
      octx.lineTo(h1X, h1Ys[j]);
      octx.stroke();
    }
  }

  octx.strokeStyle = "rgba(148, 163, 184, 0.022)";
  for (let j = 0; j < h1Len; j += 2) {
    for (let k = 0; k < h2Len; k += 2) {
      octx.beginPath();
      octx.moveTo(h1X, h1Ys[j]);
      octx.lineTo(h2X, h2Ys[k]);
      octx.stroke();
    }
  }

  octx.strokeStyle = "rgba(148, 163, 184, 0.055)";
  for (let k = 0; k < h2Len; k++) {
    for (let m = 0; m < outLen; m++) {
      octx.beginPath();
      octx.moveTo(h2X, h2Ys[k]);
      octx.lineTo(outX, outYs[m]);
      octx.stroke();
    }
  }

  fullMeshCache = { key, canvas: off };
  return off;
}

function drawNetworkScene(run, waveProgress = 1) {
  currentWaveProgress = waveProgress;
  const model = getActiveModel();
  const rect = netCanvas.getBoundingClientRect();
  const cssW = Math.max(280, rect.width || 380);
  const cssH = Math.max(150, rect.height || 250);
  const dpr = netCanvas.width / cssW || 1;

  netCtx.save();
  netCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
  netCtx.clearRect(0, 0, cssW, cssH);

  if (!run || !model) {
    netCtx.restore();
    return;
  }

  const { x, a1, a2, probs, ranked } = run;
  const { W1, W2, W3, labels } = model;

  // When output has 36 classes, display top 10 output nodes cleanly in the visualizer
  const displayOutIndices =
    probs.length <= 12
      ? probs.map((_, idx) => idx)
      : ranked.slice(0, 10).map((r) => r.idx);

  const gridBox = Math.min(44, Math.max(30, cssH * 0.18));
  const labelColWidth = 54;
  const leftPad = Math.max(28, gridBox / 2 + 10);
  const usableSpan = Math.max(140, cssW - leftPad - labelColWidth);

  const inputCenterX = leftPad;
  const h1X = leftPad + usableSpan * 0.36;
  const h2X = leftPad + usableSpan * 0.68;
  const outX = leftPad + usableSpan;

  const strokeBoost = 1 + (netZoom - 1) * 0.35;
  const radiusScale = 1 / Math.pow(netZoom, 0.32);

  netCtx.translate(netPanX, netPanY);
  netCtx.scale(netZoom, netZoom);

  const maxA1 = Math.max(...a1, 0.001);
  const maxA2 = Math.max(...a2, 0.001);
  const outYs = evenlySpacedY(displayOutIndices.length, 24, 16, cssH);

  const g1 = Math.max(0, Math.min(1, waveProgress * 3));
  const g2 = Math.max(0, Math.min(1, (waveProgress - 0.28) * 3.2));
  const g3 = Math.max(0, Math.min(1, (waveProgress - 0.56) * 3.2));

  let h1Label = `H1(${a1.length})`;
  let h2Label = `H2(${a2.length})`;

  if (currentVizMode === "textbook") {
    const tbH1 = bucketActivations(a1, 18);
    const tbH2 = bucketActivations(a2, 10);
    const tbMax1 = Math.max(...tbH1, 0.001);
    const tbMax2 = Math.max(...tbH2, 0.001);
    const tbH1Ys = evenlySpacedY(tbH1.length, 22, 14, cssH);
    const tbH2Ys = evenlySpacedY(tbH2.length, 26, 18, cssH);
    h1Label = "H1(18)";
    h2Label = "H2(10)";

    for (let i = 0; i < x.length; i += 8) {
      const row = Math.floor(i / GRID_SIZE);
      const col = i % GRID_SIZE;
      const ix = inputCenterX - gridBox / 2 + ((col + 0.5) / GRID_SIZE) * gridBox;
      const iy = cssH / 2 - gridBox / 2 + ((row + 0.5) / GRID_SIZE) * gridBox;
      const lit = x[i] > 0.25;

      for (let j = 0; j < tbH1.length; j++) {
        const act1 = tbH1[j] / tbMax1;
        const activeSignal = lit && act1 > 0.15;
        netCtx.strokeStyle = activeSignal
          ? `rgba(56, 189, 248, ${(0.18 + act1 * 0.45) * g1})`
          : "rgba(148, 163, 184, 0.09)";
        netCtx.lineWidth = (activeSignal ? 0.9 + act1 * 0.8 : 0.55) * strokeBoost;
        netCtx.beginPath();
        netCtx.moveTo(ix, iy);
        netCtx.lineTo(h1X, tbH1Ys[j]);
        netCtx.stroke();
      }
    }

    for (let j = 0; j < tbH1.length; j++) {
      const n1 = tbH1[j] / tbMax1;
      for (let k = 0; k < tbH2.length; k++) {
        const n2 = tbH2[k] / tbMax2;
        const strength = n1 * n2;
        netCtx.strokeStyle =
          strength > 0.08
            ? `rgba(56, 189, 248, ${Math.min(0.65, 0.14 + strength * 0.65) * g2})`
            : "rgba(148, 163, 184, 0.11)";
        netCtx.lineWidth = (0.6 + strength * 1.4) * strokeBoost;
        netCtx.beginPath();
        netCtx.moveTo(h1X, tbH1Ys[j]);
        netCtx.lineTo(h2X, tbH2Ys[k]);
        netCtx.stroke();
      }
    }

    for (let k = 0; k < tbH2.length; k++) {
      const n2 = tbH2[k] / tbMax2;
      displayOutIndices.forEach((m, dispIdx) => {
        const p = probs[m];
        const strength = n2 * p;
        netCtx.strokeStyle =
          strength > 0.08
            ? `rgba(63, 185, 80, ${Math.min(0.8, 0.18 + strength * 0.75) * g3})`
            : "rgba(148, 163, 184, 0.11)";
        netCtx.lineWidth = (0.65 + strength * 1.9) * strokeBoost;
        netCtx.beginPath();
        netCtx.moveTo(h2X, tbH2Ys[k]);
        netCtx.lineTo(outX, outYs[dispIdx]);
        netCtx.stroke();
      });
    }

    tbH1Ys.forEach((ny, j) => {
      const norm = tbH1[j] / tbMax1;
      const r = Math.max(2.2, 3.6 * radiusScale);
      netCtx.beginPath();
      netCtx.arc(h1X, ny, r, 0, Math.PI * 2);
      netCtx.fillStyle = norm > 0.1 ? `rgba(56, 189, 248, ${0.25 + norm * 0.75})` : "#0d1117";
      netCtx.fill();
      netCtx.lineWidth = 1.1;
      netCtx.strokeStyle = norm > 0.1 ? "#7dd3fc" : "rgba(148, 163, 184, 0.55)";
      netCtx.stroke();
    });

    tbH2Ys.forEach((ny, k) => {
      const norm = tbH2[k] / tbMax2;
      const r = Math.max(2.6, 4.4 * radiusScale);
      netCtx.beginPath();
      netCtx.arc(h2X, ny, r, 0, Math.PI * 2);
      netCtx.fillStyle = norm > 0.1 ? `rgba(56, 189, 248, ${0.25 + norm * 0.75})` : "#0d1117";
      netCtx.fill();
      netCtx.lineWidth = 1.15;
      netCtx.strokeStyle = norm > 0.1 ? "#7dd3fc" : "rgba(148, 163, 184, 0.55)";
      netCtx.stroke();
    });
  } else {
    const h1Ys = evenlySpacedY(a1.length, 18, 10, cssH);
    const h2Ys = evenlySpacedY(a2.length, 22, 14, cssH);
    const isFull = currentVizMode === "full";

    if (isFull) {
      const bgMesh = getFullMeshBackgroundCache(
        cssW,
        cssH,
        dpr,
        a1.length,
        a2.length,
        displayOutIndices.length,
        { inputCenterX, h1X, h2X, outX, gridBox, h1Ys, h2Ys, outYs }
      );
      netCtx.drawImage(bgMesh, 0, 0, cssW, cssH);
    }

    const inStep = isFull ? 2 : 4;
    const h1Step = isFull ? 1 : 2;
    const thresh1 = isFull ? 0.05 : 0.16;

    for (let i = 0; i < x.length; i += inStep) {
      if (x[i] < (isFull ? 0.12 : 0.35)) continue;
      const row = Math.floor(i / GRID_SIZE);
      const col = i % GRID_SIZE;
      const ix = inputCenterX - gridBox / 2 + ((col + 0.5) / GRID_SIZE) * gridBox;
      const iy = cssH / 2 - gridBox / 2 + ((row + 0.5) / GRID_SIZE) * gridBox;

      for (let j = 0; j < a1.length; j += h1Step) {
        const wVal = W1[i][j];
        const s = Math.abs(wVal) * x[i] * (a1[j] / maxA1);
        if (s < thresh1) continue;
        netCtx.strokeStyle =
          wVal >= 0
            ? `rgba(56, 189, 248, ${Math.min(0.45, s * 0.38) * g1})`
            : `rgba(248, 81, 73, ${Math.min(0.32, s * 0.25) * g1})`;
        netCtx.lineWidth = Math.min(2.6, s * 1.1 * strokeBoost);
        netCtx.beginPath();
        netCtx.moveTo(ix, iy);
        netCtx.lineTo(h1X, h1Ys[j]);
        netCtx.stroke();
      }
    }

    const stepH1 = isFull ? 1 : Math.max(1, Math.floor(a1.length / 256));
    const stepH2 = isFull ? 1 : Math.max(1, Math.floor(a2.length / 256));
    const thresh2 = isFull ? 0.055 : 0.14;

    for (let j = 0; j < a1.length; j += stepH1) {
      if (a1[j] <= (isFull ? 0.01 : 0.05)) continue;
      for (let k = 0; k < a2.length; k += stepH2) {
        const wVal = W2[j][k];
        const s = Math.abs(wVal) * (a1[j] / maxA1) * (a2[k] / maxA2);
        if (s < thresh2) continue;
        netCtx.strokeStyle =
          wVal >= 0
            ? `rgba(56, 189, 248, ${Math.min(0.55, s * 0.5) * g2})`
            : `rgba(248, 81, 73, ${Math.min(0.42, s * 0.35) * g2})`;
        netCtx.lineWidth = Math.min(3.2, s * 1.4 * strokeBoost);
        netCtx.beginPath();
        netCtx.moveTo(h1X, h1Ys[j]);
        netCtx.lineTo(h2X, h2Ys[k]);
        netCtx.stroke();
      }
    }

    const thresh3 = isFull ? 0.05 : 0.14;
    for (let k = 0; k < a2.length; k += stepH2) {
      if (a2[k] <= (isFull ? 0.01 : 0.05)) continue;
      displayOutIndices.forEach((m, dispIdx) => {
        const wVal = W3[k][m];
        const s = Math.abs(wVal) * (a2[k] / maxA2);
        if (s < thresh3) return;
        netCtx.strokeStyle =
          wVal >= 0
            ? `rgba(63, 185, 80, ${Math.min(0.7, s * 0.62) * g3})`
            : `rgba(248, 81, 73, ${Math.min(0.45, s * 0.38) * g3})`;
        netCtx.lineWidth = Math.min(3.8, s * 1.8 * strokeBoost);
        netCtx.beginPath();
        netCtx.moveTo(h2X, h2Ys[k]);
        netCtx.lineTo(outX, outYs[dispIdx]);
        netCtx.stroke();
      });
    }

    h1Ys.forEach((ny, j) => {
      const active = a1[j] > 0;
      const norm = active ? Math.min(1, a1[j] / maxA1) : 0;
      const baseR = active ? 1.7 + norm * 0.5 : isFull ? 1.45 : 1.25;
      netCtx.beginPath();
      netCtx.arc(h1X, ny, Math.max(0.75, baseR * radiusScale), 0, Math.PI * 2);
      netCtx.fillStyle = active
        ? `rgba(56, 189, 248, ${0.35 + norm * 0.65})`
        : isFull
        ? "rgba(148, 163, 184, 0.48)"
        : "rgba(139, 148, 158, 0.3)";
      netCtx.fill();
    });

    h2Ys.forEach((ny, k) => {
      const active = a2[k] > 0;
      const norm = active ? Math.min(1, a2[k] / maxA2) : 0;
      const baseR = active ? 2.2 + norm * 0.85 : isFull ? 1.9 : 1.7;
      netCtx.beginPath();
      netCtx.arc(h2X, ny, Math.max(0.95, baseR * radiusScale), 0, Math.PI * 2);
      netCtx.fillStyle = active
        ? `rgba(56, 189, 248, ${0.4 + norm * 0.6})`
        : isFull
        ? "rgba(148, 163, 184, 0.52)"
        : "rgba(139, 148, 158, 0.35)";
      netCtx.fill();
    });
  }

  netCtx.fillStyle = "#8b949e";
  netCtx.font = "10px ui-monospace, monospace";
  netCtx.textAlign = "center";
  netCtx.fillText("16×16", inputCenterX, 11);
  netCtx.fillText(h1Label, h1X, 11);
  netCtx.fillText(h2Label, h2X, 11);
  netCtx.fillText(probs.length > 12 ? "Top 10" : "Out", outX + 18, 11);

  const cell = gridBox / GRID_SIZE;
  const topY = (cssH - gridBox) / 2;
  const leftX = inputCenterX - gridBox / 2;
  for (let r = 0; r < GRID_SIZE; r++) {
    for (let c = 0; c < GRID_SIZE; c++) {
      const val = x[r * GRID_SIZE + c];
      netCtx.fillStyle = `rgba(230, 237, 243, ${0.1 + val * 0.9})`;
      netCtx.fillRect(
        leftX + c * cell,
        topY + r * cell,
        Math.max(1, cell - 0.3),
        Math.max(1, cell - 0.3)
      );
    }
  }

  netCtx.textAlign = "left";
  displayOutIndices.forEach((m, dispIdx) => {
    const ny = outYs[dispIdx];
    const p = probs[m];
    const baseR = 3.0 + p * 2.8;
    netCtx.beginPath();
    netCtx.arc(outX, ny, Math.max(1.4, baseR * radiusScale), 0, Math.PI * 2);
    netCtx.fillStyle =
      waveProgress >= 0.85 && p > 0.25
        ? `rgba(63, 185, 80, ${0.5 + p * 0.5})`
        : "rgba(139, 148, 158, 0.45)";
    netCtx.fill();

    netCtx.fillStyle = p > 0.25 ? "#f0f6fc" : "#8b949e";
    netCtx.font = "10.5px ui-monospace, monospace";
    netCtx.fillText(`${labels[m]} ${(p * 100).toFixed(0)}%`, outX + 9, ny + 3.5);
  });

  netCtx.restore();
}

function playThinkingAnimation(run, onComplete) {
  syncNetCanvasResolution();
  cancelAnimation();
  const durationMs = 700;
  const start = performance.now();
  thinkingStatus.textContent = "Thinking… propagating signal through layers";

  function frame(now) {
    const t = Math.min(1, (now - start) / durationMs);
    drawNetworkScene(run, t);
    if (t < 1) {
      animFrameId = requestAnimationFrame(frame);
    } else {
      animFrameId = null;
      if (onComplete) onComplete();
    }
  }

  animFrameId = requestAnimationFrame(frame);
}

function renderAllSteps(run) {
  const model = getActiveModel();
  if (!model || !run) return;
  drawNetworkScene(run, 1);

  const { x, z1, a1, z2, a2, logits, probs, ranked, inkSum } = run;
  const { b1, b2, b3, labels } = model;
  const outCount = labels.length;

  const activePixels = x.filter((v) => v > 0.05).length;
  const topPixels = x
    .map((val, idx) => ({ idx, val }))
    .sort((a, b) => b.val - a.val)
    .slice(0, 3)
    .map((item) => `x[${item.idx}]=${item.val.toFixed(2)}`)
    .join(", ");

  const activeH1 = a1.filter((v) => v > 0).length;
  const topH1 = a1
    .map((val, idx) => ({ idx, val }))
    .sort((a, b) => b.val - a.val)
    .slice(0, 2)
    .map(({ idx, val }) => `<li>h1[${idx}]: z¹=${z1[idx].toFixed(2)}, b¹=${b1[idx].toFixed(2)} → a¹=<strong>${val.toFixed(2)}</strong></li>`)
    .join("");

  const activeH2 = a2.filter((v) => v > 0).length;
  const topH2 = a2
    .map((val, idx) => ({ idx, val }))
    .sort((a, b) => b.val - a.val)
    .slice(0, 2)
    .map(({ idx, val }) => `<li>h2[${idx}]: z²=${z2[idx].toFixed(2)}, b²=${b2[idx].toFixed(2)} → a²=<strong>${val.toFixed(2)}</strong></li>`)
    .join("");

  const top3Out = ranked
    .slice(0, 3)
    .map((item) => {
      const m = item.idx;
      return `<li>"${labels[m]}": z³=${logits[m].toFixed(2)} (b³=${b3[m].toFixed(2)}) → <strong>${(probs[m] * 100).toFixed(1)}%</strong></li>`;
    })
    .join("");

  mathAllSteps.innerHTML = `
    <div class="step-block">
      <h3 class="step-heading">1. Input Normalization (16×16 → ℝ²⁵⁶)</h3>
      <p class="step-explain">Character box cropped, mass-centered, and peak-scaled to [0, 1]. Active: <strong>${activePixels}/256</strong> (mass ${inkSum.toFixed(1)}).</p>
      <div class="latex-render">${renderLatex("\\mathbf{x} = \\frac{\\mathbf{x}_{\\text{raw}}}{\\max_i x_{\\text{raw},i}} \\in [0, 1]^{256}")}</div>
      <div class="typed-formula">Typed: x = x_raw / max(x_raw) in [0, 1]^256</div>
      <div class="code-line">X = np.where(max_vals &gt; 0, X / max_vals, 0.0)</div>
      <ul class="calc-bullets"><li>Top pixels: ${topPixels || "none"}</li></ul>
    </div>

    <div class="step-block">
      <h3 class="step-heading">2. Hidden Layer 1 (256 → ${a1.length} ReLU)</h3>
      <p class="step-explain">${renderInlineMath("Linear combination with parameters $\\theta_1 = (\\mathbf{W}^{(1)}, \\mathbf{b}^{(1)})$ followed by ReLU.")} Active: <strong>${activeH1}/${a1.length}</strong>.</p>
      <div class="latex-render">${renderLatex("\\mathbf{z}^{(1)} = \\mathbf{W}^{(1)}\\mathbf{x} + \\mathbf{b}^{(1)}, \\quad \\mathbf{a}^{(1)} = \\max(\\mathbf{0}, \\mathbf{z}^{(1)})")}</div>
      <div class="typed-formula">Typed: z1 = W1*x + b1;  a1 = max(0, z1)</div>
      <div class="code-line">z1 = xb @ W1 + b1;  a1 = np.maximum(0.0, z1)</div>
      <ul class="calc-bullets">${topH1}</ul>
    </div>

    <div class="step-block">
      <h3 class="step-heading">3. Hidden Layer 2 (${a1.length} → ${a2.length} ReLU)</h3>
      <p class="step-explain">${renderInlineMath("Aggregates first-layer stroke features with $\\theta_2 = (\\mathbf{W}^{(2)}, \\mathbf{b}^{(2)})$.")} Active: <strong>${activeH2}/${a2.length}</strong>.</p>
      <div class="latex-render">${renderLatex(`z_k^{(2)} = b_k^{(2)} + \\sum_{j=1}^{${a1.length}} W_{j,k}^{(2)} a_j^{(1)}, \\quad a_k^{(2)} = \\max(0, z_k^{(2)})`)}</div>
      <div class="typed-formula">Typed: z2_k = b2_k + sum_j(W2_{j,k} * a1_j);  a2_k = max(0, z2_k)</div>
      <div class="code-line">z2 = a1 @ W2 + b2;  a2 = np.maximum(0.0, z2)</div>
      <ul class="calc-bullets">${topH2}</ul>
    </div>

    <div class="step-block">
      <h3 class="step-heading">4. Output Logits &amp; Softmax (${a2.length} → ${outCount})</h3>
      <p class="step-explain">${renderInlineMath(`Maps ${a2.length} features to ${outCount} logits $\\mathbf{z}^{(3)}$ and normalizes exponentials into probabilities.`)}</p>
      <div class="latex-render">${renderLatex(`P(y = m \\mid \\mathbf{x}; \\theta) = \\frac{\\exp(z_m^{(3)})}{\\sum_{j=0}^{${outCount - 1}} \\exp(z_j^{(3)})}`)}</div>
      <div class="typed-formula">Typed: P(y = m) = exp(z3_m) / sum_j exp(z3_j)</div>
      <div class="code-line">logits = a2 @ W3 + b3;  probs = softmax(logits)</div>
      <ul class="calc-bullets">${top3Out}</ul>
    </div>
  `;
}

function inspectSegment(segIdx) {
  const seg = lastSegments[segIdx];
  const model = getActiveModel();
  if (!seg || seg.isSpace || !seg.run || !model) return;

  selectedSegmentIdx = segIdx;
  lastRun = seg.run;
  redrawDisplayCanvas();
  renderPreview16x16(seg.run.x);

  const top1 = seg.run.ranked[0];
  previewHeading.textContent = `Normalized 16×16 Input (Char: "${top1.label}")`;
  renderProbBars(seg.run, model.labels, top1.label, false);

  document.querySelectorAll(".char-chip").forEach((el) => {
    el.classList.toggle("selected", Number(el.dataset.segIdx) === segIdx);
  });

  playThinkingAnimation(lastRun, () => {
    thinkingStatus.textContent = `Inspecting "${top1.label}" — ${lastRun.a1.filter((v) => v > 0).length}/${lastRun.a1.length} H1 & ${lastRun.a2.filter((v) => v > 0).length}/${lastRun.a2.length} H2 active.`;
    renderAllSteps(lastRun);
  });
}

function renderSequenceStrip() {
  sequenceStrip.innerHTML = "";
  sequenceStripWrap.classList.remove("hidden");

  lastSegments.forEach((seg, idx) => {
    if (seg.isSpace) {
      const sp = document.createElement("span");
      sp.className = "space-pill";
      sp.textContent = "SPACE";
      sequenceStrip.appendChild(sp);
      return;
    }

    const top1 = seg.run.ranked[0];
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = `char-chip ${idx === selectedSegmentIdx ? "selected" : ""}`;
    btn.dataset.segIdx = String(idx);
    btn.innerHTML = `
      <span class="chip-char">${top1.label}</span>
      <span class="chip-conf">${(top1.prob * 100).toFixed(0)}%</span>
    `;
    btn.addEventListener("click", () => inspectSegment(idx));
    sequenceStrip.appendChild(btn);
  });
}

replayAnimBtn.addEventListener("click", () => {
  if (!lastRun) return;
  playThinkingAnimation(lastRun, () => {
    thinkingStatus.textContent = `Done — ${lastRun.a1.filter((v) => v > 0).length}/${lastRun.a1.length} H1 & ${lastRun.a2.filter((v) => v > 0).length}/${lastRun.a2.length} H2 active.`;
  });
});

clearBtn.addEventListener("click", clearCanvas);
undoBtn.addEventListener("click", undoLastStroke);
redoBtn.addEventListener("click", redoLastStroke);

window.addEventListener("keydown", (event) => {
  if ((event.ctrlKey || event.metaKey) && !event.altKey) {
    const key = event.key.toLowerCase();
    if (key === "z" && !event.shiftKey) {
      event.preventDefault();
      undoLastStroke();
    } else if (key === "y" || (key === "z" && event.shiftKey)) {
      event.preventDefault();
      redoLastStroke();
    }
  }
});

submitBtn.addEventListener("click", () => {
  const model = getActiveModel();
  if (!model) {
    guessOutput.innerHTML =
      recognitionMode === "full62"
        ? "62-class model not loaded yet—run <code>python train_full62.py</code> (or <code>--fast</code>) first."
        : recognitionMode === "alnum"
        ? "36-class model not loaded yet—run <code>python train_alnum.py</code> first."
        : "Model weights are still loading—please wait a moment.";
    return;
  }

  if (recognitionMode === "digit") {
    const { grid, inkSum } = extractRegion16x16(ACTIVE_X, ACTIVE_Y, ACTIVE_SIZE, ACTIVE_SIZE, 16);
    renderPreview16x16(grid);

    if (strokeCount === 0 || inkSum < 1.0) {
      resetInspector();
      guessOutput.innerHTML =
        "<strong>Empty active square:</strong> Draw a digit (0–9) inside the center square before submitting.";
      return;
    }

    const forward = predictForward(grid, model);
    const check = classifyWithDoodleGuard(inkSum, forward);
    const top1 = forward.ranked[0];

    lastRun = { ...forward, inkSum };
    replayAnimBtn.disabled = false;
    guessOutput.classList.remove("doodle");
    guessOutput.innerHTML = "<em>Thinking through neural pathways…</em>";

    playThinkingAnimation(lastRun, () => {
      thinkingStatus.textContent = `Done — ${lastRun.a1.filter((v) => v > 0).length}/${lastRun.a1.length} H1 & ${lastRun.a2.filter((v) => v > 0).length}/${lastRun.a2.length} H2 active.`;
      guessOutput.classList.toggle("doodle", check.isDoodle);

      if (check.isDoodle) {
        guessOutput.innerHTML = `
          <strong>Doodle or scribble</strong> — ${check.reason}
          <br /><small>Tentative guess: "${top1.label}" (${(top1.prob * 100).toFixed(1)}%)</small>
        `;
      } else {
        const top3 = forward.ranked
          .slice(0, 3)
          .map((item) => `${item.label}: ${(item.prob * 100).toFixed(1)}%`)
          .join(" · ");

        guessOutput.innerHTML = `
          <strong>AI Guess: ${top1.label}</strong> (${(top1.prob * 100).toFixed(1)}% confidence)
          <br /><small>Top 3: ${top3}</small>
        `;
      }

      previewHeading.textContent = "Normalized 16×16 Input";
      renderProbBars(forward, model.labels, top1.label, check.isDoodle);
      renderAllSteps(lastRun);
    });
    return;
  }

  // ---------- MULTI-CHARACTER MODE ("alnum" OR "full62") ----------
  const tokens = segmentCharactersOnCanvas();
  if (strokeCount === 0 || tokens.length === 0) {
    resetInspector();
    guessOutput.innerHTML =
      "<strong>Empty canvas:</strong> Write one or more characters left-to-right before submitting.";
    return;
  }

  lastSegments = tokens.map((tok) => {
    if (tok.isSpace) {
      return { isSpace: true };
    }

    const { minX, minY, maxX, maxY } = tok.box;
    const pad = Math.max(8, Math.round(Math.max(maxX - minX, maxY - minY) * 0.14));
    const sx = Math.max(0, minX - pad);
    const sy = Math.max(0, minY - pad);
    const sw = Math.min(inkCanvas.width - sx, maxX - minX + pad * 2);
    const sh = Math.min(inkCanvas.height - sy, maxY - minY + pad * 2);

    const { grid, inkSum } = extractRegion16x16(sx, sy, sw, sh, 2);
    const forward = predictForward(grid, model);
    return { isSpace: false, box: tok.box, run: { ...forward, inkSum } };
  });

  if (recognitionMode === "full62" && typeof applySequenceContextRescoring === "function") {
    applySequenceContextRescoring(lastSegments, model.labels);
  }

  let assembledText = "";
  let firstCharIdx = -1;
  let confSum = 0;
  let charCount = 0;

  lastSegments.forEach((seg, idx) => {
    if (seg.isSpace) {
      assembledText += " ";
      return;
    }
    const top1 = seg.run.ranked[0];
    assembledText += top1.label;
    confSum += top1.prob;
    charCount += 1;
    if (firstCharIdx === -1) firstCharIdx = idx;
  });

  if (firstCharIdx === -1) {
    resetInspector();
    return;
  }

  const avgConf = ((confSum / Math.max(1, charCount)) * 100).toFixed(1);
  const modeNote =
    recognitionMode === "full62"
      ? " · sequence context enabled"
      : "";
  replayAnimBtn.disabled = false;
  guessOutput.classList.remove("doodle");
  guessOutput.innerHTML = `
    <strong>AI Read: "${assembledText}"</strong> (${charCount} character${charCount === 1 ? "" : "s"} · ${avgConf}% avg confidence${modeNote})
    <br /><small>Click any character card below to inspect its 16×16 grid, pathways, and math.</small>
  `;

  selectedSegmentIdx = firstCharIdx;
  renderSequenceStrip();
  inspectSegment(firstCharIdx);
});

window.addEventListener("resize", syncNetCanvasResolution);
syncNetCanvasResolution();
syncVizModeButton();
syncResetZoomButton();
redrawDisplayCanvas();

ensureModelLoaded("digit")
  .then(() => {
    updateArchTag();
    guessOutput.innerHTML =
      'Model ready — draw a digit (<strong>0–9</strong>) in the center square and click <strong>Submit</strong>.';
  })
  .catch((err) => {
    console.error("Failed to load model/weights.json:", err);
    guessOutput.innerHTML =
      '<strong>Model not loaded:</strong> Make sure <code>model/weights.json</code> is served over HTTP or GitHub Pages.';
  });