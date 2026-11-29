const drawCanvas = document.getElementById("drawCanvas");
const ctx = drawCanvas.getContext("2d");

// Offscreen canvas holding pure ink/eraser strokes so the live reticle never bakes into the drawing
const inkCanvas = document.createElement("canvas");
inkCanvas.width = drawCanvas.width;
inkCanvas.height = drawCanvas.height;
const inkCtx = inkCanvas.getContext("2d");

const previewCanvas = document.getElementById("previewCanvas");
const previewCtx = previewCanvas.getContext("2d");

const netCanvas = document.getElementById("netCanvas");
const netCtx = netCanvas.getContext("2d");

const toolButtons = document.querySelectorAll(".tool-btn");
const brushSizeInput = document.getElementById("brushSize");
const brushSizeValue = document.getElementById("brushSizeValue");
const clearBtn = document.getElementById("clearBtn");
const submitBtn = document.getElementById("submitBtn");
const prevStepBtn = document.getElementById("prevStepBtn");
const nextStepBtn = document.getElementById("nextStepBtn");
const stepIndicator = document.getElementById("stepIndicator");
const guessOutput = document.getElementById("guessOutput");
const strokeMeta = document.getElementById("strokeMeta");
const probBars = document.getElementById("probBars");
const mathStepBox = document.getElementById("mathStepBox");

const GRID_SIZE = 16;
const TOTAL_STEPS = 4;

const TOOL_CONFIG = {
  pen: { sizeScale: 1.0, alpha: 1.0, composite: "source-over" },
  marker: { sizeScale: 1.75, alpha: 0.65, composite: "source-over" },
  eraser: { sizeScale: 2.2, alpha: 1.0, composite: "destination-out" },
};

let currentTool = "pen";
let baseBrushSize = Number(brushSizeInput.value) || 10;
let isDrawing = false;
let strokeCount = 0;
let lastPointerType = "none";
let lastPoint = null;
let hoverPoint = null;
let hoverPressure = 0.5;
let modelData = null;

let lastRun = null;
let currentStep = 0;

inkCtx.lineCap = "round";
inkCtx.lineJoin = "round";

function getEffectiveBrushSize(pointerType, pressure) {
  const cfg = TOOL_CONFIG[currentTool];
  const base = Math.max(2, baseBrushSize * cfg.sizeScale);

  // Real stylus pressure scaling when pressure > 0 is reported
  if (pointerType === "pen" && typeof pressure === "number" && pressure > 0) {
    const clamped = Math.max(0.05, Math.min(1, pressure));
    const pressureFactor = 0.45 + clamped * 1.35; // ~0.5x light to ~1.8x firm press
    return base * pressureFactor;
  }

  return base;
}

function redrawDisplayCanvas() {
  ctx.clearRect(0, 0, drawCanvas.width, drawCanvas.height);
  ctx.drawImage(inkCanvas, 0, 0);

  if (hoverPoint) {
    const radius = getEffectiveBrushSize(lastPointerType, hoverPressure) / 2;
    ctx.save();
    ctx.beginPath();
    ctx.arc(hoverPoint.x, hoverPoint.y, Math.max(1.5, radius), 0, Math.PI * 2);
    ctx.lineWidth = 1.5;
    ctx.strokeStyle =
      currentTool === "eraser" ? "rgba(239, 68, 68, 0.9)" : "rgba(2, 132, 199, 0.9)";
    ctx.fillStyle =
      currentTool === "eraser" ? "rgba(248, 113, 113, 0.12)" : "rgba(56, 189, 248, 0.12)";
    ctx.fill();
    ctx.stroke();
    ctx.restore();
  }
}

async function loadModel() {
  try {
    const res = await fetch("./model/weights.json", { cache: "no-store" });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    modelData = await res.json();
    guessOutput.innerHTML =
      '16×16 model loaded! Draw a single digit (<strong>0–9</strong>) and tap <strong>Submit</strong>.';
  } catch (err) {
    console.error("Failed to load model/weights.json:", err);
    guessOutput.innerHTML =
      '<strong>Model not loaded:</strong> Make sure <code>model/weights.json</code> exists and is served over HTTP/GitHub Pages.';
  }
}

function applyInkStyle(pointerType, pressure) {
  const cfg = TOOL_CONFIG[currentTool];
  inkCtx.globalCompositeOperation = cfg.composite;
  inkCtx.globalAlpha = cfg.alpha;
  inkCtx.strokeStyle = "#0f172a";
  inkCtx.lineWidth = getEffectiveBrushSize(pointerType, pressure);
}

function getCanvasCoords(event) {
  const rect = drawCanvas.getBoundingClientRect();
  const scaleX = drawCanvas.width / rect.width;
  const scaleY = drawCanvas.height / rect.height;
  return {
    x: (event.clientX - rect.left) * scaleX,
    y: (event.clientY - rect.top) * scaleY,
  };
}

function updateMeta() {
  strokeMeta.textContent = `Strokes: ${strokeCount} · Input type: ${lastPointerType}`;
}

function resetVisualizer() {
  lastRun = null;
  currentStep = 0;
  prevStepBtn.disabled = true;
  nextStepBtn.disabled = true;
  stepIndicator.textContent = `Step 0 / ${TOTAL_STEPS}`;
  guessOutput.classList.remove("doodle");
  probBars.innerHTML = '<span class="muted-small">Submit a drawing to see Softmax scores.</span>';
  mathStepBox.innerHTML = `
    <div class="math-title">Waiting for input</div>
    <p class="muted-small">
      Draw a single digit (0–9) and click <strong>Submit</strong> to step through the math.
    </p>
  `;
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
  lastPointerType = "none";
  lastPoint = null;
  updateMeta();
  resetVisualizer();
  redrawDisplayCanvas();

  guessOutput.innerHTML =
    'Canvas cleared. Draw a single digit (<strong>0–9</strong>) and tap <strong>Submit</strong>.';
}

brushSizeInput.addEventListener("input", () => {
  baseBrushSize = Number(brushSizeInput.value) || 10;
  brushSizeValue.textContent = `${baseBrushSize}px`;
  redrawDisplayCanvas();
});

toolButtons.forEach((btn) => {
  btn.addEventListener("click", () => {
    toolButtons.forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    currentTool = btn.dataset.tool;
    redrawDisplayCanvas();
  });
});

drawCanvas.addEventListener("pointerdown", (event) => {
  event.preventDefault();
  drawCanvas.setPointerCapture(event.pointerId);

  isDrawing = true;
  lastPointerType = event.pointerType || "unknown";
  hoverPressure = event.pressure > 0 ? event.pressure : 0.5;
  strokeCount += 1;
  updateMeta();

  applyInkStyle(event.pointerType, event.pressure);
  lastPoint = getCanvasCoords(event);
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
    inkCtx.globalAlpha = TOOL_CONFIG[currentTool].alpha;
    inkCtx.fillStyle = "#0f172a";
    inkCtx.fill();
    inkCtx.restore();
  }

  redrawDisplayCanvas();
});

drawCanvas.addEventListener("pointermove", (event) => {
  const pt = getCanvasCoords(event);
  if (event.pointerType) {
    lastPointerType = event.pointerType;
  }
  if (event.pressure > 0) {
    hoverPressure = event.pressure;
  }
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

  // Hide reticle on touch release so a static circle doesn't stay stuck on mobile
  if (event && event.pointerType === "touch") {
    hoverPoint = null;
  }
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

// Extract 16x16 grid from pure inkCanvas with bounding-box scaling + center-of-mass alignment
function extractNormalized16x16() {
  const temp = document.createElement("canvas");
  temp.width = inkCanvas.width;
  temp.height = inkCanvas.height;
  const tCtx = temp.getContext("2d");
  tCtx.fillStyle = "#ffffff";
  tCtx.fillRect(0, 0, temp.width, temp.height);
  tCtx.drawImage(inkCanvas, 0, 0);

  const w = temp.width;
  const h = temp.height;
  const data = tCtx.getImageData(0, 0, w, h).data;

  let minX = w;
  let minY = h;
  let maxX = -1;
  let maxY = -1;

  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const idx = (y * w + x) * 4;
      const lum = (0.299 * data[idx] + 0.587 * data[idx + 1] + 0.114 * data[idx + 2]) / 255;
      if (lum < 0.85) {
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

  const pad = 14;
  minX = Math.max(0, minX - pad);
  minY = Math.max(0, minY - pad);
  maxX = Math.min(w - 1, maxX + pad);
  maxY = Math.min(h - 1, maxY + pad);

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

  sCtx.drawImage(temp, minX, minY, boxW, boxH, startX, startY, drawW, drawH);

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

  return { grid, inkSum };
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
      reason: `Ink coverage (${inkSum.toFixed(1)}) looks like a scribble or doodle rather than a single digit.`,
    };
  }

  if (top1.prob < 0.6 || margin < 0.22) {
    return {
      isDoodle: true,
      reason: `Low confidence (${(top1.prob * 100).toFixed(1)}%) or close runner-up ("${top2.label}" at ${(top2.prob * 100).toFixed(1)}%).`,
    };
  }

  return { isDoodle: false };
}

function renderProbBars(probs, labels, topLabel, isDoodle) {
  probBars.innerHTML = "";
  probs.forEach((p, idx) => {
    const pct = (p * 100).toFixed(1);
    const isTop = !isDoodle && labels[idx] === topLabel;
    const row = document.createElement("div");
    row.className = "prob-row";
    row.innerHTML = `
      <span>${labels[idx]}</span>
      <div class="prob-track">
        <div class="prob-fill ${isTop ? "top" : ""}" style="width: ${pct}%"></div>
      </div>
      <span>${pct}%</span>
    `;
    probBars.appendChild(row);
  });
}

function drawNetworkFlow(run, step) {
  const w = netCanvas.width;
  const h = netCanvas.height;
  netCtx.clearRect(0, 0, w, h);

  if (!run || !modelData) return;

  const { x, a1, a2, probs } = run;
  const { W3, labels } = modelData;
  const maxA2 = Math.max(...a2, 0.001);

  const inputX = 44;
  const h1X = w * 0.36;
  const h2X = w * 0.62;
  const outX = w - 62;

  const h1Coords = Array.from({ length: a1.length }, (_, j) => ({
    x: h1X,
    y: 12 + (j / (a1.length - 1 || 1)) * (h - 24),
  }));

  const h2Coords = Array.from({ length: a2.length }, (_, k) => ({
    x: h2X,
    y: 16 + (k / (a2.length - 1 || 1)) * (h - 32),
  }));

  const outCoords = Array.from({ length: probs.length }, (_, m) => ({
    x: outX,
    y: 18 + (m / (probs.length - 1 || 1)) * (h - 36),
  }));

  const outEdgeScale = step >= 3 ? 1 : 0.22;
  for (let k = 0; k < a2.length; k++) {
    if (a2[k] <= 0) continue;
    for (let m = 0; m < probs.length; m++) {
      const weight = W3[k][m];
      const strength = Math.abs(weight) * (a2[k] / maxA2);
      if (strength < 0.14) continue;
      netCtx.strokeStyle =
        weight >= 0
          ? `rgba(56, 189, 248, ${Math.min(0.65, strength * 0.55) * outEdgeScale})`
          : `rgba(248, 113, 113, ${Math.min(0.55, strength * 0.45) * outEdgeScale})`;
      netCtx.lineWidth = Math.min(2.4, strength * 1.9);
      netCtx.beginPath();
      netCtx.moveTo(h2Coords[k].x, h2Coords[k].y);
      netCtx.lineTo(outCoords[m].x, outCoords[m].y);
      netCtx.stroke();
    }
  }

  const gridSize = 52;
  const cell = gridSize / GRID_SIZE;
  const gridTop = (h - gridSize) / 2;
  for (let r = 0; r < GRID_SIZE; r++) {
    for (let c = 0; c < GRID_SIZE; c++) {
      const val = x[r * GRID_SIZE + c];
      netCtx.fillStyle =
        step === 1
          ? `rgba(56, 189, 248, ${0.12 + val * 0.88})`
          : `rgba(226, 232, 240, ${0.1 + val * 0.9})`;
      netCtx.fillRect(inputX - gridSize / 2 + c * cell, gridTop + r * cell, cell - 0.3, cell - 0.3);
    }
  }

  const maxA1 = Math.max(...a1, 0.001);
  h1Coords.forEach((pt, j) => {
    const active = a1[j] > 0;
    const norm = active ? Math.min(1, a1[j] / maxA1) : 0;
    netCtx.beginPath();
    netCtx.arc(pt.x, pt.y, active ? 2.4 + norm * 1.4 : 1.7, 0, Math.PI * 2);
    netCtx.fillStyle = active
      ? step === 2
        ? `rgba(34, 197, 94, ${0.4 + norm * 0.6})`
        : `rgba(56, 189, 248, ${0.3 + norm * 0.7})`
      : "rgba(100, 116, 139, 0.28)";
    netCtx.fill();
  });

  h2Coords.forEach((pt, k) => {
    const active = a2[k] > 0;
    const norm = active ? Math.min(1, a2[k] / maxA2) : 0;
    netCtx.beginPath();
    netCtx.arc(pt.x, pt.y, active ? 3.2 + norm * 1.8 : 2.2, 0, Math.PI * 2);
    netCtx.fillStyle = active
      ? step === 3
        ? `rgba(34, 197, 94, ${0.45 + norm * 0.55})`
        : `rgba(56, 189, 248, ${0.35 + norm * 0.65})`
      : "rgba(100, 116, 139, 0.32)";
    netCtx.fill();
  });

  outCoords.forEach((pt, m) => {
    const p = probs[m];
    netCtx.beginPath();
    netCtx.arc(pt.x, pt.y, 3.8 + p * 4, 0, Math.PI * 2);
    netCtx.fillStyle =
      step === 4
        ? `rgba(34, 197, 94, ${0.25 + p * 0.75})`
        : `rgba(148, 163, 184, ${0.25 + p * 0.75})`;
    netCtx.fill();

    netCtx.fillStyle = "#e2e8f0";
    netCtx.font = "11px monospace";
    netCtx.fillText(`${labels[m]} (${Math.round(p * 100)}%)`, pt.x + 10, pt.y + 4);
  });
}

function renderMathStep(run, step) {
  stepIndicator.textContent = `Step ${step} / ${TOTAL_STEPS}`;
  prevStepBtn.disabled = step <= 1;
  nextStepBtn.disabled = step >= TOTAL_STEPS;
  drawNetworkFlow(run, step);

  const { x, z1, a1, z2, a2, logits, probs, ranked } = run;
  const { W1, b1, W2, b2, b3, labels } = modelData;

  if (step === 1) {
    const activeCount = x.filter((v) => v > 0.05).length;
    const topPixels = x
      .map((val, idx) => ({ idx, val }))
      .sort((a, b) => b.val - a.val)
      .slice(0, 5)
      .map((item) => `x[${item.idx}] = ${item.val.toFixed(2)}`)
      .join(", ");

    mathStepBox.innerHTML = `
      <div class="math-title">Step 1: Centered 16×16 Input Vector x ∈ ℝ²⁵⁶</div>
      <p class="muted-small">
        Aligned by center of mass and contrast-normalized. Active cells (&gt;0.05):
        <strong>${activeCount} / 256</strong>.
      </p>
      <div class="formula-line">x = [x₀, x₁, …, x₂₅₅]ᵀ  (ink sum = ${run.inkSum.toFixed(1)})</div>
      <ul class="calc-list">
        <li>Strongest pixels: ${topPixels || "none"}</li>
      </ul>
    `;
    return;
  }

  if (step === 2) {
    const activeH1 = a1.filter((v) => v > 0).length;
    const topH1 = a1
      .map((val, idx) => ({ idx, val }))
      .sort((a, b) => b.val - a.val)
      .slice(0, 3)
      .map((item) => {
        const j = item.idx;
        const terms = [];
        for (let i = 0; i < x.length && terms.length < 3; i++) {
          if (x[i] > 0.25) terms.push(`${x[i].toFixed(2)}×${W1[i][j].toFixed(2)}`);
        }
        const termStr = terms.length ? terms.join(" + ") + " + …" : "0";
        return `<li>h1[${j}]: z¹ = ${z1[j].toFixed(2)} (${termStr} + b¹=${b1[j].toFixed(2)}) → ReLU = <strong>${a1[j].toFixed(2)}</strong></li>`;
      })
      .join("");

    mathStepBox.innerHTML = `
      <div class="math-title">Step 2: Hidden Layer 1 (64 ReLU Neurons)</div>
      <p class="muted-small">
        Linear transform over 256 inputs followed by ReLU: <strong>${activeH1} / ${a1.length}</strong> active.
      </p>
      <div class="formula-line">z¹ = W¹x + b¹,   a¹ = ReLU(z¹) = max(0, z¹)</div>
      <ul class="calc-list">${topH1}</ul>
    `;
    return;
  }

  if (step === 3) {
    const activeH2 = a2.filter((v) => v > 0).length;
    const topH2 = a2
      .map((val, idx) => ({ idx, val }))
      .sort((a, b) => b.val - a.val)
      .slice(0, 3)
      .map((item) => {
        const k = item.idx;
        const terms = [];
        for (let j = 0; j < a1.length && terms.length < 3; j++) {
          if (a1[j] > 0.2) terms.push(`${a1[j].toFixed(2)}×${W2[j][k].toFixed(2)}`);
        }
        const termStr = terms.length ? terms.join(" + ") + " + …" : "0";
        return `<li>h2[${k}]: z² = ${z2[k].toFixed(2)} (${termStr} + b²=${b2[k].toFixed(2)}) → ReLU = <strong>${a2[k].toFixed(2)}</strong></li>`;
      })
      .join("");

    mathStepBox.innerHTML = `
      <div class="math-title">Step 3: Hidden Layer 2 (32 ReLU Neurons)</div>
      <p class="muted-small">
        Combines Layer 1 stroke/shape features into higher-level digit patterns:
        <strong>${activeH2} / ${a2.length}</strong> active.
      </p>
      <div class="formula-line">z² = W²a¹ + b²,   a² = ReLU(z²) = max(0, z²)</div>
      <ul class="calc-list">${topH2}</ul>
    `;
    return;
  }

  const top3Logits = ranked
    .slice(0, 3)
    .map((item) => {
      const m = item.idx;
      return `<li>Class "${labels[m]}": logit z³ = ${logits[m].toFixed(2)} (bias b³ = ${b3[m].toFixed(2)}) → Softmax = <strong>${(probs[m] * 100).toFixed(1)}%</strong></li>`;
    })
    .join("");

  mathStepBox.innerHTML = `
    <div class="math-title">Step 4: Output Logits z³ = W³a² + b³ &amp; Softmax</div>
    <p class="muted-small">
      Maps 32 features to 10 digit logits, then converts them into probabilities summing to 100%.
    </p>
    <div class="formula-line">z³ = W³a² + b³,   P(y = m) = exp(z³ₘ) / Σⱼ exp(z³ⱼ)</div>
    <ul class="calc-list">${top3Logits}</ul>
  `;
}

prevStepBtn.addEventListener("click", () => {
  if (!lastRun || currentStep <= 1) return;
  currentStep -= 1;
  renderMathStep(lastRun, currentStep);
});

nextStepBtn.addEventListener("click", () => {
  if (!lastRun || currentStep >= TOTAL_STEPS) return;
  currentStep += 1;
  renderMathStep(lastRun, currentStep);
});

clearBtn.addEventListener("click", clearCanvas);

submitBtn.addEventListener("click", () => {
  if (!modelData) {
    guessOutput.innerHTML = "Model weights are still loading—try again in a moment.";
    return;
  }

  const { grid, inkSum } = extractNormalized16x16();

  if (strokeCount === 0 || inkSum < 1.0) {
    resetVisualizer();
    guessOutput.innerHTML =
      "<strong>Empty canvas:</strong> Draw a single digit (0–9) before submitting.";
    return;
  }

  const forward = predictForward(grid, modelData);
  const check = classifyWithDoodleGuard(inkSum, forward);
  const top1 = forward.ranked[0];

  lastRun = { ...forward, inkSum };
  currentStep = 1;

  guessOutput.classList.toggle("doodle", check.isDoodle);

  if (check.isDoodle) {
    guessOutput.innerHTML = `
      <strong>Doodle or scribble</strong><br />
      <span>${check.reason}</span><br />
      <small>Tentative top guess: "${top1.label}" (${(top1.prob * 100).toFixed(1)}%)</small>
    `;
  } else {
    const top3Html = forward.ranked
      .slice(0, 3)
      .map((item) => `${item.label}: ${(item.prob * 100).toFixed(1)}%`)
      .join(" · ");

    guessOutput.innerHTML = `
      <strong>AI Guess: ${top1.label}</strong> (${(top1.prob * 100).toFixed(1)}% confidence)<br />
      <small>Top 3: ${top3Html}</small>
    `;
  }

  renderProbBars(forward.probs, modelData.labels, top1.label, check.isDoodle);
  renderMathStep(lastRun, currentStep);
});

loadModel();