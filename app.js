const drawCanvas = document.getElementById("drawCanvas");
const ctx = drawCanvas.getContext("2d");

const previewCanvas = document.getElementById("previewCanvas");
const previewCtx = previewCanvas.getContext("2d");

const netCanvas = document.getElementById("netCanvas");
const netCtx = netCanvas.getContext("2d");

const toolButtons = document.querySelectorAll(".tool-btn");
const clearBtn = document.getElementById("clearBtn");
const submitBtn = document.getElementById("submitBtn");
const prevStepBtn = document.getElementById("prevStepBtn");
const nextStepBtn = document.getElementById("nextStepBtn");
const stepIndicator = document.getElementById("stepIndicator");
const guessOutput = document.getElementById("guessOutput");
const strokeMeta = document.getElementById("strokeMeta");
const probBars = document.getElementById("probBars");
const mathStepBox = document.getElementById("mathStepBox");

const TOOL_CONFIG = {
  pen: { size: 7, alpha: 1.0, composite: "source-over" },
  marker: { size: 16, alpha: 0.55, composite: "source-over" },
  eraser: { size: 22, alpha: 1.0, composite: "destination-out" },
};

let currentTool = "pen";
let isDrawing = false;
let strokeCount = 0;
let lastPointerType = "none";
let lastPoint = null;
let modelData = null;

// Stores latest forward pass & step state (1..3)
let lastRun = null;
let currentStep = 0;

ctx.lineCap = "round";
ctx.lineJoin = "round";

async function loadModel() {
  try {
    const res = await fetch("./model/weights.json", { cache: "no-store" });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    modelData = await res.json();
    guessOutput.innerHTML =
      'Model loaded! Draw a single digit (<strong>0–9</strong>) and tap <strong>Submit</strong>.';
  } catch (err) {
    console.error("Failed to load model/weights.json:", err);
    guessOutput.innerHTML =
      '<strong>Model not loaded:</strong> Make sure <code>model/weights.json</code> exists and you are serving via a local server or GitHub Pages.';
  }
}

function applyToolStyle(pointerType) {
  const cfg = TOOL_CONFIG[currentTool];
  ctx.globalCompositeOperation = cfg.composite;
  ctx.globalAlpha = cfg.alpha;
  ctx.strokeStyle = "#0f172a";

  const pressureScale = pointerType === "pen" ? 1.15 : 1.0;
  ctx.lineWidth = cfg.size * pressureScale;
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
  stepIndicator.textContent = "Step 0 / 3";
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
  ctx.save();
  ctx.globalCompositeOperation = "source-over";
  ctx.globalAlpha = 1.0;
  ctx.clearRect(0, 0, drawCanvas.width, drawCanvas.height);
  ctx.restore();

  previewCtx.clearRect(0, 0, previewCanvas.width, previewCanvas.height);
  strokeCount = 0;
  lastPointerType = "none";
  lastPoint = null;
  updateMeta();
  resetVisualizer();

  guessOutput.innerHTML =
    'Canvas cleared. Draw a single digit (<strong>0–9</strong>) and tap <strong>Submit</strong>.';
}

toolButtons.forEach((btn) => {
  btn.addEventListener("click", () => {
    toolButtons.forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    currentTool = btn.dataset.tool;
  });
});

drawCanvas.addEventListener("pointerdown", (event) => {
  event.preventDefault();
  drawCanvas.setPointerCapture(event.pointerId);

  isDrawing = true;
  lastPointerType = event.pointerType || "unknown";
  strokeCount += 1;
  updateMeta();

  applyToolStyle(event.pointerType);
  lastPoint = getCanvasCoords(event);

  ctx.beginPath();
  ctx.arc(lastPoint.x, lastPoint.y, ctx.lineWidth / 2, 0, Math.PI * 2);
  if (currentTool === "eraser") {
    ctx.save();
    ctx.globalCompositeOperation = "destination-out";
    ctx.globalAlpha = 1;
    ctx.fill();
    ctx.restore();
  } else {
    ctx.save();
    ctx.globalAlpha = TOOL_CONFIG[currentTool].alpha;
    ctx.fillStyle = "#0f172a";
    ctx.fill();
    ctx.restore();
  }
});

drawCanvas.addEventListener("pointermove", (event) => {
  if (!isDrawing) return;
  event.preventDefault();

  const pt = getCanvasCoords(event);
  applyToolStyle(event.pointerType);

  ctx.beginPath();
  ctx.moveTo(lastPoint.x, lastPoint.y);
  ctx.lineTo(pt.x, pt.y);
  ctx.stroke();

  lastPoint = pt;
});

function stopDrawing(event) {
  if (!isDrawing) return;
  isDrawing = false;
  lastPoint = null;
  if (event && drawCanvas.hasPointerCapture(event.pointerId)) {
    drawCanvas.releasePointerCapture(event.pointerId);
  }
}

drawCanvas.addEventListener("pointerup", stopDrawing);
drawCanvas.addEventListener("pointercancel", stopDrawing);

function extractNormalized8x8() {
  const temp = document.createElement("canvas");
  temp.width = drawCanvas.width;
  temp.height = drawCanvas.height;
  const tCtx = temp.getContext("2d");
  tCtx.fillStyle = "#ffffff";
  tCtx.fillRect(0, 0, temp.width, temp.height);
  tCtx.drawImage(drawCanvas, 0, 0);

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
    return { grid: new Array(64).fill(0), inkSum: 0 };
  }

  const pad = 12;
  minX = Math.max(0, minX - pad);
  minY = Math.max(0, minY - pad);
  maxX = Math.min(w - 1, maxX + pad);
  maxY = Math.min(h - 1, maxY + pad);

  const boxW = Math.max(1, maxX - minX + 1);
  const boxH = Math.max(1, maxY - minY + 1);

  const centered = document.createElement("canvas");
  centered.width = 8;
  centered.height = 8;
  const cCtx = centered.getContext("2d");
  cCtx.fillStyle = "#ffffff";
  cCtx.fillRect(0, 0, 8, 8);

  const targetSize = 6;
  const scale = Math.min(targetSize / boxW, targetSize / boxH);
  const drawW = boxW * scale;
  const drawH = boxH * scale;
  const offsetX = (8 - drawW) / 2;
  const offsetY = (8 - drawH) / 2;

  cCtx.drawImage(temp, minX, minY, boxW, boxH, offsetX, offsetY, drawW, drawH);

  const smallData = cCtx.getImageData(0, 0, 8, 8).data;
  const grid = [];
  let inkSum = 0;

  for (let i = 0; i < smallData.length; i += 4) {
    const lum =
      (0.299 * smallData[i] + 0.587 * smallData[i + 1] + 0.114 * smallData[i + 2]) / 255;
    const darkness = Math.max(0, Math.min(1, 1 - lum));
    grid.push(darkness);
    inkSum += darkness;
  }

  previewCtx.clearRect(0, 0, previewCanvas.width, previewCanvas.height);
  const cellW = previewCanvas.width / 8;
  const cellH = previewCanvas.height / 8;

  for (let row = 0; row < 8; row++) {
    for (let col = 0; col < 8; col++) {
      const val = grid[row * 8 + col];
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
  const { W1, b1, W2, b2, labels } = weights;
  const hiddenDim = b1.length;
  const outDim = b2.length;

  const z1 = new Array(hiddenDim).fill(0);
  const a1 = new Array(hiddenDim).fill(0);

  for (let j = 0; j < hiddenDim; j++) {
    let sum = b1[j];
    for (let i = 0; i < x.length; i++) {
      sum += x[i] * W1[i][j];
    }
    z1[j] = sum;
    a1[j] = relu(sum);
  }

  const logits = new Array(outDim).fill(0);
  for (let k = 0; k < outDim; k++) {
    let sum = b2[k];
    for (let j = 0; j < hiddenDim; j++) {
      sum += a1[j] * W2[j][k];
    }
    logits[k] = sum;
  }

  const probs = softmax(logits);
  const ranked = probs
    .map((prob, idx) => ({ label: labels[idx], prob, logit: logits[idx], idx }))
    .sort((a, b) => b.prob - a.prob);

  return { x, z1, a1, logits, probs, ranked };
}

function classifyWithDoodleGuard(inkSum, forwardResult) {
  const { ranked } = forwardResult;
  const top1 = ranked[0];
  const top2 = ranked[1];
  const margin = top1.prob - top2.prob;

  if (inkSum < 1.2 || inkSum > 34) {
    return {
      isDoodle: true,
      reason: `Ink total (${inkSum.toFixed(1)}) looks like a scribble or doodle rather than a single digit.`,
    };
  }

  if (top1.prob < 0.55 || margin < 0.2) {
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

  const { x, a1, probs } = run;
  const { W2, labels } = modelData;
  const maxA1 = Math.max(...a1, 0.001);

  const inputX = 48;
  const hiddenX = w * 0.5;
  const outputX = w - 52;

  const hiddenCount = a1.length;
  const outCount = probs.length;

  const hiddenCoords = Array.from({ length: hiddenCount }, (_, j) => ({
    x: hiddenX,
    y: 14 + (j / (hiddenCount - 1 || 1)) * (h - 28),
  }));

  const outputCoords = Array.from({ length: outCount }, (_, k) => ({
    x: outputX,
    y: 18 + (k / (outCount - 1 || 1)) * (h - 36),
  }));

  // Draw stronger hidden -> output connections (dimmed if still on step 1)
  const w2AlphaScale = step >= 2 ? 1 : 0.2;
  for (let j = 0; j < hiddenCount; j++) {
    if (a1[j] <= 0) continue;
    for (let k = 0; k < outCount; k++) {
      const weight = W2[j][k];
      const strength = Math.abs(weight) * (a1[j] / maxA1);
      if (strength < 0.14) continue;
      netCtx.strokeStyle =
        weight >= 0
          ? `rgba(56, 189, 248, ${Math.min(0.65, strength * 0.55) * w2AlphaScale})`
          : `rgba(248, 113, 113, ${Math.min(0.55, strength * 0.45) * w2AlphaScale})`;
      netCtx.lineWidth = Math.min(2.5, strength * 2);
      netCtx.beginPath();
      netCtx.moveTo(hiddenCoords[j].x, hiddenCoords[j].y);
      netCtx.lineTo(outputCoords[k].x, outputCoords[k].y);
      netCtx.stroke();
    }
  }

  // Draw input column (compact 8x8 mini-grid)
  const gridSize = 48;
  const cell = gridSize / 8;
  const gridTop = (h - gridSize) / 2;
  for (let r = 0; r < 8; r++) {
    for (let c = 0; c < 8; c++) {
      const val = x[r * 8 + c];
      netCtx.fillStyle =
        step === 1
          ? `rgba(56, 189, 248, ${0.15 + val * 0.85})`
          : `rgba(226, 232, 240, ${0.12 + val * 0.88})`;
      netCtx.fillRect(inputX - gridSize / 2 + c * cell, gridTop + r * cell, cell - 0.5, cell - 0.5);
    }
  }

  // Draw hidden nodes
  hiddenCoords.forEach((pt, j) => {
    const active = a1[j] > 0;
    const norm = active ? Math.min(1, a1[j] / maxA1) : 0;
    netCtx.beginPath();
    netCtx.arc(pt.x, pt.y, active ? 3.5 + norm * 2 : 2.5, 0, Math.PI * 2);
    netCtx.fillStyle = active
      ? step === 2
        ? `rgba(34, 197, 94, ${0.45 + norm * 0.55})`
        : `rgba(56, 189, 248, ${0.35 + norm * 0.65})`
      : "rgba(100, 116, 139, 0.35)";
    netCtx.fill();
  });

  // Draw output nodes + labels
  outputCoords.forEach((pt, k) => {
    const p = probs[k];
    netCtx.beginPath();
    netCtx.arc(pt.x, pt.y, 4 + p * 4, 0, Math.PI * 2);
    netCtx.fillStyle =
      step === 3
        ? `rgba(34, 197, 94, ${0.25 + p * 0.75})`
        : `rgba(148, 163, 184, ${0.25 + p * 0.75})`;
    netCtx.fill();

    netCtx.fillStyle = "#e2e8f0";
    netCtx.font = "11px monospace";
    netCtx.fillText(`${labels[k]} (${Math.round(p * 100)}%)`, pt.x + 10, pt.y + 4);
  });
}

function renderMathStep(run, step) {
  stepIndicator.textContent = `Step ${step} / 3`;
  prevStepBtn.disabled = step <= 1;
  nextStepBtn.disabled = step >= 3;
  drawNetworkFlow(run, step);

  const { x, z1, a1, logits, probs, ranked } = run;
  const { W1, b1, W2, b2, labels } = modelData;

  if (step === 1) {
    const nonZeroCount = x.filter((v) => v > 0.02).length;
    const topPixels = x
      .map((val, idx) => ({ idx, val }))
      .sort((a, b) => b.val - a.val)
      .slice(0, 5)
      .map((item) => `x[${item.idx}] = ${item.val.toFixed(2)}`)
      .join(", ");

    mathStepBox.innerHTML = `
      <div class="math-title">Step 1: Input Vector x ∈ ℝ⁶⁴</div>
      <p class="muted-small">
        Flattened 8×8 normalized intensities (0 = white, 1 = dark ink). Active pixels (&gt;0.02):
        <strong>${nonZeroCount} / 64</strong>.
      </p>
      <div class="formula-line">x = [x₀, x₁, …, x₆₃]ᵀ  (ink sum = ${run.inkSum.toFixed(2)})</div>
      <ul class="calc-list">
        <li>Strongest input pixels: ${topPixels || "none"}</li>
      </ul>
    `;
    return;
  }

  if (step === 2) {
    const activeHidden = a1.filter((v) => v > 0).length;
    // Show top 3 strongest hidden neurons by activation a1
    const sampleIndices = a1
      .map((val, idx) => ({ idx, val }))
      .sort((a, b) => b.val - a.val)
      .slice(0, 3)
      .map((item) => item.idx);

    const sampleItems = sampleIndices
      .map((j) => {
        // Partial dot product over first 4 non-zero inputs for readability
        const terms = [];
        for (let i = 0; i < x.length && terms.length < 3; i++) {
          if (x[i] > 0.05) {
            terms.push(`${x[i].toFixed(2)}×${W1[i][j].toFixed(2)}`);
          }
        }
        const termStr = terms.length ? terms.join(" + ") + " + …" : "0";
        return `<li>Neuron h[${j}]: z¹ = ${z1[j].toFixed(2)} (${termStr} + b¹=${b1[j].toFixed(2)}) → ReLU = <strong>${a1[j].toFixed(2)}</strong></li>`;
      })
      .join("");

    mathStepBox.innerHTML = `
      <div class="math-title">Step 2: Hidden Layer z¹ = W¹x + b¹ &amp; ReLU</div>
      <p class="muted-small">
        Each hidden neuron takes a weighted sum of all 64 inputs plus bias, then applies ReLU:
        <strong>${activeHidden} / ${a1.length}</strong> neurons activated.
      </p>
      <div class="formula-line">z¹ = W¹x + b¹,   a¹ = ReLU(z¹) = max(0, z¹)</div>
      <ul class="calc-list">${sampleItems}</ul>
    `;
    return;
  }

  // Step 3: Output logits & Softmax
  const top3Logits = ranked
    .slice(0, 3)
    .map((item) => {
      const k = item.idx;
      return `<li>Class "${labels[k]}": logit z² = ${logits[k].toFixed(2)} (bias b² = ${b2[k].toFixed(2)}) → Softmax = <strong>${(probs[k] * 100).toFixed(1)}%</strong></li>`;
    })
    .join("");

  mathStepBox.innerHTML = `
    <div class="math-title">Step 3: Output Logits z² = W²a¹ + b² &amp; Softmax</div>
    <p class="muted-small">
      Hidden activations feed into 10 output scores (logits), which Softmax turns into probabilities summing to 100%.
    </p>
    <div class="formula-line">z² = W²a¹ + b²,   P(y = k) = exp(z²ₖ) / Σⱼ exp(z²ⱼ)</div>
    <ul class="calc-list">${top3Logits}</ul>
  `;
}

prevStepBtn.addEventListener("click", () => {
  if (!lastRun || currentStep <= 1) return;
  currentStep -= 1;
  renderMathStep(lastRun, currentStep);
});

nextStepBtn.addEventListener("click", () => {
  if (!lastRun || currentStep >= 3) return;
  currentStep += 1;
  renderMathStep(lastRun, currentStep);
});

clearBtn.addEventListener("click", clearCanvas);

submitBtn.addEventListener("click", () => {
  if (!modelData) {
    guessOutput.innerHTML = "Model weights are still loading—try again in a moment.";
    return;
  }

  const { grid, inkSum } = extractNormalized8x8();

  if (strokeCount === 0 || inkSum < 0.25) {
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
