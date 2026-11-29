const drawCanvas = document.getElementById("drawCanvas");
const ctx = drawCanvas.getContext("2d");

const previewCanvas = document.getElementById("previewCanvas");
const previewCtx = previewCanvas.getContext("2d");

const toolButtons = document.querySelectorAll(".tool-btn");
const clearBtn = document.getElementById("clearBtn");
const submitBtn = document.getElementById("submitBtn");
const guessOutput = document.getElementById("guessOutput");
const strokeMeta = document.getElementById("strokeMeta");

const TOOL_CONFIG = {
  pen: { size: 6, alpha: 1.0, composite: "source-over" },
  marker: { size: 16, alpha: 0.45, composite: "source-over" },
  eraser: { size: 22, alpha: 1.0, composite: "destination-out" },
};

let currentTool = "pen";
let isDrawing = false;
let strokeCount = 0;
let lastPointerType = "none";
let lastPoint = null;

// Initialize stroke styles
ctx.lineCap = "round";
ctx.lineJoin = "round";

function applyToolStyle(pointerType) {
  const cfg = TOOL_CONFIG[currentTool];
  ctx.globalCompositeOperation = cfg.composite;
  ctx.globalAlpha = cfg.alpha;
  ctx.strokeStyle = "#0f172a";

  // Subtle pressure boost if a stylus reports pressure > 0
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

  guessOutput.innerHTML = 'Canvas cleared. Draw a single letter or number, then tap <strong>Submit</strong>.';
}

// Tool selection
toolButtons.forEach((btn) => {
  btn.addEventListener("click", () => {
    toolButtons.forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    currentTool = btn.dataset.tool;
  });
});

// Pointer events (PC mouse, touch finger, and stylus)
drawCanvas.addEventListener("pointerdown", (event) => {
  event.preventDefault();
  drawCanvas.setPointerCapture(event.pointerId);

  isDrawing = true;
  lastPointerType = event.pointerType || "unknown";
  strokeCount += 1;
  updateMeta();

  applyToolStyle(event.pointerType);
  lastPoint = getCanvasCoords(event);

  // Draw a dot in case the user taps without dragging
  ctx.beginPath();
  ctx.arc(lastPoint.x, lastPoint.y, ctx.lineWidth / 2, 0, Math.PI * 2);
  ctx.fillStyle = currentTool === "eraser" ? "rgba(0,0,0,1)" : "#0f172a";
  if (currentTool === "eraser") {
    ctx.save();
    ctx.globalCompositeOperation = "destination-out";
    ctx.globalAlpha = 1;
    ctx.fill();
    ctx.restore();
  } else {
    ctx.save();
    ctx.globalAlpha = TOOL_CONFIG[currentTool].alpha;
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

// Downsample to an 8x8 grid so we can inspect how the canvas looks when shrunk
function downsampleTo8x8() {
  // Composite onto a temporary white canvas so transparent areas become white
  const temp = document.createElement("canvas");
  temp.width = drawCanvas.width;
  temp.height = drawCanvas.height;
  const tCtx = temp.getContext("2d");
  tCtx.fillStyle = "#ffffff";
  tCtx.fillRect(0, 0, temp.width, temp.height);
  tCtx.drawImage(drawCanvas, 0, 0);

  const small = document.createElement("canvas");
  small.width = 8;
  small.height = 8;
  const sCtx = small.getContext("2d");
  sCtx.drawImage(temp, 0, 0, 8, 8);

  const imgData = sCtx.getImageData(0, 0, 8, 8).data;
  const grid = [];
  let inkSum = 0;

  for (let i = 0; i < imgData.length; i += 4) {
    // Convert RGB to darkness (0 = white background, 1 = pure dark ink)
    const r = imgData[i];
    const g = imgData[i + 1];
    const b = imgData[i + 2];
    const luminance = (0.299 * r + 0.587 * g + 0.114 * b) / 255;
    const darkness = 1 - luminance;
    grid.push(Number(darkness.toFixed(2)));
    inkSum += darkness;
  }

  // Draw enlarged 8x8 preview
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

clearBtn.addEventListener("click", clearCanvas);

submitBtn.addEventListener("click", () => {
  const { grid, inkSum } = downsampleTo8x8();

  if (strokeCount === 0 || inkSum < 0.25) {
    guessOutput.innerHTML =
      '<strong>Empty canvas:</strong> Please draw a single letter or number before submitting.';
    return;
  }

  guessOutput.innerHTML = `
    <strong>Phase 1 Input Captured</strong><br />
    Active ink total (8×8 grid): <code>${inkSum.toFixed(2)}</code> across <code>${grid.length}</code> features.<br />
    Next step (Phase 2): feed this vector into our trained neural network weights and show the step-by-step math!
  `;
});