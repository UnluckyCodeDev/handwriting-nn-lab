# Handwriting NN Lab

An interactive browser-based handwriting recognition and neural network visualization lab built from scratch. It pairs PyTorch knowledge distillation training scripts (which fold BatchNorm into linear weights and export JSON) with a client-side HTML5 Canvas + JavaScript inference engine, live layer visualizer, stroke undo/redo, and multi-character sequence inspector.

---

## What This Project Is

**Handwriting NN Lab** lets you draw digits, characters, or sequences in the browser and inspect how a neural network processes your strokes step by step—from raw canvas ink to a `16×16` normalized grid, through hidden ReLU layers, and out to class probabilities.

Instead of shipping a heavy Python backend or browser ML runtime, training happens offline in Python and exports compact JSON weight files (`./model/*.json`) that run directly in vanilla JavaScript (`app.js`) on any static host, including GitHub Pages.

---

## Key Features & What Works

### 1. Three Recognition Modes
* **Single Digit (`0–9`):** Uses `./model/weights.json` inside a highlighted center square on the canvas, complete with a **doodle / scribble guard** that flags low ink mass, messy strokes, or low-confidence/close-margin shapes.
* **Multi-Char (`0–9, A–Z`):** Uses `./model/alnum_weights.json` across the full canvas. Detects connected ink components, merges multi-stroke/overlapping strokes into single character bounding boxes, inserts `SPACE` tokens when horizontal gaps exceed a dynamic threshold, and displays clickable character chips.
* **Full 62 + Context (`0–9, A–Z, a–z`):** Uses `./model/full62_weights.json` across the full canvas and applies **sequence context rescoring** using left- and right-neighbor letter transition bonuses so surrounding letters help disambiguate visually similar characters within a word.

### 2. Drawing Tools & Stroke History
* **Drawing & Eraser:** Supports Pen (uniform), Brush (stylus pressure-sensitive when using a pen/stylus), and Eraser tools, adjustable brush size, and color swatches.
* **Undo & Redo:** Dedicated **Undo** and **Redo** buttons under the tool selector (plus `Ctrl+Z` / `Ctrl+Y` or `Cmd+Z` / `Cmd+Y`), backed by an `ImageData` snapshot stack that restores both canvas ink and stroke counts without clearing the whole canvas.
* **Clear & Submit:** Clears the canvas and resets inspector state, or runs segmentation, forward inference, and visualization on the current drawing.

### 3. Neural Inspector (`Network Flow` & `Math & Code`)
* **Three Visualizer Modes:** Switch between **Real-Time**, **Textbook** (bucketed hidden-layer view), and **Full Mesh** (cached background mesh + detailed active pathways), with **pan & zoom** (mouse wheel, drag, and pinch-to-zoom), **Reset Zoom**, and **Replay** animation.
* **Step-by-Step Math & Code:** Displays all four forward-pass stages—`16×16` normalization (`ℝ²⁵⁶`), Hidden Layer 1 (`256 → 1024` ReLU), Hidden Layer 2 (`1024 → 512` ReLU), and Output Logits + Softmax—with KaTeX formulas, plain-text equivalents, NumPy-style code snippets, and top-activating neurons/pixels.

### 4. Offline Training & Weight Export Scripts
* `train.py`: Trains a 10-class (`0–9`) distilled MLP and exports `./model/weights.json`.
* `train_alnum.py`: Trains a 36-class (`0–9, A–Z`) spatial CNN teacher and distills it into a `256 → 1024 → 512 → 36` student MLP, folding `BatchNorm1d` parameters into `W` and `b` and exporting `./model/alnum_weights.json`.
* `train_full62.py`: Builds a 62-class (`0–9, A–Z, a–z`) dataset from MNIST and EMNIST `ByClass`, distills a `SpatialCNNTeacher62` into a `256 → 1024 → 512 → 62` student MLP, logs formatted elapsed training duration (`Xd Yhr Zmin`) at the end of evaluation, supports `--fast` for quick iteration, and exports `./model/full62_weights.json`.

---

## Project Structure

~~~text
handwriting-nn-lab/
├── index.html            # Layout for drawing canvas, mode switcher, tools, and inspector
├── style.css             # Styling for dark/light panels, controls, chips, and visualizer
├── app.js                # Canvas input, undo/redo, 16x16 normalization, segmentation, inference, viz
├── train.py              # 10-class (0-9) training & weight export script
├── train_alnum.py        # 36-class (0-9, A-Z) teacher-student distillation script
├── train_full62.py       # 62-class (0-9, A-Z, a-z) distillation script with duration timer & --fast
├── model/                # Exported JSON weights (loaded over HTTP by app.js)
│   ├── weights.json
│   ├── alnum_weights.json
│   └── full62_weights.json
└── data/                 # Local MNIST / EMNIST cache (ignored in Git)
~~~

---

## How to Use

### 1. Run the Web App Locally
Because `app.js` loads JSON weights via `fetch()`, serve the folder over HTTP rather than opening `index.html` with `file://`:

~~~powershell
python -m http.server 8000 --bind 0.0.0.0
~~~

Open `http://localhost:8000` in your browser (or `http://<your-local-ip>:8000` to test on a tablet or phone on the same network).

### 2. Draw, Edit, and Inspect
1. Pick a mode at the top (**Single Digit (`0–9`)**, **Multi-Char (`0–9, A–Z`)**, or **Full 62 + Context**).
2. Draw your character(s) using mouse, touch, or stylus. Use **Undo** / **Redo** (`Ctrl+Z` / `Ctrl+Y`) to fix individual strokes.
3. Click **Submit** to see bounding boxes, sequence chips (in multi-character modes), class probabilities, animated signal flow, and step-by-step math.

### 3. Train or Retrain Models (Optional)
Make sure your Python virtual environment has `torch`, `torchvision`, `numpy`, and `pillow` installed:

~~~powershell
# Quick smoke test for the 62-class pipeline
python train_full62.py --fast

# Full 62-class training run (logs total duration at the end)
python train_full62.py
~~~

### 4. Deploy to GitHub Pages
* Keep `data/` in `.gitignore` so large raw dataset files (`> 100 MB`) are not pushed to GitHub.
* Commit `index.html`, `style.css`, `app.js`, training scripts, and the `./model/*.json` weight files, then enable GitHub Pages in **Settings → Pages** (deploy from your main branch).

---

## Future Ideas & Next Steps

* **Stronger Sequence / Language Context:** Replace or supplement the hand-crafted letter-pair bonus table with learned bigram/trigram statistics or a compact sequence model so multi-character words and mixed-case text benefit from richer context.
* **Lookalike Disambiguation:** Add targeted UI hints or confidence warnings for visually close pairs (such as `0`/`O`/`o`, `1`/`I`/`l`, `5`/`S`/`s`, `A`/`4`, or `R`/`K`).
* **Multi-Line & Touch-Stroke Grouping:** Extend left-to-right segmentation to handle multiple lines of text and tune stroke-merging rules for cursive or loosely spaced handwriting.
* **Performance & Export Enhancements:** Add optional quantized/compressed weight loading for faster mobile downloads and exportable inspection snapshots for study notes.