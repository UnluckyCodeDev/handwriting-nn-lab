import json
import math
import os
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets, transforms


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def preprocess_like_canvas_16x16(pil_gray_28: Image.Image) -> np.ndarray:
    """
    Mirrors app.js extractCenteredSquare16x16() on a white-background square:
    - Finds ink where luminance < 0.86 (on white bg = 255, dark ink = low value)
    - Adds padding, fits longest side into 12px inside a 16x16 grid
    - Applies (1 - lum)^0.78 darkness, shifts center-of-mass toward (7.5, 7.5), normalizes by peak
    """
    grid_size = 16
    # Upscale 28x28 to a 340x340 virtual square so padding/rounding behaves similarly to app.js
    sq = pil_gray_28.convert("L").resize((340, 340), Image.Resampling.BILINEAR)
    arr = np.asarray(sq, dtype=np.float32) / 255.0

    ys, xs = np.where(arr < 0.86)
    if len(xs) == 0 or len(ys) == 0:
        return np.zeros(grid_size * grid_size, dtype=np.float32)

    pad = 16
    min_x = max(0, int(xs.min()) - pad)
    min_y = max(0, int(ys.min()) - pad)
    max_x = min(339, int(xs.max()) + pad)
    max_y = min(339, int(ys.max()) + pad)

    box_w = max(1, max_x - min_x + 1)
    box_h = max(1, max_y - min_y + 1)

    cropped = sq.crop((min_x, min_y, max_x + 1, max_y + 1))

    target_box = 12.0
    scale = min(target_box / box_w, target_box / box_h)
    draw_w = max(1, int(round(box_w * scale)))
    draw_h = max(1, int(round(box_h * scale)))
    start_x = int(round((grid_size - draw_w) / 2.0))
    start_y = int(round((grid_size - draw_h) / 2.0))

    canvas16 = Image.new("L", (grid_size, grid_size), color=255)
    resized = cropped.resize((draw_w, draw_h), Image.Resampling.BILINEAR)
    canvas16.paste(resized, (start_x, start_y))

    lum16 = np.asarray(canvas16, dtype=np.float32) / 255.0
    darkness = np.clip(np.power(np.clip(1.0 - lum16, 0.0, 1.0), 0.78), 0.0, 1.0)

    total_mass = float(darkness.sum())
    centered = np.zeros_like(darkness)
    if total_mass > 1e-6:
        yy, xx = np.mgrid[0:grid_size, 0:grid_size]
        cx = float((xx * darkness).sum()) / total_mass
        cy = float((yy * darkness).sum()) / total_mass
        shift_x = int(round(7.5 - cx))
        shift_y = int(round(7.5 - cy))

        for r in range(grid_size):
            for c in range(grid_size):
                nr = r + shift_y
                nc = c + shift_x
                if 0 <= nr < grid_size and 0 <= nc < grid_size:
                    centered[nr, nc] = darkness[r, c]

    peak = float(centered.max())
    if peak > 0.0:
        centered = centered / peak

    return centered.reshape(-1).astype(np.float32)


def augment_pil_digit(img_white_bg: Image.Image, rng: random.Random) -> Image.Image:
    """Applies realistic tilt, mild shear/shift, and stroke weight variations on white background."""
    out = img_white_bg.copy()

    # Tilt range: +-22 deg helps tilted '6', '7', '2', '3', '9' without flipping labels
    angle = rng.uniform(-22.0, 22.0)
    shift_x = rng.uniform(-2.2, 2.2)
    shift_y = rng.uniform(-2.2, 2.2)
    scale = rng.uniform(0.90, 1.12)

    w, h = out.size
    cx, cy = w / 2.0, h / 2.0
    rad = math.radians(angle)
    cos_a = math.cos(rad) / scale
    sin_a = math.sin(rad) / scale

    # Affine inverse mapping around center + translation
    a = cos_a
    b = sin_a
    c = cx - a * cx - b * cy - shift_x
    d = -sin_a
    e = cos_a
    f = cy - d * cx - e * cy - shift_y

    out = out.transform(
        (w, h),
        Image.Transform.AFFINE,
        (a, b, c, d, e, f),
        resample=Image.Resampling.BILINEAR,
        fillcolor=255,
    )

    # Simulate thicker or slightly softer strokes (dark pixels = ink < 255)
    mode = rng.choice(["none", "thicker", "thinner", "soft"])
    if mode == "thicker":
        # MinFilter on grayscale makes dark ink thicker
        out = out.filter(ImageFilter.MinFilter(size=3))
    elif mode == "thinner":
        out = out.filter(ImageFilter.MaxFilter(size=3))
    elif mode == "soft":
        out = out.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.4, 0.9)))

    return out


def build_dataset(augment_copies_per_sample: int = 4, seed: int = 42):
    rng = random.Random(seed)
    data_dir = Path("./data")
    train_ds = datasets.MNIST(root=data_dir, train=True, download=True)
    test_ds = datasets.MNIST(root=data_dir, train=False, download=True)

    X_train_list, y_train_list = [], []
    for img_mnist, label in train_ds:
        # MNIST has white digit on black bg; convert to black digit on white bg for parity with canvas
        white_bg = Image.fromarray(255 - np.asarray(img_mnist, dtype=np.uint8), mode="L")

        # Original preprocessed sample
        X_train_list.append(preprocess_like_canvas_16x16(white_bg))
        y_train_list.append(int(label))

        # Augmented tilt / stroke samples
        for _ in range(augment_copies_per_sample):
            aug_img = augment_pil_digit(white_bg, rng)
            X_train_list.append(preprocess_like_canvas_16x16(aug_img))
            y_train_list.append(int(label))

    X_test_list, y_test_list = [], []
    for img_mnist, label in test_ds:
        white_bg = Image.fromarray(255 - np.asarray(img_mnist, dtype=np.uint8), mode="L")
        X_test_list.append(preprocess_like_canvas_16x16(white_bg))
        y_test_list.append(int(label))

    # Also evaluate on tilted test set to measure tilt robustness directly
    X_tilt_list, y_tilt_list = [], []
    for img_mnist, label in test_ds:
        white_bg = Image.fromarray(255 - np.asarray(img_mnist, dtype=np.uint8), mode="L")
        aug_img = augment_pil_digit(white_bg, rng)
        X_tilt_list.append(preprocess_like_canvas_16x16(aug_img))
        y_tilt_list.append(int(label))

    return (
        np.stack(X_train_list),
        np.array(y_train_list, dtype=np.int64),
        np.stack(X_test_list),
        np.array(y_test_list, dtype=np.int64),
        np.stack(X_tilt_list),
        np.array(y_tilt_list, dtype=np.int64),
    )


class DigitMLP(nn.Module):
    """
    Matches app.js forward pass:
    x (256) -> Linear1 + ReLU (h1) -> Linear2 + ReLU (h2) -> Linear3 (10)
    """
    def __init__(self, h1_dim: int = 192, h2_dim: int = 96, dropout_p: float = 0.2):
        super().__init__()
        self.fc1 = nn.Linear(256, h1_dim)
        self.drop1 = nn.Dropout(dropout_p)
        self.fc2 = nn.Linear(h1_dim, h2_dim)
        self.drop2 = nn.Dropout(dropout_p)
        self.fc3 = nn.Linear(h2_dim, 10)
        self.act = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a1 = self.act(self.fc1(x))
        a1 = self.drop1(a1)
        a2 = self.act(self.fc2(a1))
        a2 = self.drop2(a2)
        return self.fc3(a2)


def evaluate_acc(model: nn.Module, X: np.ndarray, y: np.ndarray, device: torch.device) -> float:
    model.eval()
    with torch.no_grad():
        logits = model(torch.from_numpy(X).to(device))
        preds = logits.argmax(dim=1).cpu().numpy()
    return float((preds == y).mean())


def main():
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Increase augment_copies_per_sample (e.g. 6 or 8) for even stronger tilt/thickness coverage
    X_train, y_train, X_test, y_test, X_tilt, y_tilt = build_dataset(
        augment_copies_per_sample=5, seed=42
    )
    print(f"Train samples: {len(X_train)} | Clean test: {len(X_test)} | Tilted test: {len(X_tilt)}")

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train)),
        batch_size=256,
        shuffle=True,
    )

    model = DigitMLP(h1_dim=192, h2_dim=96, dropout_p=0.2).to(device)
    epochs = 25
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.03)

    best_score = -1.0
    best_state = None

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            out = model(bx)
            loss = criterion(out, by)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * len(bx)

        scheduler.step()
        avg_loss = running_loss / len(X_train)
        clean_acc = evaluate_acc(model, X_test, y_test, device)
        tilt_acc = evaluate_acc(model, X_tilt, y_tilt, device)
        combined = 0.5 * clean_acc + 0.5 * tilt_acc

        if combined > best_score:
            best_score = combined
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        print(
            f"Epoch {epoch:02d}/{epochs:02d} | loss={avg_loss:.4f} | "
            f"clean_acc={clean_acc*100:.2f}% | tilt_acc={tilt_acc*100:.2f}%"
        )

    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()

    # Export weights matching app.js:
    # z1[j] = b1[j] + sum_i x[i] * W1[i][j]  -> PyTorch fc1.weight is [h1, 256], so W1 = fc1.weight.T
    W1 = model.fc1.weight.detach().cpu().numpy().T.tolist()
    b1 = model.fc1.bias.detach().cpu().numpy().tolist()
    W2 = model.fc2.weight.detach().cpu().numpy().T.tolist()
    b2 = model.fc2.bias.detach().cpu().numpy().tolist()
    W3 = model.fc3.weight.detach().cpu().numpy().T.tolist()
    b3 = model.fc3.bias.detach().cpu().numpy().tolist()
    labels = [str(i) for i in range(10)]

    out_path = Path("./model/weights.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "labels": labels,
        "W1": W1,
        "b1": b1,
        "W2": W2,
        "b2": b2,
        "W3": W3,
        "b3": b3,
    }
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f)

    print(f"Saved upscaled weights to {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()