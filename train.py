import json
import math
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets

def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def preprocess_like_canvas_16x16(pil_gray_28: Image.Image) -> np.ndarray:
    """
    Mirrors app.js extractCenteredSquare16x16() precisely.
    """
    grid_size = 16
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

def augment_pil_digit(img_white_bg: Image.Image, rng: random.Random, hard_digit: bool = False) -> Image.Image:
    """
    Aggressive augmentation to simulate mouse strokes, tilt, and variations.
    """
    out = img_white_bg.copy()

    # Exaggerate tilt and shear to force model to learn shape, not just angle
    max_tilt = 30.0 if hard_digit else 25.0
    angle = rng.uniform(-max_tilt, max_tilt)
    shift_x = rng.uniform(-4.0, 4.0)
    shift_y = rng.uniform(-4.0, 4.0)
    scale_x = rng.uniform(0.75, 1.25)
    scale_y = rng.uniform(0.75, 1.25)
    shear = rng.uniform(-0.25, 0.25) if hard_digit else rng.uniform(-0.15, 0.15)

    w, h = out.size
    cx, cy = w / 2.0, h / 2.0
    rad = math.radians(angle)
    cos_a = math.cos(rad)
    sin_a = math.sin(rad)

    # Combined rotation + shear + scale around center
    m11 = (cos_a + shear * sin_a) / scale_x
    m12 = (-sin_a + shear * cos_a) / scale_x
    m21 = sin_a / scale_y
    m22 = cos_a / scale_y

    c = cx - m11 * cx - m12 * cy - shift_x
    f = cy - m21 * cx - m22 * cy - shift_y

    out = out.transform(
        (w, h),
        Image.Transform.AFFINE,
        (m11, m12, c, m21, m22, f),
        resample=Image.Resampling.BILINEAR,
        fillcolor=255,
    )

    # Simulate different pen strokes (thick/thin/faded)
    style = rng.choice(["bold", "medium", "thin", "soft_bold"])
    if style == "bold":
        out = out.filter(ImageFilter.MinFilter(size=3))
    elif style == "soft_bold":
        out = out.filter(ImageFilter.MinFilter(size=3))
        out = out.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.2, 0.6)))
    elif style == "thin":
        out = out.filter(ImageFilter.MaxFilter(size=3))
    else:
        out = out.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.2, 0.7)))

    return out

def build_dataset(base_copies: int = 8, hard_extra_copies: int = 14, seed: int = 42):
    rng = random.Random(seed)
    data_dir = Path("./data")
    print("Downloading/Loading MNIST...")
    train_ds = datasets.MNIST(root=data_dir, train=True, download=True)
    test_ds = datasets.MNIST(root=data_dir, train=False, download=True)

    # 1, 3, 4, 5, 7, 8, 9 are the most commonly confused by basic MLPs
    hard_labels = {1, 3, 4, 5, 7, 8, 9}

    X_train_list, y_train_list = [], []
    
    print("Generating heavily augmented training data...")
    for img_mnist, label in train_ds:
        lbl = int(label)
        white_bg = Image.fromarray(255 - np.asarray(img_mnist, dtype=np.uint8), mode="L")

        X_train_list.append(preprocess_like_canvas_16x16(white_bg))
        y_train_list.append(lbl)

        is_hard = lbl in hard_labels
        total_copies = base_copies + (hard_extra_copies if is_hard else 0)
        
        for _ in range(total_copies):
            aug_img = augment_pil_digit(white_bg, rng, hard_digit=is_hard)
            X_train_list.append(preprocess_like_canvas_16x16(aug_img))
            y_train_list.append(lbl)

    X_test_list, y_test_list = [], []
    X_tilt_list, y_tilt_list = [], []
    
    print("Generating test data...")
    for img_mnist, label in test_ds:
        lbl = int(label)
        white_bg = Image.fromarray(255 - np.asarray(img_mnist, dtype=np.uint8), mode="L")
        X_test_list.append(preprocess_like_canvas_16x16(white_bg))
        y_test_list.append(lbl)

        aug_img = augment_pil_digit(white_bg, rng, hard_digit=(lbl in hard_labels))
        X_tilt_list.append(preprocess_like_canvas_16x16(aug_img))
        y_tilt_list.append(lbl)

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
    Upscaled MLP: 256 -> 512 -> 256 -> 10
    """
    def __init__(self, h1_dim: int = 512, h2_dim: int = 256, dropout_p: float = 0.25):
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

def get_preds(model: nn.Module, X: np.ndarray, device: torch.device) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        logits = model(torch.from_numpy(X).to(device))
        return logits.argmax(dim=1).cpu().numpy()

def print_confusion_highlights(name: str, y_true: np.ndarray, y_pred: np.ndarray) -> None:
    pairs = [(1, 7), (7, 1), (8, 3), (3, 8), (9, 4), (4, 9), (6, 5), (5, 6)]
    summary = ", ".join(
        f"{a}->{b}: {int(((y_true == a) & (y_pred == b)).sum())}" for a, b in pairs
    )
    print(f"[{name} confusions] {summary}")

def main():
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Upscaled dimensions
    h1_dim = 512
    h2_dim = 256

    X_train, y_train, X_test, y_test, X_tilt, y_tilt = build_dataset(
        base_copies=8, hard_extra_copies=14, seed=42
    )
    print(f"Train samples: {len(X_train)} | Clean test: {len(X_test)} | Tilted test: {len(X_tilt)}")

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train)),
        batch_size=512, # Increased batch size for faster training with larger data
        shuffle=True,
    )

    model = DigitMLP(h1_dim=h1_dim, h2_dim=h2_dim, dropout_p=0.25).to(device)
    epochs = 40 # Increased epochs
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    
    # OneCycleLR is vastly superior for pushing accuracy on MNIST
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=2e-3, steps_per_epoch=len(train_loader), epochs=epochs
    )
    
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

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
            scheduler.step()
            running_loss += float(loss.item()) * len(bx)

        avg_loss = running_loss / len(X_train)

        clean_preds = get_preds(model, X_test, device)
        tilt_preds = get_preds(model, X_tilt, device)
        clean_acc = float((clean_preds == y_test).mean())
        tilt_acc = float((tilt_preds == y_tilt).mean())
        combined = 0.45 * clean_acc + 0.55 * tilt_acc

        if combined > best_score:
            best_score = combined
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        print(
            f"Epoch {epoch:02d}/{epochs:02d} | loss={avg_loss:.4f} | "
            f"clean_acc={clean_acc*100:.2f}% | tilt_acc={tilt_acc*100:.2f}%"
        )

    assert best_state is not None
    model.load_state_dict(best_state)
    final_clean_preds = get_preds(model, X_test, device)
    final_tilt_preds = get_preds(model, X_tilt, device)
    print_confusion_highlights("Clean test", y_test, final_clean_preds)
    print_confusion_highlights("Tilted test", y_tilt, final_tilt_preds)

    # Export to JSON matching JS frontend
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
        "W1": W1, "b1": b1,
        "W2": W2, "b2": b2,
        "W3": W3, "b3": b3,
    }
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f)

    print(f"Saved upscaled ({h1_dim}->{h2_dim}) weights to {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")

if __name__ == "__main__":
    main()