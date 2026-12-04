import json
import math
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter
import torch
import torch.nn as nn
import torch.nn.functional as F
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


def elastic_warp_28(img_white_bg: Image.Image, rng: random.Random) -> Image.Image:
    """
    Simulates natural human hand wobble using smooth low-frequency displacement fields.
    """
    arr = np.asarray(img_white_bg, dtype=np.float32)
    h, w = arr.shape
    # Generate coarse 4x4 random displacement grid and upsample smoothly
    grid_dx = np.array([[rng.uniform(-2.2, 2.2) for _ in range(4)] for _ in range(4)], dtype=np.float32)
    grid_dy = np.array([[rng.uniform(-2.2, 2.2) for _ in range(4)] for _ in range(4)], dtype=np.float32)

    dx = np.asarray(Image.fromarray(grid_dx).resize((w, h), Image.Resampling.BICUBIC))
    dy = np.asarray(Image.fromarray(grid_dy).resize((w, h), Image.Resampling.BICUBIC))

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    src_x = np.clip(np.round(xx + dx).astype(np.int32), 0, w - 1)
    src_y = np.clip(np.round(yy + dy).astype(np.int32), 0, h - 1)

    warped = arr[src_y, src_x]
    return Image.fromarray(warped.astype(np.uint8), mode="L")


def augment_pil_digit(img_white_bg: Image.Image, rng: random.Random) -> Image.Image:
    """
    Balanced, realistic mouse-stroke augmentation without distorting 5 vs 6 topology.
    """
    out = img_white_bg.copy()

    if rng.random() < 0.65:
        out = elastic_warp_28(out, rng)

    # Keep rotation/shear realistic so a '6' doesn't morph into a '5' or '0'
    angle = rng.uniform(-20.0, 20.0)
    shift_x = rng.uniform(-2.5, 2.5)
    shift_y = rng.uniform(-2.5, 2.5)
    scale_x = rng.uniform(0.82, 1.18)
    scale_y = rng.uniform(0.82, 1.18)
    shear = rng.uniform(-0.14, 0.14)

    w, h = out.size
    cx, cy = w / 2.0, h / 2.0
    rad = math.radians(angle)
    cos_a = math.cos(rad)
    sin_a = math.sin(rad)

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

    # Simulate mouse brush thicknesses & anti-aliasing
    style = rng.choice(["bold", "medium", "thin", "soft_bold", "clean"])
    if style == "bold":
        out = out.filter(ImageFilter.MinFilter(size=3))
    elif style == "soft_bold":
        out = out.filter(ImageFilter.MinFilter(size=3))
        out = out.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.25, 0.55)))
    elif style == "thin":
        out = out.filter(ImageFilter.MaxFilter(size=3))
    elif style == "medium":
        out = out.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.25, 0.65)))

    return out


def build_dataset(copies_per_digit: int = 16, seed: int = 42):
    rng = random.Random(seed)
    data_dir = Path("./data")
    print("Downloading/Loading MNIST...")
    train_ds = datasets.MNIST(root=data_dir, train=True, download=True)
    test_ds = datasets.MNIST(root=data_dir, train=False, download=True)

    X_train_list, y_train_list = [], []

    print(f"Generating balanced dataset ({copies_per_digit} augmented copies per digit)...")
    for img_mnist, label in train_ds:
        lbl = int(label)
        white_bg = Image.fromarray(255 - np.asarray(img_mnist, dtype=np.uint8), mode="L")

        X_train_list.append(preprocess_like_canvas_16x16(white_bg))
        y_train_list.append(lbl)

        for _ in range(copies_per_digit):
            aug_img = augment_pil_digit(white_bg, rng)
            X_train_list.append(preprocess_like_canvas_16x16(aug_img))
            y_train_list.append(lbl)

    X_test_list, y_test_list = [], []
    X_tilt_list, y_tilt_list = [], []

    print("Generating clean and tilted test sets...")
    for img_mnist, label in test_ds:
        lbl = int(label)
        white_bg = Image.fromarray(255 - np.asarray(img_mnist, dtype=np.uint8), mode="L")
        X_test_list.append(preprocess_like_canvas_16x16(white_bg))
        y_test_list.append(lbl)

        aug_img = augment_pil_digit(white_bg, rng)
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

class SEBlock(nn.Module):
    """Squeeze-and-Excitation attention to highlight key stroke features."""
    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        self.fc1 = nn.Linear(channels, channels // reduction)
        self.fc2 = nn.Linear(channels // reduction, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.shape
        w = x.mean(dim=(2, 3))
        w = F.gelu(self.fc1(w))
        w = torch.sigmoid(self.fc2(w)).view(b, c, 1, 1)
        return x * w


class SpatialCNNTeacher(nn.Module):
    """
    High-accuracy 2D Convolutional Teacher operating on the 16x16 grid.
    Captures closed loops (6, 8, 9, 0) vs open curves (5, 3, 2).
    """
    def __init__(self):
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.GELU(),
            SEBlock(64),
        )
        self.pool1 = nn.MaxPool2d(2)

        self.block2 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.GELU(),
            nn.Conv2d(128, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.GELU(),
            SEBlock(128),
        )
        self.pool2 = nn.MaxPool2d(2)

        self.block3 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.GELU(),
            SEBlock(256),
        )

        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.25),
            nn.Linear(256 * 4 * 4, 256),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(256, 10),
        )

    def forward(self, x_flat: torch.Tensor) -> torch.Tensor:
        x = x_flat.view(-1, 1, 16, 16)
        x = self.pool1(self.block1(x))
        x = self.pool2(self.block2(x))
        x = self.block3(x)
        return self.head(x)


class DistilledDigitMLP(nn.Module):
    """
    Upscaled 3-layer MLP (256 -> 1024 -> 512 -> 10) compatible with app.js.
    Folds BatchNorm into Linear weights on export.
    """
    def __init__(self, h1_dim: int = 1024, h2_dim: int = 512, dropout_p: float = 0.20):
        super().__init__()
        self.fc1 = nn.Linear(256, h1_dim)
        self.bn1 = nn.BatchNorm1d(h1_dim)
        self.drop1 = nn.Dropout(dropout_p)

        self.fc2 = nn.Linear(h1_dim, h2_dim)
        self.bn2 = nn.BatchNorm1d(h2_dim)
        self.drop2 = nn.Dropout(dropout_p)

        self.fc3 = nn.Linear(h2_dim, 10)
        self.act = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a1 = self.act(self.bn1(self.fc1(x)))
        a1 = self.drop1(a1)
        a2 = self.act(self.bn2(self.fc2(a1)))
        a2 = self.drop2(a2)
        return self.fc3(a2)

    def export_folded_weights(self):
        def fuse_linear_bn(linear: nn.Linear, bn: nn.BatchNorm1d):
            w = linear.weight.detach()
            b = linear.bias.detach()
            gamma = bn.weight.detach()
            beta = bn.bias.detach()
            mean = bn.running_mean.detach()
            var = bn.running_var.detach()
            eps = bn.eps

            scale = gamma / torch.sqrt(var + eps)
            w_fused = w * scale.unsqueeze(1)
            b_fused = (b - mean) * scale + beta
            return w_fused.cpu().numpy().T.tolist(), b_fused.cpu().numpy().tolist()

        W1, b1 = fuse_linear_bn(self.fc1, self.bn1)
        W2, b2 = fuse_linear_bn(self.fc2, self.bn2)
        W3 = self.fc3.weight.detach().cpu().numpy().T.tolist()
        b3 = self.fc3.bias.detach().cpu().numpy().tolist()
        return W1, b1, W2, b2, W3, b3

@torch.no_grad()
def get_preds(model: nn.Module, X: np.ndarray, device: torch.device, batch_size: int = 1024) -> np.ndarray:
    model.eval()
    preds = []
    for i in range(0, len(X), batch_size):
        bx = torch.from_numpy(X[i : i + batch_size]).to(device)
        preds.append(model(bx).argmax(dim=1).cpu().numpy())
    return np.concatenate(preds, axis=0)


def print_confusion_highlights(name: str, y_true: np.ndarray, y_pred: np.ndarray) -> None:
    pairs = [(5, 6), (6, 5), (1, 7), (7, 1), (8, 3), (3, 8), (9, 4), (4, 9)]
    summary = ", ".join(
        f"{a}->{b}: {int(((y_true == a) & (y_pred == b)).sum())}" for a, b in pairs
    )
    print(f"[{name} confusions] {summary}")


def train_teacher(
    teacher: SpatialCNNTeacher,
    train_loader: DataLoader,
    X_test: np.ndarray,
    y_test: np.ndarray,
    X_tilt: np.ndarray,
    y_tilt: np.ndarray,
    device: torch.device,
    epochs: int = 25,
) -> SpatialCNNTeacher:
    print("\n--- PHASE 1: Training Spatial CNN Teacher ---")
    optimizer = torch.optim.AdamW(teacher.parameters(), lr=2e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=2e-3, steps_per_epoch=len(train_loader), epochs=epochs
    )
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    best_score = -1.0
    best_state = None

    for epoch in range(1, epochs + 1):
        teacher.train()
        running_loss = 0.0
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            logits = teacher(bx)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()
            scheduler.step()
            running_loss += float(loss.item()) * len(bx)

        clean_acc = float((get_preds(teacher, X_test, device) == y_test).mean())
        tilt_acc = float((get_preds(teacher, X_tilt, device) == y_tilt).mean())
        combined = 0.45 * clean_acc + 0.55 * tilt_acc

        if combined > best_score:
            best_score = combined
            best_state = {k: v.detach().cpu().clone() for k, v in teacher.state_dict().items()}

        print(
            f"[Teacher] Epoch {epoch:02d}/{epochs:02d} | loss={running_loss/len(train_loader.dataset):.4f} | "
            f"clean={clean_acc*100:.2f}% | tilt={tilt_acc*100:.2f}%"
        )

    assert best_state is not None
    teacher.load_state_dict(best_state)
    teacher.eval()
    return teacher


def train_distilled_student(
    student: DistilledDigitMLP,
    teacher: SpatialCNNTeacher,
    train_loader: DataLoader,
    X_test: np.ndarray,
    y_test: np.ndarray,
    X_tilt: np.ndarray,
    y_tilt: np.ndarray,
    device: torch.device,
    epochs: int = 45,
    temperature: float = 3.5,
    alpha: float = 0.70,
) -> DistilledDigitMLP:
    print("\n--- PHASE 2: Distilling CNN Spatial Knowledge into 1024->512 Student ---")
    teacher.eval()
    optimizer = torch.optim.AdamW(student.parameters(), lr=2.5e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=2.5e-3, steps_per_epoch=len(train_loader), epochs=epochs
    )
    ce_loss_fn = nn.CrossEntropyLoss(label_smoothing=0.03)
    kl_loss_fn = nn.KLDivLoss(reduction="batchmean")

    best_score = -1.0
    best_state = None

    for epoch in range(1, epochs + 1):
        student.train()
        running_loss = 0.0
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()

            with torch.no_grad():
                teacher_logits = teacher(bx)

            student_logits = student(bx)

            soft_targets = F.softmax(teacher_logits / temperature, dim=1)
            soft_student = F.log_softmax(student_logits / temperature, dim=1)
            distill_loss = kl_loss_fn(soft_student, soft_targets) * (temperature ** 2)
            hard_loss = ce_loss_fn(student_logits, by)

            loss = alpha * distill_loss + (1.0 - alpha) * hard_loss
            loss.backward()
            optimizer.step()
            scheduler.step()
            running_loss += float(loss.item()) * len(bx)

        clean_acc = float((get_preds(student, X_test, device) == y_test).mean())
        tilt_acc = float((get_preds(student, X_tilt, device) == y_tilt).mean())
        combined = 0.45 * clean_acc + 0.55 * tilt_acc

        if combined > best_score:
            best_score = combined
            best_state = {k: v.detach().cpu().clone() for k, v in student.state_dict().items()}

        print(
            f"[Student] Epoch {epoch:02d}/{epochs:02d} | loss={running_loss/len(train_loader.dataset):.4f} | "
            f"clean={clean_acc*100:.2f}% | tilt={tilt_acc*100:.2f}%"
        )

    assert best_state is not None
    student.load_state_dict(best_state)
    student.eval()
    return student


def main():
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    X_train, y_train, X_test, y_test, X_tilt, y_tilt = build_dataset(
        copies_per_digit=16, seed=42
    )
    print(f"Train samples: {len(X_train)} | Clean test: {len(X_test)} | Tilted test: {len(X_tilt)}")

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train)),
        batch_size=512,
        shuffle=True,
        pin_memory=torch.cuda.is_available(),
    )

    teacher = SpatialCNNTeacher().to(device)
    teacher = train_teacher(teacher, train_loader, X_test, y_test, X_tilt, y_tilt, device, epochs=25)

    h1_dim, h2_dim = 1024, 512
    student = DistilledDigitMLP(h1_dim=h1_dim, h2_dim=h2_dim, dropout_p=0.20).to(device)
    student = train_distilled_student(
        student, teacher, train_loader, X_test, y_test, X_tilt, y_tilt, device, epochs=45
    )

    final_clean_preds = get_preds(student, X_test, device)
    final_tilt_preds = get_preds(student, X_tilt, device)
    print("\n--- FINAL EVALUATION ---")
    print(f"Final Clean Accuracy:  {(final_clean_preds == y_test).mean()*100:.2f}%")
    print(f"Final Tilted Accuracy: {(final_tilt_preds == y_tilt).mean()*100:.2f}%")
    print_confusion_highlights("Clean test", y_test, final_clean_preds)
    print_confusion_highlights("Tilted test", y_tilt, final_tilt_preds)

    W1, b1, W2, b2, W3, b3 = student.export_folded_weights()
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

    print(f"Saved distilled ({h1_dim}->{h2_dim}) weights to {out_path} ({out_path.stat().st_size / (1024*1024):.2f} MB)")

if __name__ == "__main__":
    main()