import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets


LABELS_62 = (
    [str(i) for i in range(10)]
    + [chr(ord("A") + i) for i in range(26)]
    + [chr(ord("a") + i) for i in range(26)]
)


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def format_duration(seconds: float) -> str:
    total_minutes = int(round(seconds / 60.0))
    days, rem_minutes = divmod(total_minutes, 24 * 60)
    hours, minutes = divmod(rem_minutes, 60)

    parts = []
    if days > 0:
        parts.append(f"{days}d")
    if hours > 0 or days > 0:
        parts.append(f"{hours}hr")
    parts.append(f"{minutes}min")
    return " ".join(parts)


def preprocess_like_canvas_16x16(pil_gray_28: Image.Image) -> np.ndarray:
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
    arr = np.asarray(img_white_bg, dtype=np.float32)
    h, w = arr.shape
    grid_dx = np.array([[rng.uniform(-1.8, 1.8) for _ in range(4)] for _ in range(4)], dtype=np.float32)
    grid_dy = np.array([[rng.uniform(-1.8, 1.8) for _ in range(4)] for _ in range(4)], dtype=np.float32)

    dx = np.asarray(Image.fromarray(grid_dx).resize((w, h), Image.Resampling.BICUBIC))
    dy = np.asarray(Image.fromarray(grid_dy).resize((w, h), Image.Resampling.BICUBIC))

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    src_x = np.clip(np.round(xx + dx).astype(np.int32), 0, w - 1)
    src_y = np.clip(np.round(yy + dy).astype(np.int32), 0, h - 1)

    warped = arr[src_y, src_x]
    return Image.fromarray(warped.astype(np.uint8), mode="L")


def augment_pil_char(img_white_bg: Image.Image, rng: random.Random) -> Image.Image:
    out = img_white_bg.copy()
    if rng.random() < 0.55:
        out = elastic_warp_28(out, rng)

    angle = rng.uniform(-14.0, 14.0)
    shift_x = rng.uniform(-2.0, 2.0)
    shift_y = rng.uniform(-2.0, 2.0)
    scale_x = rng.uniform(0.86, 1.14)
    scale_y = rng.uniform(0.86, 1.14)
    shear = rng.uniform(-0.10, 0.10)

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

    style = rng.choice(["bold", "medium", "thin", "soft_bold", "clean"])
    if style == "bold":
        out = out.filter(ImageFilter.MinFilter(size=3))
    elif style == "soft_bold":
        out = out.filter(ImageFilter.MinFilter(size=3))
        out = out.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.25, 0.5)))
    elif style == "thin":
        out = out.filter(ImageFilter.MaxFilter(size=3))
    elif style == "medium":
        out = out.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.25, 0.55)))

    return out


def fix_emnist_orientation(pil_img: Image.Image) -> Image.Image:
    arr = np.asarray(pil_img, dtype=np.uint8).T
    return Image.fromarray(arr, mode="L")


def emnist_byclass_to_62_idx(raw_label: int) -> int | None:
    """
    EMNIST ByClass maps:
      0..9   -> '0'..'9' (0..9)
      10..35 -> 'A'..'Z' (10..35)
      36..61 -> 'a'..'z' (36..61)
    """
    lbl = int(raw_label)
    if 0 <= lbl < 62:
        return lbl
    return None


def build_full62_dataset(
    max_per_class_train: int = 2400,
    copies_per_sample: int = 2,
    max_per_class_test: int = 400,
    seed: int = 42,
):
    rng = random.Random(seed)
    data_dir = Path("./data")
    print("Loading MNIST (0-9) and EMNIST ByClass (0-9, A-Z, a-z)...")

    mnist_train = datasets.MNIST(root=data_dir, train=True, download=True)
    mnist_test = datasets.MNIST(root=data_dir, train=False, download=True)

    byclass_train = datasets.EMNIST(root=data_dir, split="byclass", train=True, download=True)
    byclass_test = datasets.EMNIST(root=data_dir, split="byclass", train=False, download=True)

    train_pools: list[list[Image.Image]] = [[] for _ in range(62)]
    test_pools: list[list[Image.Image]] = [[] for _ in range(62)]

    for img, lbl in mnist_train:
        white_bg = Image.fromarray(255 - np.asarray(img, dtype=np.uint8), mode="L")
        train_pools[int(lbl)].append(white_bg)

    for img, lbl in byclass_train:
        cls_idx = emnist_byclass_to_62_idx(lbl)
        if cls_idx is not None:
            upright = fix_emnist_orientation(img)
            white_bg = Image.fromarray(255 - np.asarray(upright, dtype=np.uint8), mode="L")
            train_pools[cls_idx].append(white_bg)

    for img, lbl in mnist_test:
        white_bg = Image.fromarray(255 - np.asarray(img, dtype=np.uint8), mode="L")
        test_pools[int(lbl)].append(white_bg)

    for img, lbl in byclass_test:
        cls_idx = emnist_byclass_to_62_idx(lbl)
        if cls_idx is not None:
            upright = fix_emnist_orientation(img)
            white_bg = Image.fromarray(255 - np.asarray(upright, dtype=np.uint8), mode="L")
            test_pools[cls_idx].append(white_bg)

    X_train_list, y_train_list = [], []
    print(f"Building balanced 62-class train set (up to {max_per_class_train} x {copies_per_sample + 1} per class)...")
    for cls_idx in range(62):
        pool = train_pools[cls_idx]
        rng.shuffle(pool)
        for white_bg in pool[:max_per_class_train]:
            X_train_list.append(preprocess_like_canvas_16x16(white_bg))
            y_train_list.append(cls_idx)
            for _ in range(copies_per_sample):
                aug = augment_pil_char(white_bg, rng)
                X_train_list.append(preprocess_like_canvas_16x16(aug))
                y_train_list.append(cls_idx)

    X_test_list, y_test_list = [], []
    X_tilt_list, y_tilt_list = [], []
    print(f"Building 62-class clean and tilted eval sets (up to {max_per_class_test}/class)...")
    for cls_idx in range(62):
        pool = test_pools[cls_idx]
        rng.shuffle(pool)
        for white_bg in pool[:max_per_class_test]:
            X_test_list.append(preprocess_like_canvas_16x16(white_bg))
            y_test_list.append(cls_idx)
            X_tilt_list.append(preprocess_like_canvas_16x16(augment_pil_char(white_bg, rng)))
            y_tilt_list.append(cls_idx)

    return (
        np.stack(X_train_list),
        np.array(y_train_list, dtype=np.int64),
        np.stack(X_test_list),
        np.array(y_test_list, dtype=np.int64),
        np.stack(X_tilt_list),
        np.array(y_tilt_list, dtype=np.int64),
    )


class SEBlock(nn.Module):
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


class SpatialCNNTeacher62(nn.Module):
    def __init__(self, num_classes: int = 62):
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
            nn.Linear(256 * 4 * 4, 384),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(384, num_classes),
        )

    def forward(self, x_flat: torch.Tensor) -> torch.Tensor:
        x = x_flat.view(-1, 1, 16, 16)
        x = self.pool1(self.block1(x))
        x = self.pool2(self.block2(x))
        x = self.block3(x)
        return self.head(x)


class DistilledFull62MLP(nn.Module):
    def __init__(self, h1_dim: int = 1024, h2_dim: int = 512, num_classes: int = 62, dropout_p: float = 0.20):
        super().__init__()
        self.fc1 = nn.Linear(256, h1_dim)
        self.bn1 = nn.BatchNorm1d(h1_dim)
        self.drop1 = nn.Dropout(dropout_p)

        self.fc2 = nn.Linear(h1_dim, h2_dim)
        self.bn2 = nn.BatchNorm1d(h2_dim)
        self.drop2 = nn.Dropout(dropout_p)

        self.fc3 = nn.Linear(h2_dim, num_classes)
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


def main():
    parser = argparse.ArgumentParser(description="Train 62-class (0-9, A-Z, a-z) distilled MLP.")
    parser.add_argument("--fast", action="store_true", help="Smaller sample/epoch budget for faster iteration.")
    args = parser.parse_args()

    train_start = time.perf_counter()
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device} | mode={'fast' if args.fast else 'full'}")

    max_train = 600 if args.fast else 2400
    copies = 1 if args.fast else 2
    max_test = 150 if args.fast else 400
    t_epochs = 6 if args.fast else 18
    s_epochs = 10 if args.fast else 32

    X_train, y_train, X_test, y_test, X_tilt, y_tilt = build_full62_dataset(
        max_per_class_train=max_train,
        copies_per_sample=copies,
        max_per_class_test=max_test,
        seed=42,
    )
    print(f"Train samples: {len(X_train)} | Clean test: {len(X_test)} | Tilted test: {len(X_tilt)}")

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train)),
        batch_size=512,
        shuffle=True,
        pin_memory=torch.cuda.is_available(),
    )

    teacher = SpatialCNNTeacher62(num_classes=62).to(device)
    print("\n--- PHASE 1: Training 62-Class Spatial CNN Teacher ---")
    t_opt = torch.optim.AdamW(teacher.parameters(), lr=2e-3, weight_decay=1e-4)
    t_sched = torch.optim.lr_scheduler.OneCycleLR(
        t_opt, max_lr=2e-3, steps_per_epoch=len(train_loader), epochs=t_epochs
    )
    ce_teacher = nn.CrossEntropyLoss(label_smoothing=0.05)

    best_t_score = -1.0
    best_t_state = None
    for epoch in range(1, t_epochs + 1):
        teacher.train()
        total_loss = 0.0
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            t_opt.zero_grad()
            loss = ce_teacher(teacher(bx), by)
            loss.backward()
            t_opt.step()
            t_sched.step()
            total_loss += float(loss.item()) * len(bx)

        clean_acc = float((get_preds(teacher, X_test, device) == y_test).mean())
        tilt_acc = float((get_preds(teacher, X_tilt, device) == y_tilt).mean())
        score = 0.45 * clean_acc + 0.55 * tilt_acc
        if score > best_t_score:
            best_t_score = score
            best_t_state = {k: v.detach().cpu().clone() for k, v in teacher.state_dict().items()}
        print(
            f"[Teacher62] Epoch {epoch:02d}/{t_epochs:02d} | loss={total_loss/len(X_train):.4f} | "
            f"clean={clean_acc*100:.2f}% | tilt={tilt_acc*100:.2f}%"
        )

    assert best_t_state is not None
    teacher.load_state_dict(best_t_state)
    teacher.eval()

    student = DistilledFull62MLP(h1_dim=1024, h2_dim=512, num_classes=62, dropout_p=0.20).to(device)
    print("\n--- PHASE 2: Distilling into 1024->512->62 Student ---")
    s_opt = torch.optim.AdamW(student.parameters(), lr=2.5e-3, weight_decay=1e-4)
    s_sched = torch.optim.lr_scheduler.OneCycleLR(
        s_opt, max_lr=2.5e-3, steps_per_epoch=len(train_loader), epochs=s_epochs
    )
    ce_student = nn.CrossEntropyLoss(label_smoothing=0.03)
    kl_loss_fn = nn.KLDivLoss(reduction="batchmean")
    temp = 3.5
    alpha = 0.70

    best_s_score = -1.0
    best_s_state = None
    for epoch in range(1, s_epochs + 1):
        student.train()
        total_loss = 0.0
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            s_opt.zero_grad()
            with torch.no_grad():
                t_logits = teacher(bx)
            s_logits = student(bx)
            distill = kl_loss_fn(
                F.log_softmax(s_logits / temp, dim=1),
                F.softmax(t_logits / temp, dim=1),
            ) * (temp ** 2)
            hard = ce_student(s_logits, by)
            loss = alpha * distill + (1.0 - alpha) * hard
            loss.backward()
            s_opt.step()
            s_sched.step()
            total_loss += float(loss.item()) * len(bx)

        clean_acc = float((get_preds(student, X_test, device) == y_test).mean())
        tilt_acc = float((get_preds(student, X_tilt, device) == y_tilt).mean())
        score = 0.45 * clean_acc + 0.55 * tilt_acc
        if score > best_s_score:
            best_s_score = score
            best_s_state = {k: v.detach().cpu().clone() for k, v in student.state_dict().items()}
        print(
            f"[Student62] Epoch {epoch:02d}/{s_epochs:02d} | loss={total_loss/len(X_train):.4f} | "
            f"clean={clean_acc*100:.2f}% | tilt={tilt_acc*100:.2f}%"
        )

    assert best_s_state is not None
    student.load_state_dict(best_s_state)

    final_clean = get_preds(student, X_test, device)
    final_tilt = get_preds(student, X_tilt, device)
    d_mask = y_test < 10
    u_mask = (y_test >= 10) & (y_test < 36)
    l_mask = y_test >= 36

    print("\n--- FINAL 62-CLASS EVALUATION ---")
    print(f"Overall Clean Accuracy:   {(final_clean == y_test).mean()*100:.2f}%")
    print(f"  - Digits (0-9) Clean:   {(final_clean[d_mask] == y_test[d_mask]).mean()*100:.2f}%")
    print(f"  - Upper (A-Z) Clean:    {(final_clean[u_mask] == y_test[u_mask]).mean()*100:.2f}%")
    print(f"  - Lower (a-z) Clean:    {(final_clean[l_mask] == y_test[l_mask]).mean()*100:.2f}%")
    print(f"Overall Tilted Accuracy:  {(final_tilt == y_tilt).mean()*100:.2f}%")
    print(f"Training duration: {format_duration(time.perf_counter() - train_start)}")

    W1, b1, W2, b2, W3, b3 = student.export_folded_weights()
    out_path = Path("./model/full62_weights.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "labels": LABELS_62,
        "W1": W1,
        "b1": b1,
        "W2": W2,
        "b2": b2,
        "W3": W3,
        "b3": b3,
    }
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f)

    print(f"Saved 62-class weights to {out_path} ({out_path.stat().st_size / (1024*1024):.2f} MB)")


if __name__ == "__main__":
    main()