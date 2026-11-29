import json
from pathlib import Path
import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split


def relu(z):
    return np.maximum(0.0, z)


def softmax(logits):
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp_vals = np.exp(shifted)
    return exp_vals / np.sum(exp_vals, axis=1, keepdims=True)


def cross_entropy_loss(probs, y_one_hot):
    eps = 1e-12
    clipped = np.clip(probs, eps, 1.0 - eps)
    return -np.mean(np.sum(y_one_hot * np.log(clipped), axis=1))


def downsample_28_to_16(images_28):
    """
    Bilinear-like area resize from (N, 28, 28) to (N, 16, 16) using pure NumPy.
    """
    n = images_28.shape[0]
    src_coords = np.linspace(0, 27, 16)
    x0 = np.floor(src_coords).astype(int)
    x1 = np.minimum(x0 + 1, 27)
    wx = src_coords - x0

    # Interpolate rows then columns
    row_interp = (
        images_28[:, x0, :] * (1.0 - wx)[None, :, None]
        + images_28[:, x1, :] * wx[None, :, None]
    )
    out = (
        row_interp[:, :, x0] * (1.0 - wx)[None, None, :]
        + row_interp[:, :, x1] * wx[None, None, :]
    )
    return out.reshape(n, 256)


def augment_shift(X_flat, rng):
    """
    Randomly shift 16x16 images by -1, 0, or +1 pixel in x and y so the model
    handles slightly off-center freehand drawings.
    """
    n = X_flat.shape[0]
    imgs = X_flat.reshape(n, 16, 16)
    shifted = np.zeros_like(imgs)
    dx = rng.integers(-1, 2, size=n)
    dy = rng.integers(-1, 2, size=n)

    for i in range(n):
        sx, sy = int(dx[i]), int(dy[i])
        src_x0 = max(0, -sx)
        src_x1 = min(16, 16 - sx)
        dst_x0 = max(0, sx)
        dst_x1 = min(16, 16 + sx)

        src_y0 = max(0, -sy)
        src_y1 = min(16, 16 - sy)
        dst_y0 = max(0, sy)
        dst_y1 = min(16, 16 + sy)

        shifted[i, dst_y0:dst_y1, dst_x0:dst_x1] = imgs[i, src_y0:src_y1, src_x0:src_x1]

    return shifted.reshape(n, 256)


def main():
    print("Fetching MNIST (70,000 handwritten digits)...")
    mnist = fetch_openml("mnist_784", version=1, as_frame=False, parser="liac-arff")
    X_28 = (mnist.data.astype(np.float32) / 255.0).reshape(-1, 28, 28)
    y = mnist.target.astype(int)

    print("Downsampling 28x28 -> 16x16...")
    X = downsample_28_to_16(X_28)

    # Normalize peak contrast per sample to [0, 1] so faint strokes match bold ones
    max_vals = np.max(X, axis=1, keepdims=True)
    X = np.where(max_vals > 0, X / max_vals, 0.0)

    num_classes = 10
    y_one_hot = np.eye(num_classes, dtype=np.float32)[y]

    X_train, X_test, y_train, y_test, y_train_oh, y_test_oh = train_test_split(
        X, y, y_one_hot, test_size=10000, random_state=42, stratify=y
    )

    rng = np.random.default_rng(42)
    input_dim = 256  # 16x16
    h1_dim = 64
    h2_dim = 32

    W1 = (rng.standard_normal((input_dim, h1_dim)) * np.sqrt(2.0 / input_dim)).astype(np.float32)
    b1 = np.zeros((1, h1_dim), dtype=np.float32)

    W2 = (rng.standard_normal((h1_dim, h2_dim)) * np.sqrt(2.0 / h1_dim)).astype(np.float32)
    b2 = np.zeros((1, h2_dim), dtype=np.float32)

    W3 = (rng.standard_normal((h2_dim, num_classes)) * np.sqrt(1.0 / h2_dim)).astype(np.float32)
    b3 = np.zeros((1, num_classes), dtype=np.float32)

    epochs = 25
    batch_size = 128
    learning_rate = 0.08
    n_samples = X_train.shape[0]

    for epoch in range(1, epochs + 1):
        indices = rng.permutation(n_samples)
        X_shuf = augment_shift(X_train[indices], rng)
        y_shuf_oh = y_train_oh[indices]

        for start in range(0, n_samples, batch_size):
            end = start + batch_size
            xb = X_shuf[start:end]
            yb = y_shuf_oh[start:end]
            m = xb.shape[0]

            # Forward pass
            z1 = xb @ W1 + b1
            a1 = relu(z1)
            z2 = a1 @ W2 + b2
            a2 = relu(z2)
            logits = a2 @ W3 + b3
            probs = softmax(logits)

            # Backpropagation
            d_logits = (probs - yb) / m
            dW3 = a2.T @ d_logits
            db3 = np.sum(d_logits, axis=0, keepdims=True)

            d_a2 = d_logits @ W3.T
            d_z2 = d_a2 * (z2 > 0)
            dW2 = a1.T @ d_z2
            db2 = np.sum(d_z2, axis=0, keepdims=True)

            d_a1 = d_z2 @ W2.T
            d_z1 = d_a1 * (z1 > 0)
            dW1 = xb.T @ d_z1
            db1 = np.sum(d_z1, axis=0, keepdims=True)

            W3 -= learning_rate * dW3
            b3 -= learning_rate * db3
            W2 -= learning_rate * dW2
            b2 -= learning_rate * db2
            W1 -= learning_rate * dW1
            b1 -= learning_rate * db1

        if epoch % 5 == 0 or epoch == 1:
            test_a1 = relu(X_test @ W1 + b1)
            test_a2 = relu(test_a1 @ W2 + b2)
            test_probs = softmax(test_a2 @ W3 + b3)
            test_acc = np.mean(np.argmax(test_probs, axis=1) == y_test)
            print(f"Epoch {epoch:2d}/{epochs} | Test Acc: {test_acc * 100:.2f}%")

    out_dir = Path("model")
    out_dir.mkdir(exist_ok=True)

    payload = {
        "architecture": {
            "grid_size": 16,
            "input": input_dim,
            "hidden1": h1_dim,
            "hidden2": h2_dim,
            "output": num_classes,
            "activation": "relu",
            "output_activation": "softmax",
        },
        "labels": [str(i) for i in range(num_classes)],
        "W1": [[round(float(v), 5) for v in row] for row in W1],
        "b1": [round(float(v), 5) for v in b1[0]],
        "W2": [[round(float(v), 5) for v in row] for row in W2],
        "b2": [round(float(v), 5) for v in b2[0]],
        "W3": [[round(float(v), 5) for v in row] for row in W3],
        "b3": [round(float(v), 5) for v in b3[0]],
    }

    out_path = out_dir / "weights.json"
    out_path.write_text(json.dumps(payload), encoding="utf-8")
    print(f"Saved upgraded model to {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()