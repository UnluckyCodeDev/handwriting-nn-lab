import json
from pathlib import Path
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split


def relu(z):
    return np.maximum(0.0, z)


def softmax(logits):
    # Subtract row max for numerical stability so exp() doesn't overflow
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp_vals = np.exp(shifted)
    return exp_vals / np.sum(exp_vals, axis=1, keepdims=True)


def cross_entropy_loss(probs, y_one_hot):
    eps = 1e-12
    clipped = np.clip(probs, eps, 1.0 - eps)
    return -np.mean(np.sum(y_one_hot * np.log(clipped), axis=1))


def main():
    # 1. Load 8x8 digits dataset (values originally in 0..16)
    X, y = load_digits(return_X_y=True)
    X = X / 16.0  # Normalize to [0.0, 1.0]

    num_classes = 10
    y_one_hot = np.eye(num_classes)[y]

    X_train, X_test, y_train, y_test, y_train_oh, y_test_oh = train_test_split(
        X, y, y_one_hot, test_size=0.2, random_state=42, stratify=y
    )

    # 2. Initialize weights (He-style scaling for ReLU hidden layer)
    rng = np.random.default_rng(42)
    input_dim = X_train.shape[1]  # 64 (8x8)
    hidden_dim = 32

    W1 = rng.standard_normal((input_dim, hidden_dim)) * np.sqrt(2.0 / input_dim)
    b1 = np.zeros((1, hidden_dim))

    W2 = rng.standard_normal((hidden_dim, num_classes)) * np.sqrt(1.0 / hidden_dim)
    b2 = np.zeros((1, num_classes))

    # 3. Train with mini-batch gradient descent
    epochs = 250
    batch_size = 64
    learning_rate = 0.15
    n_samples = X_train.shape[0]

    for epoch in range(1, epochs + 1):
        indices = rng.permutation(n_samples)
        X_shuf = X_train[indices]
        y_shuf_oh = y_train_oh[indices]

        for start in range(0, n_samples, batch_size):
            end = start + batch_size
            xb = X_shuf[start:end]
            yb = y_shuf_oh[start:end]
            m = xb.shape[0]

            # Forward pass
            z1 = xb @ W1 + b1
            a1 = relu(z1)
            logits = a1 @ W2 + b2
            probs = softmax(logits)

            # Backpropagation (softmax + cross-entropy combined gradient)
            d_logits = (probs - yb) / m
            dW2 = a1.T @ d_logits
            db2 = np.sum(d_logits, axis=0, keepdims=True)

            d_a1 = d_logits @ W2.T
            d_z1 = d_a1 * (z1 > 0).astype(np.float64)
            dW1 = xb.T @ d_z1
            db1 = np.sum(d_z1, axis=0, keepdims=True)

            # Parameter update
            W2 -= learning_rate * dW2
            b2 -= learning_rate * db2
            W1 -= learning_rate * dW1
            b1 -= learning_rate * db1

        if epoch % 50 == 0 or epoch == 1:
            train_probs = softmax(relu(X_train @ W1 + b1) @ W2 + b2)
            test_probs = softmax(relu(X_test @ W1 + b1) @ W2 + b2)
            train_loss = cross_entropy_loss(train_probs, y_train_oh)
            test_acc = np.mean(np.argmax(test_probs, axis=1) == y_test)
            print(
                f"Epoch {epoch:3d}/{epochs} | "
                f"Train Loss: {train_loss:.4f} | "
                f"Test Acc: {test_acc * 100:.2f}%"
            )

    # 4. Export weights, biases, and a couple of sample test digits to model/weights.json
    out_dir = Path("model")
    out_dir.mkdir(exist_ok=True)

    sample_indices = [0, 1, 2, 3, 4]
    samples = [
        {
            "label": int(y_test[idx]),
            "pixels": [round(float(v), 4) for v in X_test[idx]],
        }
        for idx in sample_indices
    ]

    payload = {
        "architecture": {
            "input": input_dim,
            "hidden": hidden_dim,
            "output": num_classes,
            "activation": "relu",
            "output_activation": "softmax",
        },
        "labels": [str(i) for i in range(num_classes)],
        "W1": [[round(float(v), 6) for v in row] for row in W1],
        "b1": [round(float(v), 6) for v in b1[0]],
        "W2": [[round(float(v), 6) for v in row] for row in W2],
        "b2": [round(float(v), 6) for v in b2[0]],
        "samples": samples,
    }

    out_path = out_dir / "weights.json"
    out_path.write_text(json.dumps(payload), encoding="utf-8")
    print(f"Saved trained weights to {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
    