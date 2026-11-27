"""A small grasp-quality conv net.

Input is a 16×16 jaw-aligned height crop. One 5×5 convolution with stride 4
makes a 3×3×2 feature map, and a linear layer maps those 18 numbers to a
logit. That is small on purpose: training labels are executed picks, and
there are a few hundred of them, not millions.

The geometric antipodal score is not an input. At test time the net only
sees the crop.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

CROP = 16
KERNEL = 5
STRIDE = 4
FILTERS = 2
OUT = (CROP - KERNEL) // STRIDE + 1  # 3


def _sigmoid(z: np.ndarray) -> np.ndarray:
    out = np.empty_like(z, dtype=np.float64)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def bce_with_logits(logit: np.ndarray, y: np.ndarray) -> float:
    """Mean binary cross-entropy, stable for large logits."""
    return float(
        np.mean(np.maximum(logit, 0.0) - logit * y + np.log1p(np.exp(-np.abs(logit))))
    )


class QualityNet:
    def __init__(self, rng: np.random.Generator | None = None):
        rng = np.random.default_rng(0) if rng is None else rng
        scale = np.sqrt(2.0 / KERNEL / KERNEL)
        self.conv_w = rng.normal(0.0, scale, size=(FILTERS, 1, KERNEL, KERNEL)).astype(np.float64)
        self.conv_b = np.zeros(FILTERS, dtype=np.float64)
        self.fc_w = rng.normal(0.0, 0.1, size=(FILTERS * OUT * OUT,)).astype(np.float64)
        self.fc_b = np.zeros((), dtype=np.float64)
        self._cache: dict = {}

    def forward(self, crops: np.ndarray) -> np.ndarray:
        """``crops`` is ``(N, 1, 16, 16)``. Returns logits ``(N,)``."""
        x = np.asarray(crops, dtype=np.float64)
        n = x.shape[0]
        z = np.zeros((n, FILTERS, OUT, OUT), dtype=np.float64)
        for i in range(OUT):
            for j in range(OUT):
                patch = x[:, :, i * STRIDE : i * STRIDE + KERNEL, j * STRIDE : j * STRIDE + KERNEL]
                z[:, :, i, j] = np.einsum("nchw,fchw->nf", patch, self.conv_w) + self.conv_b
        active = z > 0.0
        flat = np.where(active, z, 0.0).reshape(n, -1)
        logit = flat @ self.fc_w + self.fc_b
        self._cache = {"x": x, "z": z, "active": active, "flat": flat}
        return logit

    def backward(self, dlogit: np.ndarray) -> None:
        """Gradient of the sum of logits against ``dlogit`` (already averaged)."""
        cache = self._cache
        flat = cache["flat"]
        dlogit = np.asarray(dlogit, dtype=np.float64)
        self.d_fc_w = flat.T @ dlogit
        self.d_fc_b = float(dlogit.sum())
        dflat = dlogit[:, None] * self.fc_w[None, :]
        dz = (dflat.reshape(cache["z"].shape) * cache["active"]).astype(np.float64)
        dw = np.zeros_like(self.conv_w)
        x = cache["x"]
        for i in range(OUT):
            for j in range(OUT):
                patch = x[:, :, i * STRIDE : i * STRIDE + KERNEL, j * STRIDE : j * STRIDE + KERNEL]
                dw += np.einsum("nf,nchw->fchw", dz[:, :, i, j], patch)
        self.d_conv_w = dw
        self.d_conv_b = dz.sum(axis=(0, 2, 3))

    def predict_proba(self, crops: np.ndarray) -> np.ndarray:
        return _sigmoid(self.forward(crops))

    def state_dict(self) -> dict:
        return {
            "conv_w": self.conv_w.tolist(),
            "conv_b": self.conv_b.tolist(),
            "fc_w": self.fc_w.tolist(),
            "fc_b": float(self.fc_b),
        }

    def load_state_dict(self, state: dict) -> None:
        self.conv_w = np.asarray(state["conv_w"], dtype=np.float64)
        self.conv_b = np.asarray(state["conv_b"], dtype=np.float64)
        self.fc_w = np.asarray(state["fc_w"], dtype=np.float64)
        self.fc_b = np.asarray(state["fc_b"], dtype=np.float64)


def _adam_step(param, grad, moment, velocity, t, lr, beta1=0.9, beta2=0.999, eps=1e-8):
    moment = beta1 * moment + (1.0 - beta1) * grad
    velocity = beta2 * velocity + (1.0 - beta2) * (grad * grad)
    mhat = moment / (1.0 - beta1**t)
    vhat = velocity / (1.0 - beta2**t)
    updated = param - lr * mhat / (np.sqrt(vhat) + eps)
    return updated, moment, velocity


def train_quality_net(
    crops: np.ndarray,
    labels: np.ndarray,
    *,
    epochs: int = 80,
    lr: float = 0.03,
    l2: float = 1e-3,
    seed: int = 0,
    batch_size: int = 32,
) -> tuple[QualityNet, dict]:
    """Fit on executed-pick labels. ``crops`` is ``(N, 16, 16)`` or ``(N, 1, 16, 16)``."""
    x = np.asarray(crops, dtype=np.float64)
    if x.ndim == 3:
        x = x[:, None, :, :]
    y = np.asarray(labels, dtype=np.float64).reshape(-1)
    rng = np.random.default_rng(seed)
    net = QualityNet(rng)
    moments = {
        "conv_w": np.zeros_like(net.conv_w),
        "conv_b": np.zeros_like(net.conv_b),
        "fc_w": np.zeros_like(net.fc_w),
        "fc_b": np.zeros((), dtype=np.float64),
    }
    velocities = {k: np.zeros_like(v) for k, v in moments.items()}
    n = len(y)
    history = []
    t = 0
    idx = np.arange(n)
    for epoch in range(epochs):
        rng.shuffle(idx)
        for start in range(0, n, batch_size):
            batch = idx[start : start + batch_size]
            if batch.size == 0:
                continue
            t += 1
            logit = net.forward(x[batch])
            # d(mean BCE)/d logit
            dlogit = (_sigmoid(logit) - y[batch]) / batch.size
            net.backward(dlogit)
            grads = {
                "conv_w": net.d_conv_w + l2 * net.conv_w,
                "conv_b": net.d_conv_b,
                "fc_w": net.d_fc_w + l2 * net.fc_w,
                "fc_b": np.asarray(net.d_fc_b, dtype=np.float64),
            }
            for name in grads:
                updated, moments[name], velocities[name] = _adam_step(
                    getattr(net, name),
                    grads[name],
                    moments[name],
                    velocities[name],
                    t,
                    lr,
                )
                setattr(net, name, updated)
        history.append(bce_with_logits(net.forward(x), y))
    rate = float(np.clip(y.mean(), 1e-4, 1.0 - 1e-4)) if n else 0.5
    baseline = bce_with_logits(np.full(n, np.log(rate / (1.0 - rate))), y)
    info = {
        "epochs": epochs,
        "lr": lr,
        "l2": l2,
        "seed": seed,
        "n_samples": int(n),
        "positive_rate": float(y.mean()) if n else 0.0,
        "train_nll": history[-1] if history else None,
        "baseline_nll": baseline,
        "history_tail": [round(float(v), 5) for v in history[-5:]],
    }
    return net, info


def save_net(path: Path, net: QualityNet, info: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"architecture": "conv5x5_s4_f2_linear18", "weights": net.state_dict(), "train": info}
    path.write_text(json.dumps(payload))


def load_net(path: Path) -> tuple[QualityNet, dict]:
    payload = json.loads(Path(path).read_text())
    net = QualityNet()
    net.load_state_dict(payload["weights"])
    return net, payload
