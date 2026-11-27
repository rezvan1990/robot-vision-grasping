"""Charts and the architecture drawing. Matplotlib only, no simulator."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from PIL import Image

from vggrasp.config import repo_root


def _cell_map(summary: dict) -> dict:
    cells = {}
    for cell in summary["cells"]:
        key = (cell["method"], cell["clutter"], cell["camera"], round(cell["noise_m"], 5))
        cells[key] = cell
    return cells


def plot_success_rates(summary: dict, path: Path) -> None:
    cells = _cell_map(summary)
    methods = summary["protocol"]["methods"]
    clutters = summary["protocol"]["clutter"]
    x = np.arange(len(clutters))
    width = 0.8 / max(len(methods), 1)
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    colors = ["#4c78a8", "#f58518", "#54a24b", "#b279a2"]
    for i, method in enumerate(methods):
        rates, lows, highs = [], [], []
        for clutter in clutters:
            cell = cells.get((method, clutter, "overhead", 0.0))
            if cell is None or cell["trials"] == 0:
                rates.append(0.0)
                lows.append(0.0)
                highs.append(0.0)
                continue
            rate = cell["successes"] / cell["trials"]
            lo, hi = cell["wilson95"]
            rates.append(rate)
            lows.append(rate - lo)
            highs.append(hi - rate)
        ax.bar(
            x + (i - (len(methods) - 1) / 2) * width,
            rates,
            width=width * 0.92,
            label=method,
            color=colors[i % len(colors)],
            yerr=np.vstack([lows, highs]),
            capsize=3,
            ecolor="#333333",
        )
    ax.set_xticks(x)
    ax.set_xticklabels([str(c) for c in clutters])
    ax.set_ylim(0, 1)
    ax.set_xlabel("Objects on the table")
    ax.set_ylabel("Pick success")
    ax.set_title("Held-object rate, overhead camera, no depth noise")
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.18))
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.22)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_ablations(summary: dict, path: Path) -> None:
    cells = _cell_map(summary)
    methods = summary["protocol"]["methods"]
    focus = summary["protocol"].get("ablation_clutter", 3)
    noises = summary["protocol"].get("noise_m", [0.0, 0.002, 0.005])
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.0), sharey=True)
    colors = ["#4c78a8", "#f58518", "#54a24b", "#b279a2"]
    x = np.arange(len(noises))
    width = 0.8 / max(len(methods), 1)
    for i, method in enumerate(methods):
        rates = []
        for noise in noises:
            cell = cells.get((method, focus, "overhead", round(float(noise), 5)))
            rates.append(0.0 if cell is None or cell["trials"] == 0 else cell["successes"] / cell["trials"])
        axes[0].bar(
            x + (i - (len(methods) - 1) / 2) * width,
            rates,
            width=width * 0.92,
            color=colors[i % len(colors)],
            label=method,
        )
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([f"{n * 1000:.0f} mm" if n else "0" for n in noises])
    axes[0].set_title(f"Depth noise, {focus} objects")
    axes[0].set_ylabel("Pick success")
    axes[0].set_ylim(0, 1)
    cameras = ["overhead", "angled"]
    x2 = np.arange(len(cameras))
    for i, method in enumerate(methods):
        rates = []
        for camera in cameras:
            cell = cells.get((method, focus, camera, 0.0))
            rates.append(0.0 if cell is None or cell["trials"] == 0 else cell["successes"] / cell["trials"])
        axes[1].bar(
            x2 + (i - (len(methods) - 1) / 2) * width,
            rates,
            width=width * 0.92,
            color=colors[i % len(colors)],
            label=method,
        )
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(cameras)
    axes[1].set_title(f"Camera, {focus} objects")
    axes[1].legend(frameon=False, loc="center left", bbox_to_anchor=(1.02, 0.5))
    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.subplots_adjust(right=0.84)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_perception(example_npz: Path, path: Path) -> None:
    if not example_npz.exists():
        return
    data = np.load(example_npz, allow_pickle=False)
    rgb = data["rgb"]
    depth = data["depth"]
    labels = data["labels"]
    fig, axes = plt.subplots(1, 4, figsize=(10.5, 3.1))
    axes[0].imshow(rgb)
    axes[0].set_title("RGB")
    valid = depth < 0.999
    shown = np.array(depth, copy=True)
    if np.any(valid):
        lo, hi = np.percentile(depth[valid], [2, 98])
        shown = np.clip((depth - lo) / max(hi - lo, 1e-6), 0, 1)
    axes[1].imshow(shown, cmap="viridis")
    axes[1].set_title("Depth buffer")
    axes[2].imshow(labels, cmap="tab20", interpolation="nearest")
    axes[2].set_title("Segments")
    axes[3].imshow(rgb)
    if "grasp_u" in data.files:
        u0, v0 = float(data["line_u0"]), float(data["line_v0"])
        u1, v1 = float(data["line_u1"]), float(data["line_v1"])
        axes[3].plot([u0, u1], [v0, v1], color="#ffe14a", linewidth=2)
        axes[3].scatter([float(data["grasp_u"])], [float(data["grasp_v"])], c="#ffe14a", s=18)
    axes[3].set_title("Antipodal jaw")
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def draw_architecture(path: Path) -> None:
    fig, ax = plt.subplots(figsize=(11.2, 4.6))
    ax.set_xlim(0, 112)
    ax.set_ylim(0, 46)
    ax.axis("off")
    boxes = [
        (2, 28, 16, 10, "RGB-D camera\nPyBullet"),
        (22, 28, 16, 10, "Depth\nsegmentation"),
        (42, 34, 18, 8, "Centroid\ntop-down"),
        (42, 22, 18, 8, "Antipodal\nscore"),
        (42, 10, 18, 8, "Quality net\n(executed labels)"),
        (66, 22, 16, 10, "Panda IK\nand lift"),
        (86, 30, 22, 8, "Seeded success\nresults/*.json"),
        (86, 16, 22, 8, "FastAPI /predict\n+ Gradio"),
        (86, 2, 22, 8, "Dashboard and\ncost calculator"),
    ]
    for x, y, w, h, text in boxes:
        patch = FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.3,rounding_size=0.8",
            linewidth=1.0,
            edgecolor="#1f2933",
            facecolor="#f4f7fb",
        )
        ax.add_patch(patch)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8.5, color="#102a43")
    arrows = [
        ((18, 33), (22, 33)),
        ((38, 33), (42, 38)),
        ((38, 33), (42, 26)),
        ((38, 33), (42, 14)),
        ((60, 38), (66, 30)),
        ((60, 26), (66, 27)),
        ((60, 14), (66, 24)),
        ((82, 30), (86, 34)),
        ((82, 25), (86, 20)),
        ((82, 22), (86, 8)),
    ]
    for start, end in arrows:
        ax.add_patch(
            FancyArrowPatch(
                start,
                end,
                arrowstyle="-|>",
                mutation_scale=10,
                linewidth=1.0,
                color="#334e68",
            )
        )
    ax.text(
        56,
        44,
        "The cost calculator multiplies measured rates by assumed wages. It is not a measurement.",
        ha="center",
        va="center",
        fontsize=8,
        color="#627d98",
    )
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def save_gif(frames: list[np.ndarray], path: Path, duration_ms: int = 90) -> None:
    if not frames:
        return
    images = [Image.fromarray(np.asarray(frame, dtype=np.uint8)) for frame in frames]
    path.parent.mkdir(parents=True, exist_ok=True)
    images[0].save(
        path,
        save_all=True,
        append_images=images[1:],
        duration=duration_ms,
        loop=0,
        optimize=True,
    )


def write_all(summary_path: Path, assets: Path) -> None:
    summary = json.loads(Path(summary_path).read_text())
    plot_success_rates(summary, assets / "success_rates.png")
    plot_ablations(summary, assets / "ablations.png")
    plot_perception(repo_root() / "results" / "example_capture.npz", assets / "perception.png")
    draw_architecture(assets / "architecture.png")
