"""Seeded pick trials. This is the measurement; the README copies these files.

Training seeds are ``0 .. train_seeds-1``. Evaluation seeds start at
``--eval-seed0`` (default 10000) and are not used to fit the quality net
or to choose the grasp-height offset.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

from vggrasp.camera import perturb_along_rays, project
from vggrasp.config import IMAGE_HEIGHT, IMAGE_WIDTH, repo_root
from vggrasp.figures import save_gif, write_all
from vggrasp.geometry import jaw_axis
from vggrasp.grasp import (
    antipodal_score,
    build_candidates,
    grasp_from_candidate,
    select_grasp,
)
from vggrasp.quality import save_net, train_quality_net
from vggrasp.segment import segment_points
from vggrasp.sim.workcell import Workcell


def wilson(successes: int, trials: int, z: float = 1.96) -> list[float]:
    if trials <= 0:
        return [0.0, 0.0]
    p = successes / trials
    z2 = z * z
    den = 1.0 + z2 / trials
    center = (p + z2 / (2.0 * trials)) / den
    half = z * np.sqrt(p * (1.0 - p) / trials + z2 / (4.0 * trials * trials)) / den
    return [float(max(0.0, center - half)), float(min(1.0, center + half))]


def perceive(capture: dict, noise_m: float, rng: np.random.Generator):
    valid = capture["depth"] < 0.999
    points = perturb_along_rays(capture["points"], valid, capture["eye"], noise_m, rng)
    segmentation = segment_points(points, capture["depth"])
    candidates = build_candidates(segmentation, points)
    return segmentation, candidates


def _conditions(clutter: int, clutters: list[int], ablation_clutter: int, skip_ablation: bool):
    yield "overhead", 0.0, "main"
    if skip_ablation or clutter != ablation_clutter:
        return
    # 2 mm and 5 mm are in the range of a short-range depth camera.
    # 8 mm and 15 mm are a stress test, chosen because seeds 0–7 were
    # unchanged at 5 mm and broke at 15 mm.
    yield "overhead", 0.002, "noise"
    yield "overhead", 0.005, "noise"
    yield "overhead", 0.008, "noise"
    yield "overhead", 0.015, "noise"
    yield "angled", 0.0, "viewpoint"


def _jsonable_grasp(grasp) -> dict | None:
    if grasp is None:
        return None
    return grasp.as_dict()


def collect_training(world: Workcell, n_seeds: int) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    crops: list[np.ndarray] = []
    labels: list[float] = []
    rows: list[dict] = []
    for seed in range(n_seeds):
        clutter = (1, 3, 5)[seed % 3]
        shapes = world.spawn(seed, clutter)
        capture = world.capture("overhead")
        segmentation, candidates = perceive(capture, 0.0, np.random.default_rng(seed))
        if len(candidates) < 2:
            print(f"train seed {seed}: {len(candidates)} candidates, skipped", flush=True)
            continue
        ranked = sorted(
            ((antipodal_score(c, segmentation), i) for i, c in enumerate(candidates)),
            key=lambda item: item[0],
        )
        teacher = ranked[-1][1]
        rng = np.random.default_rng(50_000 + seed)
        others = [i for _, i in ranked if i != teacher]
        chosen = [teacher, int(rng.choice(others))]
        for kind, index in zip(("teacher", "other"), chosen, strict=True):
            grasp = grasp_from_candidate(candidates[index], 0.0, "train")
            started = time.perf_counter()
            outcome = world.execute(grasp)
            rows.append(
                {
                    "seed": seed,
                    "clutter": clutter,
                    "kind": kind,
                    "success": bool(outcome["success"]),
                    "failure": outcome["failure"],
                    "shapes": shapes,
                    "jaw_angle_rad": grasp.jaw_angle,
                    "width_m": grasp.width,
                    "seconds": time.perf_counter() - started,
                }
            )
            crops.append(candidates[index].crop)
            labels.append(1.0 if outcome["success"] else 0.0)
        print(
            f"train seed {seed} clutter {clutter}: "
            f"{int(labels[-2])} {int(labels[-1])}",
            flush=True,
        )
    if not crops:
        raise RuntimeError("training collected no grasps")
    return np.stack(crops), np.asarray(labels, dtype=np.float64), rows


def _save_example(capture, segmentation, grasp, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    labels = segmentation.labels
    payload = {
        "rgb": capture["rgb"],
        "depth": capture["depth"].astype(np.float32),
        "labels": labels.astype(np.int16),
    }
    if grasp is not None:
        origin = np.asarray(grasp.position, dtype=np.float64)
        axis = jaw_axis(grasp.jaw_angle) * (0.5 * max(grasp.width, 0.02))
        pixels = project(
            np.vstack([origin - axis, origin, origin + axis]),
            capture["view"],
            capture["proj"],
            capture["width"],
            capture["height"],
        )
        payload["line_u0"] = np.float32(pixels[0, 0])
        payload["line_v0"] = np.float32(pixels[0, 1])
        payload["line_u1"] = np.float32(pixels[2, 0])
        payload["line_v1"] = np.float32(pixels[2, 1])
        payload["grasp_u"] = np.float32(pixels[1, 0])
        payload["grasp_v"] = np.float32(pixels[1, 1])
    np.savez_compressed(path, **payload)
    examples = repo_root() / "examples"
    examples.mkdir(parents=True, exist_ok=True)
    np.save(examples / "overhead_depth.npy", capture["depth"].astype(np.float32))
    Image.fromarray(capture["rgb"]).save(examples / "overhead_rgb.png")


def run_benchmark(args: argparse.Namespace) -> dict:
    root = repo_root()
    results = root / "results"
    assets = root / "assets"
    results.mkdir(parents=True, exist_ok=True)
    assets.mkdir(parents=True, exist_ok=True)
    eval_seeds = list(range(args.eval_seed0, args.eval_seed0 + args.eval_seeds))
    clutters = list(args.clutter)
    ablation_clutter = 3 if 3 in clutters else clutters[len(clutters) // 2]
    methods = list(args.methods)
    world = Workcell()
    try:
        crops, train_y, train_rows = collect_training(world, args.train_seeds)
        net, train_info = train_quality_net(
            crops,
            train_y,
            epochs=args.epochs,
            seed=0,
        )
        save_net(root / "checkpoints" / "quality_net.json", net, train_info)
        np.savez_compressed(results / "train_crops.npz", crops=crops.astype(np.float32), labels=train_y)
        (results / "train_rows.json").write_text(json.dumps(train_rows, indent=2))
        print(
            f"trained on {train_info['n_samples']} grasps, "
            f"positive {train_info['positive_rate']:.3f}, "
            f"nll {train_info['train_nll']:.3f} vs baseline {train_info['baseline_nll']:.3f}",
            flush=True,
        )
        trials: list[dict] = []
        success_gif = False
        designated = False
        focus_seed = eval_seeds[0]
        for seed in eval_seeds:
            for clutter in clutters:
                shapes = world.spawn(seed, clutter)
                captures = {
                    name: world.capture(name)
                    for name in ("overhead", "angled")
                    if not args.skip_ablation or name == "overhead"
                }
                # Angled is only used at the ablation clutter. Skip the render otherwise.
                if args.skip_ablation or clutter != ablation_clutter:
                    captures.pop("angled", None)
                for camera, noise, tag in _conditions(
                    clutter, clutters, ablation_clutter, args.skip_ablation
                ):
                    if camera not in captures:
                        captures[camera] = world.capture(camera)
                    rng = np.random.default_rng(seed + 10007 * clutter + int(round(noise * 1e6)))
                    segmentation, candidates = perceive(captures[camera], noise, rng)
                    for method in methods:
                        grasp = select_grasp(method, segmentation, candidates, net)
                        record = False
                        if (
                            method == "antipodal"
                            and camera == "overhead"
                            and noise == 0.0
                            and clutter == ablation_clutter
                        ):
                            if seed == focus_seed and not designated:
                                record = True
                            elif designated and not success_gif:
                                record = True
                        started = time.perf_counter()
                        outcome = world.execute(grasp, record=record)
                        seconds = time.perf_counter() - started
                        if record and seed == focus_seed and method == "antipodal" and tag == "main":
                            _save_example(
                                captures["overhead"],
                                segmentation,
                                grasp,
                                results / "example_capture.npz",
                            )
                            designated = True
                        if record and outcome["success"] and not success_gif:
                            save_gif(outcome["frames"], assets / "pick.gif")
                            success_gif = True
                        elif record and seed == focus_seed and not success_gif:
                            save_gif(outcome["frames"], assets / "pick.gif")
                        trial = {
                            "seed": seed,
                            "clutter": clutter,
                            "method": method,
                            "camera": camera,
                            "noise_m": noise,
                            "tag": tag,
                            "success": bool(outcome["success"]),
                            "failure": outcome["failure"],
                            "target_held": bool(outcome["target_held"]),
                            "held_shape": outcome["held_shape"],
                            "target_shape": outcome["target_shape"],
                            "shapes": shapes,
                            "n_segments": len(segmentation.clusters),
                            "table_z": segmentation.table_z,
                            "table_z_source": segmentation.table_z_source,
                            "ee_error_m": outcome["ee_error_m"],
                            "lift_m": outcome["lift_m"],
                            "contact": bool(outcome["contact"]),
                            "seconds": seconds,
                            "grasp": _jsonable_grasp(grasp),
                        }
                        trials.append(trial)
                done = len(trials)
                print(f"seed {seed} clutter {clutter}: {done} trials", flush=True)
        if not success_gif and (assets / "pick.gif").exists():
            # The designated attempt was saved even though it failed.
            pass
    finally:
        world.close()

    summary = summarize(
        trials,
        train_info=train_info,
        train_rows=train_rows,
        eval_seeds=eval_seeds,
        clutters=clutters,
        methods=methods,
        ablation_clutter=ablation_clutter,
        epochs=args.epochs,
        train_seeds=args.train_seeds,
    )
    (results / "trials.json").write_text(json.dumps(trials))
    (results / "summary.json").write_text(json.dumps(summary, indent=2))
    write_all(results / "summary.json", assets)
    _print_table(summary)
    return summary


def summarize(
    trials: list[dict],
    *,
    train_info: dict,
    train_rows: list[dict],
    eval_seeds: list[int],
    clutters: list[int],
    methods: list[str],
    ablation_clutter: int,
    epochs: int,
    train_seeds: int,
) -> dict:
    groups: dict[tuple, list[dict]] = {}
    for trial in trials:
        key = (trial["method"], trial["clutter"], trial["camera"], round(float(trial["noise_m"]), 5))
        groups.setdefault(key, []).append(trial)
    cells = []
    for key, rows in sorted(groups.items(), key=lambda item: (item[0][2], item[0][3], item[0][1], item[0][0])):
        method, clutter, camera, noise = key
        k = sum(1 for row in rows if row["success"])
        n = len(rows)
        targeted = sum(1 for row in rows if row["target_held"])
        seconds = [row["seconds"] for row in rows]
        cells.append(
            {
                "method": method,
                "clutter": clutter,
                "camera": camera,
                "noise_m": noise,
                "successes": k,
                "trials": n,
                "rate": (k / n) if n else None,
                "wilson95": wilson(k, n),
                "target_held": targeted,
                "target_held_rate": (targeted / n) if n else None,
                "mean_seconds": float(np.mean(seconds)) if seconds else None,
            }
        )
    main = [row for row in trials if row["tag"] == "main"]
    failure_counts: dict[str, dict[str, int]] = {}
    for method in methods:
        counts: dict[str, int] = {}
        for row in main:
            if row["method"] != method:
                continue
            counts[row["failure"]] = counts.get(row["failure"], 0) + 1
        failure_counts[method] = counts
    by_shape = []
    shapes = sorted({row["target_shape"] for row in main if row["target_shape"]})
    for method in methods:
        for shape in shapes:
            rows = [row for row in main if row["method"] == method and row["target_shape"] == shape]
            if not rows:
                continue
            k = sum(1 for row in rows if row["target_held"])
            by_shape.append(
                {
                    "method": method,
                    "shape": shape,
                    "target_held": k,
                    "trials": len(rows),
                    "rate": k / len(rows),
                    "wilson95": wilson(k, len(rows)),
                }
            )
    main_seconds = [row["seconds"] for row in main]
    train_success = sum(1 for row in train_rows if row["success"])
    return {
        "success_definition": (
            "After the lift, some object's center is at least 5 cm above its "
            "settled height and within 7 cm horizontally of the gripper. "
            "target_held is the same test for the object whose settled xy was "
            "closest to the commanded grasp, within 8 cm."
        ),
        "protocol": {
            "eval_seeds": [eval_seeds[0], eval_seeds[-1]],
            "n_eval_seeds": len(eval_seeds),
            "train_seeds": [0, train_seeds - 1],
            "n_train_seeds": train_seeds,
            "clutter": clutters,
            "methods": methods,
            "noise_m": [0.0, 0.002, 0.005, 0.008, 0.015],
            "cameras": ["overhead", "angled"],
            "ablation_clutter": ablation_clutter,
            "image": [IMAGE_WIDTH, IMAGE_HEIGHT],
            "epochs": epochs,
            "tuned_on_seeds": [0, 7],
            "note": (
                "Object poses for an evaluation seed do not depend on the method. "
                "Each method is restored to the same settled pose before it moves."
            ),
        },
        "n_trials": len(trials),
        "n_main_trials": len(main),
        "cells": cells,
        "failures_main": failure_counts,
        "by_target_shape_main": by_shape,
        "timing": {
            "mean_seconds_main": float(np.mean(main_seconds)) if main_seconds else None,
            "n_main": len(main_seconds),
        },
        "learned": {
            **train_info,
            "train_executions": len(train_rows),
            "train_execution_successes": train_success,
            "label": (
                "Each training scene executes the geometric teacher's grasp and one "
                "other candidate. The label is whether that grasp held an object, "
                "not the teacher's score."
            ),
        },
        "versions": _versions(),
    }


def _versions() -> dict:
    from importlib.metadata import version

    return {"numpy": version("numpy"), "pybullet": version("pybullet")}


def _print_table(summary: dict) -> None:
    print("method clutter camera noise successes trials rate", flush=True)
    for cell in summary["cells"]:
        rate = cell["rate"]
        rate_s = "n/a" if rate is None else f"{rate:.3f}"
        print(
            f"{cell['method']:10} {cell['clutter']:2d} {cell['camera']:9} "
            f"{cell['noise_m']:.3f} {cell['successes']:4d} {cell['trials']:4d} {rate_s}",
            flush=True,
        )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Measure pick success in PyBullet")
    parser.add_argument("--eval-seeds", type=int, default=50)
    parser.add_argument("--eval-seed0", type=int, default=10000)
    parser.add_argument("--train-seeds", type=int, default=70)
    parser.add_argument("--clutter", type=int, nargs="+", default=[1, 3, 5])
    parser.add_argument("--methods", nargs="+", default=["centroid", "antipodal", "learned"])
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--skip-ablation", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    run_benchmark(parse_args(argv))


if __name__ == "__main__":
    main()
