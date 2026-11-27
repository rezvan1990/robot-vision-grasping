"""One seeded pick, for ``make demo``.

Does not write ``results/``. The GIF goes to ``assets/demo_pick.gif`` so it
does not replace the benchmark GIF.
"""

from __future__ import annotations

import numpy as np

from vggrasp.benchmark import perceive
from vggrasp.config import repo_root
from vggrasp.figures import save_gif
from vggrasp.grasp import select_grasp
from vggrasp.quality import load_net
from vggrasp.sim.workcell import Workcell


def main() -> None:
    root = repo_root()
    weights = root / "checkpoints" / "quality_net.json"
    net = load_net(weights)[0] if weights.exists() else None
    world = Workcell()
    try:
        shapes = world.spawn(10000, 3)
        capture = world.capture("overhead")
        segmentation, candidates = perceive(capture, 0.0, np.random.default_rng(10000))
        method = "learned" if net is not None else "antipodal"
        grasp = select_grasp(method, segmentation, candidates, net)
        outcome = world.execute(grasp, record=True)
    finally:
        world.close()
    gif = root / "assets" / "demo_pick.gif"
    save_gif(outcome["frames"], gif)
    print(
        f"seed 10000 clutter 3 method {method} shapes {shapes} "
        f"segments {len(segmentation.clusters)} failure {outcome['failure']} "
        f"held {outcome['held_shape']} lift_m {outcome['lift_m']:.3f}"
    )
    if gif.exists():
        print(f"wrote {gif}")


if __name__ == "__main__":
    main()
