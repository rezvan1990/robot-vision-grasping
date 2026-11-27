"""Scene and protocol constants.

Spawn limits and the grasp-height offset were checked on training seeds 0–7.
Evaluation seeds start at 10000 and were not used to pick these values.
"""

from __future__ import annotations

from pathlib import Path

# Table top is at z = 0.40 in the simulator. Perception estimates the plane
# from the point cloud; this prior is only a fallback if that estimate is wild.
TABLE_Z_PRIOR_M = 0.40
TABLE_Z_FALLBACK_RANGE = (0.25, 0.55)

# Points kept for the table-plane estimate and for object clusters.
WORKSPACE_X = (0.38, 0.72)
WORKSPACE_Y = (-0.26, 0.26)

# Where objects are dropped. Inset from the workspace so the arm can reach.
SPAWN_X = (0.45, 0.63)
SPAWN_Y = (-0.15, 0.15)

# Object points must rise at least this far above the table.
OBJECT_MIN_HEIGHT_M = 0.012
OBJECT_MAX_HEIGHT_M = 0.20
MIN_COMPONENT_PIXELS = 12

# Fingertip target sits this far below the highest point of a cluster,
# and never closer than this to the table.
GRASP_BELOW_TOP_M = 0.020
GRASP_ABOVE_TABLE_M = 0.015

# Parallel-jaw opening of the Panda gripper (two fingers, 0–4 cm each).
GRIPPER_MAX_WIDTH_M = 0.080
GRIPPER_MIN_WIDTH_M = 0.012
GRIPPER_FIT_WIDTH_M = 0.074

# A held object: center rose by this much and stayed near the gripper.
LIFT_SUCCESS_M = 0.05
HOLD_RADIUS_M = 0.07

# End effector must land this close to the commanded grasp.
IK_TOLERANCE_M = 0.025

N_JAW_ANGLES = 8

IMAGE_WIDTH = 160
IMAGE_HEIGHT = 120

# Shape mixture. Weights are relative and sum to 1.
SHAPE_WEIGHTS = (
    ("box", 0.70),
    ("cylinder", 0.15),
    ("lego", 0.10),
    ("duck", 0.05),
)


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]
