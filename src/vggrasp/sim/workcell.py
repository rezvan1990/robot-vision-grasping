"""Franka Panda, a table, and a depth camera. One process, DIRECT mode.

The grasp controller is joint-space position control with three waypoints
(hover, approach, grasp) so the hand comes down from above instead of
sweeping across the table in one IK jump.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pybullet as p
import pybullet_data

from vggrasp.camera import CAMERAS, matrices_for, to_pybullet, unproject
from vggrasp.config import (
    HOLD_RADIUS_M,
    IK_TOLERANCE_M,
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
    LIFT_SUCCESS_M,
    SHAPE_WEIGHTS,
    SPAWN_X,
    SPAWN_Y,
)
from vggrasp.geometry import down_quaternion

# Tucked. Every link AABB stays at x < 0.31, outside the camera workspace,
# so the depth image is the table and the objects.
HOME = [0.0, -1.2, 0.0, -2.4, 0.0, 2.6, 0.8]
ARM_LOWER = [-2.9671, -1.8326, -2.8973, -3.1416, -2.9671, -0.0873, -2.9671]
ARM_UPPER = [2.9671, 1.8326, 2.8973, 0.0, 2.9671, 3.8223, 2.9671]
TABLE_CENTER = (0.55, 0.0, 0.20)
TABLE_HALF = (0.30, 0.32, 0.20)
TABLE_Z = TABLE_CENTER[2] + TABLE_HALF[2]

PALETTE = (
    (0.75, 0.22, 0.17, 1.0),
    (0.13, 0.45, 0.72, 1.0),
    (0.18, 0.52, 0.34, 1.0),
    (0.86, 0.52, 0.12, 1.0),
    (0.45, 0.28, 0.62, 1.0),
    (0.12, 0.50, 0.55, 1.0),
)

URDF = {
    "lego": "lego/lego.urdf",
    "duck": "duck_vhacd.urdf",
}


@dataclass
class Body:
    body_id: int
    shape: str
    pos: tuple[float, float, float]
    orn: tuple[float, float, float, float]


class Workcell:
    def __init__(self):
        self.cid = p.connect(p.DIRECT)
        p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=self.cid)
        p.setGravity(0, 0, -9.81, physicsClientId=self.cid)
        p.setTimeStep(1.0 / 240.0, physicsClientId=self.cid)
        p.setPhysicsEngineParameter(
            deterministicOverlappingPairs=1,
            numSolverIterations=80,
            physicsClientId=self.cid,
        )
        p.loadURDF("plane.urdf", physicsClientId=self.cid)
        col = p.createCollisionShape(
            p.GEOM_BOX, halfExtents=list(TABLE_HALF), physicsClientId=self.cid
        )
        vis = p.createVisualShape(
            p.GEOM_BOX,
            halfExtents=list(TABLE_HALF),
            rgbaColor=[0.55, 0.50, 0.45, 1],
            physicsClientId=self.cid,
        )
        self.table = p.createMultiBody(
            0, col, vis, basePosition=list(TABLE_CENTER), physicsClientId=self.cid
        )
        p.changeDynamics(self.table, -1, lateralFriction=0.8, physicsClientId=self.cid)
        self.robot = p.loadURDF(
            "franka_panda/panda.urdf",
            [0, 0, 0],
            useFixedBase=True,
            physicsClientId=self.cid,
        )
        self.arm_joints = list(range(7))
        self.finger_joints = [9, 10]
        self.ee = 11
        ranges = [hi - lo for lo, hi in zip(ARM_LOWER, ARM_UPPER, strict=True)]
        self._ik_limits = (ARM_LOWER, ARM_UPPER, ranges, HOME)
        for link in self.finger_joints:
            # No friction anchor: a jaw that is wider than the object must not
            # twist the object into the hand. 1.0 is enough for a flat contact.
            p.changeDynamics(
                self.robot,
                link,
                lateralFriction=1.0,
                spinningFriction=0.05,
                rollingFriction=0.01,
                frictionAnchor=0,
                physicsClientId=self.cid,
            )
        self._reset_arm()
        self.bodies: list[Body] = []

    def close(self) -> None:
        if p.isConnected(self.cid):
            p.disconnect(self.cid)

    def _reset_arm(self) -> None:
        for index, q in enumerate(HOME):
            p.resetJointState(self.robot, index, q, 0.0, physicsClientId=self.cid)
            p.setJointMotorControl2(
                self.robot,
                index,
                p.POSITION_CONTROL,
                targetPosition=q,
                force=240,
                maxVelocity=1.6,
                physicsClientId=self.cid,
            )
        for index in self.finger_joints:
            p.resetJointState(self.robot, index, 0.04, 0.0, physicsClientId=self.cid)
            p.setJointMotorControl2(
                self.robot,
                index,
                p.POSITION_CONTROL,
                targetPosition=0.04,
                force=40,
                maxVelocity=0.2,
                physicsClientId=self.cid,
            )

    def _clear_objects(self) -> None:
        for body in self.bodies:
            p.removeBody(body.body_id, physicsClientId=self.cid)
        self.bodies = []

    def _paint(self, body_id: int, rgba) -> None:
        p.changeVisualShape(body_id, -1, rgbaColor=list(rgba), physicsClientId=self.cid)

    def _place_urdf(self, shape: str, x: float, y: float, yaw: float, rgba) -> int:
        orn = p.getQuaternionFromEuler([0.0, 0.0, yaw])
        uid = p.loadURDF(
            URDF[shape],
            [x, y, 1.0],
            orn,
            flags=p.URDF_ENABLE_CACHED_GRAPHICS_SHAPES,
            physicsClientId=self.cid,
        )
        aabb = p.getAABB(uid, physicsClientId=self.cid)
        origin = p.getBasePositionAndOrientation(uid, physicsClientId=self.cid)[0]
        bottom_offset = origin[2] - aabb[0][2]
        p.resetBasePositionAndOrientation(
            uid,
            [x, y, TABLE_Z + bottom_offset + 0.004],
            orn,
            physicsClientId=self.cid,
        )
        self._paint(uid, rgba)
        p.changeDynamics(
            uid,
            -1,
            lateralFriction=1.1,
            spinningFriction=0.02,
            rollingFriction=0.01,
            physicsClientId=self.cid,
        )
        return uid

    def _place_primitive(self, shape: str, x: float, y: float, yaw: float, rgba, rng) -> int:
        if shape == "box":
            # Most boxes are long and thin: only one jaw angle fits in 8 cm.
            # About one in four is too wide along both axes, so no top-down jaw fits.
            if rng.random() < 0.25:
                side = float(rng.uniform(0.046, 0.055))
                hx = hy = side
            else:
                hx = float(rng.uniform(0.046, 0.065))
                hy = float(rng.uniform(0.012, 0.018))
            hz = float(rng.uniform(0.015, 0.030))
            col = p.createCollisionShape(
                p.GEOM_BOX, halfExtents=[hx, hy, hz], physicsClientId=self.cid
            )
            vis = p.createVisualShape(
                p.GEOM_BOX, halfExtents=[hx, hy, hz], rgbaColor=list(rgba), physicsClientId=self.cid
            )
            mass = float(np.clip(500.0 * (8.0 * hx * hy * hz), 0.04, 0.25))
            z = TABLE_Z + hz + 0.004
        else:
            radius = float(rng.uniform(0.013, 0.028))
            height = float(rng.uniform(0.035, 0.075))
            col = p.createCollisionShape(
                p.GEOM_CYLINDER, radius=radius, height=height, physicsClientId=self.cid
            )
            vis = p.createVisualShape(
                p.GEOM_CYLINDER,
                radius=radius,
                length=height,
                rgbaColor=list(rgba),
                physicsClientId=self.cid,
            )
            mass = float(np.clip(500.0 * (np.pi * radius * radius * height), 0.04, 0.25))
            z = TABLE_Z + height / 2.0 + 0.004
        orn = p.getQuaternionFromEuler([0.0, 0.0, yaw])
        uid = p.createMultiBody(
            mass,
            col,
            vis,
            basePosition=[x, y, z],
            baseOrientation=orn,
            physicsClientId=self.cid,
        )
        p.changeDynamics(
            uid,
            -1,
            lateralFriction=1.1,
            spinningFriction=0.02,
            rollingFriction=0.02,
            physicsClientId=self.cid,
        )
        return uid

    def spawn(self, seed: int, clutter: int) -> list[str]:
        """Drop ``clutter`` objects. Returns the shape name of each one spawned."""
        self._clear_objects()
        self._reset_arm()
        rng = np.random.default_rng(seed)
        names = [name for name, _ in SHAPE_WEIGHTS]
        weights = np.array([w for _, w in SHAPE_WEIGHTS], dtype=np.float64)
        weights /= weights.sum()
        placed: list[tuple[float, float, float]] = []
        shapes: list[str] = []
        for _index in range(clutter):
            shape = str(rng.choice(names, p=weights))
            yaw = float(rng.uniform(0.0, np.pi))
            rgba = PALETTE[int(rng.integers(0, len(PALETTE)))]
            radius = {"box": 0.07, "cylinder": 0.04, "lego": 0.03, "duck": 0.06}[shape]
            x = y = 0.0
            for _ in range(40):
                x = float(rng.uniform(*SPAWN_X))
                y = float(rng.uniform(*SPAWN_Y))
                if all(np.hypot(x - px, y - py) >= radius + pr + 0.006 for px, py, pr in placed):
                    break
            placed.append((x, y, radius))
            if shape in URDF:
                uid = self._place_urdf(shape, x, y, yaw, rgba)
            else:
                uid = self._place_primitive(shape, x, y, yaw, rgba, rng)
            pos, orn = p.getBasePositionAndOrientation(uid, physicsClientId=self.cid)
            self.bodies.append(Body(uid, shape, pos, orn))
            shapes.append(shape)
        for _ in range(240):
            p.stepSimulation(physicsClientId=self.cid)
        self._snapshot()
        return shapes

    def _snapshot(self) -> None:
        frozen: list[Body] = []
        for body in self.bodies:
            pos, orn = p.getBasePositionAndOrientation(body.body_id, physicsClientId=self.cid)
            frozen.append(Body(body.body_id, body.shape, pos, orn))
        self.bodies = frozen

    def restore(self) -> None:
        self._reset_arm()
        for body in self.bodies:
            p.resetBasePositionAndOrientation(
                body.body_id, list(body.pos), list(body.orn), physicsClientId=self.cid
            )
            p.resetBaseVelocity(
                body.body_id, [0, 0, 0], [0, 0, 0], physicsClientId=self.cid
            )
        for _ in range(8):
            p.stepSimulation(physicsClientId=self.cid)

    def capture(self, camera_name: str, width: int = IMAGE_WIDTH, height: int = IMAGE_HEIGHT) -> dict:
        spec = CAMERAS[camera_name]
        view, proj = matrices_for(spec, width, height)
        image = p.getCameraImage(
            width,
            height,
            viewMatrix=to_pybullet(view),
            projectionMatrix=to_pybullet(proj),
            renderer=p.ER_TINY_RENDERER,
            physicsClientId=self.cid,
        )
        rgba = np.asarray(image[2], dtype=np.uint8).reshape(height, width, 4)
        depth = np.asarray(image[3], dtype=np.float64).reshape(height, width)
        points = self._drop_robot(unproject(depth, view, proj))
        return {
            "camera": camera_name,
            "rgb": rgba[:, :, :3].copy(),
            "depth": depth,
            "points": points,
            "view": view,
            "proj": proj,
            "eye": np.asarray(spec.eye, dtype=np.float64),
            "width": width,
            "height": height,
        }

    def _drop_robot(self, points: np.ndarray) -> np.ndarray:
        """Remove points inside link AABBs. A real camera would do this from the kinematics."""
        out = np.array(points, dtype=np.float64, copy=True)
        pad = 0.012
        for link in range(-1, p.getNumJoints(self.robot, physicsClientId=self.cid)):
            lo, hi = p.getAABB(self.robot, link, physicsClientId=self.cid)
            lo = np.asarray(lo, dtype=np.float64) - pad
            hi = np.asarray(hi, dtype=np.float64) + pad
            inside = np.all((out >= lo) & (out <= hi), axis=-1)
            out[inside] = np.nan
        return out

    def _ee_position(self) -> np.ndarray:
        state = p.getLinkState(self.robot, self.ee, physicsClientId=self.cid)
        return np.asarray(state[0], dtype=np.float64)

    def _ik(self, position, quaternion) -> list[float]:
        lower, upper, ranges, rest = self._ik_limits
        solution = p.calculateInverseKinematics(
            self.robot,
            self.ee,
            list(position),
            list(quaternion),
            lowerLimits=lower,
            upperLimits=upper,
            jointRanges=ranges,
            restPoses=rest,
            maxNumIterations=200,
            residualThreshold=1e-4,
            physicsClientId=self.cid,
        )
        return list(solution[:7])

    def _drive(self, joints, finger: float, steps: int, frames: list | None) -> bool:
        for index, value in enumerate(joints):
            p.setJointMotorControl2(
                self.robot,
                index,
                p.POSITION_CONTROL,
                targetPosition=float(value),
                force=240,
                maxVelocity=1.6,
                physicsClientId=self.cid,
            )
        for index in self.finger_joints:
            p.setJointMotorControl2(
                self.robot,
                index,
                p.POSITION_CONTROL,
                targetPosition=float(finger),
                force=45,
                maxVelocity=0.2,
                physicsClientId=self.cid,
            )
        touched = False
        ids = {body.body_id for body in self.bodies}
        for step in range(steps):
            p.stepSimulation(physicsClientId=self.cid)
            if frames is not None and step % 30 == 0:
                frames.append(self.capture("overhead")["rgb"])
            if ids and step % 4 == 0:
                for contact in p.getContactPoints(bodyA=self.robot, physicsClientId=self.cid):
                    if contact[2] in ids:
                        touched = True
                        break
        return touched

    def execute(self, grasp, record: bool = False) -> dict:
        """Run one pick from the restored settle pose. ``grasp`` may be None."""
        self.restore()
        before = {}
        live: list[tuple[Body, np.ndarray]] = []
        for body in self.bodies:
            pos, _ = p.getBasePositionAndOrientation(body.body_id, physicsClientId=self.cid)
            pos = np.asarray(pos, dtype=np.float64)
            before[body.body_id] = pos
            live.append((body, pos))
        frames: list | None = [] if record else None
        if grasp is None:
            return _outcome(
                success=False,
                failure="no_segment",
                frames=frames,
            )
        target = _nearest_body(live, grasp.position)
        target_shape = None if target is None else target.shape
        quat = down_quaternion(grasp.jaw_angle)
        position = np.asarray(grasp.position, dtype=np.float64)
        hover = position + np.array([0.0, 0.0, 0.20])
        pre = position + np.array([0.0, 0.0, 0.10])
        touched = self._drive(self._ik(hover, quat), 0.04, 240, frames)
        touched = self._drive(self._ik(pre, quat), 0.04, 140, frames) or touched
        touched = self._drive(self._ik(position, quat), 0.04, 160, frames) or touched
        error = float(np.linalg.norm(self._ee_position() - position))
        if error > IK_TOLERANCE_M:
            return _outcome(
                success=False,
                failure="unreachable",
                ee_error_m=error,
                target_shape=target_shape,
                contact=touched,
                frames=frames,
            )
        touched = self._drive(self._ik(position, quat), 0.0, 200, frames) or touched
        lift = position + np.array([0.0, 0.0, 0.16])
        touched = self._drive(self._ik(lift, quat), 0.0, 260, frames) or touched
        for _ in range(50):
            p.stepSimulation(physicsClientId=self.cid)
        if frames is not None:
            frames.append(self.capture("overhead")["rgb"])
        ee = self._ee_position()
        held_shape = None
        held_dz = 0.0
        max_dz = 0.0
        target_held = False
        for body in self.bodies:
            now, _ = p.getBasePositionAndOrientation(body.body_id, physicsClientId=self.cid)
            now = np.asarray(now, dtype=np.float64)
            dz = float(now[2] - before[body.body_id][2])
            max_dz = max(max_dz, dz)
            near = float(np.linalg.norm(now[:2] - ee[:2])) <= HOLD_RADIUS_M
            lifted = dz >= LIFT_SUCCESS_M and near
            if lifted and dz >= held_dz:
                held_dz = dz
                held_shape = body.shape
            if target is not None and body.body_id == target.body_id and lifted:
                target_held = True
        success = held_shape is not None
        if success:
            failure = "success"
        elif not touched:
            failure = "no_contact"
        else:
            failure = "not_held"
        return _outcome(
            success=success,
            failure=failure,
            ee_error_m=error,
            lift_m=held_dz if success else max_dz,
            held_shape=held_shape,
            target_shape=target_shape,
            target_held=target_held,
            contact=touched,
            frames=frames,
        )


def _nearest_body(live: list[tuple[Body, np.ndarray]], xyz, max_dist: float = 0.08) -> Body | None:
    best = None
    for body, pos in live:
        dist = float(np.hypot(pos[0] - xyz[0], pos[1] - xyz[1]))
        if dist <= max_dist and (best is None or dist < best[0]):
            best = (dist, body)
    return None if best is None else best[1]


def _outcome(
    *,
    success: bool,
    failure: str,
    ee_error_m: float | None = None,
    lift_m: float = 0.0,
    held_shape: str | None = None,
    target_shape: str | None = None,
    target_held: bool = False,
    contact: bool = False,
    frames: list | None = None,
) -> dict:
    return {
        "success": success,
        "failure": failure,
        "ee_error_m": ee_error_m,
        "lift_m": lift_m,
        "held_shape": held_shape,
        "target_shape": target_shape,
        "target_held": target_held,
        "contact": contact,
        "frames": frames or [],
    }
