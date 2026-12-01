"""Pure-numpy FK / IK for the prismatic FR3 duo URDF (rail_link frame). numpy + scipy only.

The URDF is sim/robot/duo_<variant>.urdf (variant = actual: arms tilted +-45 deg about x; upright: not tilted).
Set DUO_URDF to use another file.
"""
import os
import xml.etree.ElementTree as ET
from functools import lru_cache

import numpy as np

ROBOT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "robot")
DROID_HOME = (0, -0.628, 0, -2.513, 0, 1.885, 0.785)
AXES = {"x": (1.0, 0, 0), "y": (0, 1.0, 0), "z": (0, 0, 1.0)}


def mirror_q(q):
    """Joint angles that put the other arm's hand at the mirror image (about the rail's xz plane) of this arm's hand.
    The two arms are mirror images in the URDF, so q1, q3, q5 change sign and q7 -> pi/2 - q7: the hand sits -45 deg
    about the flange, so mirroring the hand (finger closing axis, approach, D405 mount side) rather than the bare
    flange needs the extra pi/2. Its own inverse, so it maps left -> right and right -> left."""
    q = np.asarray(q, float)
    return np.array([-q[0], q[1], -q[2], q[3], -q[4], q[5], np.pi / 2 - q[6]])


def urdf_path(variant="actual"):
    return os.environ.get("DUO_URDF") or os.path.join(ROBOT_DIR, f"duo_{variant}.urdf")


def rpy_to_R(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def _vec(el, attr):
    v = el.get(attr) if el is not None else None
    return [float(x) for x in v.split()] if v else [0.0, 0.0, 0.0]


@lru_cache(maxsize=None)
def _joints_by_child(urdf):
    """child link -> (name, type, parent link, 4x4 origin, axis, limit): the URDF is parsed once per file."""
    out = {}
    for j in ET.parse(urdf).getroot().findall("joint"):
        o, ax, lim = j.find("origin"), j.find("axis"), j.find("limit")
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = rpy_to_R(*_vec(o, "rpy")), _vec(o, "xyz")
        out[j.find("child").get("link")] = (j.get("name"), j.get("type"), j.find("parent").get("link"), T,
                                            np.array(_vec(ax, "xyz")) if ax is not None else None,
                                            (float(lim.get("lower")), float(lim.get("upper"))) if lim is not None else None)
    return out


class Chain:
    """Forward kinematics from `root` to `tip_link` over the revolute joints whose name starts with arm_prefix.
    Fixed transforms between moving joints are pre-multiplied once, so fk() is one small product per arm joint."""

    def __init__(self, tip_link, urdf=None, root="rail_link", arm_prefix="left_fr3_joint", variant="actual"):
        by_child = _joints_by_child(urdf or urdf_path(variant))
        seq, link = [], tip_link
        while link != root:
            seq.append(by_child[link])
            link = seq[-1][2]
        # fk(q) = base @ prod_i (I + sin(q_i) K_i + (1 - cos(q_i)) K_i^2) @ F_i   (Rodrigues; F_i = the static origins
        # up to the next arm joint, folded together once here, so the terms K_i @ F_i, K_i^2 @ F_i are precomputed)
        fixed, Ks, lim, T = [], [], [], np.eye(4)
        for name, typ, _, origin, axis, limit in reversed(seq):
            T = T @ origin
            if typ == "revolute" and name.startswith(arm_prefix):
                a = axis / np.linalg.norm(axis)
                K = np.zeros((4, 4))
                K[:3, :3] = [[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]]
                fixed.append(T)
                Ks.append(K)
                lim.append(limit)
                T = np.eye(4)
        self.tail = T                                   # static transform after the last arm joint
        self.lim = np.array(lim, float).reshape(-1, 2)
        K, F = np.array(Ks).reshape(-1, 4, 4), np.array(fixed[1:] + [T]).reshape(-1, 4, 4)
        self._base = fixed[0] if fixed else T
        self._F, self._KF, self._K2F = F[: len(Ks)], K @ F[: len(Ks)], K @ K @ F[: len(Ks)]

    def fk(self, q):
        q = np.asarray(q, float)[: len(self._F)]
        s, c = np.sin(q)[:, None, None], (1 - np.cos(q))[:, None, None]
        T = self._base
        for M in self._F + s * self._KF + c * self._K2F:      # (I + sK + (1-c)K^2) @ F, all joints in one op
            T = T @ M
        return T


class Arm:
    """One arm: TCP chain + hand chain (the hand's +y axis is the finger closing direction)."""

    def __init__(self, side, variant="actual", urdf=None):
        pre = f"{side}_fr3_joint"
        self.side = side
        self.tcp = Chain(f"{side}_fr3_hand_tcp", urdf=urdf, arm_prefix=pre, variant=variant)
        self.hand = Chain(f"{side}_fr3_hand", urdf=urdf, arm_prefix=pre, variant=variant)
        self.lim = self.tcp.lim
        # hand -> TCP is a fixed joint, so one hand FK gives both frames
        self._hand_tcp = np.linalg.inv(self.hand.tail) @ self.tcp.tail

    def frames(self, q):
        """(TCP pose, finger closing axis) from one FK pass."""
        H = self.hand.fk(q)
        return H @ self._hand_tcp, H[:3, 1]

    def tcp_pos(self, q):
        return self.tcp.fk(q)[:3, 3]

    def close_axis(self, q):
        return self.hand.fk(q)[:3, 1]

    def solve(self, pos, q0=None, close_along="y", seed=0, restarts=30, approach=(0.0, 0.0, -1.0)):
        """Joint angles that put the TCP at `pos` with the approach (tcp z) pointing straight down and the finger
        closing axis horizontal along world `close_along` ('x' or 'y'), so the fingers straddle an axis-aligned
        object. Without the closing-axis term the hand yaw is left to the regulariser and varies with position.
        approach: world direction of the TCP z axis (default straight down; (1, 0, 0) = horizontal, into +x, e.g. for a
        drawer handle). close_along: 'x' | 'y' | 'z' or a world vector.
        Returns (q, position error in metres, closing-axis error)."""
        from scipy.optimize import least_squares

        q0 = np.array(DROID_HOME if q0 is None else q0, float)
        want = np.array(AXES[close_along] if isinstance(close_along, str) else close_along, float)
        want /= np.linalg.norm(want)
        app = np.array(approach, float) / np.linalg.norm(approach)
        pos = np.asarray(pos, float)

        def res(q):
            T, c = self.frames(q)
            return np.concatenate([(T[:3, 3] - pos) * 20, (T[:3, 2] - app) * 5,
                                   [(1.0 - abs(float(c @ want))) * 5],          # 0 when the closing axis is +-want
                                   (q - q0) * 0.02])

        best = None
        rng = np.random.default_rng(seed)
        bounds = (self.lim[:, 0], self.lim[:, 1])
        lo, hi = self.lim[:, 0] + 0.05, self.lim[:, 1] - 0.05
        for k in range(restarts):
            s = np.clip(q0 if k == 0 else q0 + rng.normal(0, 0.6, 7), lo, hi)
            r = least_squares(res, s, bounds=bounds)
            if best is None or r.cost < best.cost:
                best = r
            if best.cost < 1e-8:
                break
        T, c = self.frames(best.x)
        return best.x, float(np.linalg.norm(T[:3, 3] - pos)), float(1 - abs(c @ want))
