"""Scene layout and camera window of a camera rig file (sim/cameras*.yaml). Pure numpy, no Isaac, so it can be tested."""
import math

import numpy as np

# Layout of the original rig (sim/cameras.yaml, narrow square crop). A rig file overrides entries in its `layout` section.
# Left-arm side, the right side mirrors y. cube_range / bowl: metres.
LAYOUT = dict(cube_nom=[0.60, 0.12], cube_range=[0.04, 0.04], bowl_nom=[0.62, 0.30],
              table_x=[0.18, 0.86], table_y=[-0.6, 0.6], mat_x=[0.18, 0.78], mat_y=[-0.29, 0.47])


# pick_place_wall: a wall between the cube and the bowl on the working arm's side (left side; the right mirrors y), coloured
# like the surface under it. Its height is random per seed, so the lift needed to carry the cube over it is only
# measurable in depth. The wall is a fixed WALL["H"]-tall box sunk into the table (only its top `h` shows), so changing
# its height needs only a move, no resize. The cube is narrowed toward the centre, the bowl moved out, to make room.
# The front camera (y ~ 0) looks over it: the wall stands beyond the cube, so it never hides the cube from that camera.
# It is a 5 cm deep BARRIER, not a thin wall: the camera sees a thin wall edge-on (a sliver a few pixels high, in depth as in
# RGB); the barrier's top face is a band of many pixels whose depth changes with its height. y 0.22..0.27 keeps it on the
# mat on both sides (mat_y -0.275..0.452), so the left and right arms see the same thing.
WALL = dict(x=(0.46, 0.74), y=0.245, thick=0.05, H=0.14, h=(0.04, 0.12), cube_y=(0.11, 0.04), bowl_y=0.39)
# pick_largest: three cubes of one colour, sizes[-1] the largest (the target), each on a thin column (a fraction `foot` of
# its cube's width, coloured like the surface under it) of random height `lift` (lift < `flush` = no column: it sinks
# out of sight and the cube stands on the table). The columns take away the cube's contact point with the table, which
# would let RGB infer distance and therefore true size. With probability illusion_p the layout is resampled until the
# largest cube is NOT the largest in the front image (apparent size = size / distance along the optical axis), so how
# big a cube looks says little about how big it is: depth does.
# Sizes are close (ratio 1.13 between neighbours) because the reachable area spans only ~0.85..1.06 m of front-camera
# depth (ratio 1.24): wider sizes could never be hidden. Measured on the calibrated full rig over 600 seeds: every wanted
# illusion is met; the largest looks largest in 48% of layouts, is the farthest in 58% (chance 33%): a cube can only
# look smaller by being farther, so "farthest" is the RGB cue that remains.
SIZE_TASK = dict(sizes=(0.040, 0.046, 0.052), x=(0.47, 0.70), y=(0.02, 0.22), gap=0.095, lift=(0.0, 0.08), flush=0.004,
                 foot=0.6, col_H=0.09, illusion_p=0.5, tries=400)


def front_view(cfg):
    """(position, unit optical axis) of the rig's front camera, world frame."""
    f = cfg["front"]
    if "T_world_cam" in f:
        T = np.array(f["T_world_cam"], float)
        return T[:3, 3], T[:3, 2] / np.linalg.norm(T[:3, 2])         # OpenCV optical frame: z forward
    eye, target = np.array(f["eye"], float), np.array(f["target"], float)
    return eye, (target - eye) / np.linalg.norm(target - eye)


def apparent_size(size, centre, view):
    """Image size of an object of `size` centred at `centre`, up to the focal length."""
    pos, fwd = view
    return size / float(np.dot(np.asarray(centre, float) - pos, fwd))


def size_layout(rng, sgn, table_z, view, spec=SIZE_TASK):
    """Random layout for pick_largest on the side sgn (+1 left, -1 right). Returns dict(xy (n, 2), lift (n,) with lifts
    below spec['flush'] set to 0, want_illusion, illusion: the largest cube does not look the largest from `view`)."""
    sizes, n = np.array(spec["sizes"]), len(spec["sizes"])
    want = bool(rng.random() < spec["illusion_p"])
    out = None
    for _ in range(spec["tries"]):
        xy = []
        while len(xy) < n:
            for _ in range(200):
                p = np.array([rng.uniform(*spec["x"]), sgn * rng.uniform(*spec["y"])])
                if all(np.linalg.norm(p - q) >= spec["gap"] for q in xy):
                    xy.append(p)
                    break
            else:
                xy = []                                             # boxed in: start over
        lift = rng.uniform(*spec["lift"], size=n)
        lift[lift < spec["flush"]] = 0.0
        app = [apparent_size(s, (*p, table_z + h + s / 2), view) for s, p, h in zip(sizes, xy, lift)]
        illusion = bool(app[-1] < max(app[:-1]))
        out = dict(xy=np.array(xy), lift=lift, want_illusion=want, illusion=illusion)
        if illusion or not want:
            return out
    return out


def layout(cfg):
    over = cfg.get("layout") or {}
    unknown = set(over) - set(LAYOUT)
    if unknown:
        raise ValueError(f"unknown layout entries {sorted(unknown)}, known: {sorted(LAYOUT)}")
    return {**LAYOUT, **over}


def render_window(cam):
    """dict(resolution, hfov_deg, crop=(x0, y0)): what to render so that cropping [y0:y0+H, x0:x0+W] gives the calibrated
    principal point (to half a pixel). The renderer always puts it at the image centre, so a slightly larger image is
    rendered around it. Without `principal_point: true` in the rig: the plain image, no crop."""
    W, H = cam["resolution"]
    if not cam.get("principal_point"):
        return dict(resolution=(W, H), hfov_deg=cam["hfov_deg"], crop=(0, 0))
    cx, cy = cam["cx"], cam["cy"]
    w2, h2 = math.ceil(max(cx, W - cx)), math.ceil(max(cy, H - cy))      # half size of the rendered image
    x0, y0 = min(max(round(w2 - cx), 0), 2 * w2 - W), min(max(round(h2 - cy), 0), 2 * h2 - H)
    return dict(resolution=(2 * w2, 2 * h2), hfov_deg=float(np.degrees(2 * np.arctan(w2 / cam["fx"]))), crop=(x0, y0))
