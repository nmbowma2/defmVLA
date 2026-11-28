"""Scene layout and camera window of a camera rig file (sim/cameras*.yaml). Pure numpy, no Isaac, so it can be tested."""
import math

import numpy as np

# Layout of the original rig (sim/cameras.yaml, narrow square crop). A rig file overrides entries in its `layout` section.
# Left-arm side, the right side mirrors y. cube_range / bowl: metres; home z is the height above the table.
LAYOUT = dict(cube_nom=[0.60, 0.12], cube_range=[0.04, 0.04], bowl_nom=[0.62, 0.30], home_nom=[0.42, 0.32, 0.30],
              table_x=[0.18, 0.86], table_y=[-0.6, 0.6], mat_x=[0.18, 0.78], mat_y=[-0.29, 0.47])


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
