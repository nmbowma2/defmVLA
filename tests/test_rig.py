import os
import sys

import pytest

yaml = pytest.importorskip("yaml")
SIM = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "sim")
sys.path.insert(0, SIM)
from rig import LAYOUT, layout, render_window  # noqa: E402

FULL = yaml.safe_load(open(os.path.join(SIM, "cameras_full.yaml")))
OLD = yaml.safe_load(open(os.path.join(SIM, "cameras.yaml")))


def test_window_reproduces_the_calibrated_intrinsics():
    import numpy as np
    for cam in ("front", "wrist"):
        c, w = FULL[cam], render_window(FULL[cam])
        (W, H), (x0, y0) = w["resolution"], w["crop"]
        assert W >= x0 + 1280 and H >= y0 + 720 and x0 >= 0 and y0 >= 0
        assert abs(W / 2 - x0 - c["cx"]) <= 0.5 and abs(H / 2 - y0 - c["cy"]) <= 0.5
        assert abs(W / 2 / np.tan(np.radians(w["hfov_deg"]) / 2) - c["fx"]) < 0.01


def test_old_rig_is_untouched():
    assert layout(OLD) == LAYOUT
    w = render_window(OLD["front"])
    assert w["resolution"] == (640, 480) and w["crop"] == (0, 0) and w["hfov_deg"] == OLD["front"]["hfov_deg"]
    with pytest.raises(ValueError):
        layout({"layout": {"cubes": 1}})


def test_full_layout_is_in_view_and_the_cube_stays_on_the_mat():
    import numpy as np
    L, f = layout(FULL), FULL["front"]
    T = np.linalg.inv(np.array(f["T_world_cam"]))
    z = FULL["scene"]["table_z"]
    for s in (1, -1):
        for a in (-1, 1):
            for b in (-1, 1):
                x, y = L["cube_nom"][0] + a * L["cube_range"][0], s * (L["cube_nom"][1] + b * L["cube_range"][1])
                assert L["mat_x"][0] < x - 0.04 and x + 0.04 < L["mat_x"][1]      # cube (rotated) wholly on the mat
                assert L["mat_y"][0] < y - 0.04 and y + 0.04 < L["mat_y"][1]
                bx, by = L["bowl_nom"][0] + a * 0.08, s * L["bowl_nom"][1] + b * 0.08
                for p in ((x, y, z), (bx, by, z)):
                    q = T[:3, :3] @ np.array(p) + T[:3, 3]
                    u, v = f["fx"] * q[0] / q[2] + f["cx"], f["fy"] * q[1] / q[2] + f["cy"]
                    assert 60 < u < 1220 and 60 < v < 660
        gap = L["bowl_nom"][1] - 0.08 - (L["cube_nom"][1] + L["cube_range"][1] + 0.025)
        assert gap > 0.03
