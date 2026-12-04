"""Layout geometry of the depth-dependent pick tasks (sim/rig.py WALL, SIZE_TASK): pure numpy, no Isaac."""
import os
import sys

import numpy as np
import pytest

yaml = pytest.importorskip("yaml")
SIM = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "sim")
sys.path.insert(0, SIM)
from rig import SIZE_TASK, WALL, apparent_size, front_view, layout, size_layout  # noqa: E402

FULL = yaml.safe_load(open(os.path.join(SIM, "cameras_full.yaml")))
TZ = FULL["scene"]["table_z"]
VIEW = front_view(FULL)
BOWL_HALF = 0.08                                    # duo_env BOWL_PARTS: 16 cm square


def test_front_view_matches_the_calibrated_camera():
    pos, fwd = VIEW
    assert np.allclose(pos, [-0.053, 0.005, 0.867], atol=1e-3)
    assert abs(np.linalg.norm(fwd) - 1) < 1e-9 and fwd[0] > 0 and fwd[2] < 0      # looks forward and down


@pytest.mark.parametrize("sgn", [1.0, -1.0])
def test_size_layouts_are_separated_inside_the_area_and_clear_the_bowl(sgn):
    L = layout(FULL)
    bowl = np.array([L["bowl_nom"][0], sgn * L["bowl_nom"][1]])
    for seed in range(200):
        lay = size_layout(np.random.default_rng(seed), sgn, TZ, VIEW)
        xy, lift = lay["xy"], lay["lift"]
        assert xy.shape == (3, 2) and lift.shape == (3,)
        for i in range(3):
            assert SIZE_TASK["x"][0] <= xy[i, 0] <= SIZE_TASK["x"][1]
            assert SIZE_TASK["y"][0] <= sgn * xy[i, 1] <= SIZE_TASK["y"][1]
            assert sgn * xy[i, 1] + SIZE_TASK["sizes"][i] / 2 < sgn * bowl[1] - BOWL_HALF   # clear of the bowl
            for j in range(i):
                assert np.linalg.norm(xy[i] - xy[j]) >= SIZE_TASK["gap"]
        assert np.all((lift == 0) | (lift >= SIZE_TASK["flush"])) and lift.max() <= SIZE_TASK["lift"][1]
        assert lift.max() < SIZE_TASK["col_H"]                                         # a column never floats


def test_size_layouts_hide_the_largest_cube_from_rgb():
    """Every wanted illusion is met, and neither apparent size nor distance gives the target away reliably."""
    n, looks, wanted = 600, 0, 0
    for seed in range(n):
        lay = size_layout(np.random.default_rng(seed), 1.0 if seed % 2 == 0 else -1.0, TZ, VIEW)
        wanted += lay["want_illusion"]
        if lay["want_illusion"]:
            assert lay["illusion"]
        sizes = SIZE_TASK["sizes"]
        app = [apparent_size(s, (*p, TZ + h + s / 2), VIEW) for s, p, h in zip(sizes, lay["xy"], lay["lift"])]
        assert lay["illusion"] == (app[-1] < max(app[:-1]))
        looks += not lay["illusion"]
    assert 0.35 < wanted / n < 0.65
    assert looks / n < 0.6                          # chance is 1/3; apparent size alone is a weak cue


def test_same_seed_same_layout():
    a = size_layout(np.random.default_rng(7), 1.0, TZ, VIEW)
    b = size_layout(np.random.default_rng(7), 1.0, TZ, VIEW)
    assert np.array_equal(a["xy"], b["xy"]) and np.array_equal(a["lift"], b["lift"])


def test_wall_sits_between_cube_and_bowl_and_never_hides_the_cube():
    L = layout(FULL)
    cube_half, (cy, ry) = 0.025, WALL["cube_y"]
    wall_in, wall_out = WALL["y"] - WALL["thick"] / 2, WALL["y"] + WALL["thick"] / 2
    assert cy + ry + cube_half < wall_in - 0.015                  # room for the fingers / hand beside the cube
    assert wall_out < WALL["bowl_y"] - BOWL_HALF                  # the bowl stands clear of the wall
    xs = (L["cube_nom"][0] - L["cube_range"][0], L["cube_nom"][0] + L["cube_range"][0])
    assert WALL["x"][0] < xs[0] and xs[1] < WALL["x"][1] and WALL["x"][0] < L["bowl_nom"][0] - BOWL_HALF
    assert WALL["h"][1] < WALL["H"]                               # the wall's foot stays inside the table
    pos = VIEW[0]
    for x in xs:
        for y in (cy - ry, cy + ry):
            for cz in (TZ, TZ + 2 * cube_half):                   # every cube corner height
                # the ray from the camera to the cube crosses the wall's plane only beyond the cube (|y| grows away
                # from the camera at y ~ 0), or above the tallest wall
                p = np.array([x, y, cz])
                t = (wall_in - pos[1]) / (p[1] - pos[1])
                assert t > 1 or pos[2] + t * (p[2] - pos[2]) > TZ + WALL["h"][1]
