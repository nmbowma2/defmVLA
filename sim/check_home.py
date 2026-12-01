"""Render the first frame of an episode for each working arm and check that the two arms rest mirror-symmetric.

    python sim/check_home.py                                   # pick_place_camo, normal, sim/cameras_full.yaml
    python sim/check_home.py --scenario open_drawer --out /tmp/home_check

Writes <out>/<scenario>_<arm>.png (front | left_wrist | right_wrist) and prints, per arm, both arms' measured joints
after the reset settles, their gap to the commanded home poses, and how far the right arm is from mirror_q(left).
"""
import argparse
import os

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--scenario", default="pick_place_camo")
ap.add_argument("--condition", default="normal")
ap.add_argument("--cameras", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "cameras_full.yaml"))
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", default="home_check")
a = ap.parse_args()

from runner import start_app

app = start_app()
import numpy as np
from PIL import Image

from duo_env import STATE_ARM, DuoSim
from duo_kin import mirror_q

sim = DuoSim(condition=a.condition, scenario=a.scenario, cameras_yaml=a.cameras)
os.makedirs(a.out, exist_ok=True)
np.set_printoptions(precision=3, suppress=True)
for arm in ("left", "right"):
    sim.reset(a.seed, arm=arm)
    s = sim.state()[STATE_ARM]
    ql, qr = s[:7], s[7:]
    print(f"[{arm} working]  left q={ql}  right q={qr}")
    print(f"   |left - home_left|={np.linalg.norm(ql - sim.home_q('left')):.4f}  "
          f"|right - home_right|={np.linalg.norm(qr - sim.home_q('right')):.4f}  "
          f"|right - mirror_q(left)|={np.linalg.norm(qr - mirror_q(ql)):.4f}", flush=True)
    rgb, _ = sim.images()
    h = min(im.shape[0] for im in rgb.values())
    tiles = [Image.fromarray(rgb[n]).resize((round(rgb[n].shape[1] * h / rgb[n].shape[0]), h))
             for n in ("front", "left_wrist", "right_wrist")]
    canvas = Image.new("RGB", (sum(t.width for t in tiles), h))
    x = 0
    for t in tiles:
        canvas.paste(t, (x, 0))
        x += t.width
    path = os.path.join(a.out, f"{a.scenario}_{arm}.png")
    canvas.save(path)
    print("   wrote", path, flush=True)
app.close()
