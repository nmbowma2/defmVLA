"""Measure the scripted demonstrator's success rate (no images saved) for several settings.

    python sim/tune_demo.py --seeds 8 --configs y:0.065 y:0.05 x:0.05      # close_along:grasp_z
    python sim/tune_demo.py --scenario pick_largest --cameras-yaml sim/cameras_full.yaml --seeds 10 --configs x:0.05
"""
import argparse
import time

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", type=int, default=6)
ap.add_argument("--seed0", type=int, default=0)
ap.add_argument("--configs", nargs="+", default=["y:0.05"])
ap.add_argument("--variant", default="actual", choices=["actual", "upright"])
ap.add_argument("--condition", default="normal")
ap.add_argument("--arms", nargs="+", default=["left", "right"])
ap.add_argument("--scenario", default="pick_place")
ap.add_argument("--cameras-yaml", default=None, help="pick_largest places its cubes from the front camera: use the rig you record with")
a = ap.parse_args()

from runner import start_app

app = start_app(640, 480)
from demonstrator import Demonstrator
from duo_env import DuoSim

sim = DuoSim(variant=a.variant, condition=a.condition, scenario=a.scenario, cameras_yaml=a.cameras_yaml)
for cfg in a.configs:
    ca, gz = cfg.split(":")
    demo = Demonstrator(sim, grasp_z=float(gz), close_along=ca)
    for arm in a.arms:
        ok, t0, fails = 0, time.time(), []
        for s in range(a.seed0, a.seed0 + a.seeds):
            info = sim.reset(s, arm=arm)
            try:
                success = demo.rollout(info)
            except RuntimeError as e:
                print("   ", e, flush=True)
                success = False
            ok += success
            if not success:
                fails.append((s, [round(float(v), 2) for v in sim.cube_pos()]))
        print(f"RESULT close_along={ca} grasp_z={gz} arm={arm}: {ok}/{a.seeds}  ({time.time() - t0:.0f}s)  fails(seed, cube_end)={fails}", flush=True)
app.close()
