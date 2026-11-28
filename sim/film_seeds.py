"""Film closed-loop rollouts of chosen seeds, successes AND failures, as frames for scripts/make_video.py.

Runs next to a policy server; normally started by scripts/run_film.sh. Settings come from the scored result file. A re-run
may end differently from the scored episode (both outcomes are written to rollouts.json), so label clips by what they show.
"""
import argparse
import json
import os
import shutil

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--results", required=True, help="results/closed_*.json of the model being served")
ap.add_argument("--seeds", type=int, nargs="+", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--port", type=int, default=6042)
ap.add_argument("--max-steps", type=int, default=240)
a = ap.parse_args()
with open(a.results) as fh:
    R = json.load(fh)
S = R["summary"]
scored = {e["seed"]: e["success"] for e in R["episodes"]}

from runner import policy_task, run_policy, start_app

app = start_app()
from PIL import Image
from defmvla.client import PolicyClient
from duo_env import DuoSim

sim = DuoSim(variant=S["variant"], condition=S["condition"], scenario=S["scenario"], cameras_yaml=S.get("cameras_yaml"))
pc = PolicyClient(port=a.port, host="localhost", square=S.get("square", 640))
info = pc.info()
log = []
for i, seed in enumerate(a.seeds):
    s = sim.reset(seed)  # arm=None as in the evaluation: passing the arm skips a random draw and moves the object
    pc.reset(seed=seed)
    task = policy_task(info, s["arm"], S["task"])
    ep = os.path.join(a.out, f"episode_{i:06d}")
    shutil.rmtree(ep, ignore_errors=True)  # frames of an interrupted attempt (may be longer)
    for c in sim.cams:
        os.makedirs(f"{ep}/rgb.{c}")

    def save(n, frame):
        for c, im in frame[0].items():
            Image.fromarray(im).save(f"{ep}/rgb.{c}/{n:06d}.png")

    o = run_policy(sim, pc, info, task, S["n_exec"], a.max_steps, on_frame=save)
    with open(f"{ep}/task.txt", "w") as fh:
        fh.write(task)
    log.append(dict(seed=seed, arm=s["arm"], success=o["success"], scored_success=scored.get(seed), steps=o["steps"], **sim.outcome()))
    print("ROLLOUT", json.dumps(log[-1]), flush=True)
    with open(f"{a.out}/meta.json", "w") as fh:
        json.dump(dict(cameras=list(sim.cams), depth_cameras=[], fps=sim.fps), fh)
    with open(f"{a.out}/rollouts.json", "w") as fh:
        json.dump(log, fh, indent=1)
app.close()
