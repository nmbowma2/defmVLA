"""Re-run closed-loop evaluation episodes and save the policy's successful rollouts as frames for scripts/make_video.py.

Runs next to a policy server (scripts/serve_policy.py). Takes seeds that succeeded in --results, re-runs them with the same
seed, and keeps --count rollouts that succeed again (a re-run may differ slightly from the scored one). Failures are not saved.
"""
import argparse
import json
import os

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--results", required=True, help="results/closed_*.json from eval_closed_loop.py")
ap.add_argument("--out", required=True, help="new directory for the frames")
ap.add_argument("--port", type=int, default=6041)
ap.add_argument("--count", type=int, default=1)
ap.add_argument("--max-tries", type=int, default=6)
ap.add_argument("--arm", default=None, choices=["left", "right"])
ap.add_argument("--max-steps", type=int, default=240)
ap.add_argument("--hold", type=int, default=15, help="frames to keep after success (arm holds still)")
a = ap.parse_args()
if os.path.exists(a.out):
    raise SystemExit(f"{a.out} already exists, choose another --out")
with open(a.results) as fh:
    R = json.load(fh)
S = R["summary"]
cand = sorted((e for e in R["episodes"] if e["success"] and a.arm in (None, e["arm"])), key=lambda e: e["steps"])
print("successful seeds:", [(e["seed"], e["arm"]) for e in cand], flush=True)

from runner import policy_task, run_policy, start_app

app = start_app()
import numpy as np
from PIL import Image
from defmvla.client import PolicyClient
from duo_env import DuoSim

sim = DuoSim(variant=S["variant"], condition=S["condition"], scenario=S["scenario"], cameras_yaml=S.get("cameras_yaml"))
pc = PolicyClient(port=a.port, host="localhost", square=S.get("square", 640))   # the rig / crop the episodes were scored with
info = pc.info()
saved = 0
for e in cand[: a.max_tries]:
    if saved >= a.count:
        break
    s = sim.reset(e["seed"])   # arm=None as in the evaluation: passing the arm skips a random draw and moves the cube
    pc.reset(seed=e["seed"])
    task = policy_task(info, s["arm"], S["task"])
    frames = []
    o = run_policy(sim, pc, info, task, S["n_exec"], a.max_steps, on_frame=lambda t, f: frames.append(f))
    print(f"seed {e['seed']} arm {s['arm']}: {'SUCCESS' if o['success'] else 'failed'} after {o['steps']} steps", flush=True)
    if not o["success"]:
        continue
    for _ in range(a.hold):
        sim.step(o["last_action"])
        frames.append(sim.images())
    ep = os.path.join(a.out, f"episode_{saved:06d}")
    for c in frames[0][0]:
        os.makedirs(f"{ep}/rgb.{c}")
        os.makedirs(f"{ep}/depth.{c}")
        for i, (rgb, dep) in enumerate(frames):
            Image.fromarray(rgb[c]).save(f"{ep}/rgb.{c}/{i:06d}.png")              # sim.images(): uint8 RGB, finite depth
            Image.fromarray(np.clip(dep[c] * 1000, 0, 65535).astype(np.uint16)).save(f"{ep}/depth.{c}/{i:06d}.png")
    with open(f"{ep}/task.txt", "w") as fh:
        fh.write(task)
    with open(f"{a.out}/meta.json", "w") as fh:
        json.dump(dict(cameras=list(frames[0][0]), depth_cameras=list(frames[0][1]), fps=sim.fps), fh)
    saved += 1
print(f"saved {saved} successful rollout(s) to {a.out}", flush=True)
app.close()
