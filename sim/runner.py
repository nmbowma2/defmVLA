"""What the Isaac entry points (record_duo, eval_closed_loop, film_*, tune_demo, build_usd) share: starting the app and
running a served policy closed-loop. Importing this module does not start Isaac."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def start_app(width=1280, height=720):
    """Headless SimulationApp; DUO_GPU=<n> pins Isaac (renderer + physics) to one GPU. width / height None = Isaac's
    default window. Call before importing duo_env (or anything else from Isaac)."""
    from isaacsim import SimulationApp

    g = os.environ.get("DUO_GPU")
    cfg = {"active_gpu": int(g), "physics_gpu": int(g), "multi_gpu": False} if g else {}
    cfg["headless"] = True
    if width and height:
        cfg.update(width=width, height=height)
    app = SimulationApp(cfg)
    if HERE not in sys.path:
        sys.path.insert(0, HERE)
    return app


def policy_task(info, arm, task):
    """Language instruction as the policy was trained on it (with the working arm when the checkpoint uses arm_prompt)."""
    return f"{arm} arm: {task}" if info.get("arm_prompt") else task


def run_policy(sim, pc, info, task, n_exec, max_steps, on_frame=None):
    """Roll the served policy out from the current state: query, execute the first n_exec actions of the chunk (one
    per sim step), re-query, until success or max_steps. on_frame(t, (rgb, depth)) gets the first frame (t = 0) and the
    frame after every step; without it frames are only read when the policy is queried.
    Returns dict(success, steps, success_step, latencies, last_action)."""
    obs = sim.images()
    if on_frame:
        on_frame(0, obs)
    t, ok, act, lat = 0, False, None, []
    while t < max_steps and not ok:
        if obs is None:
            obs = sim.images()
        rgb, dep = obs
        acts = pc.act(images={c: rgb[c] for c in info["cameras"]}, depth={c: dep[c] for c in info["depth_cameras"]},
                      state=sim.state(), task=task)
        lat.append(pc.latency_s)
        obs = None
        for act in acts[:n_exec]:
            sim.step(act)
            t += 1
            if on_frame:
                obs = sim.images()
                on_frame(t, obs)
            ok = bool(sim.success())
            if ok or t >= max_steps:
                break
    return dict(success=ok, steps=t, success_step=t if ok else None, latencies=lat, last_action=act)
