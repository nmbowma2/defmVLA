#!/usr/bin/env python3
"""Summary of a run_pipeline.sh experiment: closed-loop success per task and condition for the RGB and the RGB-D model
(same seeds, so RGB-D vs RGB is a paired comparison), offline action error per task (RGB-D with depth on / off), and the
end-of-training depth diagnostics.

  python scripts/pipeline_summary.py generalist_dtok pick_place_camo open_drawer
"""
import json
import math
import os
import sys

MODELS, CONDS = ("rgb", "rgbd"), ("normal", "low_contrast")


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def mcnemar(a, b):
    """a, b: {seed: bool}. (only a succeeds, only b succeeds, exact two-sided p) over the common seeds."""
    ks = a.keys() & b.keys()
    x, y = sum(a[k] and not b[k] for k in ks), sum(b[k] and not a[k] for k in ks)
    n = x + y
    return x, y, (min(1.0, 2 * sum(math.comb(n, i) for i in range(min(x, y) + 1)) / 2**n) if n else 1.0)


def load_closed(exp, m, task, cond):
    f = f"results/closed_{exp}_{m}_{task}_{cond}.json"
    return json.load(open(f)) if os.path.exists(f) else None


def closed_loop(exp, tasks):
    print("Closed-loop success (one model per row for ALL tasks; identical seeds in every row; 95% Wilson interval)")
    totals = {m: [0, 0] for m in MODELS}
    for task in tasks:
        for cond in CONDS:
            print(f"\n{task} / {cond}{'  (zero-shot)' if cond == 'low_contrast' else ''}")
            eps = {}
            for m in MODELS:
                r = load_closed(exp, m, task, cond)
                if not r:
                    print(f"  {m:5s} missing")
                    continue
                s = r["summary"]
                lo, hi = wilson(s["successes"], s["episodes"])
                print(f"  {m:5s} {s['successes']:>3d}/{s['episodes']:<3d} {s['success_rate']:.2f} [{lo:.2f}, {hi:.2f}]  "
                      f"by arm {s['by_arm']}  step {s.get('step')}")
                eps[m] = r["episodes"]
                if cond == "normal":
                    totals[m][0] += s["successes"]
                    totals[m][1] += s["episodes"]
            if len(eps) == 2:
                ok = {m: {e["seed"]: bool(e["success"]) for e in eps[m]} for m in MODELS}
                x, y, p = mcnemar(ok["rgbd"], ok["rgb"])
                line = f"  paired: only RGB-D {x}, only RGB {y}, p = {p:.3f}"
                for arm in ("left", "right"):
                    sub = {m: {e["seed"]: bool(e["success"]) for e in eps[m] if e["arm"] == arm} for m in MODELS}
                    ax, ay, ap = mcnemar(sub["rgbd"], sub["rgb"])
                    line += f"   | {arm}: {ax} vs {ay}, p = {ap:.3f}"
                print(line)
    if len(tasks) > 1:
        print("\nAll tasks, normal: " + "   ".join(f"{m} {k}/{n}" for m, (k, n) in totals.items() if n))


def offline(exp, tasks):
    print("\nOffline action error on held-out demos (open loop; RGB-D with depth on / off, same weights: off should be worse)")
    rep = {}
    for m in MODELS:
        f = f"results/{exp}_offline_tasks_{m}.json"
        if os.path.exists(f):
            rep[m] = json.load(open(f))["splits"]
    if not rep:
        print("  missing")
        return
    for task in tasks:
        for cond in CONDS:
            cells = []
            for m in MODELS:
                sp = [s for k, s in rep.get(m, {}).items() if k.startswith(f"{task}/{cond}/")]
                n = sum(s["chunks"] for s in sp)
                if not n:
                    continue
                mean = lambda key: sum(s[key] * s["chunks"] for s in sp) / n  # noqa: E731
                if m == "rgb":
                    cells.append(f"RGB {mean('mae_rgb'):.5f}")
                else:
                    on, off = mean("mae_depth"), mean("mae_no_depth")
                    cells.append(f"RGB-D on {on:.5f} off {off:.5f} ({100 * (off / on - 1):+.1f} % without depth)")
            print(f"  {task:16s} {cond:13s} " + ("   ".join(cells) if cells else "missing"))
    offline_by_arm(rep, tasks)


def offline_by_arm(rep, tasks):
    """Working arm's own joint error (rad, mean of its 7 joints) and gripper error, left vs right, normal condition."""
    if not any("working_arm" in s for r in rep.values() for s in r.values()):
        return                                                    # report from before eval_offline split by arm
    print("\nOffline error of the WORKING arm, normal condition (joints: rad, mean of 7; right / left > 1 = right learned worse)")
    for task in tasks:
        cells = []
        for m in MODELS:
            key = "mae_rgb" if m == "rgb" else "mae_depth"
            got = {}
            for arm in ("left", "right"):
                sp = [s["working_arm"][arm] for k, s in rep.get(m, {}).items()
                      if k.startswith(f"{task}/normal/") and arm in s.get("working_arm", {})]
                n = sum(s["chunks"] for s in sp)
                if n:
                    got[arm] = tuple(sum(s[f"{key}_{p}"] * s["chunks"] for s in sp) / n for p in ("joints", "grip"))
            if len(got) == 2:
                (lj, lg), (rj, rg) = got["left"], got["right"]
                cells.append(f"{m.upper():5s} joints L {lj:.5f} R {rj:.5f} (x{rj / lj:.2f})  grip L {lg:.4f} R {rg:.4f}")
        print(f"  {task:16s} " + ("   ".join(cells) if cells else "missing"))


def training(exp):
    f = f"runs/{exp}_rgbd/train_log.jsonl"
    if os.path.exists(f):
        recs = [x for x in (json.loads(line) for line in open(f) if line.strip()) if "val_loss" in x]
        if recs:
            r = recs[-1]
            print(f"\nend of training (step {r.get('step')}): val loss {r['val_loss']}  without depth {r.get('val_loss_no_depth')}  "
                  f"attention on depth tokens: action {r.get('attn_action')}  rgb {r.get('attn_rgb')}  language {r.get('attn_language')}  "
                  f"(uniform would be {r.get('attn_uniform')})")
    for m in MODELS:
        f = f"runs/{exp}_{m}/selected_checkpoint.txt"
        if os.path.exists(f):
            print(f"evaluated checkpoint {m}: {open(f).read().strip()}")


def main():
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    exp, tasks = sys.argv[1], sys.argv[2:]
    closed_loop(exp, tasks)
    offline(exp, tasks)
    training(exp)


if __name__ == "__main__":
    main()
