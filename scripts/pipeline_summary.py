#!/usr/bin/env python3
"""Summary of a run_pipeline.sh experiment: closed-loop success per task and condition for the RGB and the RGB-D model
(same seeds, so RGB-D vs RGB is a paired comparison), offline action error per task (RGB-D with depth on / off), and the
end-of-training depth diagnostics.

  python scripts/pipeline_summary.py generalist_dtok pick_place_camo open_drawer
  python scripts/pipeline_summary.py generalist_heat pick_place_camo ... --base generalist_dtok
      a variant (MODELS=rgbd) next to the RGB / RGB-D models of an earlier run with the same tasks and seeds:
      rows rgb, rgbd (the base run) and new_rgbd; paired tests new vs base RGB-D and new vs base RGB
"""
import json
import math
import os
import sys

MODELS, CONDS = ("rgb", "rgbd"), ("normal", "low_contrast")


def arms(exp, base=None):
    """[(label, exp, model)] rows of the tables, and the [(a, b)] label pairs to test (a vs b, paired by seed)."""
    if not base:
        return [(m, exp, m) for m in MODELS], [("rgbd", "rgb")]
    rows = [(m, base, m) for m in MODELS] + [(f"new_{m}", exp, m) for m in MODELS
                                              if os.path.exists(f"runs/{exp}_{m}") or os.path.isdir("results") and any(
                                                  f.startswith(f"closed_{exp}_{m}_") for f in os.listdir("results"))]
    return rows, [(lab, ref) for lab, _, _ in rows if lab.startswith("new_") for ref in ("rgbd", "rgb")]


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


def closed_loop(exp, tasks, base=None):
    print("Closed-loop success (one model per row for ALL tasks; identical seeds in every row; 95% Wilson interval)")
    rows, pairs = arms(exp, base)
    totals = {lab: [0, 0] for lab, _, _ in rows}
    common = {lab: [0, 0] for lab, _, _ in rows}  # normal cells that every row has (fair total when a variant skips cells)
    for task in tasks:
        for cond in CONDS:
            got = {lab: load_closed(e, m, task, cond) for lab, e, m in rows}
            if base and not any(got[lab] for lab, _, _ in rows if lab.startswith("new_")):
                continue  # a cell the variant was not evaluated on
            print(f"\n{task} / {cond}{'  (zero-shot)' if cond == 'low_contrast' else ''}")
            eps = {}
            for lab, _, _ in rows:
                r = got[lab]
                if not r:
                    print(f"  {lab:8s} missing")
                    continue
                s = r["summary"]
                lo, hi = wilson(s["successes"], s["episodes"])
                print(f"  {lab:8s} {s['successes']:>3d}/{s['episodes']:<3d} {s['success_rate']:.2f} [{lo:.2f}, {hi:.2f}]  "
                      f"by arm {s['by_arm']}  step {s.get('step')}")
                eps[lab] = r["episodes"]
                if cond == "normal":
                    totals[lab][0] += s["successes"]
                    totals[lab][1] += s["episodes"]
            if cond == "normal" and len(eps) == len(rows):
                for lab in eps:
                    common[lab][0] += sum(bool(e["success"]) for e in eps[lab])
                    common[lab][1] += len(eps[lab])
            for a, b in pairs:
                if a not in eps or b not in eps:
                    continue
                ok = {k: {e["seed"]: bool(e["success"]) for e in eps[k]} for k in (a, b)}
                x, y, p = mcnemar(ok[a], ok[b])
                line = f"  paired {a} vs {b}: only {a} {x}, only {b} {y}, p = {p:.3f}"
                for arm in ("left", "right"):
                    sub = {k: {e["seed"]: bool(e["success"]) for e in eps[k] if e["arm"] == arm} for k in (a, b)}
                    ax, ay, ap = mcnemar(sub[a], sub[b])
                    line += f"   | {arm}: {ax} vs {ay}, p = {ap:.3f}"
                print(line)
    if len(tasks) > 1:
        print("\nAll tasks, normal: " + "   ".join(f"{k} {s}/{n}" for k, (s, n) in totals.items() if n))
        if base:
            print("Normal cells evaluated for every row: " + "   ".join(f"{k} {s}/{n}" for k, (s, n) in common.items() if n))


def offline(exp, tasks, base=None):
    print("\nOffline action error on held-out demos (open loop; RGB-D with depth on / off, same weights: off should be worse)")
    rows, _ = arms(exp, base)
    rep, model_of = {}, {lab: m for lab, _, m in rows}
    for lab, e, m in rows:
        f = f"results/{e}_offline_tasks_{m}.json"
        if os.path.exists(f):
            rep[lab] = json.load(open(f))["splits"]
    if not rep:
        print("  missing")
        return
    for task in tasks:
        for cond in CONDS:
            cells = []
            for lab in rep:
                sp = [s for k, s in rep[lab].items() if k.startswith(f"{task}/{cond}/")]
                n = sum(s["chunks"] for s in sp)
                if not n:
                    continue
                mean = lambda key: sum(s[key] * s["chunks"] for s in sp) / n  # noqa: E731
                if "mae_depth" not in sp[0]:
                    cells.append(f"{lab} {mean('mae_rgb'):.5f}")
                else:
                    on, off = mean("mae_depth"), mean("mae_no_depth")
                    cells.append(f"{lab} on {on:.5f} off {off:.5f} ({100 * (off / on - 1):+.1f} % without DeFM)")
            print(f"  {task:16s} {cond:13s} " + ("   ".join(cells) if cells else "missing"))
    offline_by_arm(rep, tasks, model_of)


def offline_by_arm(rep, tasks, model_of):
    """Working arm's own joint error (rad, mean of its 7 joints) and gripper error, left vs right, normal condition."""
    if not any("working_arm" in s for r in rep.values() for s in r.values()):
        return                                                    # report from before eval_offline split by arm
    print("\nOffline error of the WORKING arm, normal condition (joints: rad, mean of 7; right / left > 1 = right learned worse)")
    for task in tasks:
        cells = []
        for m in rep:
            key = "mae_rgb" if model_of[m] == "rgb" else "mae_depth"
            got = {}
            for arm in ("left", "right"):
                sp = [s["working_arm"][arm] for k, s in rep[m].items()
                      if k.startswith(f"{task}/normal/") and arm in s.get("working_arm", {})]
                n = sum(s["chunks"] for s in sp)
                if n:
                    got[arm] = tuple(sum(s[f"{key}_{p}"] * s["chunks"] for s in sp) / n for p in ("joints", "grip"))
            if len(got) == 2:
                (lj, lg), (rj, rg) = got["left"], got["right"]
                cells.append(f"{m:8s} joints L {lj:.5f} R {rj:.5f} (x{rj / lj:.2f})  grip L {lg:.4f} R {rg:.4f}")
        print(f"  {task:16s} " + ("   ".join(cells) if cells else "missing"))


def training(exp, base=None):
    rows, _ = arms(exp, base)
    for lab, e, m in rows:
        f = f"runs/{e}_{m}/train_log.jsonl"
        if m != "rgbd" or not os.path.exists(f):
            continue
        recs = [x for x in (json.loads(line) for line in open(f) if line.strip()) if "val_loss" in x]
        if recs:
            r = recs[-1]
            print(f"\n{lab} end of training (step {r.get('step')}): val loss {r['val_loss']}  without DeFM {r.get('val_loss_no_depth')}  "
                  f"attention on DeFM tokens: action {r.get('attn_action')}  rgb {r.get('attn_rgb')}  language {r.get('attn_language')}  "
                  f"(uniform would be {r.get('attn_uniform')})")
            if "val_loss_no_heatmap" in r:
                print(f"  heatmap: val loss without it {r['val_loss_no_heatmap']}  attention on heatmap tokens: action "
                      f"{r.get('heat_action')}  rgb {r.get('heat_rgb')}  language {r.get('heat_language')}  (uniform would be "
                      f"{r.get('heat_uniform')})  heatmap rows on RGB {r.get('heat_reads_rgb')} (uniform {r.get('rgb_uniform')})")
    for lab, e, m in rows:
        f = f"runs/{e}_{m}/selected_checkpoint.txt"
        if os.path.exists(f):
            print(f"evaluated checkpoint {lab}: {open(f).read().strip()}")


def main():
    args, base = sys.argv[1:], None
    if "--base" in args:
        i = args.index("--base")
        base = args[i + 1] if i + 1 < len(args) else None
        args = args[:i] + args[i + 2:]
        if not base:
            raise SystemExit("--base needs an EXP")
    if len(args) < 2:
        raise SystemExit(__doc__)
    exp, tasks = args[0], args[1:]
    closed_loop(exp, tasks, base)
    offline(exp, tasks, base)
    training(exp, base)


if __name__ == "__main__":
    main()
