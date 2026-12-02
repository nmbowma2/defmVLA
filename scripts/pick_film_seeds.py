#!/usr/bin/env python3
"""Print seeds worth filming, from the paired scores: per arm up to 2 where only RGB-D won, then 1 only-RGB, both-fail, both-win.

  python scripts/pick_film_seeds.py generalist_dtok open_drawer low_contrast      (EXP TASK CONDITION)
"""
import json
import sys

exp, task, cond = sys.argv[1:4]
A, B = ({e["seed"]: e for e in json.load(open(f"results/closed_{exp}_{m}_{task}_{cond}.json"))["episodes"]} for m in ("rgb", "rgbd"))
out = []
for arm in ("right", "left"):
    for want, k in (((False, True), 2), ((True, False), 1), ((False, False), 1), ((True, True), 1)):
        out += [s for s in sorted(A.keys() & B.keys()) if A[s]["arm"] == arm and (A[s]["success"], B[s]["success"]) == want][:k]
print(*out)
