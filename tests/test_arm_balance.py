"""Left / right balance: seed parity fixes the arm (evaluation), recording alternates the SAVED episodes whatever fails,
and training samples both arms of a task equally."""
import os
import random
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sim"))
from arms import BalancedSeeds, arm_for_seed  # noqa: E402

from defmvla.data import EpisodeDataset, arm_balance_weights, arm_counts  # noqa: E402


def test_consecutive_eval_seeds_split_exactly():
    arms = [arm_for_seed(s) for s in range(2_000_000, 2_000_040)]
    assert arms.count("left") == arms.count("right") == 20


@pytest.mark.parametrize("seed0", [0, 7, 1_000_000, 100_001])
@pytest.mark.parametrize("fail", [0.0, 0.3, 0.7])
def test_recording_alternates_saved_episodes_whatever_fails(seed0, fail):
    rnd = random.Random(seed0)
    for start in ("left", "right"):
        plan, saved, used = BalancedSeeds(seed0, start), [], set()
        while len(saved) < 25:
            seed, arm = plan.next()
            assert arm_for_seed(seed) == arm and seed >= seed0 and seed not in used  # replaying the seed gives the same arm
            used.add(seed)
            if rnd.random() >= fail:
                saved.append(arm)
                plan.saved()
        assert saved[0] == start and all(a != b for a, b in zip(saved, saved[1:]))
        assert saved.count(start) == 13


def test_workers_starting_on_alternate_arms_give_an_exact_total():
    total = {"left": 0, "right": 0}
    for w in range(4):  # collect_parallel.sh: worker w starts left if w is even
        plan = BalancedSeeds(w * 100_000, "left" if w % 2 == 0 else "right")
        for _ in range(25):
            total[plan.next()[1]] += 1
            plan.saved()
    assert total == {"left": 50, "right": 50}


def _ep(task, arm, n):
    return {"base_task": task, "arm": arm, "state": np.zeros((n, 16), np.float32)}


def test_training_weights_balance_arms_within_each_task():
    eps = [_ep("pick", "left", 100), _ep("pick", "left", 120), _ep("pick", "right", 90),  # 220 left vs 90 right frames
           _ep("drawer", "left", 50), _ep("drawer", "right", 60), _ep("drawer", "right", 70)]
    w = arm_balance_weights(eps)
    assert len(w) == len(EpisodeDataset(eps, 4, [], []).index)  # one weight per frame, same order as the dataset
    frame_ep = np.repeat(np.arange(len(eps)), [len(e["state"]) for e in eps])
    mass = {}
    for i, e in enumerate(eps):
        mass[(e["base_task"], e["arm"])] = mass.get((e["base_task"], e["arm"]), 0) + w[frame_ep == i].sum()
    for task, frames in (("pick", 310), ("drawer", 180)):
        assert mass[(task, "left")] == pytest.approx(mass[(task, "right")])
        assert mass[(task, "left")] + mass[(task, "right")] == pytest.approx(frames)  # tasks keep their share
    assert arm_counts(eps) == {"pick": {"left": 2, "right": 1}, "drawer": {"left": 1, "right": 2}}


def test_one_arm_task_keeps_uniform_weights():
    assert np.allclose(arm_balance_weights([_ep("pick", "left", 10), _ep("pick", "left", 5)]), 1.0)
