"""Which arm works in an episode, balanced left / right (pure Python, no Isaac).

The seed fixes the arm: even seed = left, odd = right (arm_for_seed). So consecutive seeds alternate, and any N consecutive
seeds give an exact split (N even: N/2 each), e.g. the 40 closed-loop seeds 2,000,000.. give 20 left / 20 right, the same
for every model. Replaying a seed (sim/film_rollout.py, sim/film_seeds.py) gets the same arm and layout.

Recording skips failed attempts, so consecutive seeds alone would let failures tilt the saved split. BalancedSeeds makes
the SAVED episodes alternate instead: the next attempt is for the arm whose turn it is, on the next unused seed of that
arm's parity. A failure is retried on that arm (a new seed), so a worker's saved episodes split ceil/floor(N/2), and
workers that start on alternate arms (collect_parallel.sh: even workers left, odd right) give an exact total split.
"""
ARMS = ("left", "right")


def arm_for_seed(seed: int) -> str:
    return ARMS[int(seed) % 2]


def other(arm: str) -> str:
    return "right" if arm == "left" else "left"


class BalancedSeeds:
    """next() -> (seed, arm) of the next attempt; saved() after a successful one (the turn passes to the other arm)."""

    def __init__(self, seed0: int, start: str = "left"):
        if start not in ARMS:
            raise ValueError(f"start must be one of {ARMS}")
        seed0 = int(seed0)
        self.turn = start
        self.next_seed = {arm: seed0 + ((i - seed0) % 2) for i, arm in enumerate(ARMS)}  # first seed >= seed0 of each parity

    def next(self):
        seed = self.next_seed[self.turn]
        self.next_seed[self.turn] += 2
        return seed, self.turn

    def saved(self):
        self.turn = other(self.turn)
