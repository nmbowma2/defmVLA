"""The heatmap stream: normalised depth -> extra SigLIP images that behave exactly like RGB image tokens.

    pytest -q tests/test_heatmap.py                 # colormap only
    pytest -q -m weights tests/test_heatmap.py      # against the real SmolVLA + DeFM weights
"""

import gc

import pytest

torch = pytest.importorskip("torch")

from defmvla.fusion import depth_heatmap  # noqa: E402


def test_heatmap_colours():
    d = torch.tensor([0.0, 0.05, 0.1, 0.3, 1.0, 5.0, float("nan")]).view(1, 1, 1, -1)
    img = depth_heatmap(d, 0.1, 1.0)[0, :, 0].T  # (pixels, rgb)
    assert img.shape == (7, 3) and img.min() >= 0 and img.max() <= 1
    assert not img[0].any() and not img[6].any()  # no reading -> black
    assert torch.equal(img[1], img[2]) and torch.equal(img[4], img[5])  # out of range clamps to the end colours
    assert img[2, 0] > img[2, 2] and img[4, 2] > img[4, 0]  # near = red end, far = blue end
    assert img[2].sum() > 0 and img[4].sum() > 0  # the end colours are not black


# ------------------------------------------------------------------------------------------------ real weights
lerobot = pytest.importorskip("lerobot")
pytest.importorskip("defm")
import test_depth_attention as ta  # noqa: E402
import test_policy as tp  # noqa: E402
from defmvla.runtime import make_processors, preprocess  # noqa: E402

N = 64
RGB_FRONT, HEAT, DEFM = slice(N, 2 * N), slice(2 * N, 3 * N), slice(3 * N, 4 * N)  # [wrist | front | heat front | DeFM front | ...]
RANGE = {"observation.depth.front": [0.2, 1.0]}


def build(**kw):
    kw.setdefault("heatmap", True)
    kw.setdefault("heatmap_range_m", RANGE)
    kw.setdefault("depth_map", tp.DEPTH_MAP)
    p = tp.build(**kw).eval().float()
    return p, make_processors(p.config, tp.STATS)[0]


@pytest.fixture(scope="module")
def both():
    p, pre = build()
    yield p, pre
    del p
    gc.collect()


def run(p, b):
    with ta.Spy(p) as spy, torch.no_grad():
        p.forward(dict(b))  # training graph
        ta.chunk(p, b)  # inference: prefix cache + denoising steps
    return spy


@pytest.mark.weights
def test_heatmap_tokens_have_rgb_permissions_everywhere(both):
    p, pre = both
    b = preprocess(pre, ta.raw(), tp.DEV)
    spy = run(p, b)
    n_prefix = spy.pos[0][2].shape[1] - tp.H
    shapes = set()
    for mask, rows, cols in spy.masks:
        shapes.add((rows >= n_prefix, cols))
        assert torch.equal(mask[:, :, HEAT], mask[:, :, RGB_FRONT])  # who reads a heatmap token = who reads its RGB token
        if rows >= n_prefix:  # the rows hold the prefix
            assert torch.equal(mask[:, HEAT], mask[:, RGB_FRONT])  # a heatmap token reads what its RGB token reads
            assert mask[:, HEAT, :2 * N].all() and mask[:, :2 * N, HEAT].all()  # RGB <-> heatmap, both ways
            assert mask[:, HEAT, DEFM].any() and mask[:, DEFM, HEAT].any()  # and DeFM, like RGB (default readers / reads)
    assert len(shapes) >= 4  # joint, prefix-only, cross-attention and denoising calls were all checked


@pytest.mark.weights
def test_heatmap_positions(both):
    p, pre = both
    b = preprocess(pre, ta.raw(), tp.DEV)
    spy = run(p, b)
    lang = b["observation.language.attention_mask"].bool().cpu()
    pos = spy.pos[0][2]  # training pass, layer 0
    assert torch.equal(pos[:, HEAT], pos[:, RGB_FRONT]) and pos[0, :2 * N].tolist() == list(range(2 * N))
    assert torch.equal(pos[:, DEFM], pos[:, RGB_FRONT])  # DeFM unchanged
    n_prefix = pos.shape[1] - tp.H
    stock_action_start = 2 * N + lang.sum(1) + 1  # where the actions sit without heatmap / DeFM tokens
    assert torch.equal(pos[:, n_prefix], stock_action_start)
    steps = [x for kind, layer, x in spy.pos if x.shape[1] == tp.H]  # denoising steps
    assert steps and all(torch.equal(s, pos[:, n_prefix:]) for s in steps)


@pytest.mark.weights
def test_sequential_positions_and_attention_probe():
    p, pre = build(heatmap_shared_pos=False)
    b = preprocess(pre, ta.raw(), tp.DEV)
    spy = run(p, b)
    pos = spy.pos[0][2]
    assert pos[0, :3 * N].tolist() == list(range(3 * N))  # the heatmap is one more camera
    assert torch.equal(pos[:, DEFM], pos[:, RGB_FRONT])
    s = p.attention_to_depth(b)
    want = {"attn_action", "attn_rgb", "attn_heatmap", "attn_language", "heat_action", "heat_rgb", "heat_language",
            "heat_reads_rgb", "attn_uniform", "heat_uniform", "rgb_uniform"}
    assert set(s) == want and all(0 < v < 1 for v in s.values())
    del p
    gc.collect()


@pytest.mark.weights
def test_heatmap_only_off_is_stock_and_on_reads_depth():
    p, pre = build(use_depth=False)
    rgb = tp.build(use_depth=False).eval().float()
    b = preprocess(pre, ta.raw(), tp.DEV)
    on = ta.chunk(p, b)
    p.config.heatmap = False
    try:
        off = ta.chunk(p, b)
    finally:
        p.config.heatmap = True
    assert torch.allclose(off, ta.chunk(rgb, b), atol=1e-5)  # heatmap off = the stock RGB policy
    b2 = dict(b, **{"observation.depth.front": b["observation.depth.front"] * 0.7})
    assert not torch.allclose(on, ta.chunk(p, b2), atol=1e-4)  # the actions depend on the depth through the heatmap
    assert not torch.allclose(on, off, atol=1e-4)
    del p, rgb
    gc.collect()
