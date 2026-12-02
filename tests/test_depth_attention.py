"""Rigorous checks of the depth-token attention design, against an independent reference and by behaviour.

Design under test (policy.py): every camera with depth adds 64 depth tokens after the images. Who may attend to whom:

    query \\ key   RGB  depth  language  state  action
    RGB            yes  yes*   yes       -      -
    depth          yes+ yes+   -+        -      -
    language       yes  -*     yes       -      -
    state          yes  -*     yes       yes    -
    action         yes  yes*   yes       yes    causal
    (* = model.depth_readers, default RGB + action;  + = model.depth_reads, default RGB + depth.
     Padding / invalid depth: nobody.)

SmolVLA runs attention in five different shapes, and the mask must be right in every one of them:
    training,  even layers:  [prefix + action] x [prefix + action]          joint self-attention
    training,  odd layers:   prefix x prefix,  then  action x prefix         VLM self-attention + expert cross-attention
    inference, prefill:      prefix x prefix, all 16 layers                  fills the KV cache
    inference, denoise even: action x [cache + action]
    inference, denoise odd:  action x cache
Here every one of those calls, for every sample, every layer and every denoising step, is compared with a mask built
from the table above (not from the code under test). Then the behaviour is checked without looking at masks at all:
what changes when depth changes, layer by layer; training == inference; samples do not see each other; gradients.

    pytest -q -m weights tests/test_depth_attention.py
"""

import gc

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("lerobot")
pytest.importorskip("defm")

import test_policy as tp  # noqa: E402  (same base model, cameras and stats)
from defmvla.runtime import make_processors, preprocess  # noqa: E402

pytestmark = pytest.mark.weights

DEV, H, N, HW = tp.DEV, tp.H, 64, tp.HW
CELL = HW[0] // 8  # pixels of the 96 x 96 test image per token: token (r, c) covers rows 12r..12r+11, columns 12c..12c+11
RANGE = (0.07, 0.9)  # metres; outside = invalid, like the wrist cameras' 7-50 cm
TASKS = ["pick up the mug", "open the top drawer of the white cabinet on the left side of the table", "go"]
GROUP_OF_READER = {"rgb": "rgb", "language": "lang", "state": "state", "action": "act"}
GROUP_OF_SOURCE = {"rgb": "rgb", "depth": "depth", "language": "lang"}


# ------------------------------------------------------------------------------------------------ fixtures / helpers
def build(depth_keys=("front",), readers=None, sources=None):
    dm = {f"observation.images.{c}": f"observation.depth.{c}" for c in depth_keys}
    kw = dict(depth_map=dm, depth_mask_invalid=True, depth_range_m={v: list(RANGE) for v in dm.values()})
    if readers is not None:
        kw["depth_readers"] = readers
    if sources is not None:
        kw["depth_reads"] = sources
    p = tp.build(**kw).eval().float()
    return p, make_processors(p.config, tp.STATS)[0]


def free():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def raw(seed=0, depth_keys=("front",), scale=1.0):
    """3 samples with different text lengths and different invalid depth:
    0: a 2 x 2 token corner of zeros + a 2 x 2 token corner out of range (2 m);  1: left half zero except ONE valid pixel;
    2: no valid depth at all (what depth dropout does to a sample)."""
    g = torch.Generator().manual_seed(seed)
    bs = len(TASKS)
    out = {f"observation.images.{c}": torch.rand(bs, 3, *HW, generator=g) for c in tp.CAMS}
    for c in depth_keys:
        d = torch.rand(bs, 1, *HW, generator=g) * 0.5 + 0.3  # 0.3 - 0.8 m: in range
        d[0, :, :2 * CELL, :2 * CELL] = 0.0
        d[0, :, -2 * CELL:, -2 * CELL:] = 2.0
        d[1, :, :, :HW[1] // 2] = 0.0
        d[1, :, 50, 5] = 0.5  # token (4, 0) has a single valid pixel
        d[2] = 0.0
        valid = d > 0
        out[f"observation.depth.{c}"] = torch.where(valid & (d < 1.0), d * scale, d)  # scale only in-range values
    out.update({"observation.state": torch.randn(bs, tp.S, generator=g), "action": torch.randn(bs, H, tp.A, generator=g),
                "action_is_pad": torch.zeros(bs, H, dtype=torch.bool), "task": list(TASKS)})
    return out


def pick(batch, i):
    return {k: (v[i:i + 1] if torch.is_tensor(v) else v[i:i + 1]) for k, v in batch.items()}


def expected_valid(depth):
    """(B, 64) token validity straight from the raw depth: a token is valid iff any of its pixels is in range."""
    d = depth[:, 0].cpu()
    ok = (d >= RANGE[0]) & (d <= RANGE[1])
    return ok.unflatten(1, (8, CELL)).unflatten(3, (8, CELL)).any(4).any(2).flatten(1)


def layout(policy, batch, depth_keys):
    """Group label and validity of every token of every sample, built from the batch alone."""
    lang = batch["observation.language.attention_mask"].bool().cpu()
    bs, n_lang = lang.shape
    groups = ["rgb"] * (N * len(tp.CAMS)) + ["depth"] * (N * len(depth_keys)) + ["lang"] * n_lang + ["state"] + ["act"] * H
    valid = torch.cat([torch.ones(bs, N * len(tp.CAMS), dtype=torch.bool)]
                      + [expected_valid(batch[f"observation.depth.{c}"]) for c in depth_keys]
                      + [lang, torch.ones(bs, 1 + H, dtype=torch.bool)], 1)
    return groups, valid


def reference_mask(groups, valid, readers, sources):
    reads = {"rgb": {"rgb", "lang"}, "depth": {GROUP_OF_SOURCE[s] for s in sources}, "lang": {"rgb", "lang"},
             "state": {"rgb", "lang", "state"}, "act": {"rgb", "lang", "state", "act"}}
    for r in readers:
        reads[GROUP_OF_READER[r]].add("depth")
    n = len(groups)
    allowed = torch.tensor([[groups[k] in reads[groups[q]] for k in range(n)] for q in range(n)])
    act = torch.tensor([g == "act" for g in groups])
    idx = torch.arange(n)
    causal = ~(act[:, None] & act[None, :]) | (idx[None, :] <= idx[:, None])  # actions: token i reads actions <= i
    return allowed[None] & causal[None] & valid[:, :, None] & valid[:, None, :]


def reference_positions(groups, valid, depth_keys):
    """Every non-depth token sits where stock SmolVLA (no depth) would put it; depth token j at its RGB token's place."""
    keep = torch.tensor([g != "depth" for g in groups])
    pos = torch.zeros(valid.shape, dtype=torch.long)
    pos[:, keep] = torch.cumsum(valid[:, keep].long(), 1) - 1
    starts = [tp.CAMS.index(c) * N for c in depth_keys]
    pos[:, ~keep] = pos[:, torch.cat([torch.arange(s, s + N) for s in starts])]
    return pos


class Spy:
    """Records the mask of every attention call and the position ids of every layer."""

    def __init__(self, policy):
        self.vlm, self.masks, self.pos = policy.model.vlm_with_expert, [], []

    def __enter__(self):
        vlm, inner = self.vlm, self.vlm.eager_attention_forward
        self.inner = inner
        self.attn, self.cross = vlm.forward_attn_layer, vlm.forward_cross_attn_layer

        def attention(mask, bs, hd, q, k, v):
            self.masks.append((mask.detach().cpu().clone(), q.shape[1], k.shape[1]))
            return inner(mask, bs, hd, q, k, v)

        def wrap(fn, kind):
            def f(model_layers, inputs_embeds, layer_idx, position_ids, attention_mask, *a, **k):
                self.pos.append((kind, layer_idx, position_ids.detach().cpu().clone()))
                return fn(model_layers, inputs_embeds, layer_idx, position_ids, attention_mask, *a, **k)
            return f

        vlm.eager_attention_forward = attention
        vlm.forward_attn_layer, vlm.forward_cross_attn_layer = wrap(self.attn, "self"), wrap(self.cross, "cross")
        return self

    def __exit__(self, *exc):
        self.vlm.eager_attention_forward = self.inner
        del self.vlm.forward_attn_layer, self.vlm.forward_cross_attn_layer  # back to the class methods


def fixed_noise(batch, policy, seed=1):
    g = torch.Generator(device=DEV).manual_seed(seed)
    bs = batch["observation.state"].shape[0]
    noise = torch.randn((bs, H, policy.config.max_action_dim), generator=g, device=DEV)
    time = torch.rand(bs, generator=g, device=DEV) * 0.9 + 0.05
    return noise, time


def velocities(policy, batch, noise, time):
    """v_t of the training graph (one joint pass) and of the inference graph (prefix cache + one denoising step), for the
    same noisy actions and time."""
    from lerobot.policies.smolvla.modeling_smolvla import make_att_2d_masks
    from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS

    m, out = policy.model, []
    hook = m.action_out_proj.register_forward_hook(lambda _m, _i, o: out.append(o.detach().float()))
    try:
        with torch.no_grad():
            policy.forward(dict(batch), noise=noise, time=time)
            with policy._depth(batch):
                images, img_masks = policy.prepare_images(batch)
                state, actions = policy.prepare_state(batch), policy.prepare_action(batch)
                x_t = time[:, None, None] * noise + (1 - time[:, None, None]) * actions
                pe, pp, pa = m.embed_prefix(images, img_masks, batch[OBS_LANGUAGE_TOKENS], batch[OBS_LANGUAGE_ATTENTION_MASK],
                                            state=state)
                _, kv = m.vlm_with_expert.forward(attention_mask=make_att_2d_masks(pp, pa), position_ids=torch.cumsum(pp, 1) - 1,
                                                  past_key_values=None, inputs_embeds=[pe, None], use_cache=True)
                m.denoise_step(pp, kv, x_t, time)
    finally:
        hook.remove()
    return out[0], out[1]


def prefix_residuals(policy, batch):
    """Residual stream of the prefix right after attention, per VLM layer: (layers, B, prefix, D)."""
    from lerobot.policies.smolvla.modeling_smolvla import make_att_2d_masks
    from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS

    m, out = policy.model, []
    hooks = [layer.post_attention_layernorm.register_forward_pre_hook(lambda _m, a: out.append(a[0].detach().float().cpu()))
             for layer in policy.text_model.layers[:m.vlm_with_expert.num_vlm_layers]]
    try:
        with torch.no_grad(), policy._depth(batch):
            images, img_masks = policy.prepare_images(batch)
            pe, pp, pa = m.embed_prefix(images, img_masks, batch[OBS_LANGUAGE_TOKENS], batch[OBS_LANGUAGE_ATTENTION_MASK],
                                        state=policy.prepare_state(batch))
            m.vlm_with_expert.forward(attention_mask=make_att_2d_masks(pp, pa), position_ids=torch.cumsum(pp, 1) - 1,
                                      past_key_values=None, inputs_embeds=[pe, None], use_cache=True)
    finally:
        for h in hooks:
            h.remove()
    return torch.stack(out)


def without_depth_rows(res, n_depth):
    """Rows of a with-depth prefix that exist in the no-depth prefix (drop the depth block)."""
    a = N * len(tp.CAMS)
    return torch.cat([res[..., :a, :], res[..., a + n_depth:, :]], -2)


def rel_err(x, ref, rows):
    """Largest difference on the rows that are read, relative to the largest activation of that layer. The residual stream
    of SmolVLM has outlier channels near 2000, where float32 only resolves ~1e-4: a leak shows up near 1e-2, rounding
    below 1e-5."""
    d = (x - ref).abs()[:, rows]
    scale = ref.abs().flatten(1).max(1).values
    return float((d.flatten(1).max(1).values / scale).max())


def chunk(policy, batch):
    noise, _ = fixed_noise(batch, policy)
    return policy.predict_action_chunk(dict(batch), noise=noise).float()


@pytest.fixture(scope="module")
def default():
    p, pre = build()
    yield p, pre
    del p
    free()


# ------------------------------------------------------------------------------------------------ 1. masks, every call
def audit(policy, batch, depth_keys):
    groups, valid = layout(policy, batch, depth_keys)
    ref = reference_mask(groups, valid, policy.config.depth_readers, policy.config.depth_reads)
    ref_pos = reference_positions(groups, valid, depth_keys)
    n_prefix = len(groups) - H
    with torch.no_grad():
        toks = policy.depth_tokens(batch)
    for j, c in enumerate(depth_keys):  # the policy's validity == the one computed here from the raw depth
        got = toks[tp.CAMS.index(c)][1].cpu()
        assert got.equal(valid[:, N * len(tp.CAMS) + j * N:][:, :N]), f"depth validity of {c} differs"

    def check(spy, phase):
        kinds = {}
        for mask, rows, cols in spy.masks:
            if (rows, cols) == (n_prefix + H, n_prefix + H):
                kind, want = "joint", ref
            elif (rows, cols) == (n_prefix, n_prefix):
                kind, want = "prefix", ref[:, :n_prefix, :n_prefix]
            elif (rows, cols) == (H, n_prefix):
                kind, want = "cross", ref[:, n_prefix:, :n_prefix]
            elif (rows, cols) == (H, n_prefix + H):
                kind, want = "step", ref[:, n_prefix:]
            else:
                raise AssertionError(f"{phase}: unexpected attention shape {rows} x {cols} (prefix {n_prefix})")
            kinds[kind] = kinds.get(kind, 0) + 1
            diff = (mask != want).nonzero()
            assert not len(diff), f"{phase} {kind}: {len(diff)} wrong entries, first (sample, query, key) {diff[0].tolist()}: " \
                                  f"{groups[diff[0, 1]] if kind in ('joint', 'prefix') else 'act'} -> {groups[diff[0, 2]]}"
        for kind, _layer, pos in spy.pos:
            if pos.shape[1] == n_prefix + H:
                want = ref_pos
            elif pos.shape[1] == n_prefix:
                want = ref_pos[:, :n_prefix]
            else:
                want = ref_pos[:, n_prefix:]
            keep = valid[:, -pos.shape[1]:]  # positions of padding are never used
            assert torch.equal(pos[keep], want[keep]), f"{phase}: positions differ ({kind} layer {_layer})"
        return kinds

    layers = policy.model.vlm_with_expert.num_vlm_layers
    with torch.no_grad(), Spy(policy) as spy:
        policy.forward(dict(batch))
    assert check(spy, "training") == {"joint": layers // 2, "prefix": layers // 2, "cross": layers // 2}
    with torch.no_grad(), Spy(policy) as spy:
        chunk(policy, batch)
    steps = policy.config.num_steps
    assert check(spy, "inference") == {"prefix": layers, "step": steps * layers // 2, "cross": steps * layers // 2}


def test_every_attention_call_matches_the_table(default):
    p, pre = default
    assert p.config.depth_reads == ["rgb", "depth", "language"] and p.config.depth_readers == ["rgb", "language", "action"]  # the design
    audit(p, preprocess(pre, raw(), DEV), ("front",))


@pytest.mark.parametrize("readers", [[], ["action"], ["rgb", "action"], ["rgb", "language", "state", "action"]])
def test_every_attention_call_matches_the_table_for_other_readers(readers):
    p, pre = build(readers=readers)
    audit(p, preprocess(pre, raw(), DEV), ("front",))
    del p
    free()


@pytest.mark.parametrize("sources", [["rgb", "depth"], ["depth"]])
def test_every_attention_call_matches_the_table_for_other_depth_sources(sources):
    p, pre = build(sources=sources)
    audit(p, preprocess(pre, raw(), DEV), ("front",))
    del p
    free()


def test_bad_settings_are_refused():
    with pytest.raises(ValueError):
        build(sources=["state"])
    with pytest.raises(ValueError):
        build(sources=[])


def test_two_depth_cameras_and_dropout_drop_whole_samples():
    keys = ("wrist", "front")
    p, pre = build(depth_keys=keys)
    b = preprocess(pre, raw(depth_keys=keys), DEV)
    audit(p, b, keys)
    # dropout: a sample loses the depth of all its cameras or of none
    big = preprocess(pre, {k: (torch.cat([v] * 6) if torch.is_tensor(v) else v * 6) for k, v in raw(depth_keys=keys).items()}, DEV)
    p.config.depth_dropout = 0.5
    torch.manual_seed(0)
    try:
        p.train()
        with torch.no_grad():
            (_, vw), (_, vf) = p.depth_tokens(big)
        p.eval()
        with torch.no_grad():
            (_, ew), (_, ef) = p.depth_tokens(big)
    finally:
        p.config.depth_dropout = 0.0
        p.eval()
    has, kept = ew.any(1) | ef.any(1), vw.any(1) | vf.any(1)
    for i in range(len(has)):
        if kept[i]:  # kept: exactly the eval-mode validity on BOTH cameras
            assert vw[i].equal(ew[i]) and vf[i].equal(ef[i]), f"sample {i} kept the depth of only one camera"
    n_drop = int((has & ~kept).sum())
    assert 0 < n_drop < int(has.sum()), n_drop
    del p
    free()


# ------------------------------------------------------------------------------------------------ 2. behaviour
def _policy(default, **kw):
    """The shared default policy, or a freshly built one for another setting (caller frees it)."""
    return (default, False) if not kw else (build(**kw), True)


@pytest.mark.parametrize("readers", [None, ["rgb", "action"]], ids=["default", "language_does_not_read_depth"])
def test_depth_reaches_exactly_whom_it_should_layer_by_layer(default, readers):
    """Change only the depth values (same validity). At layer 0: RGB moves; language moves exactly when it reads depth (the
    default), otherwise it equals the policy without depth; state never reads depth, so it equals the no-depth policy.
    From layer 1 on language moves in both settings (indirectly, through RGB tokens that read depth), and so does state."""
    (p, pre), fresh = _policy(default, **({} if readers is None else {"readers": readers}))
    lang_reads = "language" in p.config.depth_readers
    b1, b2 = preprocess(pre, raw(), DEV), preprocess(pre, raw(scale=0.8), DEV)
    r1, r2 = prefix_residuals(p, b1), prefix_residuals(p, b2)
    p.config.use_depth = False
    try:
        r0 = prefix_residuals(p, b1)
    finally:
        p.config.use_depth = True
    a, n_lang = 2 * N, b1["observation.language.attention_mask"].shape[1]
    lang, state = slice(a + N, a + N + n_lang), slice(a + N + n_lang, a + N + n_lang + 1)
    words = b1["observation.language.attention_mask"].bool().cpu()
    d12 = (r1 - r2).abs()
    lang_d = torch.stack([d12[l, :2][:, lang][words[:2]].max() for l in range(len(r1))])
    print("max change of language tokens per layer when depth changes:", [f"{x:.2e}" for x in lang_d.tolist()])
    for s in (0, 1):
        assert d12[0, s, state].max() == 0, "layer 0: state reads depth"
        moved = d12[0, s, lang][words[s]].max()
        assert (moved > 1e-3) if lang_reads else (moved == 0), f"layer 0: language change {float(moved)} (reads depth: {lang_reads})"
        assert d12[0, s, :a].max() > 1e-3, "layer 0: RGB does not react to depth"
    assert (lang_d[1:] > 1e-4).all(), "expected depth to reach language at every later layer"
    # at layer 0 the rows that do not read depth are exactly the no-depth policy's (so their positions are unchanged too)
    nd = without_depth_rows(r1, N)
    rows = torch.cat([torch.zeros(3, a, dtype=torch.bool), words & (not lang_reads), torch.ones(3, 1, dtype=torch.bool)], 1)
    err = rel_err(nd[:1], r0[:1], rows)
    assert err < 1e-6, err
    # sample 2 has no valid depth: every token at every layer is the no-depth policy's
    rows2 = torch.cat([torch.ones(2 * N, dtype=torch.bool), words[2], torch.ones(1, dtype=torch.bool)])
    err = rel_err(nd[:, 2:], r0[:, 2:], rows2[None])
    assert err < 1e-5, err
    assert d12[:, 2].max() == 0
    if fresh:
        del p
        free()


@pytest.mark.parametrize("sources", [None, ["rgb", "depth"]], ids=["default", "depth_does_not_read_language"])
def test_depth_reads_language_exactly_when_configured(default, sources):
    """Change only the task text. At layer 0 the depth tokens move exactly when they read language (the default); otherwise
    they move only from layer 1 on, through the RGB tokens they read. RGB moves at layer 0 in both (it reads language)."""
    (p, pre), fresh = _policy(default, **({} if sources is None else {"sources": sources}))
    reads = "language" in p.config.depth_reads
    rb = raw()
    other = {**rb, "task": ["close the drawer", "put the red block in the bin on the right", "stop"]}
    b1, b2 = preprocess(pre, rb, DEV), preprocess(pre, other, DEV)
    assert not torch.equal(b1["observation.language.tokens"], b2["observation.language.tokens"])
    r1, r2 = prefix_residuals(p, b1), prefix_residuals(p, b2)
    a = 2 * N
    valid = p.depth_tokens(b1)[1][1].cpu()
    d = (r1 - r2).abs()
    for s in (0, 1):
        moved = d[0, s, a:a + N][valid[s]].max()
        assert (moved > 1e-3) if reads else (moved == 0), f"layer 0: depth change {float(moved)} (reads language: {reads})"
        assert d[0, s, :a].max() > 1e-3, "layer 0: RGB does not react to the text"
        assert d[1, s, a:a + N][valid[s]].max() > 0, "expected the text to reach depth by layer 1"
    if fresh:
        del p
        free()


def test_when_nobody_reads_depth_it_is_the_policy_without_depth():
    """depth_readers=[]: depth tokens still run (they read RGB and depth) but nothing reads them, so every output must
    be that of the same weights without depth tokens, at every layer and in the actions. Catches any position shift."""
    p, pre = build(readers=[])
    b = preprocess(pre, raw(), DEV)
    noise, time = fixed_noise(b, p)
    res, (vt, vi), act = prefix_residuals(p, b), velocities(p, b, noise, time), chunk(p, b)
    p.config.use_depth = False
    try:
        res0, (vt0, vi0), act0 = prefix_residuals(p, b), velocities(p, b, noise, time), chunk(p, b)
    finally:
        p.config.use_depth = True
    words = torch.cat([torch.ones(3, 2 * N, dtype=torch.bool), b["observation.language.attention_mask"].bool().cpu(),
                       torch.ones(3, 1, dtype=torch.bool)], 1)
    err = rel_err(without_depth_rows(res, N), res0, words)
    print(f"no readers vs no depth, relative residual difference {err:.1e}")
    assert err < 1e-5, err
    for x, y in ((vt, vt0), (vi, vi0), (act, act0)):
        assert torch.allclose(x, y, atol=1e-4), float((x - y).abs().max())
    del p
    free()


def test_only_the_expert_reads_depth():
    """depth_readers=[action]: the whole VLM prefix is the no-depth one at every layer; only the actions change."""
    p, pre = build(readers=["action"])
    b = preprocess(pre, raw(), DEV)
    res, act = prefix_residuals(p, b), chunk(p, b)
    p.config.use_depth = False
    try:
        res0, act0 = prefix_residuals(p, b), chunk(p, b)
    finally:
        p.config.use_depth = True
    words = torch.cat([torch.ones(3, 2 * N, dtype=torch.bool), b["observation.language.attention_mask"].bool().cpu(),
                       torch.ones(3, 1, dtype=torch.bool)], 1)
    err = rel_err(without_depth_rows(res, N), res0, words)
    assert err < 1e-5, err
    assert (act[:2] - act0[:2]).abs().max() > 1e-3, "the expert ignores depth"
    assert torch.allclose(act[2], act0[2], atol=1e-4)  # no valid depth in sample 2
    del p
    free()


def test_training_and_inference_compute_the_same_velocity(default):
    """Same noisy actions, same time: the joint training pass and the cached inference step must give the same v_t.
    Tests that masks and positions agree between the two graphs, including the expert's cross-attention layers.
    The policy without depth is the control: it shows how close lerobot's own two graphs are."""
    p, pre = default
    b = preprocess(pre, raw(), DEV)
    noise, time = fixed_noise(b, p)
    vt, vi = velocities(p, b, noise, time)
    p.config.use_depth = False
    try:
        ct, ci = velocities(p, b, noise, time)
    finally:
        p.config.use_depth = True
    gap, control = float((vt - vi).abs().max()), float((ct - ci).abs().max())
    print(f"training vs inference v_t: depth {gap:.2e}, control without depth {control:.2e}")
    assert gap < max(1e-4, 10 * control), (gap, control)
    assert (vt - ct).abs().max() > 1e-3  # and depth does change v_t


def test_samples_do_not_see_each_other(default):
    """Different text lengths and different numbers of valid depth tokens per sample (so different position shifts):
    each sample's v_t in the batch must equal its v_t alone. Sample 2 (no valid depth) must equal the no-depth policy."""
    p, pre = default
    rb = raw()
    b = preprocess(pre, rb, DEV)
    noise, time = fixed_noise(b, p)
    tf32 = torch.backends.cudnn.allow_tf32
    torch.backends.cudnn.allow_tf32 = False  # DeFM's patch-embedding conv in TF32 rounds differently per batch size (~4e-4)
    try:
        _check_samples(p, pre, rb, b, noise, time)
    finally:
        torch.backends.cudnn.allow_tf32 = tf32


def _check_samples(p, pre, rb, b, noise, time):
    vt, vi = velocities(p, b, noise, time)
    for i in range(len(TASKS)):
        bi = preprocess(pre, pick(rb, i), DEV)
        ti, ii = velocities(p, bi, noise[i:i + 1], time[i:i + 1])
        assert torch.allclose(vt[i:i + 1], ti, atol=1e-4), (i, float((vt[i:i + 1] - ti).abs().max()))
        assert torch.allclose(vi[i:i + 1], ii, atol=1e-4), (i, float((vi[i:i + 1] - ii).abs().max()))
    p.config.use_depth = False
    try:
        b2 = preprocess(pre, pick(rb, 2), DEV)
        t2, _ = velocities(p, b2, noise[2:], time[2:])
    finally:
        p.config.use_depth = True
    assert torch.allclose(vt[2:], t2, atol=1e-4), float((vt[2:] - t2).abs().max())


def test_gradients_reach_valid_depth_tokens_only(default):
    """Backward pass: valid depth tokens get gradient, invalid ones exactly none, and a sample without valid depth sends
    nothing at all to the depth projector (no leak through the masked rows or the RMS matching)."""
    p, pre = default
    b = preprocess(pre, raw(), DEV)
    noise, time = fixed_noise(b, p)
    real, leaves = p.depth_tokens, []

    def leaf_tokens(batch):
        out = []
        for tv in real(batch):
            if tv is None:
                out.append(None)
                continue
            t = tv[0].detach().clone().requires_grad_(True)
            leaves.append((t, tv[1]))
            out.append((t, tv[1]))
        return out

    p.depth_tokens = leaf_tokens
    try:
        losses, _ = p.forward(dict(b), noise=noise, time=time, reduction="none")
        losses.sum().backward()
    finally:
        del p.depth_tokens
    t, valid = leaves[0]
    g = t.grad.abs().sum(-1)
    assert (g[~valid] == 0).all(), "invalid depth tokens receive gradient"
    assert (g[valid] > 0).all(), "some valid depth tokens receive no gradient"
    assert g[2].sum() == 0
    # the real projector, sample 2 alone
    p.zero_grad(set_to_none=True)
    p.model.depth_projector.requires_grad_(True)
    losses, _ = p.forward(dict(b), noise=noise, time=time, reduction="none")
    losses[2].backward()
    grads = [q.grad for q in p.model.depth_projector.parameters()]
    assert all(g is None or (g == 0).all() for g in grads), "a sample without valid depth trains the projector"
    p.zero_grad(set_to_none=True)
    losses, _ = p.forward(dict(b), noise=noise, time=time, reduction="none")
    losses[0].backward()
    assert any(q.grad is not None and q.grad.abs().sum() > 0 for q in p.model.depth_projector.parameters())
    p.zero_grad(set_to_none=True)
