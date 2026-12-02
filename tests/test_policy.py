"""Tests against the real SmolVLA + DeFM weights (downloaded on first run; CPU is enough, a GPU is used if free).

They answer the two design questions directly:
  1. mask: exactly the allowed groups attend to depth tokens, in training and in inference; invalid depth cannot leak.
  2. with every depth token masked the policy is numerically the RGB policy, and that is stock SmolVLA.
plus freezing, LoRA save / load / merge.

    pytest -q -m weights
"""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("lerobot")
pytest.importorskip("defm")

from defmvla.runtime import make_features, make_processors, preprocess  # noqa: E402

pytestmark = pytest.mark.weights

BASE = "lerobot/smolvla_base"
DEV = "cuda" if torch.cuda.is_available() and torch.cuda.get_device_properties(0).total_memory > 10 * 2**30 else "cpu"
CAMS, HW, S, A, H = ["wrist", "front"], (96, 96), 8, 7, 8
DEPTH_MAP = {"observation.images.front": "observation.depth.front"}  # depth on the SECOND camera only
STATS = {"observation.state": {"mean": np.zeros(S, np.float32), "std": np.ones(S, np.float32),
                               "min": -np.ones(S, np.float32), "max": np.ones(S, np.float32)},
         "action": {"mean": np.zeros(A, np.float32), "std": np.ones(A, np.float32),
                    "min": -np.ones(A, np.float32), "max": np.ones(A, np.float32)}}


def raw_batch(bs=2, seed=0):
    g = torch.Generator().manual_seed(seed)
    depth = torch.rand(bs, 1, *HW, generator=g) * 0.8 + 0.3
    depth[:, :, :10, :10] = 0.0  # some invalid pixels
    return {"observation.images.wrist": torch.rand(bs, 3, *HW, generator=g),
            "observation.images.front": torch.rand(bs, 3, *HW, generator=g),
            "observation.depth.front": depth,
            "observation.state": torch.randn(bs, S, generator=g),
            "action": torch.randn(bs, H, A, generator=g),
            "action_is_pad": torch.zeros(bs, H, dtype=torch.bool),
            "task": ["pick up the mug"] * bs}


def build(**kw):
    from defmvla.policy import build_policy

    inputs, outputs = make_features(CAMS, HW, S, A)
    kw.setdefault("use_depth", True)
    if kw["use_depth"]:
        kw.setdefault("depth_map", DEPTH_MAP)
    return build_policy(BASE, inputs, outputs, device=DEV, chunk_size=H, n_action_steps=H, empty_cameras=0,
                        depth_dropout=0.0, **kw)


@pytest.fixture(scope="module")
def policy():
    return build(lora_r=8)


@pytest.fixture(scope="module")
def pre(policy):
    return make_processors(policy.config, STATS)[0]


def chunk(policy, batch, seed=0):
    g = torch.Generator(device=DEV).manual_seed(seed)
    noise = torch.randn((batch["observation.state"].shape[0], H, policy.config.max_action_dim), generator=g, device=DEV)
    return policy.predict_action_chunk(dict(batch), noise=noise).float().cpu()


N = 64  # tokens per camera; prefix: [wrist 64 | front 64 | depth of front 64 | language | state]
A0, B0 = 2 * N, 3 * N


@pytest.fixture()
def seen(policy, monkeypatch):
    """The attention masks / position ids the transformer receives (innermost: what our wrapper passes on)."""
    log = []
    vlm = policy.model.vlm_with_expert
    inner = type(vlm).forward
    orig_layer = vlm.forward_attn_layer

    def spy(model_layers, inputs_embeds, layer_idx, position_ids, attention_mask, *a, **k):
        if layer_idx == 0:
            log.append((attention_mask.clone(), position_ids.clone(), [None if e is None else e.shape[1] for e in inputs_embeds]))
        return orig_layer(model_layers, inputs_embeds, layer_idx, position_ids, attention_mask, *a, **k)

    assert inner is not None
    monkeypatch.setattr(vlm, "forward_attn_layer", spy)
    return log


def check_prefix_mask(mask, n_prefix):
    """Every row of the depth columns and of the depth rows, for the first sample."""
    m = mask[0].cpu()
    state = n_prefix - 1
    lang = slice(B0, state)
    real_lang = m[0, lang]  # padding of the text is masked for everybody
    d = slice(A0, B0)
    assert m[:A0, d].all()  # RGB reads depth
    assert m[d, :B0].all() and (m[d, lang] == real_lang).all() and not m[d, state].any()  # depth: RGB, itself, language
    assert m[lang, d][real_lang].all() and not m[lang, d][~real_lang].any()  # real words read depth, padding nothing
    assert not m[state, d].any()  # state does not read depth
    assert m[:A0, :A0].all() and torch.equal(m[0, lang], real_lang) and not m[:state, state].any()  # the rest is stock
    assert m[state, :A0].all() and m[state, state]


def test_attention_mask_and_positions(policy, pre, seen):
    b = preprocess(pre, raw_batch(), DEV)
    policy.eval()
    with torch.no_grad():
        policy.forward(b)
    mask, pos, lens = seen[0]
    n_prefix = lens[0]
    check_prefix_mask(mask, n_prefix)
    act = mask[0, n_prefix:].cpu()
    assert act[:, :B0].all()  # actions read RGB and depth
    assert not mask[0, :n_prefix, n_prefix:].any()  # nothing in the prefix reads the actions
    # depth tokens sit at the positions of their RGB tokens, everything else where it would be without depth
    p = pos[0].cpu()
    assert torch.equal(p[A0:B0], p[N:2 * N]) and p[:A0].tolist() == list(range(A0)) and p[B0] == A0
    seen.clear()
    chunk(policy, b)  # inference: one prefix pass, then denoising steps on the cache
    check_prefix_mask(seen[0][0], seen[0][2][0])
    step_mask, step_pos, step_len = seen[1]
    assert step_len[0] is None and step_mask[0, :, :B0].all()
    assert torch.equal(step_pos[0].cpu(), p[n_prefix:])  # same action positions as in training


def test_readers_config(pre):
    for readers in ([], ["language", "state"], ["rgb", "language", "state", "action"]):
        p = build(depth_readers=readers).eval()
        log = []
        orig = p.model.vlm_with_expert.forward_attn_layer
        p.model.vlm_with_expert.forward_attn_layer = lambda ml, ie, li, pi, am, *a, **k: (log.append((am, ie)), orig(ml, ie, li, pi, am, *a, **k))[1]
        with torch.no_grad():
            p.forward(preprocess(pre, raw_batch(), DEV))
        m, n = log[0][0][0].cpu(), log[0][1][0].shape[1]
        got = {"rgb": m[:A0, A0:B0], "language": m[B0:n - 1, A0:B0], "state": m[n - 1:n, A0:B0], "action": m[n:, A0:B0]}
        words = m[0, B0:n - 1]  # real words only: rows of padded text are masked anyway
        got["language"] = got["language"][words]
        assert {k for k, v in got.items() if v.all()} == set(readers) and all(v.all() or not v.any() for v in got.values())
        del p, orig
    with pytest.raises(ValueError):
        build(depth_readers=["depth"])


def test_masked_depth_is_exactly_no_depth(pre):
    """In float32: in bf16 the two paths round differently (about 0.005 in the actions)."""
    p = build(depth_mask_invalid=True).eval().float()
    b = preprocess(pre, raw_batch(), DEV)
    none = chunk(p, {**b, "observation.depth.front": torch.zeros_like(b["observation.depth.front"])})  # all invalid
    p.config.use_depth = False
    off = chunk(p, b)
    assert torch.allclose(none, off, atol=1e-4), float((none - off).abs().max())


def test_without_depth_it_is_stock_smolvla_and_depth_matters(pre):
    """Float32 again: the two attention implementations round bf16 differently."""
    from lerobot.configs import PreTrainedConfig
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    p = build().eval().float()
    b = preprocess(pre, raw_batch(), DEV)
    on = chunk(p, b)
    closer = chunk(p, {**b, "observation.depth.front": b["observation.depth.front"] * 0.5})
    p.config.use_depth = False
    off = chunk(p, b)
    cfg = PreTrainedConfig.from_pretrained(BASE)
    cfg.input_features, cfg.output_features = p.config.input_features, p.config.output_features
    cfg.chunk_size = cfg.n_action_steps = H
    cfg.empty_cameras, cfg.device = 0, DEV
    del p
    stock = SmolVLAPolicy.from_pretrained(BASE, config=cfg).eval().float()
    ref = chunk(stock, {k: v for k, v in b.items() if "depth" not in k})
    assert torch.allclose(off, ref, atol=1e-3), float((off - ref).abs().max())
    assert (on - off).abs().max() > 1e-2
    assert (closer - on).abs().max() > 1e-3  # different depth gives different actions


def test_invalid_depth_cannot_leak(policy, pre):
    """What an invalid depth token holds must not matter: not to RGB, not to actions."""
    b = preprocess(pre, raw_batch(), DEV)
    policy.eval()
    real = policy.depth_tokens

    def tampered(noise):
        def f(batch):
            out = real(batch)
            t, v = out[1]
            v = v.clone()
            v[:, :20] = False
            t = t.clone()
            t[:, :20] += noise * torch.randn_like(t[:, :20])
            return [None, (t, v)]
        return f

    try:
        policy.depth_tokens = tampered(0.0)
        x = chunk(policy, b)
        policy.depth_tokens = tampered(5.0)
        y = chunk(policy, b)
    finally:
        del policy.depth_tokens
    assert torch.equal(x, y)


def test_only_projector_lora_and_heads_train(policy, pre):
    counts = policy.configure_trainable("lora", train_heads=True)
    assert counts["vlm_trainable"] == 0 and counts["defm_trainable"] == 0
    assert counts["depth_projector_trainable"] > 0 and counts["depth_projector_frozen"] == 0
    assert 0 < counts["expert_trainable"] < 0.1 * counts["expert_frozen"]  # adapters only
    policy.train()
    assert not policy.model.depth_encoder.model.training and not policy.model.vlm_with_expert.vlm.training
    try:
        loss, _ = policy.forward(preprocess(pre, raw_batch(), DEV))
        loss.backward()
        named = dict(policy.named_parameters())
        with_grad = {n for n, p in named.items() if p.grad is not None and p.grad.abs().sum() > 0}
        assert {n for n in named if n.startswith("model.depth_projector.")} <= with_grad  # gradient from the first step
        assert any("lora_" in n for n in with_grad)
        assert not any(n.startswith(("model.vlm_with_expert.vlm.", "model.depth_encoder.")) for n in with_grad)
        assert all(named[n].requires_grad for n in with_grad)
    finally:
        policy.zero_grad(set_to_none=True)
        policy.eval()


def test_sdpa_attention_equals_smolvlas_eager_attention(policy):
    from defmvla.policy import sdpa_attention

    vlm = policy.model.vlm_with_expert
    eager = type(vlm).eager_attention_forward
    nh, nk, hd = vlm.num_attention_heads, vlm.num_key_value_heads, vlm.vlm.config.text_config.head_dim
    torch.manual_seed(0)
    q, k, v = (torch.randn(2, n, h, hd, device=DEV) for n, h in ((7, nh), (11, nk), (11, nk)))
    mask = torch.rand(2, 7, 11, device=DEV) > 0.4
    mask[:, :, 0] = True
    mask[0, 3] = False  # a masked token
    a, b = eager(vlm, mask, 2, hd, q, k, v), sdpa_attention(mask, 2, hd, q, k, v)
    assert a.shape == b.shape and torch.isfinite(b).all()
    rows = mask.any(-1)
    assert torch.allclose(a[rows], b[rows], atol=1e-4)


def test_dropout_and_attention_share(policy, pre):
    b = preprocess(pre, raw_batch(), DEV)
    policy.config.depth_dropout = 0.999999
    try:
        policy.train()
        assert not policy.depth_tokens(b)[1][1].any()
        policy.eval()
        assert policy.depth_tokens(b)[1][1].all()  # off in eval mode
    finally:
        policy.config.depth_dropout = 0.0
    s = policy.attention_to_depth(b)
    assert set(s) == {"attn_action", "attn_rgb", "attn_language", "attn_uniform"} and all(0 < v < 1 for v in s.values())
    assert 0.2 < s["attn_uniform"] < 0.35  # 64 of ~200 tokens
    assert policy.model._probe is None and policy.model._layout is None


def test_save_load_merge_round_trip(policy, pre, tmp_path):
    from defmvla.policy import load_policy
    from defmvla.runtime import load_processors, save_checkpoint

    # make the adapters non-trivial, as after training
    torch.manual_seed(0)
    for n, p in policy.named_parameters():
        if "lora_B" in n:
            p.data.normal_(0, 0.02)
    try:
        b = preprocess(pre, raw_batch(), DEV)
        before = chunk(policy, b)
        pre_, post_ = make_processors(policy.config, STATS)
        ck = str(tmp_path / "ck")
        save_checkpoint(ck, policy, pre_, post_, {"cameras": CAMS, "depth_cameras": ["front"], "image_hw": list(HW)})
    finally:
        for n, p in policy.named_parameters():
            if "lora_B" in n:
                p.data.zero_()

    loaded = load_policy(ck, DEV)
    assert loaded.config.lora_r == 8 and not any(p.requires_grad for p in loaded.parameters())
    pre2, _ = load_processors(ck, loaded.config, DEV)
    b2 = preprocess(pre2, raw_batch(), DEV)
    assert torch.allclose(chunk(loaded, b2), before, atol=1e-4)
    loaded.merge_lora()
    assert loaded.config.lora_r == 0 and not any("lora_" in n for n, _ in loaded.named_parameters())
    assert torch.allclose(chunk(loaded, b2), before, atol=1e-4)


# ------------------------------------------------------------------ backbone LoRA + connector
@pytest.fixture(scope="module", params=[8, 16])
def vlm_policy(request):
    return build(vlm_lora_r=8, vlm_lora_dropout=0.5, vlm_lora_layers=request.param, train_connector=True)


VLM = "model.vlm_with_expert.vlm.model."


def test_vlm_lora_starts_as_the_policy_without_it(vlm_policy, pre):
    b = preprocess(pre, raw_batch(), DEV)
    ref = build(vlm_float32=True, connector_float32=True, vlm_lora_layers=vlm_policy.config.vlm_lora_layers)  # same precision, no adapters (bf16 differs by rounding)
    assert ref.config.vlm_lora_r == 0
    vlm_policy.eval()
    ref.model.depth_projector.load_state_dict(vlm_policy.model.depth_projector.state_dict())
    assert torch.allclose(chunk(vlm_policy, b), chunk(ref.eval(), b), atol=1e-5)  # zero adapters (the projector is random: copied below)


def test_vlm_lora_and_connector_train_and_nothing_else_of_the_vlm(vlm_policy, pre):
    p = vlm_policy
    counts = p.configure_trainable("expert", True, train_connector=True)
    assert counts["vlm_trainable"] > 0 and counts["connector_frozen"] == 0 and counts["connector_trainable"] > 0
    p.train()
    drops = [m for n, m in p.text_model.named_modules() if n.endswith("lora_dropout.default")]
    assert drops and all(d.training for d in drops)  # lerobot's vlm.eval() must not switch them off
    assert not p.model.depth_encoder.model.training
    try:
        loss, _ = p.forward(preprocess(pre, raw_batch(), DEV))
        loss.backward()
        named = dict(p.named_parameters())
        got = {n for n, q in named.items() if q.grad is not None and q.grad.abs().sum() > 0}
        # B starts at zero, so the first gradient reaches lora_B only; every adapter must get one (no dead adapters)
        adapters = {n for n in named if n.startswith(VLM + "text_model") and "lora_B" in n}
        assert adapters and adapters <= got
        assert {int(n.split(".layers.")[1].split(".")[0]) for n in adapters} == set(range(16 - p.config.vlm_lora_layers, 16))
        assert any(n.startswith(VLM + "connector") for n in got) and "model.depth_projector.fc1.weight" in got
        assert all(n.startswith(VLM + "connector") or "lora_" in n for n in got if n.startswith(VLM))
        groups = {g["name"]: g for g in p.param_groups(1e-4, 4.0, 0.5)}
        assert groups["vlm"]["lr"] == pytest.approx(5e-5)
        assert sum(len(g["params"]) for g in groups.values()) == sum(q.requires_grad for q in p.parameters())
    finally:
        p.zero_grad(set_to_none=True)
        p.eval()


def test_vlm_lora_save_load_merge_reload(vlm_policy, pre, tmp_path):
    from defmvla.policy import load_policy
    from defmvla.runtime import save_checkpoint

    p = vlm_policy
    torch.manual_seed(0)
    for n, q in p.named_parameters():
        if "lora_B" in n:
            q.data.normal_(0, 0.02)
        elif n.startswith(VLM + "connector"):
            q.data += 1e-4 * torch.randn_like(q)  # too small for bf16 to keep exactly
    b = preprocess(pre, raw_batch(), DEV)
    before = chunk(p, b)
    ck, dep = str(tmp_path / "ck"), str(tmp_path / "dep")
    save_checkpoint(ck, p, *make_processors(p.config, STATS), {})
    loaded = load_policy(ck, DEV)
    assert loaded.config.vlm_lora_r == 8 and torch.allclose(chunk(loaded, b), before, atol=1e-4)
    loaded.merge_lora()
    assert loaded.config.vlm_lora_r == 0 and not any("lora_" in n for n, _ in loaded.named_parameters())
    merged = chunk(loaded, b)
    loaded.save_pretrained(dep)  # what merge_for_deploy.py does; the reload is what gets deployed
    del loaded
    again = chunk(load_policy(dep, DEV), b)
    assert torch.allclose(again, merged, atol=1e-5) and torch.allclose(merged, before, atol=5e-3)
