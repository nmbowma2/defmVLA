"""SmolVLA with separate DeFM depth tokens and a custom attention mask (lerobot 0.6.1).

What changes relative to stock SmolVLA
--------------------------------------
Stock:   [image tokens | language | state] -> VLM -> action expert
Here:    [image tokens | DEPTH tokens | language | state]: for every camera in `depth_map`
             depth -> frozen DeFM -> DepthProjector -> 64 tokens, at the size (RMS) of that camera's RGB tokens.
Nothing is added to the RGB tokens: no fusion, no gate.

Who reads whom (rows = the token that attends; x = allowed). `depth_readers` sets the depth column, `depth_reads` the
depth row:
                RGB   depth  language  state  action
    RGB          x      x       x
    depth        x      x       x
    language     x      x       x
    state        x              x        x
    action       x      x       x        x      x      (action -> action / state as in stock SmolVLA)
Depth that is invalid or dropped is masked out of every column, so it cannot influence anything.

Each depth token takes the position id of its RGB token (same camera, same image region) and all other tokens keep the
positions they have without depth. With every depth token masked the policy is therefore the RGB policy.

SmolVLA's own code runs unmodified: `embed_prefix` is wrapped to insert the tokens, the transformer's `forward` is wrapped to
edit the attention mask and the position ids it receives. Training and inference both go through these two wrappers.

Heatmap stream (`heatmap`, independent of the DeFM stream; either, both or neither)
-----------------------------------------------------------------------------------
    [RGB images | HEATMAP images | DeFM tokens | language | state]
For every camera in `depth_map` its depth becomes a normalised heatmap image (fixed per-camera range, inverse depth,
turbo) that is appended to SmolVLA's image list, so it goes through the same frozen SigLIP + connector as RGB and is an
image token in every respect: it attends to / is attended by exactly what RGB is (the "RGB" row and column above). With
`heatmap_shared_pos` each heatmap token takes the position id of the RGB token of the same image region (a soft RoPE prior,
nothing is tied or fused); off = sequential positions, like one more camera.

Trainable / frozen
------------------
frozen:     SigLIP, DeFM, the VLM's own text weights
trainable:  DepthProjector, the action expert (LoRA adapters or all of it), optionally the small state / action / time
            projections, the connector (image projector, all of it) and LoRA adapters on the attention of the last
            `vlm_lora_layers` VLM text layers
"""

from __future__ import annotations

import contextlib
import dataclasses
import logging
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor, nn

from lerobot.configs import PreTrainedConfig
from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

from .fusion import DeFMEncoder, DepthProjector, depth_heatmap, match_rms, resize_depth_like_rgb, resize_rgb_antialias

READERS = ("rgb", "language", "state", "action")  # may read depth (depth_readers)
DEPTH_SOURCES = ("rgb", "depth", "language")  # depth may read (depth_reads)
log = logging.getLogger(__name__)

HEADS = ("state_proj", "action_in_proj", "action_out_proj", "action_time_mlp_in", "action_time_mlp_out")
TRAIN_MODES = ("lora", "expert", "none")


@PreTrainedConfig.register_subclass("smolvla_depth")
@dataclass
class DepthSmolVLAConfig(SmolVLAConfig):
    # --- depth branch -------------------------------------------------------------------------------
    use_depth: bool = True  # False = stock SmolVLA architecture (the RGB-only baseline, same code path)
    # RGB feature -> depth batch key, e.g. {"observation.images.wrist": "observation.depth.wrist"}.
    # The depth map must be pixel-aligned with that RGB image (same camera, same resolution).
    depth_map: dict[str, str] = field(default_factory=dict)
    defm_variant: str = "defm_vit_s14"
    defm_input_size: int = 448  # 448 / 14 = 32 x 32 DeFM patches = 4 x 4 per SmolVLA image token (8 x 8)
    defm_weights_path: str | None = None  # local .pth; None = Hugging Face Hub (leggedrobotics/defm)
    defm_pretrained: bool = True  # set False by load_policy: the checkpoint already holds the DeFM weights
    depth_pool: str = "unshuffle"  # "unshuffle" | "avg"
    depth_hidden: int = 1024
    depth_max_m: float = 0.0  # > 0: clamp depth to this range before DeFM (keeps DeFM's per-image channel stable)
    # Which groups of tokens may attend to depth tokens. State does not (stock: state reads only the prefix images / text).
    depth_readers: list[str] = field(default_factory=lambda: ["rgb", "language", "action"])
    # Which groups depth tokens may attend to. With language both ways, the instruction can pick out what in the depth
    # matters for the task (cube vs drawer handle) and the words can carry geometry.
    depth_reads: list[str] = field(default_factory=lambda: ["rgb", "depth", "language"])
    depth_dropout: float = 0.25  # training: mask all depth tokens of a sample with this probability
    depth_noise_m: float = 0.0  # training: Gaussian noise (std, metres) on valid depth pixels

    # Full-resolution pipeline (off = the behaviour of earlier checkpoints, which keep working unchanged):
    # depth outside [near, far] metres becomes 0 = invalid, per depth key, e.g. {"observation.depth.left_wrist": [0.07, 0.5]}
    depth_range_m: dict[str, list[float]] = field(default_factory=dict)
    depth_mask_invalid: bool = False  # DeFM scales over valid pixels only; depth tokens without any valid pixel are masked
    # Resize the stored frame once per encoder: RGB antialiased to SigLIP's size, depth straight to DeFM's size.
    native_resize: bool = False

    # --- heatmap stream: normalised depth as extra SigLIP images (the DeFM stream above is unaffected) -----
    heatmap: bool = False  # for every camera in depth_map: depth -> heatmap image -> SigLIP -> connector
    # per depth key [near, far] metres: inverse depth over this range -> turbo; outside clamps to the end colours
    heatmap_range_m: dict[str, list[float]] = field(default_factory=dict)
    heatmap_shared_pos: bool = True  # heatmap token = position id of its RGB token; False = sequential

    # --- LoRA on the action expert (0 = no adapters) -------------------------------------------------
    lora_r: int = 0
    lora_alpha: int = 32
    lora_dropout: float = 0.0
    lora_targets: list[str] = field(default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj"])
    # smolvla_base stores most of the action expert in bfloat16 and lerobot keeps (and trains) it that way.
    # Here the expert's weights are held in float32 (the cast is exact): optimizer updates and LoRA deltas
    # smaller than bf16's 8-bit mantissa are not rounded away, and merging LoRA for deployment is exact.
    # Under autocast the forward pass still runs in bf16. The frozen VLM stays bfloat16.
    expert_float32: bool = True

    # --- LoRA on the VLM backbone: attention of the last `vlm_lora_layers` text layers (0 = no adapters) ---
    # Depth tokens join after SigLIP and the connector, so only the text layers process them.
    vlm_lora_r: int = 0
    vlm_lora_alpha: int = 32
    vlm_lora_dropout: float = 0.0
    vlm_lora_layers: int = 8
    vlm_lora_targets: list[str] = field(default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj"])
    # Same reason as expert_float32. Both stay true after merging: a checkpoint must be rebuilt in the precision
    # its weights were saved in, or the merged / trained weights would be rounded to bf16 on load.
    vlm_float32: bool = False  # the VLM layers that carry (or carried) adapters
    connector_float32: bool = False  # the connector, when it is (or was) trained

    def __post_init__(self):
        super().__post_init__()
        for k, r in self.depth_range_m.items():
            if k not in self.depth_map.values() and self.use_depth:
                raise ValueError(f"depth_range_m key {k!r} is not a depth key of depth_map {self.depth_map}")
            if len(r) != 2 or not 0 <= r[0] < r[1]:
                raise ValueError(f"depth_range_m[{k!r}] must be [near, far] in metres, got {r}")
        if self.depth_pool not in ("unshuffle", "avg"):
            raise ValueError(f"depth_pool must be 'unshuffle' or 'avg', got {self.depth_pool!r}")
        bad = set(self.depth_readers) - set(READERS)
        if bad:
            raise ValueError(f"depth_readers may contain {READERS}, got {sorted(bad)}")
        bad = set(self.depth_reads) - set(DEPTH_SOURCES)
        if bad or not self.depth_reads:
            raise ValueError(f"depth_reads must be a non-empty subset of {DEPTH_SOURCES}, got {self.depth_reads}")
        if not 0.0 <= self.depth_dropout < 1.0:
            raise ValueError("depth_dropout must be in [0, 1)")
        if self.heatmap:
            missing = set(self.depth_map.values()) - set(self.heatmap_range_m)
            if not self.depth_map or missing:
                raise ValueError(f"heatmap needs depth_map and a heatmap_range_m for every depth key, missing {sorted(missing)}")
            for k, r in self.heatmap_range_m.items():
                if len(r) != 2 or not 0 < r[0] < r[1]:
                    raise ValueError(f"heatmap_range_m[{k!r}] must be [near, far] metres with 0 < near < far, got {r}")


def sdpa_attention(mask, batch_size, head_dim, q, k, v):
    """Same result as SmolVLA's `eager_attention_forward` (checked in the tests), but it does not keep the attention matrices
    for the backward pass: with the longer depth prefix those no longer fit a 24 GB GPU at batch 32."""
    groups = q.shape[2] // k.shape[2]
    q = q.float().transpose(1, 2)
    k = k.float().repeat_interleave(groups, dim=2).transpose(1, 2)
    v = v.repeat_interleave(groups, dim=2).transpose(1, 2)
    mask = mask | ~mask.any(-1, keepdim=True)  # rows of masked tokens see nothing: avoid 0 / 0, nobody reads their output
    with torch.autocast(device_type=q.device.type, enabled=False):
        out = F.scaled_dot_product_attention(q, k, v.float(), attn_mask=mask[:, None], scale=head_dim**-0.5)
    return out.to(v.dtype).transpose(1, 2).reshape(batch_size, -1, q.shape[1] * head_dim)


class DepthSmolVLAPolicy(SmolVLAPolicy):
    config_class = DepthSmolVLAConfig
    name = "smolvla_depth"

    def __init__(self, config: DepthSmolVLAConfig, **kwargs):
        super().__init__(config, **kwargs)
        m = self.model
        m._depth_tok = None  # per-forward list of (tokens, valid), aligned with the image list
        m._layout = None  # where the token groups sit in the current prefix, set by embed_prefix
        m._probe = None  # dict: collect attention statistics (see attention_to_depth)
        m._heat = None  # per-forward: for each appended heatmap image, the index of its RGB image (set by prepare_images)
        if config.use_depth or config.heatmap:
            unknown = set(config.depth_map) - set(config.image_features)
            if not config.depth_map or unknown:
                raise ValueError(f"depth_map must map RGB features of the policy to depth keys; unknown RGB keys "
                                 f"{sorted(unknown)}, image features {list(config.image_features)}")
        if config.use_depth:
            m.depth_encoder = DeFMEncoder(config.defm_variant, config.defm_pretrained, config.defm_weights_path,
                                          config.defm_input_size)
            m.depth_projector = DepthProjector(m.depth_encoder.out_channels, m.depth_encoder.grid,
                                         self.image_token_grid(), m.vlm_with_expert.config.text_config.hidden_size,
                                         hidden=config.depth_hidden, pool=config.depth_pool)
        if config.use_depth or config.heatmap:
            self._install_hooks()
        if config.expert_float32:
            self.expert.float()
        if config.vlm_float32:
            for layer in {i for i, _ in self._vlm_lora_sites()}:
                self.text_model.layers[layer].float()  # whole layer, so it also runs without autocast
        if config.connector_float32:
            connector = m.vlm_with_expert.get_vlm_model().connector
            connector.float()  # SigLIP hands over bf16; without autocast the dtypes would not match
            connector.register_forward_pre_hook(lambda _m, args: (args[0].float(),))
        if config.lora_r > 0:
            self._inject_lora()
        if config.vlm_lora_r > 0:
            self._inject_vlm_lora()

    def train(self, mode: bool = True):
        """lerobot puts the whole VLM in eval mode when train_expert_only is set, which would silently switch off
        the dropout of the VLM adapters."""
        super().train(mode)
        for n, mod in self.text_model.named_modules():
            if n.endswith("lora_dropout.default"):
                mod.train(mode)
        return self

    # ------------------------------------------------------------------ token-count bookkeeping
    def image_token_grid(self) -> int:
        """Side of the square token grid one image becomes (8 for SmolVLM2-500M at 512 px: 32 x 32 SigLIP
        patches, pixel-shuffled 4 x 4 -> 8 x 8 = 64 tokens)."""
        vcfg = self.model.vlm_with_expert.config
        size = self.config.resize_imgs_with_padding
        if size is None:
            side = vcfg.vision_config.image_size
        else:
            if size[0] != size[1]:
                raise ValueError(f"depth tokens need a square SmolVLA input, got resize_imgs_with_padding={size}")
            side = size[0]
        patches = side // vcfg.vision_config.patch_size
        if patches % vcfg.scale_factor:
            raise ValueError(f"{patches} patches per side is not divisible by the connector scale {vcfg.scale_factor}")
        return patches // vcfg.scale_factor

    def _install_hooks(self):
        m, vlm, readers = self.model, self.model.vlm_with_expert, set(self.config.depth_readers)
        sources = set(self.config.depth_reads)
        stock_embed, stock_forward = m.embed_prefix, vlm.forward
        n = self.image_token_grid() ** 2

        def embed_prefix(images, img_masks, lang_tokens, lang_masks, state=None):
            embs, pad, att = stock_embed(images, img_masks, lang_tokens, lang_masks, state=state)
            m._layout = None
            heat = m._heat or []
            if m._depth_tok is None and not heat:
                return embs, pad, att
            lead = m.global_image_start_token.numel() if m.add_image_special_tokens else 0
            tail = m.image_end_token.numel() if m.add_image_special_tokens else 0
            block, n_lang = lead + n + tail, lang_masks.shape[1]
            bsize, length, dim = embs.shape
            a = len(images) * block  # the depth tokens go right after the images (the heatmap images are images)
            h0 = a - len(heat) * block  # the heatmap images are the last ones
            n_state = length - a - n_lang
            if (len(m._depth_tok or []) + len(heat) > len(images) or n_state < 1 or n_state > 2 or m.prefix_length > 0
                    or (heat and self.config.heatmap_shared_pos and (lead or tail))):
                raise RuntimeError(f"unexpected prefix of {length} tokens ({len(images)} images of {block}, {n_lang} language): "
                                   "the depth hook is out of sync with this lerobot version / config (prefix_length must be off, "
                                   "no image special tokens with heatmap_shared_pos)")
            toks, valid, src = [], [], []
            for i, tv in enumerate(m._depth_tok or []):
                if tv is None:
                    continue
                t, v = tv
                if t.shape != (bsize, n, dim) or v.shape != (bsize, n):
                    raise RuntimeError(f"depth tokens {tuple(t.shape)} / {tuple(v.shape)} do not match {(bsize, n, dim)} of image {i}")
                s = i * block + lead
                toks.append(match_rms(t, embs[:, s:s + n]))
                valid.append(v & pad[:, s:s + n])
                src += range(s, s + n)
            if toks:
                toks, valid = torch.cat(toks, 1), torch.cat(valid, 1)
                embs = embs.float()  # bf16 would round the projector's output
            else:  # heatmap only: no DeFM token in the prefix
                toks, valid = embs.new_zeros(bsize, 0, dim), pad.new_zeros(bsize, 0)
            dst, hsrc = [], []
            if heat and self.config.heatmap_shared_pos:
                for j, i in enumerate(heat):
                    dst += range(h0 + j * block, h0 + (j + 1) * block)
                    hsrc += range(i * block, (i + 1) * block)
            n_valid = valid.sum(1, keepdim=True)
            n_heat = pad[:, h0:a].sum(1, keepdim=True) if dst else torch.zeros_like(n_valid)
            b = a + toks.shape[1]
            idx = lambda x: torch.tensor(x, dtype=torch.long, device=embs.device)  # noqa: E731
            m._layout = {"a": a, "b": b, "h0": h0, "lang_end": b + n_lang, "prefix": length + toks.shape[1], "valid": valid,
                         "src": idx(src), "heat_dst": idx(dst), "heat_src": idx(hsrc), "n_valid": n_valid,
                         "shift": n_valid + n_heat,  # tokens that take an RGB token's position: everything after moves back
                         "n_rgb": pad[:, :h0].sum(1, keepdim=True), "n_heat_tok": pad[:, h0:a].sum(1, keepdim=True),
                         "other": pad.sum(1, keepdim=True)}
            return (torch.cat([embs[:, :a], toks, embs[:, a:]], 1), torch.cat([pad[:, :a], valid, pad[:, a:]], 1),
                    torch.cat([att[:, :a], att.new_zeros(bsize, toks.shape[1]), att[:, a:]], 1))

        def forward(attention_mask=None, position_ids=None, past_key_values=None, inputs_embeds=None, use_cache=None):
            lay = m._layout
            if lay is not None:
                a, b, end = lay["a"], lay["b"], lay["prefix"]
                mask = attention_mask.clone()
                if inputs_embeds[0] is not None:  # training pass, or filling the prefix cache: rows = prefix (+ suffix)
                    for group, rows in (("rgb", slice(0, a)), ("language", slice(b, lay["lang_end"])),
                                        ("state", slice(lay["lang_end"], end)), ("action", slice(end, None))):
                        if group not in readers:
                            mask[:, rows, a:b] = False
                    for group, cols in (("rgb", slice(0, a)), ("depth", slice(a, b)), ("language", slice(b, lay["lang_end"]))):
                        if group not in sources:  # the depth rows
                            mask[:, a:b, cols] = False
                    pos = position_ids.clone()
                    pos[:, b:] -= lay["shift"]  # cumsum counted the valid depth (and shared-position heatmap) tokens
                    pos[:, lay["heat_dst"]] = pos[:, lay["heat_src"]]  # RGB positions: not moved
                    pos[:, a:b] = pos[:, lay["src"]]
                else:  # denoising step: rows = suffix, columns = cached prefix + suffix
                    if "action" not in readers:
                        mask[:, :, a:b] = False
                    pos = position_ids - lay["shift"]
                attention_mask, position_ids = mask, pos
            return stock_forward(attention_mask=attention_mask, position_ids=position_ids, past_key_values=past_key_values,
                                 inputs_embeds=inputs_embeds, use_cache=use_cache)

        def attention(mask, batch_size, head_dim, q, k, v):
            if m._probe is not None and m._layout is not None:
                self._probe_attention(mask, head_dim, q, k)
            return sdpa_attention(mask, batch_size, head_dim, q, k, v)

        m.embed_prefix, vlm.forward, vlm.eager_attention_forward = embed_prefix, forward, attention

    @torch.no_grad()
    def _probe_attention(self, mask, head_dim, q, k):
        lay, probe = self.model._layout, self.model._probe
        a, b, h0, end, rows, cols = lay["a"], lay["b"], lay["h0"], lay["prefix"], q.shape[1], k.shape[1]
        rgb, heat, depth, lang = slice(0, h0), slice(h0, a), slice(a, b), slice(b, lay["lang_end"])
        # key: share of the rows' attention that lands on the columns. attn_* = on DeFM tokens, heat_* = on heatmap tokens
        if rows >= end:  # prefix (+ joint self-attention, whose action rows also see each other: not logged here)
            pairs = [("attn_rgb", rgb, depth), ("attn_heatmap", heat, depth), ("attn_language", lang, depth),
                     ("heat_rgb", rgb, heat), ("heat_language", lang, heat), ("heat_reads_rgb", heat, rgb)]
        elif cols == end:  # expert cross-attention over the prefix
            pairs = [("attn_action", slice(0, rows), depth), ("heat_action", slice(0, rows), heat)]
        else:
            return
        groups = q.shape[2] // k.shape[2]
        kk = k.repeat_interleave(groups, dim=2).float().transpose(1, 2)
        w = torch.matmul(q.float().transpose(1, 2), kk.transpose(2, 3)) * head_dim**-0.5
        w = torch.where(mask[:, None], w, torch.finfo(w.dtype).min).softmax(-1)
        for key, r, c in pairs:
            if r.stop <= r.start or c.stop <= c.start:
                continue
            share = w[:, :, r, c].sum(-1)  # (B, heads, rows)
            real = mask[:, r].any(-1)[:, None].expand_as(share)  # rows that attend to anything (not padded text)
            if real.any():
                probe.setdefault(key, []).append(float(share[real].mean()))

    @torch.no_grad()
    def attention_to_depth(self, batch, **kw) -> dict[str, float]:
        """Share of attention that lands on depth tokens in one pass: of the action tokens' cross-attention, of the RGB tokens
        and of the (real, unpadded) language tokens. `attn_uniform` = share if all valid prefix tokens were attended equally. High attention is not proof of use
        (the depth on / off error is), but a share near zero means depth is ignored.
        With the heatmap stream also heat_{action,rgb,language} (share on heatmap tokens), heat_reads_rgb (heatmap rows on
        RGB tokens), attn_heatmap (heatmap rows on DeFM tokens) and their uniform shares heat_uniform / rgb_uniform."""
        m = self.model
        if not (self.config.use_depth or self.config.heatmap):
            return {}
        m._probe = {}
        try:
            self._uniform = {}
            self.forward(batch, **kw)
            out = {k: sum(v) / len(v) for k, v in m._probe.items() if v}
        finally:
            m._probe = None
        out.update(self._uniform)
        return out

    # ------------------------------------------------------------------ full-resolution RGB
    def prepare_images(self, batch):
        """Stock SmolVLA resizes with plain bilinear sampling, which skips pixels when shrinking a full-resolution
        frame (1280 -> 512). native_resize does the same letterbox geometry antialiased; stock then finds nothing left to do."""
        cfg, raw = self.config, batch
        if cfg.native_resize and cfg.resize_imgs_with_padding is not None:
            w, h = cfg.resize_imgs_with_padding
            batch = dict(batch)
            for k in (k for k in cfg.image_features if k in batch):
                img = batch[k][:, -1] if batch[k].ndim == 5 else batch[k]
                batch[k] = resize_rgb_antialias(img, w, h)
        images, img_masks = super().prepare_images(batch)
        if cfg.heatmap:
            images, img_masks = list(images), list(img_masks)
            self.model._heat = []
            for i, key in enumerate(k for k in cfg.image_features if k in raw):
                if key in cfg.depth_map:
                    images.append(self.heatmap_image(raw, key, images[i]) * 2.0 - 1.0)  # SigLIP range, like stock
                    img_masks.append(img_masks[i])
                    self.model._heat.append(i)
        return images, img_masks

    def heatmap_image(self, batch: dict, key: str, like: Tensor) -> Tensor:
        """(B, 3, H, W) in [0, 1]: the normalised depth heatmap of camera `key`, in the letterbox geometry of its
        prepared RGB image `like` (black padding, like RGB). Raw depth: the DeFM-side range masking does not apply."""
        dkey = self.config.depth_map[key]
        if dkey not in batch:
            raise KeyError(f"batch has {key!r} but not its depth {dkey!r}")
        d = batch[dkey]
        d = d[:, -1] if d.ndim == 5 else d
        d = d[:, None] if d.ndim == 3 else d
        rgb = batch[key]
        if d.shape[-2:] != rgb.shape[-2:] and d.shape[-1] != d.shape[-2]:  # square = letterboxed by the data loader
            raise ValueError(f"{dkey} {tuple(d.shape[-2:])} is not pixel-aligned with {key} {tuple(rgb.shape[-2:])}")
        near, far = self.config.heatmap_range_m[dkey]
        h, w = like.shape[-2:]
        return resize_rgb_antialias(depth_heatmap(d, near, far), w, h).to(like.dtype)

    # ------------------------------------------------------------------ depth -> tokens
    def depth_tokens(self, batch: dict) -> list[tuple[Tensor, Tensor] | None]:
        """One entry per image SmolVLA will embed (same order as `prepare_images`): (tokens (B, 64, 960),
        valid (B, 64)) for cameras with depth, None for the others."""
        cfg, m = self.config, self.model
        out: list[tuple[Tensor, Tensor] | None] = []
        keep = None  # depth dropout: the same samples lose the depth of ALL their cameras
        for key in (k for k in cfg.image_features if k in batch):
            dkey = cfg.depth_map.get(key)
            if dkey is None:
                out.append(None)
                continue
            if dkey not in batch:
                raise KeyError(f"batch has {key!r} but not its depth {dkey!r}")
            d = batch[dkey]
            if d.ndim == 5:  # (B, T, 1, H, W) -> last step
                d = d[:, -1]
            if d.ndim == 3:  # (B, H, W)
                d = d[:, None]
            if d.ndim != 4 or d.shape[1] != 1:
                raise ValueError(f"{dkey} must be (B, 1, H, W) metric depth, got {tuple(d.shape)}")
            rgb = batch[key]
            sized = (cfg.native_resize and d.shape[-2:] == (m.depth_encoder.input_size,) * 2  # already encoder-sized
                     and rgb.shape[-2:] == tuple(cfg.resize_imgs_with_padding or ())[::-1])     # by the data loader
            if d.shape[-2:] != rgb.shape[-2:] and not sized:
                raise ValueError(f"{dkey} {tuple(d.shape[-2:])} is not pixel-aligned with {key} {tuple(rgb.shape[-2:])}")
            d = torch.nan_to_num(d.float(), nan=0.0, posinf=0.0, neginf=0.0)
            if dkey in cfg.depth_range_m:
                near, far = cfg.depth_range_m[dkey]
                d = torch.where((d >= near) & (d <= far), d, torch.zeros_like(d))
            if cfg.depth_max_m > 0:
                d = d.clamp(max=cfg.depth_max_m)
            if self.training and cfg.depth_noise_m > 0:
                d = torch.where(d > 0, (d + cfg.depth_noise_m * torch.randn_like(d)).clamp(min=1e-3), d)
            if cfg.native_resize or cfg.depth_mask_invalid:
                d = resize_depth_like_rgb(d, m.depth_encoder.input_size, m.depth_encoder.input_size)
            elif cfg.resize_imgs_with_padding is not None:
                d = resize_depth_like_rgb(d, *cfg.resize_imgs_with_padding)
            tok = m.depth_projector(m.depth_encoder(d, cfg.depth_mask_invalid))
            valid = torch.ones(tok.shape[:2], dtype=torch.bool, device=tok.device)
            if cfg.depth_mask_invalid:
                cell = d.shape[-1] // m.depth_projector.out_grid
                valid = F.max_pool2d((d > 0).float(), cell).flatten(1) > 0
            if self.training and cfg.depth_dropout > 0:
                if keep is None:
                    keep = torch.rand(tok.shape[0], 1, device=tok.device) >= cfg.depth_dropout
                valid = valid & keep
            out.append((tok, valid))
        return out

    @contextlib.contextmanager
    def _depth(self, batch: dict):
        m, cfg = self.model, self.config
        if not (cfg.use_depth or cfg.heatmap):
            yield
            return
        m._depth_tok = self.depth_tokens(batch) if cfg.use_depth else None
        m._heat = m._layout = None  # prepare_images (inside) sets _heat
        try:
            yield
            if m._layout is None:
                raise RuntimeError("embed_prefix never ran: the depth hook is out of sync with this lerobot version")
        finally:
            if m._layout is not None and m._probe is not None:
                lay = m._layout
                total = (lay["n_valid"] + lay["other"]).float()
                if cfg.use_depth:
                    self._uniform["attn_uniform"] = float((lay["n_valid"] / total).mean())
                if m._heat:
                    self._uniform["heat_uniform"] = float((lay["n_heat_tok"] / total).mean())
                    self._uniform["rgb_uniform"] = float((lay["n_rgb"] / total).mean())
            m._depth_tok = m._layout = m._heat = None

    def forward(self, batch, noise=None, time=None, reduction: str = "mean"):
        with self._depth(batch):
            return super().forward(batch, noise=noise, time=time, reduction=reduction)

    def _get_action_chunk(self, batch, noise=None, **kwargs):
        with self._depth(batch):
            return super()._get_action_chunk(batch, noise=noise, **kwargs)

    # ------------------------------------------------------------------ LoRA on the action expert
    @property
    def expert(self) -> nn.Module:
        return self.model.vlm_with_expert.lm_expert

    def _inject_lora(self):
        from peft import LoraConfig, inject_adapter_in_model

        c = self.config
        inject_adapter_in_model(LoraConfig(r=c.lora_r, lora_alpha=c.lora_alpha, lora_dropout=c.lora_dropout,
                                           target_modules=list(c.lora_targets), bias="none"), self.expert)

    # ------------------------------------------------------------------ LoRA on the VLM backbone
    @property
    def text_model(self) -> nn.Module:
        return self.model.vlm_with_expert.get_vlm_model().text_model

    def _vlm_lora_sites(self) -> list[tuple[int, str]]:
        """(layer, projection) pairs that get an adapter. In the very last layer only k / v reach the action
        expert; its q / o feed an output nobody reads and would never receive a gradient."""
        total = len(self.text_model.layers)
        first = total - self.config.vlm_lora_layers
        if not 0 <= first < total:
            raise ValueError(f"vlm_lora_layers must be in 1..{total}, got {self.config.vlm_lora_layers}")
        return [(i, t) for i in range(first, total) for t in self.config.vlm_lora_targets
                if not (i == total - 1 and t in ("q_proj", "o_proj"))]

    def _inject_vlm_lora(self):
        from peft import LoraConfig, inject_adapter_in_model

        c = self.config
        pattern = "|".join(rf"layers\.{i}\.self_attn\.{t}" for i, t in self._vlm_lora_sites())
        inject_adapter_in_model(LoraConfig(r=c.vlm_lora_r, lora_alpha=c.vlm_lora_alpha, lora_dropout=c.vlm_lora_dropout,
                                           target_modules=pattern, bias="none"), self.text_model)

    def add_vlm_lora(self, r: int):
        """Add adapters to the VLM of a policy that has none; layers / targets / alpha / dropout come from the
        config. Needs vlm_float32 (set it when building), otherwise the adapters would live in bf16."""
        if self.config.vlm_lora_r > 0:
            raise RuntimeError("this policy already has VLM LoRA adapters")
        if not self.config.vlm_float32:
            raise RuntimeError("build the policy with vlm_float32=True before adding VLM LoRA")
        self.config.vlm_lora_r = int(r)
        self._inject_vlm_lora()
        self.to(next(self.model.action_out_proj.parameters()).device)

    def add_lora(self, r: int, alpha: int = 32, dropout: float = 0.0, targets: list[str] | None = None):
        """Add LoRA adapters to the action expert of a policy that has none (recorded in the config, so a
        saved checkpoint rebuilds them on load)."""
        if self.config.lora_r > 0:
            raise RuntimeError("this policy already has LoRA adapters")
        c = self.config
        c.lora_r, c.lora_alpha, c.lora_dropout = int(r), int(alpha), float(dropout)
        if targets:
            c.lora_targets = list(targets)
        self._inject_lora()
        self.to(next(self.model.action_out_proj.parameters()).device)

    def merge_lora(self):
        """Fold the expert's and the VLM's adapters into their weights and remove them: a plain frozen network for
        deployment (same outputs, no adapter overhead). The config then says lora_r = vlm_lora_r = 0."""
        from peft.tuners.lora import LoraLayer

        for root in (self.expert, self.text_model):
            for parent in list(root.modules()):
                for name, child in list(parent.named_children()):
                    if isinstance(child, LoraLayer):
                        child.merge()
                        setattr(parent, name, child.get_base_layer())
        self.config.lora_r = self.config.vlm_lora_r = 0

    # ------------------------------------------------------------------ freezing
    def configure_trainable(self, mode: str = "lora", train_heads: bool = True,
                            train_connector: bool = False) -> dict[str, int]:
        """Freeze everything, then enable: the expert's LoRA adapters ("lora") or the whole expert ("expert"),
        the depth projector, and (train_heads) the state / action / time projections.
        Of the VLM only its LoRA adapters (if it has any) and, with train_connector, the connector train.
        SigLIP, DeFM and the VLM's own text weights always stay frozen."""
        if mode not in TRAIN_MODES:
            raise ValueError(f"mode must be one of {TRAIN_MODES}")
        if mode == "lora" and self.config.lora_r <= 0:
            raise ValueError("mode='lora' needs LoRA adapters (lora_r > 0)")
        self.requires_grad_(False)
        m = self.model
        if mode == "lora":
            for n, p in self.expert.named_parameters():
                p.requires_grad = "lora_" in n
        elif mode == "expert":
            for n, p in self.expert.named_parameters():
                p.requires_grad = "lm_head" not in n
        for n, p in self.text_model.named_parameters():
            p.requires_grad = "lora_" in n
        if train_connector:
            if not self.config.connector_float32:
                raise ValueError("train_connector needs a policy built with connector_float32=True")
            m.vlm_with_expert.get_vlm_model().connector.requires_grad_(True)
        if train_heads:
            for h in HEADS:
                getattr(m, h).requires_grad_(True)
        if self.config.use_depth:
            m.depth_projector.requires_grad_(True)
        return self.count_parameters()

    def count_parameters(self) -> dict[str, int]:
        groups = {"depth_projector": "model.depth_projector.", "defm": "model.depth_encoder.",
                  "expert": "model.vlm_with_expert.lm_expert.",
                  "connector": "model.vlm_with_expert.vlm.model.connector.", "vlm": "model.vlm_with_expert.vlm."}
        out = {f"{g}_{k}": 0 for g in (*groups, "heads") for k in ("trainable", "frozen")}
        for n, p in self.named_parameters():
            g = next((g for g, pre in groups.items() if n.startswith(pre)), "heads")
            out[f"{g}_{'trainable' if p.requires_grad else 'frozen'}"] += p.numel()
        out["total_trainable"] = sum(v for k, v in out.items() if k.endswith("_trainable"))
        return out

    def param_groups(self, lr: float, depth_lr_mult: float = 4.0, vlm_lr_mult: float = 0.5) -> list[dict]:
        """Optimizer groups: the new depth projector weights get lr * depth_lr_mult (they start from scratch), the pretrained VLM parts (connector, LoRA) lr * vlm_lr_mult, everything else lr."""
        proj, vlm = "model.depth_projector.", "model.vlm_with_expert.vlm."
        named = [(n, p) for n, p in self.named_parameters() if p.requires_grad]
        depth = [p for n, p in named if n.startswith(proj)]
        backbone = [p for n, p in named if n.startswith(vlm)]
        rest = [p for n, p in named if not n.startswith((proj, vlm))]
        groups = [{"params": rest, "lr": lr, "lr_mult": 1.0, "name": "policy"}]
        if depth:
            groups.append({"params": depth, "lr": lr * depth_lr_mult, "lr_mult": depth_lr_mult, "name": "depth_projector"})
        if backbone:
            groups.append({"params": backbone, "lr": lr * vlm_lr_mult, "lr_mult": vlm_lr_mult, "name": "vlm"})
        return [g for g in groups if g["params"]]

# ---------------------------------------------------------------------- build / load
def _checkpoint_keys(init_from: str) -> set[str]:
    import os

    from huggingface_hub import hf_hub_download
    from safetensors import safe_open

    init_from = str(init_from)
    f = (os.path.join(init_from, "model.safetensors") if os.path.isdir(init_from)
         else hf_hub_download(repo_id=init_from, filename="model.safetensors"))
    with safe_open(f, framework="pt") as sf:
        return set(sf.keys())


def build_policy(init_from: str, input_features: dict, output_features: dict, *, device: str = "cuda",
                 lora_r: int = 0, lora_alpha: int = 32, lora_dropout: float = 0.0,
                 lora_targets: list[str] | None = None, vlm_lora_r: int = 0, train_connector: bool = False,
                 **overrides) -> DepthSmolVLAPolicy:
    """New training run. `init_from` is `lerobot/smolvla_base` (or any stock SmolVLA checkpoint) or one of this
    project's checkpoints (e.g. the RGB-only run, to warm-start the RGB-D run from it).

    Weights present in `init_from` are loaded; the only weights allowed to be new are the depth branch (DeFM
    comes from its own pretrained weights, the projector is fresh) and LoRA adapters."""
    src = PreTrainedConfig.from_pretrained(init_from)
    base_fields = {f.name for f in dataclasses.fields(DepthSmolVLAConfig) if f.init}
    kw = {f.name: getattr(src, f.name) for f in dataclasses.fields(src) if f.init and f.name in base_fields}
    src_lora = int(getattr(src, "lora_r", 0))
    if src_lora and lora_r and lora_r != src_lora:
        raise ValueError(f"{init_from} already has LoRA r={src_lora}; cannot re-initialise with r={lora_r} "
                         "(merge it first with scripts/merge_for_deploy.py)")
    src_vlm_lora = int(getattr(src, "vlm_lora_r", 0))
    if src_vlm_lora and vlm_lora_r and vlm_lora_r != src_vlm_lora:
        raise ValueError(f"{init_from} already has VLM LoRA r={src_vlm_lora}; cannot re-initialise with r={vlm_lora_r} "
                         "(merge it first with scripts/merge_for_deploy.py)")
    kw.update(overrides)
    kw["vlm_float32"] = bool(kw.get("vlm_float32")) or vlm_lora_r > 0
    kw["connector_float32"] = bool(kw.get("connector_float32")) or train_connector
    kw.update(input_features=input_features, output_features=output_features, device=device, defm_pretrained=True)
    if not src_lora:
        kw["lora_r"] = 0  # build without adapters so the plain expert weights load, add them afterwards
    cfg = DepthSmolVLAConfig(**kw)
    policy = DepthSmolVLAPolicy.from_pretrained(init_from, config=cfg, strict=False)

    have, want = _checkpoint_keys(init_from), set(policy.state_dict())
    missing = sorted(k for k in want - have if not k.startswith(("model.depth_encoder.", "model.depth_projector.")))
    if missing:
        raise RuntimeError(f"{len(missing)} weights of the policy are not in {init_from} and would stay randomly "
                           f"initialised, e.g. {missing[:5]}")
    unexpected = sorted(have - want)
    if unexpected:
        log.warning("%d weights in %s were not used, e.g. %s", len(unexpected), init_from, unexpected[:5])
    if not src_lora and lora_r > 0:
        policy.add_lora(lora_r, lora_alpha, lora_dropout, lora_targets)
    if not src_vlm_lora and vlm_lora_r > 0:
        policy.add_vlm_lora(vlm_lora_r)
    return policy


def load_policy(checkpoint: str, device: str = "cuda") -> DepthSmolVLAPolicy:
    """Load one of this project's checkpoints for evaluation / deployment: eval mode, every parameter frozen.
    All weights (including DeFM) come from the checkpoint; nothing is fetched for DeFM."""
    cfg = PreTrainedConfig.from_pretrained(checkpoint)
    if not isinstance(cfg, DepthSmolVLAConfig):
        raise TypeError(f"{checkpoint} is a {type(cfg).__name__} checkpoint, not smolvla_depth")
    cfg.device = device
    cfg.defm_pretrained, cfg.defm_weights_path = False, None
    policy = DepthSmolVLAPolicy.from_pretrained(checkpoint, config=cfg, strict=True)
    policy.requires_grad_(False)
    return policy.eval()
