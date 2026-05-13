import os
import sys

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_LOCAL_CLIP_ROOT = os.path.join(_PROJECT_ROOT, "CLIP")
if os.path.isdir(_LOCAL_CLIP_ROOT) and _LOCAL_CLIP_ROOT not in sys.path:
    sys.path.insert(0, _LOCAL_CLIP_ROOT)

import clip
from clip.simple_tokenizer import SimpleTokenizer as _Tokenizer

_tokenizer = _Tokenizer()

import copy
import math
import numpy as np
import time

import torch
import torch.nn as nn
import torch.nn.functional as F


class SlotAttention(nn.Module):
    def __init__(self, dim=768, iters=3, eps=1e-8, hidden_dim=512, drop_rate=0.4, feature_size=512):
        super().__init__()
        self.iters = iters
        self.eps = eps
        self.scale = dim ** -0.5
        self.feature_size = feature_size

        self.to_q = nn.Linear(dim, dim)
        slot_share_qk = False
        if slot_share_qk:
            self.to_k = self.to_q
        else:
            self.to_k = nn.Linear(dim, dim)

        self.to_v = nn.Linear(feature_size, feature_size)

        hidden_dim = max(dim, hidden_dim, feature_size)

        self.gru = nn.GRUCell(feature_size, feature_size)
        self.mlp = nn.Sequential(
            nn.Linear(feature_size, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, feature_size),
        )

        self.norm_slots = nn.LayerNorm(feature_size)
        self.norm_pre_ff = nn.LayerNorm(feature_size)
        self.norm_input = nn.LayerNorm(feature_size)

        self.slot_dropout = nn.Dropout(drop_rate)
        self.input_dropout = nn.Dropout(drop_rate)

    def forward(self, cand_feat, pano_feat):
        b, d, device = *pano_feat.shape, pano_feat.device
        slots = cand_feat.clone()
        slots = self.slot_dropout(slots)
        pano_feat = self.norm_input(pano_feat.clone())
        pano_feat = self.input_dropout(pano_feat)
        k = self.to_k(slots)
        v = self.to_v(slots)
        attn_weights = []
        for t in range(self.iters):
            slots_prev = slots
            slots = self.norm_slots(slots.clone())
            q = self.to_q(pano_feat.clone())
            dots = torch.einsum("id,jd->ijd", k, q) * self.scale

            attn = dots.softmax(dim=1)
            attn_weights.append(attn)
            updates = torch.einsum("id,ijd->id", v, attn)
            gru_updates = self.gru(
                updates.reshape(-1, self.feature_size),
                slots_prev.clone().reshape(-1, self.feature_size),
            )
            gru_updates = gru_updates + self.mlp(self.norm_pre_ff(gru_updates))
            slots = gru_updates.clone()
        return slots


class TextEncoder(nn.Module):
    def __init__(self, clip_model):
        super().__init__()
        self.transformer = clip_model.transformer
        self.positional_embedding = clip_model.positional_embedding
        self.ln_final = clip_model.ln_final
        self.text_projection = clip_model.text_projection
        self.dtype = clip_model.dtype

    def _replace_context_tokens(self, x, deep_prompt, context_start_indices, n_ctx):
        if deep_prompt is None or context_start_indices is None or n_ctx <= 0:
            return x

        batch_first = x.permute(1, 0, 2).contiguous()
        deep_prompt = deep_prompt.to(device=batch_first.device, dtype=batch_first.dtype)
        max_tokens = batch_first.shape[1]

        for prompt_idx, start_idx in enumerate(context_start_indices.tolist()):
            start_idx = int(start_idx)
            if start_idx >= max_tokens:
                continue
            end_idx = min(start_idx + n_ctx, max_tokens)
            width = end_idx - start_idx
            if width > 0:
                batch_first[prompt_idx, start_idx:end_idx, :] = deep_prompt[:width]

        return batch_first.permute(1, 0, 2)

    def forward(self, prompts, tokenized_prompts, deep_prompts=None, context_start_indices=None, n_ctx=0):
        x = prompts + self.positional_embedding.type(self.dtype)
        x = x.permute(1, 0, 2)

        if deep_prompts is not None and len(deep_prompts) > 0:
            resblocks = self.transformer.resblocks if hasattr(self.transformer, "resblocks") else self.transformer
            context_start_indices = context_start_indices.to(device=x.device)

            for layer_idx, block in enumerate(resblocks):
                if layer_idx > 0 and (layer_idx - 1) < len(deep_prompts):
                    x = self._replace_context_tokens(
                        x,
                        deep_prompts[layer_idx - 1],
                        context_start_indices,
                        n_ctx,
                    )
                x = block(x)
        else:
            x = self.transformer(x)

        x = x.permute(1, 0, 2)
        x = self.ln_final(x).type(self.dtype)
        x = x[torch.arange(x.shape[0]), tokenized_prompts.argmax(dim=-1)] @ self.text_projection
        return x


class PromptLearner(nn.Module):
    def __init__(self, cfg, classnames, clip_model):
        super().__init__()
        n_cls = len(classnames)
        n_ctx = cfg.MODEL.PROMPT_LEARNER.N_CTX
        ctx_init = cfg.MODEL.PROMPT_LEARNER.CTX_INIT
        dtype = clip_model.dtype
        device = clip_model.token_embedding.weight.device
        ctx_dim = clip_model.ln_final.weight.shape[0]
        clip_imsize = clip_model.visual.input_resolution
        cfg_imsize = cfg.INPUT.SIZE[0] if hasattr(cfg.INPUT, "SIZE") else 224
        assert cfg_imsize == clip_imsize, f"cfg_imsize ({cfg_imsize}) must equal to clip_imsize ({clip_imsize})"

        if ctx_init:
            ctx_init = ctx_init.replace("_", " ")
            n_ctx = len(ctx_init.split(" "))
            prompt = clip.tokenize(ctx_init).to(device)
            with torch.no_grad():
                embedding = clip_model.token_embedding(prompt).type(dtype)
            ctx_vectors = embedding[0, 1 : 1 + n_ctx, :]
            prompt_prefix = ctx_init
        else:
            if cfg.MODEL.PROMPT_LEARNER.CSC:
                print("Initializing class-specific contexts")
                ctx_vectors = torch.empty(n_cls, n_ctx, ctx_dim, dtype=dtype, device=device)
            else:
                print("Initializing a generic context")
                ctx_vectors = torch.empty(n_ctx, ctx_dim, dtype=dtype, device=device)
            nn.init.normal_(ctx_vectors, std=0.02)
            prompt_prefix = " ".join(["X"] * n_ctx)

        print(f'Initial context: "{prompt_prefix}"')
        print(f"Number of context words (tokens): {n_ctx}")

        pl_cfg = cfg.MODEL.PROMPT_LEARNER
        self.class_token_position = cfg.MODEL.PROMPT_LEARNER.CLASS_TOKEN_POSITION
        self.weather_ensemble = getattr(pl_cfg, "WEATHER_ENSEMBLE", False)
        self.aggregation = getattr(pl_cfg, "AGGREGATION", "logsumexp")
        self.consistency_weight = getattr(pl_cfg, "CONSISTENCY_WEIGHT", 0.0)
        self.multimodal_enabled = bool(getattr(pl_cfg, "MULTIMODAL", False))
        self.prompt_depth = max(int(getattr(pl_cfg, "PROMPT_DEPTH", 1)), 1)
        self.visual_prompt_scale = float(getattr(pl_cfg, "VISUAL_PROMPT_SCALE", 0.1))
        self.anchor_prompt = getattr(pl_cfg, "ANCHOR_PROMPT", "").replace("_", " ").strip()
        self.weather_ctx_alpha = getattr(pl_cfg, "WEATHER_CTX_ALPHA", 0.05)
        self.weather_ctx_std = getattr(pl_cfg, "WEATHER_CTX_STD", 0.005)
        self.weather_delta_reg_weight = getattr(pl_cfg, "WEATHER_DELTA_REG_WEIGHT", 0.0)
        self.scale_aware = getattr(pl_cfg, "SCALE_AWARE", False)
        self.scale_buckets = sorted(float(x) for x in getattr(pl_cfg, "SCALE_BUCKETS", [32, 96]))
        self.n_scale = len(self.scale_buckets) + 1 if self.scale_aware else 1

        if self.weather_ensemble and self.class_token_position != "end":
            raise ValueError("Weather prompt ensemble currently supports CLASS_TOKEN_POSITION='end' only.")
        if self.prompt_depth > 1 and self.class_token_position != "end":
            raise ValueError("Deep prompting currently supports CLASS_TOKEN_POSITION='end' only.")

        classnames = [name.replace("_", " ") for name in classnames]
        self.name_lens = [len(_tokenizer.encode(name)) for name in classnames]
        self.n_cls = n_cls
        self.n_ctx = n_ctx

        fixed_prefix_str = ""
        n_fixed = 0
        token_fixed = None
        weather_prompts = []
        context_start_indices = []
        fixed_cfg = getattr(pl_cfg, "FIXED_PREFIX", "")
        fixed_file = getattr(pl_cfg, "FIXED_PREFIX_FILE", "")
        use_all = getattr(pl_cfg, "FIXED_PREFIX_USE_ALL", False)

        if fixed_cfg and fixed_cfg.strip():
            fixed_prefix_str = fixed_cfg.replace("_", " ").strip()
            if self.weather_ensemble:
                weather_prompts = [fixed_prefix_str]
            else:
                pt = clip.tokenize(fixed_prefix_str).to(device)
                with torch.no_grad():
                    emb = clip_model.token_embedding(pt).type(dtype)
                n_fixed = len(fixed_prefix_str.split())
                token_fixed = emb[0, 1 : 1 + n_fixed, :].unsqueeze(0)
                print(f'Fixed prefix (frozen): "{fixed_prefix_str}" (n_fixed={n_fixed})')
        elif fixed_file and fixed_file.strip():
            import os

            path = fixed_file.strip()
            if not os.path.isabs(path):
                path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), path)
            if os.path.isfile(path):
                with open(path, "r", encoding="utf-8") as f:
                    lines = [s.strip() for s in f.readlines() if s.strip()]
                if not lines:
                    pass
                elif self.weather_ensemble:
                    weather_prompts = [line.replace("_", " ").strip() for line in lines]
                elif use_all and len(lines) > 1:
                    fixed_prefix_str = lines[0].replace("_", " ")
                    n_fixed = len(fixed_prefix_str.split())
                    embs = []
                    for line in lines:
                        line = line.replace("_", " ").strip()
                        pt = clip.tokenize(line).to(device)
                        with torch.no_grad():
                            e = clip_model.token_embedding(pt).type(dtype)
                        embs.append(e[0, 1 : 1 + n_fixed, :])
                    token_fixed = torch.stack(embs, dim=0).mean(dim=0).unsqueeze(0)
                    print(f'Fixed prefix (frozen): average of {len(lines)} lines from {fixed_file} (n_fixed={n_fixed})')
                else:
                    fixed_prefix_str = lines[0].replace("_", " ").strip()
                    pt = clip.tokenize(fixed_prefix_str).to(device)
                    with torch.no_grad():
                        emb = clip_model.token_embedding(pt).type(dtype)
                    n_fixed = len(fixed_prefix_str.split())
                    token_fixed = emb[0, 1 : 1 + n_fixed, :].unsqueeze(0)
                    print(f'Fixed prefix (frozen): first line from {fixed_file} "{fixed_prefix_str}" (n_fixed={n_fixed})')
            else:
                print(f"FIXED_PREFIX_FILE not found: {path}")

        if self.weather_ensemble:
            if self.anchor_prompt and self.anchor_prompt not in weather_prompts:
                weather_prompts = [self.anchor_prompt] + weather_prompts
            if not weather_prompts:
                raise ValueError("WEATHER_ENSEMBLE requires FIXED_PREFIX or FIXED_PREFIX_FILE to provide weather prompts.")

            prompt_texts = []
            prompt_class_indices = []
            prompt_weather_indices = []
            prompt_scale_indices = []
            prefix_token_lens = []
            for scale_idx in range(self.n_scale):
                for weather_idx, weather in enumerate(weather_prompts):
                    weather_len = len(_tokenizer.encode(weather))
                    for class_idx, name in enumerate(classnames):
                        prompt_texts.append(f"{weather} {prompt_prefix} {name}.")
                        prompt_class_indices.append(class_idx)
                        prompt_weather_indices.append(weather_idx)
                        prompt_scale_indices.append(scale_idx)
                        prefix_token_lens.append(weather_len)
                        context_start_indices.append(1 + weather_len)

            tokenized_prompts = torch.cat([clip.tokenize(p) for p in prompt_texts]).to(device)
            with torch.no_grad():
                embedding = clip_model.token_embedding(tokenized_prompts).type(dtype)

            self.weather_prompts = weather_prompts
            self.n_weather = len(weather_prompts)
            self.n_fixed = 0
            self.register_buffer("prompt_embeddings", embedding)
            self.register_buffer("prompt_class_indices", torch.tensor(prompt_class_indices, dtype=torch.long, device=device))
            self.register_buffer("prompt_weather_indices", torch.tensor(prompt_weather_indices, dtype=torch.long, device=device))
            self.register_buffer("prompt_scale_indices", torch.tensor(prompt_scale_indices, dtype=torch.long, device=device))
            self.register_buffer("prefix_token_lens", torch.tensor(prefix_token_lens, dtype=torch.long, device=device))
            self.register_buffer(
                "context_start_indices",
                torch.tensor(context_start_indices, dtype=torch.long, device=device),
            )
            self.register_buffer("tokenized_prompts", tokenized_prompts)
            self.register_buffer("token_fixed", torch.empty(0, 0, ctx_dim, dtype=dtype, device=device))
            self.register_buffer("token_prefix", torch.empty(0, 0, ctx_dim, dtype=dtype, device=device))
            self.register_buffer("token_suffix", torch.empty(0, 0, ctx_dim, dtype=dtype, device=device))
            print(f"Loaded {self.n_weather} weather prompts for ensemble guidance.")
        else:
            self.n_fixed = n_fixed
            self.n_weather = 1
            self.weather_prompts = [fixed_prefix_str] if fixed_prefix_str else []
            if token_fixed is not None:
                self.register_buffer("token_fixed", token_fixed)
            else:
                self.register_buffer("token_fixed", torch.empty(0, 0, ctx_dim, dtype=dtype, device=device))

            prompt_texts = []
            prompt_class_indices = []
            prompt_scale_indices = []
            for scale_idx in range(self.n_scale):
                for class_idx, name in enumerate(classnames):
                    if n_fixed > 0:
                        prompt_texts.append(fixed_prefix_str + " " + prompt_prefix + " " + name + ".")
                    else:
                        prompt_texts.append(prompt_prefix + " " + name + ".")
                    prompt_class_indices.append(class_idx)
                    prompt_scale_indices.append(scale_idx)
                    context_start_indices.append(1 + n_fixed)

            tokenized_prompts = torch.cat([clip.tokenize(p) for p in prompt_texts]).to(device)
            with torch.no_grad():
                embedding = clip_model.token_embedding(tokenized_prompts).type(dtype)

            self.register_buffer("token_prefix", embedding[:, :1, :])
            self.register_buffer("token_suffix", embedding[:, 1 + n_fixed + n_ctx :, :])
            self.register_buffer("tokenized_prompts", tokenized_prompts)
            self.register_buffer("prompt_embeddings", torch.empty(0, 0, ctx_dim, dtype=dtype, device=device))
            self.register_buffer("prompt_class_indices", torch.tensor(prompt_class_indices, dtype=torch.long, device=device))
            self.register_buffer("prompt_weather_indices", torch.empty(0, dtype=torch.long, device=device))
            self.register_buffer("prompt_scale_indices", torch.tensor(prompt_scale_indices, dtype=torch.long, device=device))
            self.register_buffer("prefix_token_lens", torch.empty(0, dtype=torch.long, device=device))
            self.register_buffer(
                "context_start_indices",
                torch.tensor(context_start_indices, dtype=torch.long, device=device),
            )

        self.base_ctx = nn.Parameter(ctx_vectors)
        weather_ctx_vectors = torch.zeros(self.n_weather, n_ctx, ctx_dim, dtype=dtype, device=device)
        nn.init.normal_(weather_ctx_vectors, std=self.weather_ctx_std)
        self.weather_ctx = nn.Parameter(weather_ctx_vectors)
        self.weather_gate_scale = max(float(self.weather_ctx_alpha) * 2.0, 1e-6)
        self.weather_gate_logits = nn.Parameter(
            torch.zeros(self.n_weather, self.n_scale, dtype=dtype, device=device)
        )
        self.deep_text_prompts = nn.ParameterList()
        self.visual_prompt_projections = nn.ModuleDict()

        if self.multimodal_enabled:
            print(f"Enabling RN-MaPLe prompting with depth={self.prompt_depth}")
            if self.prompt_depth > 1:
                self.deep_text_prompts = nn.ParameterList(
                    [nn.Parameter(torch.empty(n_ctx, ctx_dim, dtype=dtype, device=device)) for _ in range(self.prompt_depth - 1)]
                )
                for deep_prompt in self.deep_text_prompts:
                    nn.init.normal_(deep_prompt, std=0.02)

            for stage_name, stage_dim in {"res4": 1024, "res5": 2048, "local": 512, "global": 512}.items():
                self.visual_prompt_projections[stage_name] = nn.Linear(ctx_dim, stage_dim)

    def _expand_base_ctx(self):
        ctx = self.base_ctx
        if ctx.dim() == 2:
            ctx = ctx.unsqueeze(0).expand(self.n_cls, -1, -1)
        return ctx

    def _aggregate_weather_delta(self):
        weather_gates = self.get_weather_gates()
        gate_weights = weather_gates.mean(dim=1).to(dtype=self.weather_ctx.dtype)
        return (gate_weights[:, None, None] * self.weather_ctx).mean(dim=0)

    def get_shared_text_context(self):
        base_ctx = self._expand_base_ctx().mean(dim=0)
        return base_ctx + self._aggregate_weather_delta()

    def get_deep_text_prompts(self):
        if not self.multimodal_enabled or len(self.deep_text_prompts) == 0:
            return []

        weather_delta = self._aggregate_weather_delta()
        return [deep_prompt + weather_delta for deep_prompt in self.deep_text_prompts]

    def build_visual_prompt_state(self):
        if not self.multimodal_enabled or len(self.visual_prompt_projections) == 0:
            return None

        prompt_summaries = [self.get_shared_text_context().mean(dim=0)]
        for deep_prompt in self.get_deep_text_prompts():
            prompt_summaries.append(deep_prompt.mean(dim=0))

        stacked_summaries = torch.stack(prompt_summaries, dim=0)
        stage_inputs = {
            "res4": prompt_summaries[0],
            "res5": prompt_summaries[min(1, len(prompt_summaries) - 1)],
            "local": stacked_summaries.mean(dim=0),
            "global": prompt_summaries[-1],
        }

        visual_prompt_state = {}
        for stage_name, summary in stage_inputs.items():
            prompt_vector = self.visual_prompt_projections[stage_name](summary)
            visual_prompt_state[stage_name] = self.visual_prompt_scale * torch.tanh(prompt_vector)

        return visual_prompt_state

    def get_weather_delta_reg_loss(self):
        if self.weather_delta_reg_weight <= 0:
            return None
        weather_gates = self.get_weather_gates().view(self.n_weather, self.n_scale, 1, 1)
        weather_ctx = self.weather_ctx.unsqueeze(1)
        return self.weather_delta_reg_weight * (weather_gates * weather_ctx).pow(2).mean()

    def get_weather_gates(self):
        return torch.sigmoid(self.weather_gate_logits) * self.weather_gate_scale

    def forward(self):
        base_ctx = self._expand_base_ctx()
        weather_gates = self.get_weather_gates()

        if self.weather_ensemble:
            prompts = []
            for prompt_idx in range(self.prompt_embeddings.shape[0]):
                class_idx = int(self.prompt_class_indices[prompt_idx].item())
                weather_idx = int(self.prompt_weather_indices[prompt_idx].item())
                scale_idx = int(self.prompt_scale_indices[prompt_idx].item())
                prefix_len = 1 + int(self.prefix_token_lens[prompt_idx].item())
                prefix = self.prompt_embeddings[prompt_idx : prompt_idx + 1, :prefix_len, :]
                suffix = self.prompt_embeddings[prompt_idx : prompt_idx + 1, prefix_len + self.n_ctx :, :]
                weather_delta = self.weather_ctx[weather_idx : weather_idx + 1, :, :]
                gate = weather_gates[weather_idx, scale_idx].view(1, 1, 1)
                ctx_i = base_ctx[class_idx : class_idx + 1, :, :] + gate * weather_delta
                prompts.append(torch.cat([prefix, ctx_i, suffix], dim=1))
            return torch.cat(prompts, dim=0)

        prefix = self.token_prefix
        suffix = self.token_suffix
        if self.scale_aware:
            ctx = torch.cat(
                [
                    base_ctx + weather_gates[0, scale_idx].view(1, 1, 1) * self.weather_ctx[0:1]
                    for scale_idx in range(self.n_scale)
                ],
                dim=0,
            )
        else:
            ctx = base_ctx + weather_gates[0, 0].view(1, 1, 1) * self.weather_ctx[0:1]

        if self.class_token_position == "end":
            if self.n_fixed > 0:
                fixed = self.token_fixed.expand(ctx.shape[0], self.n_fixed, -1)
                prompts = torch.cat([prefix, fixed, ctx, suffix], dim=1)
            else:
                prompts = torch.cat([prefix, ctx, suffix], dim=1)
        elif self.class_token_position == "middle":
            half_n_ctx = self.n_ctx // 2
            prompts = []
            fixed = self.token_fixed.expand(ctx.shape[0], self.n_fixed, -1) if self.n_fixed > 0 else None
            for i in range(ctx.shape[0]):
                class_idx = int(self.prompt_class_indices[i].item())
                name_len = self.name_lens[class_idx]
                prefix_i = prefix[i : i + 1, :, :]
                class_i = suffix[i : i + 1, :name_len, :]
                suffix_i = suffix[i : i + 1, name_len:, :]
                ctx_i_half1 = ctx[i : i + 1, :half_n_ctx, :]
                ctx_i_half2 = ctx[i : i + 1, half_n_ctx:, :]
                if fixed is not None:
                    prompt = torch.cat([prefix_i, fixed[i : i + 1], ctx_i_half1, class_i, ctx_i_half2, suffix_i], dim=1)
                else:
                    prompt = torch.cat([prefix_i, ctx_i_half1, class_i, ctx_i_half2, suffix_i], dim=1)
                prompts.append(prompt)
            prompts = torch.cat(prompts, dim=0)
        elif self.class_token_position == "front":
            prompts = []
            fixed = self.token_fixed.expand(ctx.shape[0], self.n_fixed, -1) if self.n_fixed > 0 else None
            for i in range(ctx.shape[0]):
                class_idx = int(self.prompt_class_indices[i].item())
                name_len = self.name_lens[class_idx]
                prefix_i = prefix[i : i + 1, :, :]
                class_i = suffix[i : i + 1, :name_len, :]
                suffix_i = suffix[i : i + 1, name_len:, :]
                ctx_i = ctx[i : i + 1, :, :]
                if fixed is not None:
                    prompt = torch.cat([prefix_i, fixed[i : i + 1], class_i, ctx_i, suffix_i], dim=1)
                else:
                    prompt = torch.cat([prefix_i, class_i, ctx_i, suffix_i], dim=1)
                prompts.append(prompt)
            prompts = torch.cat(prompts, dim=0)
        else:
            raise ValueError

        return prompts


class ClipPredictor(nn.Module):
    def __init__(self, clip_enocder_name, inshape, device, clsnames, cfg=None, use_learnable_prompt=False):
        super().__init__()
        self.model, self.preprocess = clip.load(clip_enocder_name, device)
        self.model.float()
        for name, val in self.model.named_parameters():
            val.requires_grad = False
        self.frozen_clip_model = copy.deepcopy(self.model)

        self.visual_enc = self.model.visual

        self.use_learnable_prompt = use_learnable_prompt
        self.prompt_aggregation = "mean"
        self.prompt_consistency_weight = 0.0
        self.prompt_distill_weight = 0.0
        self.latest_prompt_aux_loss = None
        self._cached_prompt_text_features = None
        self._cached_visual_prompt_state = None

        if use_learnable_prompt and cfg is not None:
            self.prompt_learner = PromptLearner(cfg, clsnames, self.model)
            self.prompt_aggregation = self.prompt_learner.aggregation
            self.prompt_consistency_weight = self.prompt_learner.consistency_weight
            self.prompt_distill_weight = getattr(cfg.MODEL.PROMPT_LEARNER, "DISTILL_WEIGHT", 0.1)
            self.text_encoder = TextEncoder(self.model)
            self.tokenized_prompts = self.prompt_learner.tokenized_prompts
            with torch.no_grad():
                self.text_features = self._encode_prompt_text_features()
                self.text_features = self.text_features / self.text_features.norm(dim=-1, keepdim=True)
        else:
            prompt = "a photo of a {}"
            print(clsnames)
            with torch.no_grad():
                text_inputs = torch.cat([clip.tokenize(prompt.format(cls)) for cls in clsnames]).to(device)
                self.text_features = self.model.encode_text(text_inputs).float()

        if not self.use_learnable_prompt:
            self.text_features /= self.text_features.norm(dim=-1, keepdim=True)

        self.projection = nn.Linear(inshape, 512)
        self.projection_global = nn.Linear(inshape, 512)

        self.slot_attention = SlotAttention(dim=512, iters=3, drop_rate=0)

    def reset_prompt_cache(self):
        self._cached_prompt_text_features = None
        self._cached_visual_prompt_state = None

    def _encode_prompt_text_features(self):
        prompts = self.prompt_learner()
        deep_prompts = self.prompt_learner.get_deep_text_prompts()
        return self.text_encoder(
            prompts,
            self.tokenized_prompts,
            deep_prompts=deep_prompts,
            context_start_indices=self.prompt_learner.context_start_indices,
            n_ctx=self.prompt_learner.n_ctx,
        ).float()

    def prepare_multimodal_prompt_cache(self, training=None):
        if not self.use_learnable_prompt:
            return None

        self.reset_prompt_cache()
        if training is None:
            training = self.training

        if training:
            text_features = self._encode_prompt_text_features()
            visual_prompt_state = self.prompt_learner.build_visual_prompt_state()
        else:
            with torch.no_grad():
                text_features = self._encode_prompt_text_features()
                visual_prompt_state = self.prompt_learner.build_visual_prompt_state()

        self._cached_prompt_text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        self._cached_visual_prompt_state = visual_prompt_state
        return visual_prompt_state

    def _get_prompt_text_features(self):
        if self._cached_prompt_text_features is None:
            self.prepare_multimodal_prompt_cache(training=self.training)
        return self._cached_prompt_text_features

    def get_visual_prompt_state(self):
        if not self.use_learnable_prompt or not getattr(self.prompt_learner, "multimodal_enabled", False):
            return None
        if self._cached_visual_prompt_state is None:
            self.prepare_multimodal_prompt_cache(training=self.training)
        return self._cached_visual_prompt_state

    def _apply_visual_prompt(self, feat, stage_name):
        visual_prompt_state = self.get_visual_prompt_state()
        if visual_prompt_state is None or stage_name not in visual_prompt_state or feat is None:
            return feat

        prompt_vector = visual_prompt_state[stage_name].to(device=feat.device, dtype=feat.dtype)
        while prompt_vector.dim() < feat.dim():
            prompt_vector = prompt_vector.unsqueeze(0)
        return feat + prompt_vector

    def _aggregate_prompt_scores(self, scores):
        if scores.dim() == 2:
            return 100.0 * scores

        if self.prompt_aggregation == "mean":
            return 100.0 * scores.mean(dim=1)
        if self.prompt_aggregation == "max":
            return 100.0 * scores.max(dim=1).values
        if self.prompt_aggregation == "logsumexp":
            return 100.0 * (torch.logsumexp(scores, dim=1) - math.log(scores.shape[1]))
        raise ValueError(f"Unsupported prompt aggregation: {self.prompt_aggregation}")

    def _compute_prompt_consistency(self, text_features):
        if self.prompt_consistency_weight <= 0:
            return None

        if text_features.dim() == 3:
            if text_features.shape[0] <= 1:
                return None
            anchor = text_features[0:1]
            cosine_gap = 1.0 - (text_features[1:] * anchor).sum(dim=-1)
        elif text_features.dim() == 4:
            if text_features.shape[1] <= 1:
                return None
            anchor = text_features[:, 0:1]
            cosine_gap = 1.0 - (text_features[:, 1:] * anchor).sum(dim=-1)
        else:
            return None

        return self.prompt_consistency_weight * cosine_gap.mean()

    def _compute_weather_prompt_distillation(self, raw_scores):
        if self.prompt_distill_weight <= 0 or raw_scores.dim() != 3 or raw_scores.shape[1] <= 1:
            return None

        temperature = 2.0
        anchor_scores = raw_scores[:, 0, :].detach()
        adverse_scores = raw_scores[:, 1:, :]
        anchor_prob = torch.softmax(anchor_scores / temperature, dim=-1)
        adverse_log_prob = torch.log_softmax(adverse_scores / temperature, dim=-1)
        target_prob = anchor_prob.unsqueeze(1).expand_as(adverse_log_prob)
        kl = F.kl_div(adverse_log_prob, target_prob, reduction="none").sum(dim=-1).mean()
        return self.prompt_distill_weight * (temperature ** 2) * kl

    def _merge_prompt_aux_losses(self, *losses):
        merged = [loss for loss in losses if loss is not None]
        if not merged:
            return None
        total = merged[0]
        for loss in merged[1:]:
            total = total + loss
        return total

    def _prepare_scale_ids(self, scale_ids, num_boxes, device):
        if not self.use_learnable_prompt or not getattr(self.prompt_learner, "scale_aware", False):
            return None
        if scale_ids is None:
            return torch.zeros(num_boxes, dtype=torch.long, device=device)
        if scale_ids.shape[0] != num_boxes:
            raise ValueError(f"Expected {num_boxes} scale ids, but got {scale_ids.shape[0]}.")
        return scale_ids.to(device=device, dtype=torch.long)

    def _get_slot_attention_text_features(self, text_features, flat_text_features):
        if not self.use_learnable_prompt or not getattr(self.prompt_learner, "scale_aware", False):
            return flat_text_features

        if self.prompt_learner.weather_ensemble:
            # Keep scale-aware classification, but avoid tripling the slot-attention
            # context count by collapsing the scale dimension here.
            return text_features.mean(dim=0).reshape(-1, text_features.shape[-1])

        return text_features.mean(dim=0)

    def forward(self, feat, gfeat=None, scale_ids=None):
        self.latest_prompt_aux_loss = None
        if self.use_learnable_prompt:
            text_features = self._get_prompt_text_features()
            if self.prompt_learner.weather_ensemble:
                if self.prompt_learner.scale_aware:
                    text_features = text_features.view(
                        self.prompt_learner.n_scale,
                        self.prompt_learner.n_weather,
                        self.prompt_learner.n_cls,
                        -1,
                    )
                else:
                    text_features = text_features.view(self.prompt_learner.n_weather, self.prompt_learner.n_cls, -1)
                flat_text_features = text_features.view(-1, text_features.shape[-1])
            else:
                if self.prompt_learner.scale_aware:
                    text_features = text_features.view(self.prompt_learner.n_scale, self.prompt_learner.n_cls, -1)
                    flat_text_features = text_features.view(-1, text_features.shape[-1])
                else:
                    flat_text_features = text_features
                self.latest_prompt_aux_loss = self.prompt_learner.get_weather_delta_reg_loss()
        else:
            flat_text_features = self.text_features
            text_features = flat_text_features

        if feat.shape[-1] > 512:
            feat = self.projection(feat)
        feat = self._apply_visual_prompt(feat, "local")

        slot_text_features = self._get_slot_attention_text_features(text_features, flat_text_features)
        feat = 0.5 * feat + 0.5 * self.slot_attention(feat, slot_text_features.detach())
        feat = feat / feat.norm(dim=-1, keepdim=True)

        if gfeat is not None:
            gfeat = self._apply_visual_prompt(gfeat, "global")
            feat = feat - gfeat
            feat = feat / feat.norm(dim=-1, keepdim=True)

        scale_ids = self._prepare_scale_ids(scale_ids, feat.shape[0], feat.device)

        if self.use_learnable_prompt and self.prompt_learner.weather_ensemble:
            if self.prompt_learner.scale_aware:
                selected_text_features = text_features[scale_ids]
                raw_scores = torch.einsum("nd,nkcd->nkc", feat, selected_text_features)
            else:
                raw_scores = torch.einsum("nd,kcd->nkc", feat, text_features)
            if self.training:
                scores = 100.0 * raw_scores[:, 0, :]
                self.latest_prompt_aux_loss = self._merge_prompt_aux_losses(
                    self._compute_prompt_consistency(text_features),
                    self._compute_weather_prompt_distillation(raw_scores),
                    self.prompt_learner.get_weather_delta_reg_loss(),
                )
            else:
                scores = self._aggregate_prompt_scores(raw_scores)
        else:
            if self.use_learnable_prompt and getattr(self.prompt_learner, "scale_aware", False):
                selected_text_features = text_features[scale_ids]
                scores = self._aggregate_prompt_scores(torch.einsum("nd,ncd->nc", feat, selected_text_features))
            else:
                scores = self._aggregate_prompt_scores(torch.matmul(feat, flat_text_features.T))

        scores = torch.cat([scores, torch.zeros(scores.shape[0], 1, device=scores.device)], dim=1)
        return scores
