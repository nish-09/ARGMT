"""
Relevance-Guided Attention (Eq. 3):
    Attn(Q, K, V) = Softmax(Q K^T / sqrt(d_k) + alpha * R) V

Provides:
1. Exact character-to-token span alignment for retrieved chunks in a prompt.
2. Explicit construction and normalization of token-level bias vector r_token
   ('centered' z-score or 'nonneg_minmax' in [0, 1]).
3. Layer-scoped PyTorch forward pre-hook injector compatible with HuggingFace
   causal LMs (Qwen2, LLaMA, etc.) under both prefill and KV-cache decoding,
   for both 'sdpa' and 'eager' attention implementations.
4. Post-softmax attention-mass probe on gold supporting vs distractor passages.
"""

from __future__ import annotations

import math
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from memory_system.config.observability import sync_perf_counter


@dataclass
class PassageSpan:
    """Character span and relevance score for one retrieved passage in a prompt."""

    passage_idx: int
    title: str
    char_start: int
    char_end: int
    score: float
    is_supporting: bool = False


def normalize_passage_scores(
    scores: Sequence[float],
    mode: str = "centered",
) -> List[float]:
    """
    Normalize scalar passage relevance scores before token expansion.

    Modes:
        centered      : z-score normalization (s - mean) / (std + eps); positive for
                        above-average chunks, negative for below-average chunks.
        nonneg_minmax : min-max scaling into [0, 1] (or all 1.0 if identical).
    """
    if not scores:
        return []
    vals = [float(s) for s in scores]
    if len(vals) == 1:
        return [1.0] if mode == "nonneg_minmax" else [0.0]

    if mode == "centered":
        mean = sum(vals) / len(vals)
        var = sum((v - mean) ** 2 for v in vals) / len(vals)
        std = math.sqrt(var)
        if std < 1e-6:
            return [0.0 for _ in vals]
        return [(v - mean) / (std + 1e-6) for v in vals]

    if mode == "nonneg_minmax":
        lo, hi = min(vals), max(vals)
        if hi - lo < 1e-6:
            return [1.0 for _ in vals]
        return [(v - lo) / (hi - lo) for v in vals]

    raise ValueError(f"Unknown normalization mode: {mode}")


def build_prompt_with_spans(
    tokenizer: Any,
    question: str,
    passages: Sequence[Dict[str, Any]],
    scores: Sequence[float],
    system_prompt: str = (
        "You are a precise question answering assistant. "
        "Give short, exact answers without extra explanation."
    ),
) -> Tuple[str, List[PassageSpan], int]:
    """
    Build a chat-templated prompt and record exact character spans of each passage
    and the start character index of the Question block.
    """
    sentinel_prefix = "<<ARGMT_P_"
    lines: List[str] = []
    for idx, p in enumerate(passages):
        text = p["text"] if isinstance(p, dict) else str(p)
        lines.append(f"[{idx+1}] {sentinel_prefix}{idx}>>{text}<<END_P_{idx}>>")

    q_marker = "<<ARGMT_Q_START>>"
    user_msg = (
        "Context:\n"
        + "\n\n".join(lines)
        + f"\n\n{q_marker}Question: {question}\n"
        + "Answer concisely with only the direct answer (a short phrase or yes/no)."
    )
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_msg},
    ]

    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        templated = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    else:
        templated = f"{system_prompt}\n\n{user_msg}\nAnswer:"

    # Strip sentinels while tracking exact offsets in the final prompt
    spans: List[PassageSpan] = []
    clean_parts: List[str] = []
    cursor = 0

    for idx, (p, score) in enumerate(zip(passages, scores)):
        start_tok = f"{sentinel_prefix}{idx}>>"
        end_tok = f"<<END_P_{idx}>>"
        s_pos = templated.find(start_tok, cursor)
        e_pos = templated.find(end_tok, s_pos + len(start_tok))
        if s_pos == -1 or e_pos == -1:
            raise RuntimeError(f"Failed to locate passage sentinel {idx} in prompt")

        clean_parts.append(templated[cursor:s_pos])
        char_start = sum(len(part) for part in clean_parts)
        passage_body = templated[s_pos + len(start_tok) : e_pos]
        clean_parts.append(passage_body)
        char_end = char_start + len(passage_body)
        cursor = e_pos + len(end_tok)

        title = p.get("title", f"p{idx}") if isinstance(p, dict) else f"p{idx}"
        is_sf = bool(p.get("is_supporting", False)) if isinstance(p, dict) else False
        spans.append(
            PassageSpan(
                passage_idx=idx,
                title=title,
                char_start=char_start,
                char_end=char_end,
                score=float(score),
                is_supporting=is_sf,
            )
        )

    q_pos = templated.find(q_marker, cursor)
    if q_pos == -1:
        raise RuntimeError("Failed to locate question marker in prompt")
    clean_parts.append(templated[cursor:q_pos])
    query_char_start = sum(len(part) for part in clean_parts)
    clean_parts.append(templated[q_pos + len(q_marker) :])

    final_prompt = "".join(clean_parts)
    return final_prompt, spans, query_char_start


def build_token_bias_vector(
    tokenizer: Any,
    prompt: str,
    spans: Sequence[PassageSpan],
    query_char_start: int,
    norm_mode: str = "centered",
) -> Tuple[Dict[str, torch.Tensor], torch.Tensor, int, List[List[int]]]:
    """
    Tokenize prompt with offset mapping and construct:
        - tokenized inputs (input_ids, attention_mask)
        - r_token: 1D float32 tensor of length prompt_len assigning normalized
          passage score r_m to all tokens overlapping passage span S_m, 0 elsewhere.
        - query_token_start: first token index belonging to the query block.
        - passage_token_indices: list of token-index lists per passage (for probes).
    """
    enc = tokenizer(prompt, return_offsets_mapping=True, return_tensors="pt")
    offsets = enc.pop("offset_mapping")[0].tolist()
    prompt_len = len(offsets)

    norm_scores = normalize_passage_scores([s.score for s in spans], mode=norm_mode)
    r_token = torch.zeros(prompt_len, dtype=torch.float32)
    passage_token_indices: List[List[int]] = [[] for _ in spans]

    query_token_start = prompt_len
    for tok_idx, (ts, te) in enumerate(offsets):
        if te > ts and ts >= query_char_start and tok_idx < query_token_start:
            query_token_start = tok_idx
        if te <= ts:
            continue
        for m, sp in enumerate(spans):
            if te > sp.char_start and ts < sp.char_end:
                r_token[tok_idx] = norm_scores[m]
                passage_token_indices[m].append(tok_idx)
                break

    return enc, r_token, query_token_start, passage_token_indices


def select_target_layers(num_layers: int, layer_scope: str) -> List[int]:
    """Return layer indices to receive the additive attention bias."""
    if layer_scope == "all":
        return list(range(num_layers))
    if layer_scope == "mid_late":
        start = num_layers // 2
        return list(range(start, num_layers))
    raise ValueError(f"Unknown layer_scope: {layer_scope}")


def _get_decoder_layers(model: torch.nn.Module) -> List[torch.nn.Module]:
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return list(model.model.layers)
    if hasattr(model, "layers"):
        return list(model.layers)
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return list(model.transformer.h)
    raise ValueError("Unsupported causal LM architecture: cannot locate decoder layers")


class RelevanceAttentionInjector:
    """
    Forward pre-hook injector adding alpha * R directly to pre-softmax attention
    logits for target decoder layers during both prefill and KV-cache decoding.

    When ``alpha == 0.0``, no hooks modify ``attention_mask``, ensuring exact
    equivalence to unmodified HuggingFace attention.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        r_token: torch.Tensor,
        query_token_start: int,
        alpha: float = 0.0,
        layer_scope: str = "mid_late",
    ) -> None:
        self.model = model
        self.r_token = r_token.detach().float()
        self.prompt_len = int(r_token.shape[0])
        self.query_token_start = int(query_token_start)
        self.alpha = float(alpha)
        self.layer_scope = layer_scope
        self._layers = _get_decoder_layers(model)
        self._target_layers = set(select_target_layers(len(self._layers), layer_scope))
        self._handles: List[Any] = []
        self.bias_build_ms: float = 0.0
        self._cached_prefill_masks: Dict[Tuple[Any, ...], torch.Tensor] = {}

    def _build_4d_mask(
        self,
        existing_mask: Optional[torch.Tensor],
        batch_size: int,
        q_len: int,
        kv_len: int,
        past_len: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        t0 = sync_perf_counter()
        neg_inf = torch.finfo(dtype).min

        # Key-level bias vector of length kv_len (0 beyond prompt_len)
        key_bias = torch.zeros(kv_len, dtype=dtype, device=device)
        valid_prompt = min(self.prompt_len, kv_len)
        if valid_prompt > 0:
            key_bias[:valid_prompt] = (
                self.alpha * self.r_token[:valid_prompt].to(device=device, dtype=dtype)
            )

        if q_len == 1:
            # Single-token KV-cached decode step: all keys <= past_len are visible
            # and current token is strictly >= prompt_len >= query_token_start.
            bias_4d = key_bias.view(1, 1, 1, kv_len).expand(batch_size, 1, 1, kv_len).clone()
        else:
            cache_key = (batch_size, q_len, kv_len, past_len, dtype, device)
            cached = self._cached_prefill_masks.get(cache_key)
            if cached is not None:
                bias_4d = cached.clone()
            else:
                q_pos = torch.arange(past_len, past_len + q_len, device=device).unsqueeze(1)
                k_pos = torch.arange(kv_len, device=device).unsqueeze(0)
                causal_disallow = k_pos > q_pos
                # Apply bias only for query/generation rows >= query_token_start
                q_active = (q_pos >= self.query_token_start).to(dtype)
                add_mat = q_active * key_bias.unsqueeze(0)
                add_mat = add_mat.masked_fill(causal_disallow, neg_inf)
                bias_4d = add_mat.view(1, 1, q_len, kv_len).expand(batch_size, 1, q_len, kv_len).contiguous()
                self._cached_prefill_masks[cache_key] = bias_4d.clone()

        if existing_mask is not None:
            em = existing_mask
            if em.dtype == torch.bool:
                float_em = torch.zeros_like(em, dtype=dtype)
                float_em = float_em.masked_fill(~em, neg_inf)
                em = float_em
            else:
                em = em.to(device=device, dtype=dtype)
            # Combine additive bias with existing causal/padding mask
            if em.shape[-1] == kv_len and em.shape[-2] == q_len:
                bias_4d = torch.where(em <= neg_inf / 2, em, bias_4d + em)

        self.bias_build_ms += (sync_perf_counter() - t0) * 1000.0
        return bias_4d

    def _make_pre_hook(self, layer_idx: int):
        def hook(_module, args, kwargs):
            if self.alpha == 0.0 or layer_idx not in self._target_layers:
                return None

            hidden_states = kwargs.get("hidden_states")
            if hidden_states is None and args:
                hidden_states = args[0]
            if hidden_states is None:
                return None

            batch_size, q_len, _ = hidden_states.shape
            past_kv = kwargs.get("past_key_values")
            past_len = int(past_kv.get_seq_length(layer_idx)) if past_kv is not None else 0
            kv_len = past_len + q_len
            existing_mask = kwargs.get("attention_mask")

            biased_mask = self._build_4d_mask(
                existing_mask=existing_mask,
                batch_size=batch_size,
                q_len=q_len,
                kv_len=kv_len,
                past_len=past_len,
                dtype=hidden_states.dtype,
                device=hidden_states.device,
            )
            new_kwargs = dict(kwargs)
            new_kwargs["attention_mask"] = biased_mask
            return args, new_kwargs

        return hook

    def __enter__(self) -> "RelevanceAttentionInjector":
        if self.alpha != 0.0:
            for idx, layer in enumerate(self._layers):
                if idx in self._target_layers:
                    h = layer.self_attn.register_forward_pre_hook(
                        self._make_pre_hook(idx), with_kwargs=True
                    )
                    self._handles.append(h)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()
        self._cached_prefill_masks.clear()


@contextmanager
def relevance_attention_context(
    model: torch.nn.Module,
    r_token: Optional[torch.Tensor],
    query_token_start: int,
    alpha: float = 0.0,
    layer_scope: str = "mid_late",
):
    """Context manager attaching RelevanceAttentionInjector when alpha != 0 and r_token is provided."""
    if r_token is None or alpha == 0.0:
        yield None
        return
    injector = RelevanceAttentionInjector(
        model=model,
        r_token=r_token,
        query_token_start=query_token_start,
        alpha=alpha,
        layer_scope=layer_scope,
    )
    with injector:
        yield injector


def extract_passage_attention_mass(
    model: torch.nn.Module,
    enc: Dict[str, torch.Tensor],
    spans: Sequence[PassageSpan],
    passage_token_indices: Sequence[Sequence[int]],
    r_token: torch.Tensor,
    query_token_start: int,
    alpha: float = 0.0,
    layer_scope: str = "mid_late",
) -> Dict[str, Any]:
    """
    Run a single prefill forward pass with output_attentions=True (requires eager
    attention implementation) and compute total attention mass from the final
    prompt token onto gold supporting passages vs distractor passages, plus
    per-passage mass by position.
    """
    device = next(model.parameters()).device
    inputs = {k: v.to(device) for k, v in enc.items()}

    prev_attn_impl = getattr(model.config, "_attn_implementation", "sdpa")
    switched = prev_attn_impl != "eager"
    if switched and hasattr(model, "set_attn_implementation"):
        model.set_attn_implementation("eager")

    try:
        with torch.no_grad():
            with relevance_attention_context(
                model, r_token=r_token, query_token_start=query_token_start, alpha=alpha, layer_scope=layer_scope
            ):
                out = model(**inputs, output_attentions=True, use_cache=False)

        attentions = out.attentions  # tuple of (B, H, N, N)
        target_layers = select_target_layers(len(attentions), layer_scope)

        # Average attention weights from final prompt token (row -1) across heads & target layers
        layer_vecs = []
        for l_idx in target_layers:
            # attentions[l_idx]: (1, H, N, N) -> row -1 -> mean over heads -> (N,)
            vec = attentions[l_idx][0, :, -1, :].float().mean(dim=0).cpu()
            layer_vecs.append(vec)
        mean_attn = torch.stack(layer_vecs, dim=0).mean(dim=0)

        gold_mass = 0.0
        distractor_mass = 0.0
        per_passage: List[Dict[str, Any]] = []
        num_p = max(1, len(spans))
        for m, (sp, tok_idxs) in enumerate(zip(spans, passage_token_indices)):
            mass = float(mean_attn[tok_idxs].sum().item()) if tok_idxs else 0.0
            if sp.is_supporting:
                gold_mass += mass
            else:
                distractor_mass += mass
            # Positional bucket: beginning (first third), middle (mid third), end (last third)
            rel_pos = m / max(1, num_p - 1) if num_p > 1 else 0.0
            per_passage.append(
                {
                    "passage_idx": m,
                    "rel_pos": round(rel_pos, 3),
                    "is_supporting": sp.is_supporting,
                    "score": round(sp.score, 4),
                    "attention_mass": round(mass, 6),
                }
            )

        return {
            "gold_mass": round(gold_mass, 6),
            "distractor_mass": round(distractor_mass, 6),
            "per_passage": per_passage,
        }
    finally:
        if switched and hasattr(model, "set_attn_implementation"):
            model.set_attn_implementation(prev_attn_impl)
