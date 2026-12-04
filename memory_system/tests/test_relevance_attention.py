"""
Unit tests for Relevance-Guided Attention (Eq. 3).

Verifies:
1. alpha=0 reproduces standard unmodified HuggingFace logits and greedy output (atol=1e-5).
2. alpha>0 monotonically increases post-softmax attention mass on high-relevance passage tokens.
3. KV-cached decoding with bias active matches non-cached full-sequence forward logits.
4. Both normalization modes ('centered', 'nonneg_minmax') and layer scopes ('all', 'mid_late').
"""

from __future__ import annotations

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from memory_system.llm.relevance_attention import (
    RelevanceAttentionInjector,
    normalize_passage_scores,
    relevance_attention_context,
    select_target_layers,
)


def _tiny_qwen2_model(attn_impl: str = "eager") -> Qwen2ForCausalLM:
    torch.manual_seed(0)
    cfg = Qwen2Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
        use_cache=True,
    )
    cfg._attn_implementation = attn_impl
    model = Qwen2ForCausalLM(cfg)
    model.eval()
    return model


def test_normalize_passage_scores():
    c = normalize_passage_scores([0.2, 0.8, 0.5], mode="centered")
    assert abs(sum(c)) < 1e-5
    assert c[1] > c[2] > c[0]

    mm = normalize_passage_scores([0.2, 0.8, 0.5], mode="nonneg_minmax")
    assert mm[0] == 0.0 and mm[1] == 1.0 and abs(mm[2] - 0.5) < 1e-6


def test_select_target_layers():
    assert select_target_layers(4, "all") == [0, 1, 2, 3]
    assert select_target_layers(4, "mid_late") == [2, 3]


def test_alpha_zero_matches_standard_forward_and_generate():
    for attn_impl in ("eager", "sdpa"):
        model = _tiny_qwen2_model(attn_impl=attn_impl)
        input_ids = torch.tensor([[1, 5, 6, 7, 8, 9, 10, 11]], dtype=torch.long)
        r_token = torch.tensor([0.0, 1.0, 1.0, -1.0, -1.0, 0.0, 0.0, 0.0], dtype=torch.float32)

        with torch.no_grad():
            std_logits = model(input_ids=input_ids, use_cache=False).logits
            std_gen = model.generate(input_ids=input_ids, max_new_tokens=5, do_sample=False)

            with relevance_attention_context(
                model, r_token=r_token, query_token_start=5, alpha=0.0, layer_scope="all"
            ):
                zero_logits = model(input_ids=input_ids, use_cache=False).logits
                zero_gen = model.generate(input_ids=input_ids, max_new_tokens=5, do_sample=False)

            # Also test injector entered directly with alpha=0.0
            inj = RelevanceAttentionInjector(
                model, r_token=r_token, query_token_start=5, alpha=0.0, layer_scope="all"
            )
            with inj:
                inj_logits = model(input_ids=input_ids, use_cache=False).logits

        assert torch.allclose(std_logits, zero_logits, atol=1e-5, rtol=1e-5)
        assert torch.allclose(std_logits, inj_logits, atol=1e-5, rtol=1e-5)
        assert torch.equal(std_gen, zero_gen)


def test_positive_alpha_shifts_attention_mass_to_target_passage():
    model = _tiny_qwen2_model(attn_impl="eager")
    input_ids = torch.tensor([[1, 5, 6, 7, 8, 9, 10, 11]], dtype=torch.long)
    # Tokens [1, 2] = passage A (score +1.0), tokens [3, 4] = passage B (score -1.0), query starts at 5
    r_token = torch.tensor([0.0, 1.0, 1.0, -1.0, -1.0, 0.0, 0.0, 0.0], dtype=torch.float32)

    masses_a = []
    masses_b = []
    with torch.no_grad():
        for alpha in (0.0, 1.0, 3.0):
            with relevance_attention_context(
                model, r_token=r_token, query_token_start=5, alpha=alpha, layer_scope="mid_late"
            ):
                out = model(input_ids=input_ids, output_attentions=True, use_cache=False)
            # Last layer, last query token (-1), mean over heads
            last_attn = out.attentions[-1][0, :, -1, :].mean(dim=0)
            masses_a.append(float(last_attn[1:3].sum()))
            masses_b.append(float(last_attn[3:5].sum()))

    assert masses_a[1] > masses_a[0]
    assert masses_a[2] > masses_a[1]
    assert masses_b[2] < masses_b[0]

    # Early layer (layer 0) must be untouched under mid_late
    with torch.no_grad():
        base_l0 = model(input_ids=input_ids, output_attentions=True, use_cache=False).attentions[0]
        with relevance_attention_context(
            model, r_token=r_token, query_token_start=5, alpha=3.0, layer_scope="mid_late"
        ):
            biased_l0 = model(input_ids=input_ids, output_attentions=True, use_cache=False).attentions[0]
    assert torch.allclose(base_l0, biased_l0, atol=1e-6)


def test_kv_cache_decode_matches_non_cached_logits():
    for attn_impl in ("eager", "sdpa"):
        model = _tiny_qwen2_model(attn_impl=attn_impl)
        prompt_ids = torch.tensor([[1, 5, 6, 7, 8, 9, 10]], dtype=torch.long)
        next_tok = torch.tensor([[12]], dtype=torch.long)
        full_ids = torch.cat([prompt_ids, next_tok], dim=1)
        r_token = torch.tensor([0.0, 1.2, 1.2, -0.8, -0.8, 0.0, 0.0], dtype=torch.float32)

        with torch.no_grad():
            with relevance_attention_context(
                model, r_token=r_token, query_token_start=5, alpha=2.0, layer_scope="all"
            ):
                full_out = model(input_ids=full_ids, use_cache=False)
                expected_next_logits = full_out.logits[:, -1, :]

                prefill_out = model(input_ids=prompt_ids, use_cache=True)
                decode_out = model(
                    input_ids=next_tok,
                    past_key_values=prefill_out.past_key_values,
                    use_cache=True,
                )
                cached_next_logits = decode_out.logits[:, -1, :]

        assert torch.allclose(expected_next_logits, cached_next_logits, atol=1e-4, rtol=1e-4)
