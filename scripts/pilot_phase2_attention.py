#!/usr/bin/env python3
"""
Phase 2 Go/No-Go Pilot: Relevance-Guided Attention (Eq. 3).

Protocol (fixed before running):
- Dataset: 200 HotpotQA validation dev examples from configs/splits.json (0:200).
- Sweep on Qwen2.5-1.5B-Instruct (bfloat16, greedy):
    alpha in {0.0, 0.5, 1.0, 2.0, 4.0}
    layer_scope in {'all', 'mid_late'}
    norm_mode in {'centered', 'nonneg_minmax'}
- Verify on Qwen2.5-3B-Instruct (bfloat16, greedy):
    alpha in {0.0, 0.5, 1.0, 2.0, 4.0} at best (layer_scope, norm_mode) from 1.5B.
- Controls at best alpha on both models:
    1. shuffled_R        : same scores randomly permuted across retrieved passages
    2. oracle_R          : gold supporting-fact=1.0, distractor=0.0
    3. filter_order_only : alpha=0.0, top-k ordered descending by relevance (standard baseline)
    4. unordered_alpha_0 : alpha=0.0, same top-k passages in original doc order
- Attention-mass probe (eager mode) on Qwen2.5-3B-Instruct:
    gold vs distractor attention mass & positional breakdown for alpha=0 vs best alpha.
- Decision rule:
    GO iff best alpha beats alpha=0 by >= +0.0200 (+2.0 Answer-F1 points)
    on BOTH Qwen2.5-1.5B and Qwen2.5-3B (paired bootstrap 95% CI reported).
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.loader import load_hotpotqa
from memory_system.config.observability import sync_perf_counter
from memory_system.evaluation.qa_metrics import (
    answer_token_metrics,
    compute_faithfulness,
    exact_match_score,
    retrieval_metrics_single,
)
from memory_system.llm.relevance_attention import (
    build_prompt_with_spans,
    build_token_bias_vector,
    extract_passage_attention_mass,
    relevance_attention_context,
)
from memory_system.retrieval.embeddings import EmbeddingModel


def get_git_commit() -> str:
    try:
        return (
            subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT)
            .decode("utf-8")
            .strip()
        )
    except Exception:
        return "unknown"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def paired_bootstrap_ci(
    vals_a: Sequence[float],
    vals_b: Sequence[float],
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, float]:
    """Paired bootstrap CI for mean(vals_a - vals_b)."""
    a = np.asarray(vals_a, dtype=np.float64)
    b = np.asarray(vals_b, dtype=np.float64)
    diff = a - b
    n = len(diff)
    rng = np.random.default_rng(seed)
    boot_means = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boot_means[i] = diff[idx].mean()
    return {
        "mean_diff": round(float(diff.mean()), 4),
        "ci95_low": round(float(np.percentile(boot_means, 2.5)), 4),
        "ci95_high": round(float(np.percentile(boot_means, 97.5)), 4),
        "p_greater_zero": round(float((boot_means > 0).mean()), 4),
    }


def prepare_retrieved_examples(
    examples: List[Dict[str, Any]],
    embed_model: EmbeddingModel,
    top_k: int = 5,
) -> List[Dict[str, Any]]:
    """Retrieve top-k passages once per example so all alpha/control runs share identical inputs."""
    prepared: List[Dict[str, Any]] = []
    for ex in examples:
        t0 = sync_perf_counter()
        q = ex["question"]
        p_dicts = ex["passage_dicts"]
        q_emb = np.asarray(embed_model.embed_query(q), dtype=np.float32)
        p_embs = np.asarray(
            embed_model.embed_documents([p["text"] for p in p_dicts]), dtype=np.float32
        )
        sims = (p_embs @ q_emb).tolist()
        ret_ms = (sync_perf_counter() - t0) * 1000.0

        ranked_idx = sorted(range(len(p_dicts)), key=lambda i: sims[i], reverse=True)[:top_k]
        ranked_passages = [p_dicts[i] for i in ranked_idx]
        ranked_scores = [float(sims[i]) for i in ranked_idx]

        # Original document order subset of the same top-k passages
        orig_idx = sorted(ranked_idx)
        orig_passages = [p_dicts[i] for i in orig_idx]
        orig_scores = [float(sims[i]) for i in orig_idx]

        ret_m = retrieval_metrics_single(
            [p["title"] for p in ranked_passages],
            ex["supporting_titles"],
            k=top_k,
        )

        prepared.append(
            {
                "id": ex["id"],
                "question": q,
                "answer": ex["answer"],
                "type": ex["type"],
                "level": ex["level"],
                "supporting_titles": ex["supporting_titles"],
                "ranked_passages": ranked_passages,
                "ranked_scores": ranked_scores,
                "orig_passages": orig_passages,
                "orig_scores": orig_scores,
                "retrieval_ms": ret_ms,
                "retrieval_metrics": ret_m,
            }
        )
    return prepared


def load_hf_model(model_name: str):
    local_candidate = ROOT / "data" / "model_cache" / model_name.split("/")[-1]
    target = str(local_candidate) if local_candidate.exists() else model_name
    tok = AutoTokenizer.from_pretrained(target)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    kwargs: Dict[str, Any] = {"device_map": "auto"}
    if torch.cuda.is_available():
        kwargs["dtype"] = torch.bfloat16
    model = AutoModelForCausalLM.from_pretrained(target, **kwargs)
    model.eval()
    return model, tok


def evaluate_config(
    prepared: List[Dict[str, Any]],
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    alpha: float,
    layer_scope: str,
    norm_mode: str,
    score_mode: str = "retriever",
    order_mode: str = "ranked",
    seed: int = 42,
    max_new_tokens: int = 48,
) -> Tuple[Dict[str, Any], List[float]]:
    """
    Evaluate one (alpha, layer_scope, norm_mode, score_mode, order_mode) configuration.
    Returns (summary_dict, per_example_f1_list).
    """
    device = next(model.parameters()).device
    rng = random.Random(seed)

    ems: List[float] = []
    f1s: List[float] = []
    faiths: List[float] = []
    halls: List[float] = []
    gen_lats: List[float] = []
    bias_lats: List[float] = []
    ret_lats: List[float] = []
    ret_ps: List[float] = []
    ret_rs: List[float] = []
    ret_f1s: List[float] = []

    for ex in prepared:
        if order_mode == "ranked":
            passages = ex["ranked_passages"]
            base_scores = list(ex["ranked_scores"])
        elif order_mode == "original":
            passages = ex["orig_passages"]
            base_scores = list(ex["orig_scores"])
        else:
            raise ValueError(order_mode)

        if score_mode == "retriever":
            scores = base_scores
        elif score_mode == "shuffled":
            scores = list(base_scores)
            rng.shuffle(scores)
        elif score_mode == "oracle":
            scores = [1.0 if p.get("is_supporting", False) else 0.0 for p in passages]
        else:
            raise ValueError(score_mode)

        prompt, spans, q_char_start = build_prompt_with_spans(
            tokenizer, ex["question"], passages, scores
        )
        enc, r_token, q_tok_start, _ = build_token_bias_vector(
            tokenizer, prompt, spans, q_char_start, norm_mode=norm_mode
        )
        inputs = {k: v.to(device) for k, v in enc.items()}
        prompt_len = int(inputs["input_ids"].shape[-1])

        t_gen = sync_perf_counter()
        bias_ms = 0.0
        with torch.no_grad():
            with relevance_attention_context(
                model,
                r_token=r_token,
                query_token_start=q_tok_start,
                alpha=alpha,
                layer_scope=layer_scope,
            ) as inj:
                out = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                )
                if inj is not None:
                    bias_ms = inj.bias_build_ms

        total_gen_ms = (sync_perf_counter() - t_gen) * 1000.0
        ans = tokenizer.decode(out[0][prompt_len:], skip_special_tokens=True).strip()
        ans = ans.splitlines()[0].strip() if ans else ""

        em = exact_match_score(ans, ex["answer"])
        f1, _, _ = answer_token_metrics(ans, ex["answer"])
        ctx_str = "\n".join(p["text"] for p in passages)
        f_res = compute_faithfulness(ans, ctx_str, ex["question"])

        ems.append(em)
        f1s.append(f1)
        faiths.append(f_res["faithfulness_score"])
        halls.append(f_res["hallucinated"])
        bias_lats.append(bias_ms)
        gen_lats.append(max(0.0, total_gen_ms - bias_ms))
        ret_lats.append(ex["retrieval_ms"])
        ret_ps.append(ex["retrieval_metrics"]["retrieval_precision"])
        ret_rs.append(ex["retrieval_metrics"]["retrieval_recall"])
        ret_f1s.append(ex["retrieval_metrics"]["retrieval_f1"])

    summary = {
        "alpha": alpha,
        "layer_scope": layer_scope,
        "norm_mode": norm_mode,
        "score_mode": score_mode,
        "order_mode": order_mode,
        "n": len(prepared),
        "answer_em": round(float(np.mean(ems)), 4),
        "answer_f1": round(float(np.mean(f1s)), 4),
        "faithfulness": round(float(np.mean(faiths)), 4),
        "hallucination_rate": round(float(np.mean(halls)), 4),
        "retrieval_precision": round(float(np.mean(ret_ps)), 4),
        "retrieval_recall": round(float(np.mean(ret_rs)), 4),
        "retrieval_f1": round(float(np.mean(ret_f1s)), 4),
        "retrieval_ms": round(float(np.mean(ret_lats)), 2),
        "attention_bias_ms": round(float(np.mean(bias_lats)), 2),
        "generation_ms": round(float(np.mean(gen_lats)), 2),
        "total_ms": round(
            float(np.mean(ret_lats) + np.mean(bias_lats) + np.mean(gen_lats)), 2
        ),
    }
    return summary, f1s


def run_attention_probe(
    prepared: List[Dict[str, Any]],
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    best_alpha: float,
    layer_scope: str,
    norm_mode: str,
    out_prefix: Path,
) -> Dict[str, Any]:
    """Probe attention mass on gold vs distractor passages and by passage rank/position."""
    gold_by_alpha: Dict[float, List[float]] = {0.0: [], best_alpha: []}
    dist_by_alpha: Dict[float, List[float]] = {0.0: [], best_alpha: []}
    pos_gold: Dict[float, Dict[int, List[float]]] = {
        0.0: {i: [] for i in range(5)},
        best_alpha: {i: [] for i in range(5)},
    }
    pos_all: Dict[float, Dict[int, List[float]]] = {
        0.0: {i: [] for i in range(5)},
        best_alpha: {i: [] for i in range(5)},
    }

    for alpha in (0.0, best_alpha):
        for ex in prepared:
            passages = ex["ranked_passages"]
            scores = ex["ranked_scores"]
            prompt, spans, q_char_start = build_prompt_with_spans(
                tokenizer, ex["question"], passages, scores
            )
            enc, r_token, q_tok_start, p_tok_idxs = build_token_bias_vector(
                tokenizer, prompt, spans, q_char_start, norm_mode=norm_mode
            )
            res = extract_passage_attention_mass(
                model=model,
                enc=enc,
                spans=spans,
                passage_token_indices=p_tok_idxs,
                r_token=r_token,
                query_token_start=q_tok_start,
                alpha=alpha,
                layer_scope=layer_scope,
            )
            gold_by_alpha[alpha].append(res["gold_mass"])
            dist_by_alpha[alpha].append(res["distractor_mass"])
            for item in res["per_passage"]:
                p_idx = item["passage_idx"]
                if p_idx < 5:
                    pos_all[alpha][p_idx].append(item["attention_mass"])
                    if item["is_supporting"]:
                        pos_gold[alpha][p_idx].append(item["attention_mass"])

    probe_summary = {
        "alpha_0": {
            "mean_gold_mass": round(float(np.mean(gold_by_alpha[0.0])), 6),
            "mean_distractor_mass": round(float(np.mean(dist_by_alpha[0.0])), 6),
            "by_rank_all": {
                str(i): round(float(np.mean(pos_all[0.0][i])), 6) for i in range(5)
            },
            "by_rank_gold": {
                str(i): round(float(np.mean(pos_gold[0.0][i])), 6) if pos_gold[0.0][i] else 0.0
                for i in range(5)
            },
        },
        "best_alpha": {
            "alpha": best_alpha,
            "mean_gold_mass": round(float(np.mean(gold_by_alpha[best_alpha])), 6),
            "mean_distractor_mass": round(float(np.mean(dist_by_alpha[best_alpha])), 6),
            "by_rank_all": {
                str(i): round(float(np.mean(pos_all[best_alpha][i])), 6) for i in range(5)
            },
            "by_rank_gold": {
                str(i): round(float(np.mean(pos_gold[best_alpha][i])), 6) if pos_gold[best_alpha][i] else 0.0
                for i in range(5)
            },
        },
    }

    # Publication-style plot (PNG + SVG)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    # Panel A: Total attention mass on Gold vs Distractors
    cats = ["Gold Supporting", "Distractors"]
    vals_0 = [probe_summary["alpha_0"]["mean_gold_mass"], probe_summary["alpha_0"]["mean_distractor_mass"]]
    vals_a = [probe_summary["best_alpha"]["mean_gold_mass"], probe_summary["best_alpha"]["mean_distractor_mass"]]
    x = np.arange(len(cats))
    w = 0.34
    axes[0].bar(x - w / 2, vals_0, w, label="alpha = 0 (Baseline)", color="#6b7280")
    axes[0].bar(x + w / 2, vals_a, w, label=f"alpha = {best_alpha} (ARGMT)", color="#2563eb")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(cats)
    axes[0].set_ylabel("Mean Attention Mass (Final Token)")
    axes[0].set_title("Attention Mass: Gold vs. Distractors")
    axes[0].legend(frameon=False)
    axes[0].grid(axis="y", alpha=0.25)

    # Panel B: Gold passage attention mass by rank/position
    ranks = np.arange(5)
    g_0 = [probe_summary["alpha_0"]["by_rank_gold"][str(i)] for i in range(5)]
    g_a = [probe_summary["best_alpha"]["by_rank_gold"][str(i)] for i in range(5)]
    axes[1].plot(ranks + 1, g_0, marker="o", label="alpha = 0", color="#6b7280", linewidth=2)
    axes[1].plot(ranks + 1, g_a, marker="s", label=f"alpha = {best_alpha}", color="#2563eb", linewidth=2)
    axes[1].set_xticks(ranks + 1)
    axes[1].set_xlabel("Retrieved Passage Rank / Position (1 = Top)")
    axes[1].set_ylabel("Mean Attention Mass on Gold Passage")
    axes[1].set_title("Gold Attention Mass by Passage Position")
    axes[1].legend(frameon=False)
    axes[1].grid(alpha=0.25)

    fig.tight_layout()
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_prefix.with_suffix(".png"), dpi=220)
    fig.savefig(out_prefix.with_suffix(".svg"))
    plt.close(fig)
    return probe_summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits-config", default="configs/splits.json")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-json", default="results/phase2_pilot.json")
    parser.add_argument("--out-fig", default="results/phase2_attention_mass")
    args = parser.parse_args()

    set_seed(args.seed)
    commit = get_git_commit()
    splits = json.loads(Path(args.splits_config).read_text(encoding="utf-8"))
    dev_cfg = splits["hotpotqa_distractor"]["dev"]

    print(
        f"Phase 2 Pilot | commit={commit} | dev={dev_cfg['split']}[{dev_cfg['offset']}:{dev_cfg['offset']+dev_cfg['limit']}]",
        flush=True,
    )
    dev_examples = load_hotpotqa(
        split=dev_cfg["split"],
        limit=dev_cfg["limit"],
        config_name=splits["hotpotqa_distractor"]["config"],
        seed=splits["seed"],
        offset=dev_cfg["offset"],
    )

    embed_device = "cuda" if torch.cuda.is_available() else "cpu"
    embed_model = EmbeddingModel(model_name="all-MiniLM-L6-v2", device=embed_device)
    prepared = prepare_retrieved_examples(dev_examples, embed_model, top_k=args.top_k)

    alphas = [0.0, 0.5, 1.0, 2.0, 4.0]
    layer_scopes = ["all", "mid_late"]
    norm_modes = ["centered", "nonneg_minmax"]

    cache_path = Path(args.out_json).with_name("phase2_pilot_cache.json")
    cache: Dict[str, Any] = (
        json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
    )

    def run_cached(
        tag: str,
        model_obj: AutoModelForCausalLM,
        tok_obj: AutoTokenizer,
        alpha: float,
        layer_scope: str,
        norm_mode: str,
        score_mode: str = "retriever",
        order_mode: str = "ranked",
    ) -> Tuple[Dict[str, Any], List[float]]:
        key = f"{tag}|a={alpha}|ls={layer_scope}|nm={norm_mode}|sm={score_mode}|om={order_mode}"
        if key in cache:
            entry = cache[key]
            return entry["summary"], entry["f1s"]
        summary, f1s = evaluate_config(
            prepared,
            model_obj,
            tok_obj,
            alpha=alpha,
            layer_scope=layer_scope,
            norm_mode=norm_mode,
            score_mode=score_mode,
            order_mode=order_mode,
            seed=args.seed,
        )
        cache[key] = {"summary": summary, "f1s": f1s}
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(cache), encoding="utf-8")
        return summary, f1s

    # 1. Qwen2.5-1.5B-Instruct full sweep
    print("\n--- Loading Qwen/Qwen2.5-1.5B-Instruct ---", flush=True)
    m15, tok15 = load_hf_model("Qwen/Qwen2.5-1.5B-Instruct")
    t0 = time.perf_counter()
    base15_sum, base15_f1s = run_cached(
        "1.5b", m15, tok15, alpha=0.0, layer_scope="mid_late", norm_mode="centered"
    )
    print(f"[1.5B] alpha=0.0 | F1={base15_sum['answer_f1']:.4f} EM={base15_sum['answer_em']:.4f} ({time.perf_counter()-t0:.1f}s)", flush=True)

    sweep_15: List[Dict[str, Any]] = [base15_sum]
    f1_map_15: Dict[Tuple[str, str, float], List[float]] = {}
    best_cfg_15 = {"answer_f1": -1.0, "layer_scope": "mid_late", "norm_mode": "centered", "alpha": 0.0}

    for ls in layer_scopes:
        for nm in norm_modes:
            for a in alphas:
                if a == 0.0:
                    continue
                res, f1s = run_cached(
                    "1.5b", m15, tok15, alpha=a, layer_scope=ls, norm_mode=nm
                )
                boot = paired_bootstrap_ci(f1s, base15_f1s, seed=args.seed)
                res["delta_f1_vs_0"] = boot["mean_diff"]
                res["ci95_low"] = boot["ci95_low"]
                res["ci95_high"] = boot["ci95_high"]
                sweep_15.append(res)
                f1_map_15[(ls, nm, a)] = f1s
                print(
                    f"[1.5B] scope={ls:8s} norm={nm:13s} a={a:.1f} | "
                    f"F1={res['answer_f1']:.4f} (Δ={boot['mean_diff']:+.4f} [{boot['ci95_low']:+.4f},{boot['ci95_high']:+.4f}]) "
                    f"EM={res['answer_em']:.4f} bias={res['attention_bias_ms']:.1f}ms",
                    flush=True,
                )
                if res["answer_f1"] > best_cfg_15["answer_f1"]:
                    best_cfg_15 = {
                        "answer_f1": res["answer_f1"],
                        "layer_scope": ls,
                        "norm_mode": nm,
                        "alpha": a,
                    }

    # Controls on 1.5B at best config
    b_ls, b_nm, b_a = best_cfg_15["layer_scope"], best_cfg_15["norm_mode"], best_cfg_15["alpha"]
    ctrl15_shuffled, ctrl15_shuf_f1s = run_cached(
        "1.5b", m15, tok15, alpha=b_a, layer_scope=b_ls, norm_mode=b_nm, score_mode="shuffled"
    )
    ctrl15_oracle, ctrl15_ora_f1s = run_cached(
        "1.5b", m15, tok15, alpha=b_a, layer_scope=b_ls, norm_mode=b_nm, score_mode="oracle"
    )
    ctrl15_unord, ctrl15_unord_f1s = run_cached(
        "1.5b", m15, tok15, alpha=0.0, layer_scope=b_ls, norm_mode=b_nm, order_mode="original"
    )
    ctrl15_shuffled["vs_alpha0"] = paired_bootstrap_ci(ctrl15_shuf_f1s, base15_f1s, seed=args.seed)
    ctrl15_oracle["vs_alpha0"] = paired_bootstrap_ci(ctrl15_ora_f1s, base15_f1s, seed=args.seed)
    ctrl15_unord["vs_alpha0"] = paired_bootstrap_ci(ctrl15_unord_f1s, base15_f1s, seed=args.seed)
    print(
        f"[1.5B controls] shuf={ctrl15_shuffled['answer_f1']:.4f} "
        f"oracle={ctrl15_oracle['answer_f1']:.4f} unord={ctrl15_unord['answer_f1']:.4f}",
        flush=True,
    )
    controls_15 = {
        "filter_order_only_alpha_0": base15_sum,
        "unordered_alpha_0": ctrl15_unord,
        "shuffled_R": ctrl15_shuffled,
        "oracle_R": ctrl15_oracle,
    }
    del m15
    torch.cuda.empty_cache()

    # 2. Qwen2.5-3B-Instruct verification across all alphas + both layer_scopes at best norm_mode
    print("\n--- Loading Qwen/Qwen2.5-3B-Instruct ---", flush=True)
    m3, tok3 = load_hf_model("Qwen/Qwen2.5-3B-Instruct")
    base3_sum, base3_f1s = run_cached(
        "3b", m3, tok3, alpha=0.0, layer_scope=b_ls, norm_mode=b_nm
    )
    print(f"[3B] alpha=0.0 | F1={base3_sum['answer_f1']:.4f} EM={base3_sum['answer_em']:.4f}", flush=True)

    sweep_3: List[Dict[str, Any]] = [base3_sum]
    f1_map_3: Dict[Tuple[str, str, float], List[float]] = {}
    best_cfg_3 = {"answer_f1": -1.0, "layer_scope": b_ls, "norm_mode": b_nm, "alpha": 0.0}

    for ls in layer_scopes:
        for a in alphas:
            if a == 0.0:
                continue
            res, f1s = run_cached(
                "3b", m3, tok3, alpha=a, layer_scope=ls, norm_mode=b_nm
            )
            boot = paired_bootstrap_ci(f1s, base3_f1s, seed=args.seed)
            res["delta_f1_vs_0"] = boot["mean_diff"]
            res["ci95_low"] = boot["ci95_low"]
            res["ci95_high"] = boot["ci95_high"]
            sweep_3.append(res)
            f1_map_3[(ls, b_nm, a)] = f1s
            print(
                f"[3B] scope={ls:8s} norm={b_nm:13s} a={a:.1f} | "
                f"F1={res['answer_f1']:.4f} (Δ={boot['mean_diff']:+.4f} [{boot['ci95_low']:+.4f},{boot['ci95_high']:+.4f}]) "
                f"EM={res['answer_em']:.4f} bias={res['attention_bias_ms']:.1f}ms",
                flush=True,
            )
            if res["answer_f1"] > best_cfg_3["answer_f1"]:
                best_cfg_3 = {
                    "answer_f1": res["answer_f1"],
                    "layer_scope": ls,
                    "norm_mode": b_nm,
                    "alpha": a,
                }

    b3_ls, b3_nm, b3_a = best_cfg_3["layer_scope"], best_cfg_3["norm_mode"], best_cfg_3["alpha"]
    ctrl3_shuffled, ctrl3_shuf_f1s = run_cached(
        "3b", m3, tok3, alpha=b3_a, layer_scope=b3_ls, norm_mode=b3_nm, score_mode="shuffled"
    )
    ctrl3_oracle, ctrl3_ora_f1s = run_cached(
        "3b", m3, tok3, alpha=b3_a, layer_scope=b3_ls, norm_mode=b3_nm, score_mode="oracle"
    )
    ctrl3_unord, ctrl3_unord_f1s = run_cached(
        "3b", m3, tok3, alpha=0.0, layer_scope=b3_ls, norm_mode=b3_nm, order_mode="original"
    )
    ctrl3_shuffled["vs_alpha0"] = paired_bootstrap_ci(ctrl3_shuf_f1s, base3_f1s, seed=args.seed)
    ctrl3_oracle["vs_alpha0"] = paired_bootstrap_ci(ctrl3_ora_f1s, base3_f1s, seed=args.seed)
    ctrl3_unord["vs_alpha0"] = paired_bootstrap_ci(ctrl3_unord_f1s, base3_f1s, seed=args.seed)
    print(
        f"[3B controls] shuf={ctrl3_shuffled['answer_f1']:.4f} "
        f"oracle={ctrl3_oracle['answer_f1']:.4f} unord={ctrl3_unord['answer_f1']:.4f}",
        flush=True,
    )
    controls_3 = {
        "filter_order_only_alpha_0": base3_sum,
        "unordered_alpha_0": ctrl3_unord,
        "shuffled_R": ctrl3_shuffled,
        "oracle_R": ctrl3_oracle,
    }

    # 3. Attention-mass probe on 3B
    print(f"\n--- Running Attention-Mass Probe on 3B (alpha=0 vs {b3_a}, {b3_ls}, {b3_nm}) ---", flush=True)
    probe = run_attention_probe(
        prepared,
        m3,
        tok3,
        best_alpha=b3_a,
        layer_scope=b3_ls,
        norm_mode=b3_nm,
        out_prefix=Path(args.out_fig),
    )

    # Decision rule check
    boot15 = paired_bootstrap_ci(f1_map_15[(b_ls, b_nm, b_a)], base15_f1s, seed=args.seed)
    boot3 = paired_bootstrap_ci(f1_map_3[(b3_ls, b3_nm, b3_a)], base3_f1s, seed=args.seed)
    go = (boot15["mean_diff"] >= 0.0200) and (boot3["mean_diff"] >= 0.0200)

    report = {
        "commit_hash": commit,
        "seed": args.seed,
        "dev_slice": dev_cfg,
        "top_k": args.top_k,
        "decision": "GO" if go else "NO-GO",
        "decision_threshold_f1_delta": 0.02,
        "qwen_1_5b": {
            "best_config": best_cfg_15,
            "best_vs_alpha0_bootstrap": boot15,
            "sweep": sweep_15,
            "controls": controls_15,
        },
        "qwen_3b": {
            "best_config": best_cfg_3,
            "best_vs_alpha0_bootstrap": boot3,
            "sweep": sweep_3,
            "controls": controls_3,
        },
        "attention_mass_probe_3b": probe,
    }

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"\nDECISION: {report['decision']} | "
        f"1.5B ΔF1={boot15['mean_diff']:+.4f} [{boot15['ci95_low']:+.4f},{boot15['ci95_high']:+.4f}] | "
        f"3B ΔF1={boot3['mean_diff']:+.4f} [{boot3['ci95_low']:+.4f},{boot3['ci95_high']:+.4f}]",
        flush=True,
    )
    print(f"Saved -> {out_path} and {args.out_fig}.png/.svg", flush=True)


if __name__ == "__main__":
    main()
