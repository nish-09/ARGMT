#!/usr/bin/env python3
"""
Phase 1: Train and evaluate the Adaptive Logistic Router on same-distribution
retrieve-vs-skip labels derived from HotpotQA (train split only).

Label definition (no cross-dataset shortcuts):
    label = 1  if  F1(with_retrieval) > F1(no_retrieval)
    label = 0  otherwise

Evaluates on a disjoint HotpotQA validation dev subset against:
    1. always-retrieve
    2. never-retrieve
    3. rule-table (MemoryRouter mode='rule')
    4. majority-class baseline
    5. adaptive router across thresholds tau in {0.3, 0.4, 0.5, 0.6, 0.7, 0.8}
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.loader import load_hotpotqa
from memory_system.config.observability import sync_perf_counter
from memory_system.evaluation.qa_metrics import answer_token_metrics, exact_match_score
from memory_system.memory_router.learned_router import (
    AdaptiveLogisticRouter,
    build_feature_vector,
)
from memory_system.memory_router.router import MemoryRouter
from memory_system.query_processor.processor import QueryProcessor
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
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def retrieve_top_k_dense(
    question: str,
    passages: List[str],
    embed_model: EmbeddingModel,
    k: int = 5,
) -> Tuple[List[str], float]:
    t0 = sync_perf_counter()
    q_emb = np.asarray(embed_model.embed_query(question), dtype=np.float32)
    p_embs = np.asarray(embed_model.embed_documents(passages), dtype=np.float32)
    sims = p_embs @ q_emb
    top_idx = np.argsort(-sims)[: min(k, len(passages))]
    selected = [passages[i] for i in top_idx]
    ret_ms = (sync_perf_counter() - t0) * 1000.0
    return selected, ret_ms


def greedy_answer(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    question: str,
    context_passages: List[str] | None,
    max_new_tokens: int = 48,
) -> Tuple[str, float]:
    t0 = sync_perf_counter()
    if context_passages:
        ctx = "\n\n".join(f"[{i+1}] {p}" for i, p in enumerate(context_passages))
        user_msg = (
            f"Context:\n{ctx}\n\n"
            f"Question: {question}\n"
            f"Answer concisely with only the direct answer (a short phrase or yes/no)."
        )
    else:
        user_msg = (
            f"Question: {question}\n"
            f"Answer concisely from memory with only the direct answer (a short phrase or yes/no)."
        )

    messages = [
        {
            "role": "system",
            "content": "You are a precise question answering assistant. Give short, exact answers without extra explanation.",
        },
        {"role": "user", "content": user_msg},
    ]

    if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    else:
        prompt = f"{messages[0]['content']}\n\n{user_msg}\nAnswer:"

    inputs = tokenizer(prompt, return_tensors="pt")
    device = next(model.parameters()).device
    inputs = {k: v.to(device) for k, v in inputs.items()}
    prompt_len = int(inputs["input_ids"].shape[-1])

    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
    gen_tokens = out[0][prompt_len:]
    ans = tokenizer.decode(gen_tokens, skip_special_tokens=True).strip()
    # Take first non-empty line for clean EM/F1
    ans = ans.splitlines()[0].strip() if ans else ""
    lat_ms = (sync_perf_counter() - t0) * 1000.0
    return ans, lat_ms


def label_examples(
    examples: List[Dict[str, Any]],
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    embed_model: EmbeddingModel,
    processor: QueryProcessor,
    top_k: int,
    split_name: str,
) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    t_start = time.perf_counter()
    for idx, ex in enumerate(examples):
        q = ex["question"]
        gold = ex["answer"]
        passages = ex["passages"]

        t_qp = sync_perf_counter()
        pq = processor.process(q)
        q_emb = embed_model.embed_query(q)
        qp_ms = (sync_perf_counter() - t_qp) * 1000.0

        ans_no_ret, lat_no_ret = greedy_answer(model, tokenizer, q, None)
        f1_no_ret, _, _ = answer_token_metrics(ans_no_ret, gold)
        em_no_ret = exact_match_score(ans_no_ret, gold)

        top_passages, ret_ms = retrieve_top_k_dense(q, passages, embed_model, k=top_k)
        ans_ret, gen_ret_ms = greedy_answer(model, tokenizer, q, top_passages)
        f1_ret, _, _ = answer_token_metrics(ans_ret, gold)
        em_ret = exact_match_score(ans_ret, gold)

        # Strict same-distribution label: did retrieval strictly improve F1?
        label = 1 if f1_ret > f1_no_ret else 0

        records.append(
            {
                "id": ex["id"],
                "question": q,
                "gold_answer": gold,
                "type": ex.get("type", "unknown"),
                "level": ex.get("level", "unknown"),
                "processed_query": pq,
                "query_embedding": q_emb,
                "qp_ms": round(qp_ms, 2),
                "ans_no_ret": ans_no_ret,
                "f1_no_ret": round(f1_no_ret, 4),
                "em_no_ret": em_no_ret,
                "lat_no_ret_ms": round(lat_no_ret, 2),
                "ans_ret": ans_ret,
                "f1_ret": round(f1_ret, 4),
                "em_ret": em_ret,
                "ret_ms": round(ret_ms, 2),
                "gen_ret_ms": round(gen_ret_ms, 2),
                "lat_ret_ms": round(ret_ms + gen_ret_ms, 2),
                "label": label,
            }
        )
        if (idx + 1) % 25 == 0 or (idx + 1) == len(examples):
            elapsed = time.perf_counter() - t_start
            pos_rate = sum(r["label"] for r in records) / len(records)
            print(
                f"[{split_name}] {idx+1}/{len(examples)} done in {elapsed:.1f}s | "
                f"pos_rate(ret_helps)={pos_rate:.3f}",
                flush=True,
            )
    return records


def evaluate_routing_policy(
    records: List[Dict[str, Any]],
    decisions: List[bool],
    overhead_ms: List[float],
) -> Dict[str, float]:
    """Evaluate retrieve-vs-skip accuracy and end-to-end EM/F1/latency."""
    n = len(records)
    correct = 0
    f1s: List[float] = []
    ems: List[float] = []
    lats: List[float] = []
    retrieve_count = 0

    for rec, do_ret, ov_ms in zip(records, decisions, overhead_ms):
        if int(do_ret) == rec["label"]:
            correct += 1
        if do_ret:
            retrieve_count += 1
            f1s.append(rec["f1_ret"])
            ems.append(rec["em_ret"])
            lats.append(rec["qp_ms"] + ov_ms + rec["lat_ret_ms"])
        else:
            f1s.append(rec["f1_no_ret"])
            ems.append(rec["em_no_ret"])
            lats.append(rec["qp_ms"] + ov_ms + rec["lat_no_ret_ms"])

    return {
        "n": n,
        "routing_acc": round(correct / n, 4),
        "retrieve_rate": round(retrieve_count / n, 4),
        "skip_rate": round(1.0 - (retrieve_count / n), 4),
        "answer_em": round(float(np.mean(ems)), 4),
        "answer_f1": round(float(np.mean(f1s)), 4),
        "mean_latency_ms": round(float(np.mean(lats)), 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-name", default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--embed-model", default="all-MiniLM-L6-v2")
    parser.add_argument("--n-train", type=int, default=400)
    parser.add_argument("--n-dev", type=int, default=150)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-config", default="configs/router_default.json")
    parser.add_argument("--out-results", default="results/phase1_router_eval.json")
    args = parser.parse_args()

    set_seed(args.seed)
    commit_hash = get_git_commit()
    print(f"Commit={commit_hash} | Model={args.model_name} | Seed={args.seed}")

    embed_device = "cuda" if torch.cuda.is_available() else "cpu"
    embed_model = EmbeddingModel(model_name=args.embed_model, device=embed_device)
    processor = QueryProcessor()

    print(f"Loading tokenizer & model '{args.model_name}'...")
    local_candidate = ROOT / "data" / "model_cache" / args.model_name.split("/")[-1]
    load_target = str(local_candidate) if local_candidate.exists() else args.model_name
    tokenizer = AutoTokenizer.from_pretrained(load_target)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model_kwargs: Dict[str, Any] = {"device_map": "auto"}
    if torch.cuda.is_available():
        model_kwargs["dtype"] = torch.bfloat16
    model = AutoModelForCausalLM.from_pretrained(load_target, **model_kwargs)
    model.eval()

    print(f"Loading HotpotQA train ({args.n_train}) and dev ({args.n_dev})...")
    train_examples = load_hotpotqa(
        split="train", limit=args.n_train, config_name="distractor", seed=args.seed, offset=0
    )
    dev_examples = load_hotpotqa(
        split="validation", limit=args.n_dev, config_name="distractor", seed=args.seed, offset=0
    )

    train_records = label_examples(
        train_examples, model, tokenizer, embed_model, processor, args.top_k, "train"
    )
    dev_records = label_examples(
        dev_examples, model, tokenizer, embed_model, processor, args.top_k, "dev"
    )

    X_train = np.stack(
        [build_feature_vector(r["processed_query"], r["query_embedding"]) for r in train_records]
    )
    y_train = np.asarray([r["label"] for r in train_records], dtype=np.int64)

    X_dev = np.stack(
        [build_feature_vector(r["processed_query"], r["query_embedding"]) for r in dev_records]
    )
    y_dev = np.asarray([r["label"] for r in dev_records], dtype=np.int64)

    train_pos = int(y_train.sum())
    train_neg = int(len(y_train) - train_pos)
    dev_pos = int(y_dev.sum())
    dev_neg = int(len(y_dev) - dev_pos)
    print(
        f"Class balance | train: pos={train_pos}/{len(y_train)} ({train_pos/len(y_train):.3f}), "
        f"dev: pos={dev_pos}/{len(y_dev)} ({dev_pos/len(y_dev):.3f})"
    )

    # Fit scaler + tune C strictly on train CV
    scaler = StandardScaler()
    X_train_std = scaler.fit_transform(X_train)

    best_c = 0.1
    best_cv = -1.0
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=args.seed)
    for c_val in [0.01, 0.05, 0.1, 0.5, 1.0, 5.0]:
        clf = LogisticRegression(
            C=c_val, max_iter=1000, class_weight="balanced", random_state=args.seed
        )
        scores = cross_val_score(clf, X_train_std, y_train, cv=cv, scoring="roc_auc")
        mean_auc = float(np.mean(scores))
        print(f"  Train 5-fold CV ROC-AUC | C={c_val}: {mean_auc:.4f}")
        if mean_auc > best_cv:
            best_cv = mean_auc
            best_c = c_val

    # Also fit unweighted LogisticRegression at best_c for calibrated probability comparison
    final_clf = LogisticRegression(
        C=best_c, max_iter=1000, class_weight=None, random_state=args.seed
    )
    final_clf.fit(X_train_std, y_train)

    router_model = AdaptiveLogisticRouter(
        weights=final_clf.coef_[0],
        bias=float(final_clf.intercept_[0]),
        scaler_mean=scaler.mean_,
        scaler_scale=scaler.scale_,
        threshold=0.5,
        use_embeddings=True,
        metadata={
            "label_model": args.model_name,
            "embed_model": args.embed_model,
            "label_source": "hotpotqa/hotpot_qa distractor train split: label=1 iff greedy f1_ret > f1_no_ret",
            "n_train": args.n_train,
            "n_dev": args.n_dev,
            "top_k": args.top_k,
            "seed": args.seed,
            "train_pos_count": train_pos,
            "train_neg_count": train_neg,
            "train_pos_rate": round(train_pos / len(y_train), 4),
            "cv_roc_auc": round(best_cv, 4),
            "best_C": best_c,
            "class_weight": "none_calibrated",
            "commit_hash": commit_hash,
        },
    )

    # Evaluate baselines on dev
    always_dec = [True] * len(dev_records)
    never_dec = [False] * len(dev_records)
    majority_label = bool(train_pos >= train_neg)
    majority_dec = [majority_label] * len(dev_records)

    rule_router = MemoryRouter(mode="rule")
    rule_dec: List[bool] = []
    rule_ov: List[float] = []
    for r in dev_records:
        t0 = sync_perf_counter()
        d = rule_router.route(r["processed_query"])
        rule_ov.append((sync_perf_counter() - t0) * 1000.0)
        rule_dec.append(not d.skip_retrieval)

    baseline_results = {
        "always_retrieve": evaluate_routing_policy(dev_records, always_dec, [0.0] * len(dev_records)),
        "never_retrieve": evaluate_routing_policy(dev_records, never_dec, [0.0] * len(dev_records)),
        "majority_class": evaluate_routing_policy(dev_records, majority_dec, [0.0] * len(dev_records)),
        "rule_table": evaluate_routing_policy(dev_records, rule_dec, rule_ov),
    }

    # Evaluate adaptive router at multiple thresholds on dev
    dev_probs: List[float] = []
    adaptive_ov: List[float] = []
    for r in dev_records:
        t0 = sync_perf_counter()
        p = router_model.predict_proba(r["processed_query"], r["query_embedding"])
        adaptive_ov.append((sync_perf_counter() - t0) * 1000.0)
        dev_probs.append(p)

    threshold_results: Dict[str, Dict[str, float]] = {}
    best_tau = 0.5
    best_f1 = -1.0
    for tau in [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]:
        decs = [p >= tau for p in dev_probs]
        res = evaluate_routing_policy(dev_records, decs, adaptive_ov)
        res["threshold"] = tau
        threshold_results[f"adaptive_tau_{tau:.1f}"] = res
        # Pick best tau on dev maximizing Answer F1 (ties: higher routing_acc)
        if res["answer_f1"] > best_f1 or (
            abs(res["answer_f1"] - best_f1) < 1e-6
            and res["routing_acc"] > threshold_results.get(f"adaptive_tau_{best_tau:.1f}", {}).get("routing_acc", -1.0)
        ):
            best_f1 = res["answer_f1"]
            best_tau = tau

    router_model.threshold = best_tau
    router_model.metadata["dev_selected_threshold"] = best_tau
    router_model.save(args.out_config)

    # Save full report JSON + CSV
    out_res_path = Path(args.out_results)
    out_res_path.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        "commit_hash": commit_hash,
        "seed": args.seed,
        "model_name": args.model_name,
        "embed_model": args.embed_model,
        "top_k": args.top_k,
        "train_class_balance": {"pos": train_pos, "neg": train_neg, "pos_rate": round(train_pos / len(y_train), 4)},
        "dev_class_balance": {"pos": dev_pos, "neg": dev_neg, "pos_rate": round(dev_pos / len(y_dev), 4)},
        "selected_threshold": best_tau,
        "baselines": baseline_results,
        "adaptive_thresholds": threshold_results,
    }
    out_res_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    csv_path = out_res_path.with_suffix(".csv")
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "id", "type", "level", "label", "p_retrieve",
                "f1_no_ret", "em_no_ret", "lat_no_ret_ms",
                "f1_ret", "em_ret", "ret_ms", "gen_ret_ms", "lat_ret_ms",
            ],
        )
        writer.writeheader()
        for r, p in zip(dev_records, dev_probs):
            writer.writerow(
                {
                    "id": r["id"],
                    "type": r["type"],
                    "level": r["level"],
                    "label": r["label"],
                    "p_retrieve": round(p, 4),
                    "f1_no_ret": r["f1_no_ret"],
                    "em_no_ret": r["em_no_ret"],
                    "lat_no_ret_ms": r["lat_no_ret_ms"],
                    "f1_ret": r["f1_ret"],
                    "em_ret": r["em_ret"],
                    "ret_ms": r["ret_ms"],
                    "gen_ret_ms": r["gen_ret_ms"],
                    "lat_ret_ms": r["lat_ret_ms"],
                }
            )

    print("\n=== DEV ROUTER EVALUATION ===")
    for name, metrics in {**baseline_results, **threshold_results}.items():
        print(
            f"{name:20s} | acc={metrics['routing_acc']:.4f} | "
            f"skip={metrics['skip_rate']:.3f} | EM={metrics['answer_em']:.4f} | "
            f"F1={metrics['answer_f1']:.4f} | lat={metrics['mean_latency_ms']:.1f}ms"
        )
    print(f"\nSaved router config -> {args.out_config} (selected tau={best_tau})")
    print(f"Saved evaluation   -> {args.out_results}")


if __name__ == "__main__":
    main()
