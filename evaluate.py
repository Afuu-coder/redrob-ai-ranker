#!/usr/bin/env python3
"""
Offline Evaluation Harness
==========================
Scores a submission CSV against proxy gold labels using the EXACT metrics
the hackathon uses (submission_spec.md Section 4):

    final_composite = 0.50 * NDCG@10 + 0.30 * NDCG@50 + 0.15 * MAP + 0.05 * P@10

WHY THIS EXISTS
---------------
The JD lists "designing evaluation frameworks for ranking systems -- NDCG,
MRR, MAP, A/B test interpretation" as a CORE requirement of the very role
we're hiring for. Having this harness:
  1. Lets us MEASURE whether a rank.py change helps -- not just eyeball it.
  2. Is a direct demonstration we understand the role's craft.
  3. Is a strong Stage-5 interview talking point.

The gold labels come from `label_gold.py` (a deterministic JD-faithful
proxy). This is NOT the hidden ground truth -- it's a reproducible local
proxy so we can iterate. Real scores are revealed only after submission.

Usage:
    # 1. Generate proxy gold labels (run once after any JD-rule change)
    python label_gold.py --candidates ./candidates.jsonl --out ./gold_labels.jsonl

    # 2. Score your submission
    python evaluate.py --submission ./submission.csv --gold ./gold_labels.jsonl

    # 3. Compare two submissions (e.g. before/after a rank.py change)
    python evaluate.py --submission ./submission.csv --gold ./gold_labels.jsonl --baseline ./submission_bm25.csv
"""

import json
import csv
import math
import argparse
from pathlib import Path


# ============================================================
# Metric implementations (standard IR definitions)
# ============================================================

def dcg_at_k(gains, k):
    """Discounted Cumulative Gain at position k.
    gains: list of relevance grades in rank order.
    Uses the standard DCG formula: sum_{i=1..k} (2^gains[i] - 1) / log2(i+1)
    """
    dcg = 0.0
    for i, g in enumerate(gains[:k]):
        # 2^g - 1 emphasizes highly relevant docs (industry-standard NDCG variant)
        dcg += (2 ** g - 1) / math.log2(i + 2)
    return dcg


def ndcg_at_k(ranked_tiers, k):
    """Normalized DCG at k.
    ranked_tiers: relevance tier (0-4) of each candidate, in submission order.
    """
    if not ranked_tiers:
        return 0.0
    dcg = dcg_at_k(ranked_tiers, k)
    # Ideal: sort tiers descending -- the best possible ordering
    ideal = sorted(ranked_tiers, reverse=True)
    idcg = dcg_at_k(ideal, k)
    if idcg == 0:
        return 0.0
    return dcg / idcg


def average_precision(ranked_tiers, threshold=3):
    """Average precision for one ranking.
    Counts a candidate as 'relevant' if its tier >= threshold.
    """
    hits = 0
    sum_prec = 0.0
    for i, t in enumerate(ranked_tiers):
        if t >= threshold:
            hits += 1
            sum_prec += hits / (i + 1)
    if hits == 0:
        return 0.0
    return sum_prec / hits


def precision_at_k(ranked_tiers, k, threshold=3):
    """Fraction of top-k that are relevant (tier >= threshold)."""
    if k == 0:
        return 0.0
    top = ranked_tiers[:k]
    return sum(1 for t in top if t >= threshold) / k


def reciprocal_rank(ranked_tiers, threshold=3):
    """MRR component: 1/rank of the first relevant result."""
    for i, t in enumerate(ranked_tiers):
        if t >= threshold:
            return 1.0 / (i + 1)
    return 0.0


# ============================================================
# Loader + scorer
# ============================================================

def load_gold(gold_path):
    """Load {candidate_id: tier} from the gold labels file."""
    gold = {}
    with open(gold_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            gold[rec['candidate_id']] = rec['tier']
    return gold


def load_submission(sub_path):
    """Return list of candidate_ids in submission order (rank 1..N)."""
    order = []
    with open(sub_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            order.append(row['candidate_id'].strip())
    return order


def score_submission(sub_order, gold):
    """
    Map each submitted candidate_id to its gold tier (default 0 if unknown
    -- shouldn't happen since we label all candidates, but defensive), then
    compute the full metric suite.
    """
    ranked_tiers = [gold.get(cid, 0) for cid in sub_order]

    ndcg10 = ndcg_at_k(ranked_tiers, 10)
    ndcg50 = ndcg_at_k(ranked_tiers, 50)
    ndcg100 = ndcg_at_k(ranked_tiers, 100)
    map_score = average_precision(ranked_tiers, threshold=3)
    p5 = precision_at_k(ranked_tiers, 5, threshold=3)
    p10 = precision_at_k(ranked_tiers, 10, threshold=3)
    mrr = reciprocal_rank(ranked_tiers, threshold=3)

    # Composite uses the EXACT weights from submission_spec.md Section 4.
    composite = 0.50 * ndcg10 + 0.30 * ndcg50 + 0.15 * map_score + 0.05 * p10

    return {
        'NDCG@10': ndcg10,
        'NDCG@50': ndcg50,
        'NDCG@100': ndcg100,
        'MAP': map_score,
        'P@5': p5,
        'P@10': p10,
        'MRR': mrr,
        'composite': composite,
        'n_submitted': len(ranked_tiers),
        'tier_distribution': {t: ranked_tiers.count(t) for t in range(5)},
    }


def print_report(name, metrics):
    print(f"\n{'='*60}")
    print(f"  {name}")
    print(f"{'='*60}")
    print(f"  Submitted: {metrics['n_submitted']} candidates")
    print(f"\n  Tier distribution in your top-{metrics['n_submitted']}:")
    for t in range(4, -1, -1):
        n = metrics['tier_distribution'].get(t, 0)
        bar = '#' * n
        print(f"    Tier {t}: {n:3d}  {bar}")
    print(f"\n  Metrics:")
    print(f"    NDCG@10  : {metrics['NDCG@10']:.4f}   (weight 0.50)")
    print(f"    NDCG@50  : {metrics['NDCG@50']:.4f}   (weight 0.30)")
    print(f"    MAP      : {metrics['MAP']:.4f}   (weight 0.15)")
    print(f"    P@10     : {metrics['P@10']:.4f}   (weight 0.05)")
    print(f"    ------")
    print(f"    P@5      : {metrics['P@5']:.4f}   (tiebreaker)")
    print(f"    MRR      : {metrics['MRR']:.4f}")
    print(f"    NDCG@100 : {metrics['NDCG@100']:.4f}")
    print(f"\n  >>> COMPOSITE SCORE: {metrics['composite']:.4f}")
    print(f"{'='*60}")


def main():
    parser = argparse.ArgumentParser(description='Evaluate submission against proxy gold labels')
    parser.add_argument('--submission', type=str, required=True,
                        help='Path to submission CSV')
    parser.add_argument('--gold', type=str, default='./gold_labels.jsonl',
                        help='Path to gold_labels.jsonl (from label_gold.py)')
    parser.add_argument('--baseline', type=str, default=None,
                        help='Optional second submission to compare against')
    args = parser.parse_args()

    if not Path(args.gold).exists():
        print(f"ERROR: gold file not found: {args.gold}")
        print("Run: python label_gold.py --candidates ./candidates.jsonl --out ./gold_labels.jsonl")
        return

    gold = load_gold(args.gold)
    print(f"Loaded {len(gold)} gold labels from {args.gold}")

    sub_order = load_submission(args.submission)
    metrics = score_submission(sub_order, gold)
    print_report(f"Submission: {Path(args.submission).name}", metrics)

    if args.baseline:
        base_order = load_submission(args.baseline)
        base_metrics = score_submission(base_order, gold)
        print_report(f"Baseline:   {Path(args.baseline).name}", base_metrics)

        delta = metrics['composite'] - base_metrics['composite']
        sign = '+' if delta >= 0 else ''
        print(f"\n  DELTA (submission - baseline): {sign}{delta:.4f} composite")
        print(f"    NDCG@10: {sign}{metrics['NDCG@10']-base_metrics['NDCG@10']:+.4f}")
        print(f"    NDCG@50: {sign}{metrics['NDCG@50']-base_metrics['NDCG@50']:+.4f}")
        print(f"    MAP    : {sign}{metrics['MAP']-base_metrics['MAP']:+.4f}")
        print(f"    P@10   : {sign}{metrics['P@10']-base_metrics['P@10']:+.4f}")


if __name__ == '__main__':
    main()
