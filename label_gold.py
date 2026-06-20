#!/usr/bin/env python3
"""
Proxy Ground-Truth Labeler
===========================
Generates a local "gold" relevance label (tier 0-4) for every candidate,
derived deterministically from the Senior AI Engineer JD's stated intent.

WHY THIS EXISTS
---------------
The hackathon's real ground truth is hidden and only revealed after
submissions close. To iterate on `rank.py` locally -- to actually MEASURE
whether a change improves NDCG@10, instead of eyeballing it -- we need a
proxy relevance signal. This file produces one by encoding the JD's
explicit signals as deterministic rules.

This is NOT a substitute for the hidden ground truth. It is a
reproducible, JD-faithful proxy that lets us:
  1. Run `evaluate.py` to measure NDCG/MAP locally during development.
  2. Defend ranking choices at the Stage-5 interview ("here's the rubric
     we used; here's how a candidate earned tier-4 vs tier-2").

RELEVANCE TIERS (mirrors the spec's own tier language)
------------------------------------------------------
  Tier 4  Excellent fit   -- the "ideal candidate" profile from the JD.
  Tier 3  Strong fit      -- solid on skills + production + trajectory.
  Tier 2  Moderate fit    -- adjacent profile, partial overlap.
  Tier 1  Weak fit        -- mostly off-target but not disqualified.
  Tier 0  Not relevant    -- honeypots, disqualifiers, keyword stuffers.

Usage:
    python label_gold.py --candidates ./candidates.jsonl --out ./gold_labels.jsonl
    python label_gold.py --candidates ./candidates.jsonl --out ./gold_labels.jsonl --limit 2000
"""

import json
import gzip
import re
import argparse
import time
from pathlib import Path
from datetime import datetime, date

# Reuse the exact same rule set as rank.py so the proxy gold and the
# ranker share one coherent definition of "fit". Importing avoids drift.
from rank import (
    detect_honeypot,
    get_disqualifier,
    PREMIUM_SKILLS,
    CORE_SKILLS,
    CV_SPEECH_ROBOTICS,
    CONSULTING_COMPANIES,
    TOP_PREFERRED_LOCATIONS,
    PREFERRED_LOCATIONS,
    PRODUCTION_KEYWORDS,
    STRONG_TITLE_PATTERNS,
    ANTI_TITLE_PATTERNS,
    REFERENCE_DATE,
)


def _matches_any(text, patterns):
    return any(re.search(p, text) for p in patterns)


def label_candidate(c):
    """
    Assign a relevance tier (0-4) to a candidate using JD-derived rules.
    Returns (tier: int, reasons: list[str]).
    """
    reasons = []
    profile = c.get('profile', {})
    career = c.get('career_history', [])
    skills = c.get('skills', [])
    signals = c.get('redrob_signals', {})

    # ---- Tier 0: honeypot or explicit JD disqualifier ----
    is_hp, hp_reasons = detect_honeypot(c)
    if is_hp:
        return 0, ['honeypot: ' + hp_reasons[0]]

    dq, dq_reason = get_disqualifier(c)
    if dq:
        return 0, ['disqualified: ' + dq_reason]

    yoe = profile.get('years_of_experience', 0)
    title = profile.get('current_title', '')
    title_lower = title.lower()
    country = profile.get('country', '').lower()
    location = profile.get('location', '').lower()
    skill_names = [s.get('name', '').lower().strip() for s in skills]

    # ---- Count signal components ----
    premium_hits = sum(1 for n in skill_names if n in PREMIUM_SKILLS)
    core_hits = sum(1 for n in skill_names if n in CORE_SKILLS and n not in PREMIUM_SKILLS)

    # Production experience anywhere in career history
    all_desc = ' '.join(j.get('description', '').lower() for j in career)
    has_production = any(k in all_desc for k in PRODUCTION_KEYWORDS)

    # Product vs consulting career ratio
    cons_months = sum(
        j.get('duration_months', 0) for j in career
        if any(cc in j.get('company', '').lower() for cc in CONSULTING_COMPANIES)
    )
    total_months = sum(j.get('duration_months', 0) for j in career)
    cons_ratio = (cons_months / total_months) if total_months > 0 else 0.0

    # Behavioral availability: active recently + responsive
    last_active = signals.get('last_active_date', '')
    recency_ok = False
    if last_active:
        try:
            days = (REFERENCE_DATE - datetime.strptime(last_active, '%Y-%m-%d').date()).days
            recency_ok = days <= 90
        except ValueError:
            pass
    rr = signals.get('recruiter_response_rate', 0.0)
    available = recency_ok and rr >= 0.2

    title_strong = _matches_any(title_lower, STRONG_TITLE_PATTERNS)
    title_anti = _matches_any(title_lower, ANTI_TITLE_PATTERNS)

    in_india = country == 'india'
    in_preferred_zone = in_india and any(city in location for city in TOP_PREFERRED_LOCATIONS)
    in_india_major = in_india and any(city in location for city in PREFERRED_LOCATIONS)

    # ---- Tier 4: the JD's "ideal candidate" profile ----
    # 6-8yr, 4+ premium skills, production exp, product-company weighted,
    # India (preferred zone), AI title, behaviorally available.
    ideal_exp = 6 <= yoe <= 8
    if (ideal_exp and premium_hits >= 4 and has_production and cons_ratio <= 0.5
            and title_strong and in_india and available):
        reasons.append('matches the JD ideal-candidate profile')
        if in_preferred_zone:
            reasons.append('based in Pune/Noida/Delhi-NCR preferred zone')
        return 4, reasons

    # ---- Tier 3: strong fit ----
    # Strong on the must-haves (skills + production) but missing 1-2 ideal
    # signals (e.g. slightly off on experience band, or consulting-heavy).
    strong_skills = premium_hits >= 3 or (premium_hits >= 2 and core_hits >= 3)
    if strong_skills and has_production and title_strong and cons_ratio < 0.9:
        reasons.append(f'{premium_hits} premium + {core_hits} core skills, production experience')
        if ideal_exp:
            reasons.append(f'{yoe:.1f}yr in the ideal experience band')
        elif 5 <= yoe <= 9:
            reasons.append(f'{yoe:.1f}yr within the 5-9yr band')
        if cons_ratio < 0.25:
            reasons.append('product-company career')
        return 3, reasons

    # ---- Tier 2: moderate / adjacent fit ----
    # Some real overlap (a couple of premium skills or strong core skills +
    # a relevant title) but not enough to be a confident shortlist.
    if (premium_hits >= 1 and title_strong) or (core_hits >= 3 and not title_anti):
        reasons.append(f'adjacent profile ({premium_hits} premium, {core_hits} core skills)')
        if 4 <= yoe <= 12:
            reasons.append(f'{yoe:.1f}yr experience in a reasonable band')
        return 2, reasons

    # ---- Tier 1: weak fit ----
    # Off-target but not disqualified (e.g. data engineer with one ML skill).
    if not title_anti and total_months > 0:
        reasons.append('weak direct overlap; included as filler candidate')
        return 1, reasons

    # ---- Tier 0: anything that fell through (anti-title, no signal) ----
    return 0, ['no relevant signal; title/skills off-target']


def main():
    parser = argparse.ArgumentParser(description='Generate proxy gold relevance labels')
    parser.add_argument('--candidates', type=str, required=True,
                        help='Path to candidates.jsonl or .jsonl.gz')
    parser.add_argument('--out', type=str, default='./gold_labels.jsonl',
                        help='Output JSONL path (one {candidate_id, tier, reasons} per line)')
    parser.add_argument('--limit', type=int, default=0,
                        help='Only label first N candidates (0 = all). Useful for fast iteration.')
    args = parser.parse_args()

    t0 = time.time()
    src = Path(args.candidates)

    def opener():
        if src.suffix == '.gz':
            return gzip.open(src, 'rt', encoding='utf-8')
        return open(src, 'r', encoding='utf-8')

    tier_counts = {0: 0, 1: 0, 2: 0, 3: 0, 4: 0}
    n = 0
    with opener() as fin, open(args.out, 'w', encoding='utf-8') as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            c = json.loads(line)
            tier, reasons = label_candidate(c)
            fout.write(json.dumps({
                'candidate_id': c['candidate_id'],
                'tier': tier,
                'reasons': reasons,
            }) + '\n')
            tier_counts[tier] += 1
            n += 1
            if args.limit and n >= args.limit:
                break

    elapsed = time.time() - t0
    print(f"\n{'='*60}")
    print(f"Labeled {n} candidates in {elapsed:.1f}s -> {args.out}")
    print("\nTier distribution:")
    for t in sorted(tier_counts):
        pct = 100 * tier_counts[t] / max(n, 1)
        print(f"  Tier {t}: {tier_counts[t]:6d}  ({pct:5.1f}%)")
    relevant = tier_counts[3] + tier_counts[4]
    print(f"\n  Relevant (tier 3+4): {relevant}  ({100*relevant/max(n,1):.1f}%)")
    print(f"  (JD: 'we'd rather see 10 great matches than 1000 maybes')")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
