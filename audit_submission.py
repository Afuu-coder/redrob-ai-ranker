#!/usr/bin/env python3
"""
Submission Audit
================
Forensic check of a submission CSV against the JD's explicit disqualifiers
and trap profiles. Use this as a pre-submit gate: it flags any top-100
candidate that should not be there (keyword stuffers, all-consulting
careers, non-India non-relocating, title-chasers, CV-primary without NLP/IR,
out-of-band experience, honeypot-ish profiles).

This is the same rule set encoded in rank.py's gate, run as an independent
sanity check on the OUTPUT -- so a bug in scoring can't silently leak a
disqualified candidate.

Usage:
    python audit_submission.py submission.csv
    python audit_submission.py submission.csv --gold gold_labels.jsonl
"""
import json
import csv
import re
import argparse
from pathlib import Path

from rank import (
    detect_honeypot,
    get_disqualifier,
    CONSULTING_COMPANIES,
    CV_SPEECH_ROBOTICS,
)

HERE = Path(__file__).parent


def load_ranked_ids(csv_path):
    ids = []
    with open(csv_path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            ids.append(row["candidate_id"])
    return ids


def load_candidates_by_ids(jsonl_path, ids):
    wanted = set(ids)
    found = {}
    with open(jsonl_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or not any(cid in line for cid in wanted):
                continue
            c = json.loads(line)
            if c["candidate_id"] in wanted:
                found[c["candidate_id"]] = c
    return found


def audit(c):
    """Return a list of human-readable issue strings for a candidate."""
    issues = []
    # Reuse the production detectors first.
    is_hp, hp_reasons = detect_honeypot(c)
    if is_hp:
        issues.append("HONEYPOT: " + hp_reasons[0])
    dq, dq_reason = get_disqualifier(c)
    if dq:
        issues.append("DISQUALIFIED: " + dq_reason)

    p = c.get("profile", {})
    sk = c.get("skills", [])
    sig = c.get("redrob_signals", {})

    # Experience band (5-9 ideal; outside 4-12 is a yellow flag worth noting).
    yoe = p.get("years_of_experience", 0)
    if not (4 <= yoe <= 12):
        issues.append(f"YOE={yoe} outside the 4-12 reasonable band")

    # Non-India: even relocate=True candidates are case-by-case per JD.
    if p.get("country", "").lower() != "india":
        rel = sig.get("willing_to_relocate", False)
        issues.append(f"NON-INDIA ({p.get('country')}, relocate={rel})")

    # Pure research title without production signal.
    title = p.get("current_title", "").lower()
    if re.search(r"research\s*(scientist|engineer|fellow|intern)", title):
        all_desc = " ".join(j.get("description", "").lower() for j in c.get("career_history", []))
        if not any(k in all_desc for k in ("production", "deployed", "shipped", "serving")):
            issues.append("RESEARCH-only title, no production signal")

    # CV/speech primary, no NLP/IR.
    names = [s.get("name", "").lower() for s in sk]
    cv = sum(1 for n in names if any(k in n for k in CV_SPEECH_ROBOTICS))
    ir = sum(1 for n in names if any(k in n for k in
             ("retrieval", "search", "ranking", "recommendation", "embedding",
              "llm", "rag", "semantic", "elasticsearch", "vector", "nlp")))
    if cv >= 3 and ir == 0:
        issues.append(f"CV/speech PRIMARY ({cv} skills), no NLP/IR")

    return issues


def main():
    parser = argparse.ArgumentParser(description="Audit a submission CSV for JD disqualifier leakage")
    parser.add_argument("submission", help="Path to submission CSV")
    parser.add_argument("--candidates", default=str(HERE / "candidates.jsonl"),
                        help="Path to candidates.jsonl (default: ./candidates.jsonl)")
    args = parser.parse_args()

    ranked = load_ranked_ids(args.submission)
    print(f"Auditing {len(ranked)} ranked candidates from {args.submission}")
    cands = load_candidates_by_ids(args.candidates, ranked)
    print(f"Loaded {len(cands)} candidate records")

    n_issues = 0
    by_tag = {}
    offenders = []
    for i, cid in enumerate(ranked):
        if cid not in cands:
            print(f"  WARNING: {cid} not found in candidates file")
            continue
        issues = audit(cands[cid])
        if issues:
            offenders.append((i + 1, cid, issues))
            n_issues += len(issues)
            for it in issues:
                tag = it.split(":")[0].split(" (")[0]
                by_tag[tag] = by_tag.get(tag, 0) + 1

    print("\n" + "=" * 70)
    print(f"{len(offenders)} candidates with >=1 issue ({n_issues} total issues)")
    if by_tag:
        print("\nBreakdown:")
        for k, v in sorted(by_tag.items(), key=lambda x: -x[1]):
            print(f"  {v:3d}  {k}")
        print("\nOffenders:")
        for rank, cid, issues in offenders[:20]:
            print(f"  R{rank:3d} {cid}: {' | '.join(issues)}")
    else:
        print("  No disqualifier/trap leakage detected. Clean submission.")
    print("=" * 70)


if __name__ == "__main__":
    main()
