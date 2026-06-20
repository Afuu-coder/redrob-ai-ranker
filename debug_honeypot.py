"""Quick diagnostic script to check honeypot detection stats.

Run:  python debug_honeypot.py
Prints how many candidates (in the first 500 of candidates.jsonl) get flagged
by each honeypot check, so you can sanity-check the thresholds in rank.py.
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

HERE = Path(__file__).parent
SAMPLE = HERE / "sample_candidates.json"
FULL = HERE / "candidates.jsonl"

from rank import detect_honeypot  # reuse the production detector

# Load the first 500 candidates of the full pool for a quick stat read.
full_cands = []
with open(FULL, "r", encoding="utf-8") as f:
    for i, line in enumerate(f):
        if i >= 500:
            break
        full_cands.append(json.loads(line.strip()))

flagged = 0
flagged_examples = []
for c in full_cands:
    is_hp, reasons = detect_honeypot(c)
    if is_hp:
        flagged += 1
        if len(flagged_examples) < 10:
            flagged_examples.append((c["candidate_id"], reasons))

print(f"Checked {len(full_cands)} candidates, flagged {flagged} as honeypots.")
print(f"\nExamples:")
for cid, reasons in flagged_examples:
    print(f"  {cid}: {' | '.join(reasons)}")
