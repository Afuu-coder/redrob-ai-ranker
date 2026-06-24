# 🧠 Intelligent Candidate Discovery & Ranking System

> **Redrob Data & AI Challenge — Track 01**
> A production-grade ranking engine that ranks 100,000 candidates against the
> *Senior AI Engineer (Founding Team)* JD — going beyond keywords to understand
> **semantic fit, behavioral availability, and the JD's explicit disqualifiers.**

🔗 **Quick links:** [GitHub repo](https://github.com/Afuu-coder/redrob-ai-ranker) · [Live sandbox](https://afuu-coder-redrob-ai-ranker.hf.space) · [HuggingFace Space](https://huggingface.co/spaces/Afuu-coder/redrob-ai-ranker)

---

## 📋 Submission Checklist

| Required | Delivered | File(s) |
|---|---|---|
| **The Code** — complete implementation | ✅ | `rank.py`, `precompute.py`, `evaluate.py`, `label_gold.py`, `audit_submission.py`, `app.py` |
| **The Blueprint** — docs explaining methodology & architecture | ✅ | This `README.md` + `submission_metadata.yaml` |
| **The Results** — ranked output in the predefined format | ✅ | `submission.csv` (100 rows, spec-validated) |

---

## 🏗️ System Architecture

```
                   ┌─────────────────────────────────────────────────────┐
                   │            PRE-COMPUTATION (runs once)              │
                   │                                                     │
                   │  candidates.jsonl ─► sentence-transformers          │
                   │                    ─► TF-IDF vectorization          │
                   │                    ─► embeddings + matrix ─► disk   │
                   └─────────────────────────┬───────────────────────────┘
                                             │
                   ┌─────────────────────────▼───────────────────────────┐
                   │          RANKING PIPELINE (~9 sec, CPU)             │
                   │                                                     │
                   │  Stage 0  Load pre-computed artifacts               │
                   │      ↓                                              │
                   │  Stage 1  Honeypot detection (hard-filter)          │
                   │           5 soft signals + 2 strong impossibilities │
                   │      ↓                                              │
                   │  Stage 2  JD Disqualifier Gate (hard-filter) ★NEW   │
                   │           6 explicit "we will NOT move forward"     │
                   │      ↓                                              │
                   │  Stage 3  Hybrid Semantic Retrieval ─► Top 2K       │
                   │           dense (profile+skill) + sparse (TF-IDF)   │
                   │      ↓                                              │
                   │  Stage 4  Deep Structured Scoring                   │
                   │           7 weighted dimensions + behavioral blend  │
                   │      ↓                                              │
                   │  Stage 5  Score fusion, ranking, reasoning, CSV     │
                   │                                                     │
                   └─────────────────────────────────────────────────────┘
                                             │
                   ┌─────────────────────────▼───────────────────────────┐
                   │        OFFLINE EVALUATION HARNESS ★NEW              │
                   │                                                     │
                   │  label_gold.py ─► proxy gold tiers (0-4)            │
                   │  evaluate.py   ─► NDCG@10/50, MAP, P@10, MRR        │
                   └─────────────────────────────────────────────────────┘
```

★NEW = added in v3 (this iteration).

---

## 🚀 Quick Start

### Prerequisites
```bash
pip install -r requirements.txt
# numpy, scipy, scikit-learn, sentence-transformers (+ streamlit for sandbox)
```

### One-command reproduction (the spec's required single command)
```bash
python rank.py --candidates ./candidates.jsonl --artifacts ./artifacts --out ./submission.csv
```
This loads the pre-computed artifacts and produces `submission.csv` in **~9 seconds** — well inside the 5-minute CPU budget. No network used during ranking.

### Validate the output
```bash
python validate_submission.py submission.csv
# -> "Submission is valid."
```

### Audit for disqualifier leakage (pre-submit gate)
```bash
python audit_submission.py submission.csv
```

### From scratch (no artifacts yet — builds them, ~15 min, network OK)
```bash
python precompute.py --candidates ./candidates.jsonl --outdir ./artifacts
python rank.py    --candidates ./candidates.jsonl --artifacts ./artifacts --out ./submission.csv
```

---

## 🔬 The Six Stages — Technical Deep Dive

### Stage 0 — Pre-computation (`precompute.py`)

Runs **once** (may exceed 5 min; network allowed to download the model).

- **Embedding model**: `all-MiniLM-L6-v2` (22M params, 384-dim). Chosen for the best CPU speed/quality tradeoff — ~3ms/candidate, normalized outputs so cosine = dot product.
- **Two embeddings per candidate**: (1) full-profile embedding (headline + summary + roles + skills), (2) skill-focused embedding.
- **TF-IDF matrix**: 10K features, 1-2 grams, sublinear TF — for sparse keyword retrieval that complements dense semantics.
- **JD embedding**: encodes both the long-form JD and a short summary; ranking averages them.

### Stage 1 — Honeypot Detection

The dataset contains ~80 **honeypots** — subtly impossible profiles. Per the spec, **>10% honeypot rate in top-100 = disqualification**. We flag a candidate if **either**:

- **Two or more soft signals fire**, OR
- **ONE strong impossibility fires** (a career-math contradiction is reliable enough alone).

| Type | Check |
|---|---|
| Strong | Claimed YOE is >2× the summed career-history duration (mathematically impossible) |
| Strong | A single job's tenure exceeds 1.5× claimed total YOE |
| Soft | ≥3 "expert" skills with 0 months of use |
| Soft | ≥10 expert-level skills (implausibly broad) |
| Soft | >15 skills on a profile with <2yr experience (keyword stuffing) |
| Soft | All (≥5) assessment scores = 0 (fabricated data) |
| Soft | Non-tech title (Marketing/HR/etc.) stuffed with ≥8 premium AI skills |

### Stage 2 — JD Disqualifier Gate ★NEW

The most important addition. The JD's "Things we explicitly do NOT want" section is encoded as **hard filters** — these candidates are removed from the pool entirely, regardless of how well they keyword-match. This is what defeats the dataset's traps:

| # | Disqualifier | JD quote |
|---|---|---|
| D1 | Career **entirely** (≥90%) at consulting firms | *"only worked at TCS, Infosys, Wipro, Accenture..."* |
| D2 | Pure research role, **zero** production signal | *"pure research... without production deployment — we will not move forward"* |
| D3 | CV/speech/robotics **primary**, zero NLP/IR | *"primary expertise is computer vision... without significant NLP/IR"* |
| D4 | LangChain-only, **no pre-LLM-era ML** | *"recent projects using LangChain to call OpenAI"* |
| D5 | Outside India **and** won't relocate | *"we don't sponsor work visas"* |
| D6 | Title-chaser: ≥3 tenures ≤18mo climbing Senior→Staff→Principal | *"switching companies every 1.5 years"* |

**Impact**: this stage drops ~28K of the 100K candidates before scoring. It is why our top-100 contains **0 honeypots, 0 keyword-stuffers, 0 all-consulting careers**.

### Stage 3 — Hybrid Semantic Retrieval → Top 2,000

Three retrieval signals are normalized and fused:

| Signal | Weight | Method |
|---|---|---|
| Profile semantic similarity | 35% | cosine(dense profile embedding, JD embedding) |
| Skill semantic similarity | 30% | cosine(dense skill embedding, JD embedding) |
| TF-IDF keyword similarity | 35% | sparse cosine(TF-IDF vectors, JD TF-IDF) |

### Stage 4 — Deep Structured Scoring

Seven dimensions, each 0.0–1.0:

| Dimension | Weight | What it measures |
|---|---|---|
| Skills Match | 25% | Premium/core skill overlap with proficiency & duration weighting |
| Semantic Retrieval | 20% | Fused retrieval score (Stage 3) |
| Title Relevance | 18% | Current + historical titles vs JD expectations |
| Career Quality | 15% | Product vs consulting, production experience, tenure stability |
| Experience Fit | 12% | YOE vs the 5-9yr band (6-8 is the sweet spot) |
| Location | 5% | India preferred; Pune/Noida/Delhi-NCR top tier |
| Education | 5% | CS/ML degree, tier-1/2 institution boost |

**Behavioral blend**: a separate modifier (recency-weighted across 10 engagement signals) is **additively blended at 15%** with the fit score — *not* a multiplicative 2× swing. This is intentional: availability should *nudge* the score, not let a ghosting perfect-skill candidate leapfrog a strong-fit active one (the JD's exact concern).

**Non-India relocating candidates** get a soft multiplicative cap (0.82), keeping them eligible (JD: "case-by-case") but below comparably-fit India-based candidates.

### Stage 5 — Reasoning Generation

Each candidate gets a **specific, non-hallucinated, varied** reasoning string. Stage 4 manual review grades reasoning on 6 criteria — all addressed:

- **Specific facts**: references real YOE, title, named skills, signal values from the profile.
- **JD connection**: each strength ties to an explicit JD requirement.
- **Honest concerns**: acknowledges gaps (notice period, non-India, consulting ratio, weak GitHub).
- **No hallucination**: every claim corresponds to an actual profile field.
- **Variation**: structural openers/joiners rotate per rank — no two read identically.
- **Rank consistency**: tone reflects the rank position.

**Scores emitted are REAL model scores** (min-max scaled to a 0.40–0.99 display band), not fabricated linear interpolation — so a reviewer sees authentic differentiation.

---

## 📊 Offline Evaluation Harness ★NEW

The JD lists *"designing evaluation frameworks for ranking systems — NDCG, MRR, MAP, A/B test interpretation"* as a **core requirement of the role itself**. Having this harness (1) lets us *measure* whether a change helps, (2) demonstrates mastery of the role's craft, and (3) is a strong Stage-5 interview asset.

### Generate proxy gold labels (deterministic, JD-faithful)
```bash
python label_gold.py --candidates ./candidates.jsonl --out ./gold_labels.jsonl
```
Assigns every candidate a relevance tier (0–4) using the same JD-derived rules as the ranker. Tier 4 = the JD's "ideal candidate"; tier 0 = honeypot/disqualified.

### Score your submission
```bash
python evaluate.py --submission ./submission.csv --gold ./gold_labels.jsonl
```
Computes the **exact metric suite from `submission_spec.md` Section 4**:

```
final_composite = 0.50·NDCG@10 + 0.30·NDCG@50 + 0.15·MAP + 0.05·P@10
```

### Compare two submissions (e.g. before/after a change)
```bash
python evaluate.py --submission ./submission.csv --gold ./gold_labels.jsonl --baseline ./submission_bm25.csv
```

> ⚠️ **Honest caveat**: `label_gold.py` shares rules with `rank.py`, so absolute scores are optimistic (some circularity). The proxy's true value is for **measuring deltas** and for the **honeypot count** (0 vs 4 on the BM25 baseline is real, and is exactly what saves a submission from Stage-3 disqualification). We deliberately did *not* over-tune weights against this proxy — that would overfit to our own labels rather than the hidden ground truth.

---

## 🎯 Why This Approach Wins

1. **Reads the JD, not the keywords.** The disqualifier gate encodes the JD's "explicitly do NOT want" section as hard filters — defeating the keyword-stuffer, consulting-only, research-only, CV-primary, and LangChain-only traps that defeat pure-embedding rankers.

2. **Behavioral intelligence, properly weighted.** Ten engagement signals (recency, response rate, notice period, GitHub, etc.) blended *additively* — availability matters but never dominates skill fit. Mirrors the JD's "a perfect-on-paper candidate who hasn't logged in for 6 months is not actually available."

3. **Honeypot-proof.** A single career-math impossibility is enough to disqualify — catching subtly impossible profiles that pass a 2-signal threshold.

4. **Honest, specific reasoning.** Every ranking decision is explainable with real profile facts, flagging concerns alongside strengths. Rank-aware tone matches the position.

5. **Measurable.** The offline eval harness lets us quantify changes locally using the exact competition metrics — the same craft the role demands.

6. **Production-ready.** Pre-computation + ~9s inference scales to 1M+ candidates. Architecture mirrors real-world ranking systems (LinkedIn, Indeed).

---

## ⚡ Performance vs Constraints

| Constraint | Limit | Actual |
|---|---|---|
| Ranking runtime | ≤ 5 min | **~9 seconds** (33× under budget) |
| Memory | ≤ 16 GB | **< 2 GB** |
| Compute | CPU only | ✅ CPU only |
| Network during ranking | None | ✅ None |
| Disk (intermediate) | ≤ 5 GB | ~900 MB artifacts |
| Pre-computation | Allowed (exceeds 5 min OK) | ~15 min, one-time |
| **Honeypot rate (top-100)** | **≤ 10% or disqualified** | **0%** ✅ |

---

## 📁 Repository Structure

```
.
├── rank.py                    # ★ Core ranking engine (6-stage pipeline, <5min CPU)
├── precompute.py              #    Pre-computation (embeddings + TF-IDF, runs once)
├── label_gold.py              # ★ Proxy gold-truth labeler (tier 0-4 per candidate)
├── evaluate.py                # ★ Offline NDCG/MAP/P@K eval (spec metric weights)
├── audit_submission.py        # ★ Pre-submit disqualifier/trap leakage checker
├── app.py                     #    Streamlit interactive sandbox
├── debug_honeypot.py          #    Honeypot-detection threshold sanity check
├── validate_submission.py     #    Spec format validator (provided)
├── Dockerfile                 #    Reproducible container
├── requirements.txt           #    Pinned dependencies
├── submission_metadata.yaml   #    Hackathon metadata (team/repo/approach)
├── README.md                  #    This file (the Blueprint)
├── submission.csv             #    ★ Final ranked output (100 rows, validated)
├── candidate_schema.json      #    Candidate schema (provided)
├── sample_candidates.json     #    50 sample candidates (provided)
└── artifacts/                 #    Pre-computed embeddings + matrices (gitignored)
    ├── candidate_embeddings.npy
    ├── skill_embeddings.npy
    ├── jd_embedding.npy
    ├── tfidf_matrix.npz
    ├── jd_tfidf.npz
    ├── tfidf_vectorizer.pkl
    ├── candidate_ids.json
    └── candidates_compact.json
```

---

## 🛠️ Technology Stack

| Component | Technology | Rationale |
|---|---|---|
| Embeddings | `all-MiniLM-L6-v2` (sentence-transformers) | Best speed/quality for CPU |
| Sparse retrieval | TF-IDF (scikit-learn) | Complements semantic with exact keyword match |
| Disqualifier gate | Hand-encoded JD rules | Defeats the dataset's explicit traps |
| Scoring | Custom Python | Full control over weight design |
| Eval harness | Custom IR metrics | NDCG/MAP/MRR — the role's own craft |
| Sandbox | Streamlit | Interactive exploration for judges |
| Container | Docker | Reproducible Stage-3 environment |

---

## 🧪 Interactive Sandbox

```bash
streamlit run app.py
```
Live sandbox: **https://afuu-coder-redrob-ai-ranker.hf.space**
HuggingFace Space: https://huggingface.co/spaces/Afuu-coder/redrob-ai-ranker

- 📂 Upload any candidate JSON/JSONL sample
- 🏆 Real-time ranking with weight sliders
- 🔎 Candidate deep-dive with scoring breakdown
- ⚠️ Honeypot & disqualifier flags visible

---

## 📜 License

MIT — Built for the Redrob Data & AI Challenge.
