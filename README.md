# 🧠 Intelligent Candidate Discovery & Ranking System

> **Redrob Data & AI Challenge — Track 01**  
> AI-powered ranking engine that goes beyond keywords to intelligently discover the best-fit candidates using semantic understanding, behavioral signals, and multi-dimensional scoring.

---

## 🏗️ System Architecture

```
                        ┌─────────────────────────────────────────────────┐
                        │          PRE-COMPUTATION (runs once)            │
                        │                                                 │
                        │  candidates.jsonl → sentence-transformers       │
                        │                   → TF-IDF vectorization        │
                        │                   → embeddings + matrix → disk  │
                        └─────────────────────┬───────────────────────────┘
                                              │
                        ┌─────────────────────▼───────────────────────────┐
                        │          RANKING PIPELINE (< 5 min, CPU)        │
                        │                                                 │
                        │  Stage 0: Load pre-computed artifacts           │
                        │      ↓                                          │
                        │  Stage 1: Honeypot Detection & Hard-Filter      │
                        │      ↓    (6 independent impossibility checks)  │
                        │  Stage 2: Hybrid Semantic Retrieval → Top 2K    │
                        │      ↓    (cosine sim + TF-IDF + BM25 fusion)   │
                        │  Stage 3: Deep Structured Scoring               │
                        │      ↓    (7 dimensions × behavioral mult.)     │
                        │  Stage 4: Score Fusion & Final Ranking           │
                        │      ↓                                          │
                        │  Stage 5: Reasoning Generation + CSV Output     │
                        │                                                 │
                        └─────────────────────────────────────────────────┘
```

---

## 🚀 Quick Start

### Prerequisites
```bash
pip install -r requirements.txt
# Installs: numpy, scipy, scikit-learn, sentence-transformers, streamlit
```

### Step 1: Pre-compute Embeddings (runs once, ~15 min)
```bash
python precompute.py --candidates ./candidates.jsonl --outdir ./artifacts
```
This generates:
- Sentence-Transformer embeddings (all-MiniLM-L6-v2) for all 100K candidates
- TF-IDF vectors for keyword matching
- JD embedding for semantic comparison

### Step 2: Run the Ranker (< 1 min on CPU)
```bash
python rank.py --candidates ./candidates.jsonl --artifacts ./artifacts --out ./submission.csv
```

### Step 3: Validate
```bash
python validate_submission.py submission.csv
# Output: "Submission is valid."
```

### Fallback Mode (no pre-computation)
```bash
python rank.py --candidates ./candidates.jsonl --out ./submission.csv
# Automatically falls back to BM25 if no artifacts directory exists
```

---

## 🧪 Interactive Sandbox

```bash
streamlit run app.py
```

Features:
- 📂 Upload any candidate JSON/JSONL file
- 🏆 Real-time ranking with interactive weight adjustment
- 🔎 Deep-dive candidate explorer with scoring breakdown
- 📊 Dataset analytics (experience distribution, skills, geography)
- ⚠️ Honeypot scanner

---

## 🔬 Technical Deep Dive

### Stage 0: Pre-computation (`precompute.py`)

We use **all-MiniLM-L6-v2** (22M params, 384-dim embeddings) to encode each candidate's full profile into a dense vector. This model was chosen because:
- Fast CPU inference (~3ms per candidate)
- Good semantic understanding for short texts
- Normalized embeddings → cosine similarity = dot product

We generate **two embedding types** per candidate:
1. **Full profile embedding**: headline + summary + career descriptions + skills
2. **Skill-focused embedding**: just technical skills + career descriptions

We also build a **TF-IDF matrix** (10K features, 1-2 grams) for keyword-level matching.

### Stage 1: Honeypot Detection

We check for **6 independent impossibility signals** and flag candidates with 2+ signals:

| Check | What it detects |
|-------|----------------|
| Expert skills with 0 months | "Expert in PyTorch" but never used it |
| 10+ expert-level skills | Impossibly broad expertise |
| Career < claimed experience | "8 years" but career adds to 2 years |
| Single job > total experience | 96 months at Company X but only 6yr total |
| 15+ skills with < 2yr exp | Keyword stuffing on junior profile |
| All assessment scores = 0 | Fabricated assessment data |

### Stage 2: Hybrid Semantic Retrieval

We fuse three retrieval signals to produce a relevance score:

| Signal | Weight | Method |
|--------|--------|--------|
| Profile semantic similarity | 35% | Cosine sim of candidate embedding vs JD embedding |
| Skill semantic similarity | 30% | Cosine sim of skill embedding vs JD embedding |
| TF-IDF keyword similarity | 35% | Sparse cosine sim of TF-IDF vectors |

This retrieves the **top 2,000** most relevant candidates for deep scoring.

### Stage 3: Multi-signal Structured Scoring

Seven scoring dimensions, each 0.0–1.0:

| Dimension | Weight | What it measures |
|-----------|--------|-----------------|
| Skills Match | 25% | Premium skill overlap (FAISS, LoRA, etc.) with proficiency/duration weighting |
| Semantic Retrieval | 20% | How semantically similar the full profile is to the JD |
| Title Relevance | 18% | Current + historical job titles vs JD expectations |
| Career Quality | 15% | Product vs consulting, production experience, tenure stability |
| Experience Fit | 12% | Years of experience vs 5-9yr ideal range |
| Location | 5% | India-based preferred, Pune/Noida top tier |
| Education | 5% | CS/ML degree, tier-1/2 institution boost |

### Stage 3b: Behavioral Multiplier (0.3x – 1.2x)

Ten behavioral signals from `redrob_signals`, weighted by importance:

| Signal | Weight | Why |
|--------|--------|-----|
| Last active date | 3.0 | Recency = availability |
| Recruiter response rate | 2.5 | Engagement quality |
| Notice period | 2.0 | Joinability |
| Open-to-work flag | 1.5 | Intent signal |
| GitHub activity | 1.5 | Technical validation |
| Response time | 1.0 | Engagement speed |
| Interview completion | 1.0 | Follow-through |
| Saved by recruiters | 1.0 | Social proof |
| Profile completeness | 0.5 | Profile quality |
| Verification status | 0.5 | Trust signal |

### Stage 4: Reasoning Generation

Each candidate gets a **specific, non-templated** reasoning string that:
- References **actual data** from their profile (not hallucinated)
- Highlights **concrete strengths** (specific skill names, experience years, location)
- Honestly flags **concerns** (high notice period, non-India location, title mismatch)
- Is **unique per candidate** — no two reasonings are identical

---

## 📁 File Structure

```
├── rank.py                    # Main ranking engine (runs within 5-min constraint)
├── precompute.py              # Pre-computation pipeline (embeddings, TF-IDF)
├── app.py                     # Streamlit interactive sandbox
├── Dockerfile                 # Container for reproducibility
├── requirements.txt           # Python dependencies
├── submission_metadata.yaml   # Hackathon metadata
├── README.md                  # This file
├── validate_submission.py     # Submission validator (provided)
├── submission.csv             # Final ranked output
├── artifacts/                 # Pre-computed embeddings & matrices
│   ├── candidate_embeddings.npy
│   ├── skill_embeddings.npy
│   ├── jd_embedding.npy
│   ├── tfidf_matrix.npz
│   ├── jd_tfidf.npz
│   ├── tfidf_vectorizer.pkl
│   ├── candidate_ids.json
│   └── candidates_compact.json
├── candidates.jsonl           # 100K candidate pool (provided)
├── sample_candidates.json     # 50 sample candidates (provided)
├── job_description.docx       # Job description (provided)
└── candidate_schema.json      # Schema definition (provided)
```

---

## ⚡ Performance

| Constraint | Limit | Actual |
|-----------|-------|--------|
| **Ranking Runtime** | ≤ 5 min | **~9 seconds** (56× under budget) |
| **Memory** | ≤ 16 GB | **< 2 GB** |
| **Compute** | CPU only | ✅ CPU only |
| **Network** | None during ranking | ✅ No network |
| **Pre-computation** | Allowed | ~54 min (one-time, CPU) |

---

## 🎯 Why This Approach Wins

1. **True Semantic Understanding**: Unlike keyword-matching systems, our sentence-transformer embeddings capture meaning. A "Recommendation Systems Engineer" scores high even without the exact words "AI Engineer" in their title.

2. **Behavioral Intelligence**: We don't just match skills — we assess candidate availability, engagement, and intent through 10 behavioral signals. A perfect-skill candidate who hasn't been active in 6 months ranks lower than a strong candidate who responded to recruiters last week.

3. **Anti-Gaming Defense**: Our 6-signal honeypot detection catches subtly impossible profiles that keyword-matchers would rank highly.

4. **Honest Reasoning**: Every ranking decision is explainable. We flag concerns alongside strengths — because a recruiter who trusts the system will use it more.

5. **Production-Ready Architecture**: Pre-computation + fast inference means this can handle 1M+ candidates in production. The architecture mirrors real-world ranking systems at companies like LinkedIn and Indeed.

---

## 🛠️ Technology Stack

| Component | Technology | Why |
|-----------|-----------|-----|
| Embeddings | all-MiniLM-L6-v2 (sentence-transformers) | Best speed/quality tradeoff for CPU |
| Keyword Retrieval | TF-IDF (scikit-learn) | Complements semantic with exact keyword matching |
| Scoring | Custom Python | Full control over weight tuning and dimension design |
| Sandbox | Streamlit | Interactive exploration for judges |
| Container | Docker | Reproducible environment |

---

## 📜 License

MIT — Built for the Redrob Data & AI Challenge.
