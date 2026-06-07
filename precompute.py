#!/usr/bin/env python3
"""
Pre-computation Pipeline for Intelligent Candidate Discovery
=============================================================
This script runs ONCE before the ranking step. It:
  1. Loads all candidates from candidates.jsonl
  2. Generates semantic embeddings using sentence-transformers (all-MiniLM-L6-v2)
  3. Generates a TF-IDF matrix for fast retrieval
  4. Builds a JD embedding for comparison
  5. Saves everything to disk as numpy arrays + pickle

This step CAN use network (to download model) and CAN take longer than 5 minutes.
The ranking step (rank.py) loads these pre-computed artifacts and runs in < 1 minute.

Usage:
    python precompute.py --candidates ./candidates.jsonl --outdir ./artifacts
"""

import json
import gzip
import numpy as np
import pickle
import argparse
import time
import re
from pathlib import Path
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer


# ============================================================
# JOB DESCRIPTION TEXT (for semantic matching)
# ============================================================

JD_TEXT = """
Senior AI Engineer — Founding Team at Redrob AI (Series A AI-native talent intelligence platform).
Location: Pune/Noida, India. Experience Required: 5-9 years.

We need someone who is simultaneously comfortable with deep technical depth in modern ML systems — 
embeddings, retrieval, ranking, LLMs, fine-tuning — and a scrappy product-engineering attitude — 
willing to ship a working ranker in a week.

The high-level mandate: own the intelligence layer of Redrob's product. That means the ranking, 
retrieval, and matching systems that decide what recruiters see when they search for candidates.

First 90 days: Audit current system (BM25 + rule-based). Ship a v2 ranking system with embeddings, 
hybrid retrieval, and LLM-based re-ranking. Set up evaluation infrastructure — offline benchmarks, 
online A/B testing, recruiter-feedback loops.

Things you absolutely need:
- Production experience with embeddings-based retrieval systems (sentence-transformers, OpenAI embeddings, BGE, E5)
- Production experience with vector databases or hybrid search (Pinecone, Weaviate, Qdrant, Milvus, FAISS, Elasticsearch)
- Strong Python and code quality
- Evaluation frameworks for ranking systems — NDCG, MRR, MAP, A/B test interpretation

Things we'd like: LLM fine-tuning (LoRA, QLoRA, PEFT), learning-to-rank models, HR-tech experience.

Disqualifiers: Pure research without production. Recent LangChain-only experience. Career entirely at 
consulting firms (TCS, Infosys, Wipro, Accenture, Cognizant, Capgemini). Computer vision/speech/robotics 
without NLP/IR. No external validation of work.

Ideal candidate: 6-8 years total, 4-5 in applied ML/AI at product companies. Shipped end-to-end 
ranking/search/recommendation system. Strong opinions on retrieval, evaluation, LLM integration.
Located in or willing to relocate to Noida or Pune. Active on platform.
"""

JD_SUMMARY_SHORT = """
Senior AI Engineer building ranking, retrieval, matching systems using embeddings, vector databases, 
LLMs, fine-tuning. 5-9 years production ML experience at product companies. Python, NLP, information 
retrieval, evaluation metrics. India-based preferred.
"""


def build_candidate_text(candidate):
    """Build a rich text representation of a candidate for embedding."""
    parts = []
    profile = candidate.get('profile', {})
    
    # Profile text
    parts.append(profile.get('headline', ''))
    parts.append(profile.get('summary', ''))
    parts.append(f"Current role: {profile.get('current_title', '')} at {profile.get('current_company', '')}")
    parts.append(f"Industry: {profile.get('current_industry', '')}")
    parts.append(f"Location: {profile.get('location', '')}, {profile.get('country', '')}")
    parts.append(f"Experience: {profile.get('years_of_experience', 0)} years")
    
    # Skills
    skill_names = [s.get('name', '') for s in candidate.get('skills', [])]
    if skill_names:
        parts.append(f"Skills: {', '.join(skill_names)}")
    
    # Career history
    for job in candidate.get('career_history', []):
        parts.append(f"{job.get('title', '')} at {job.get('company', '')} ({job.get('duration_months', 0)} months)")
        parts.append(job.get('description', ''))
    
    # Education
    for edu in candidate.get('education', []):
        parts.append(f"{edu.get('degree', '')} in {edu.get('field_of_study', '')} from {edu.get('institution', '')}")
    
    # Certifications
    for cert in candidate.get('certifications', []):
        parts.append(f"Certified: {cert.get('name', '')} by {cert.get('issuer', '')}")
    
    return ' '.join(parts)


def build_skills_text(candidate):
    """Build text focused on technical skills for skill-specific embedding."""
    parts = []
    for s in candidate.get('skills', []):
        name = s.get('name', '')
        prof = s.get('proficiency', '')
        dur = s.get('duration_months', 0)
        parts.append(f"{name} ({prof}, {dur} months)")
    
    # Also extract skill-related content from career descriptions
    for job in candidate.get('career_history', []):
        desc = job.get('description', '')
        parts.append(desc)
    
    return ' '.join(parts)


def load_candidates(path):
    """Load candidates from .jsonl or .jsonl.gz or .json"""
    candidates = []
    p = Path(path)
    
    if p.suffix == '.gz':
        opener = lambda: gzip.open(p, 'rt', encoding='utf-8')
    elif p.suffix == '.jsonl':
        opener = lambda: open(p, 'r', encoding='utf-8')
    elif p.suffix == '.json':
        with open(p, 'r', encoding='utf-8') as f:
            return json.load(f)
    else:
        raise ValueError(f"Unsupported file format: {p.suffix}")
    
    with opener() as f:
        for line in f:
            line = line.strip()
            if line:
                candidates.append(json.loads(line))
    
    return candidates


def main():
    parser = argparse.ArgumentParser(description='Pre-compute embeddings and TF-IDF for candidates')
    parser.add_argument('--candidates', type=str, required=True,
                       help='Path to candidates.jsonl or candidates.jsonl.gz')
    parser.add_argument('--outdir', type=str, default='./artifacts',
                       help='Output directory for pre-computed artifacts')
    parser.add_argument('--model', type=str, default='all-MiniLM-L6-v2',
                       help='Sentence transformer model name')
    parser.add_argument('--batch-size', type=int, default=64,
                       help='Batch size for embedding generation')
    
    args = parser.parse_args()
    t0 = time.time()
    
    # Create output directory
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    
    # Load candidates
    print(f"[{time.time()-t0:.1f}s] Loading candidates from {args.candidates}...")
    candidates = load_candidates(args.candidates)
    print(f"[{time.time()-t0:.1f}s] Loaded {len(candidates)} candidates.")
    
    # Extract candidate IDs
    candidate_ids = [c['candidate_id'] for c in candidates]
    
    # Build text representations
    print(f"[{time.time()-t0:.1f}s] Building text representations...")
    full_texts = [build_candidate_text(c) for c in candidates]
    skill_texts = [build_skills_text(c) for c in candidates]
    
    # ---- Step 1: TF-IDF Matrix ----
    print(f"[{time.time()-t0:.1f}s] Building TF-IDF matrix...")
    tfidf = TfidfVectorizer(
        max_features=10000,
        ngram_range=(1, 2),
        stop_words='english',
        min_df=2,
        max_df=0.95,
        sublinear_tf=True,
    )
    tfidf_matrix = tfidf.fit_transform(full_texts)
    
    # TF-IDF for JD
    jd_tfidf = tfidf.transform([JD_TEXT])
    
    print(f"[{time.time()-t0:.1f}s] TF-IDF matrix shape: {tfidf_matrix.shape}")
    
    # ---- Step 2: Sentence Transformer Embeddings ----
    print(f"[{time.time()-t0:.1f}s] Loading sentence transformer model: {args.model}...")
    model = SentenceTransformer(args.model)
    
    # Generate JD embedding
    print(f"[{time.time()-t0:.1f}s] Generating JD embedding...")
    jd_embedding = model.encode([JD_TEXT, JD_SUMMARY_SHORT], show_progress_bar=False)
    
    # Generate candidate embeddings (full profile)
    print(f"[{time.time()-t0:.1f}s] Generating candidate embeddings (full profile)...")
    # Truncate to ~512 chars (model max ~256 tokens). Shorter = faster CPU inference.
    truncated_texts = [t[:512] for t in full_texts]
    candidate_embeddings = model.encode(
        truncated_texts,
        batch_size=args.batch_size,
        show_progress_bar=True,
        normalize_embeddings=True,
    )
    
    # Generate skill-focused embeddings
    print(f"[{time.time()-t0:.1f}s] Generating skill-focused embeddings...")
    truncated_skills = [t[:512] for t in skill_texts]
    skill_embeddings = model.encode(
        truncated_skills,
        batch_size=args.batch_size,
        show_progress_bar=True,
        normalize_embeddings=True,
    )
    
    # ---- Step 3: Save everything ----
    print(f"[{time.time()-t0:.1f}s] Saving artifacts to {outdir}...")
    
    # Save candidate IDs
    with open(outdir / 'candidate_ids.json', 'w') as f:
        json.dump(candidate_ids, f)
    
    # Save embeddings as numpy arrays
    np.save(outdir / 'candidate_embeddings.npy', candidate_embeddings)
    np.save(outdir / 'skill_embeddings.npy', skill_embeddings)
    np.save(outdir / 'jd_embedding.npy', jd_embedding)
    
    # Save TF-IDF (sparse matrix + vectorizer)
    from scipy import sparse
    sparse.save_npz(outdir / 'tfidf_matrix.npz', tfidf_matrix)
    sparse.save_npz(outdir / 'jd_tfidf.npz', jd_tfidf)
    with open(outdir / 'tfidf_vectorizer.pkl', 'wb') as f:
        pickle.dump(tfidf, f)
    
    # Save candidates data (for structured scoring during ranking)
    # We save a compact version with just the fields we need
    compact_candidates = []
    for c in candidates:
        compact = {
            'candidate_id': c['candidate_id'],
            'profile': c.get('profile', {}),
            'career_history': c.get('career_history', []),
            'education': c.get('education', []),
            'skills': c.get('skills', []),
            'certifications': c.get('certifications', []),
            'redrob_signals': c.get('redrob_signals', {}),
        }
        compact_candidates.append(compact)
    
    with open(outdir / 'candidates_compact.json', 'w', encoding='utf-8') as f:
        json.dump(compact_candidates, f)
    
    elapsed = time.time() - t0
    print(f"\n{'='*60}")
    print(f"Pre-computation complete in {elapsed:.1f}s ({elapsed/60:.1f} minutes)")
    print(f"Artifacts saved to: {outdir}")
    print(f"  - candidate_ids.json        ({len(candidate_ids)} IDs)")
    print(f"  - candidate_embeddings.npy   ({candidate_embeddings.shape})")
    print(f"  - skill_embeddings.npy       ({skill_embeddings.shape})")
    print(f"  - jd_embedding.npy           ({jd_embedding.shape})")
    print(f"  - tfidf_matrix.npz           ({tfidf_matrix.shape})")
    print(f"  - jd_tfidf.npz")
    print(f"  - tfidf_vectorizer.pkl")
    print(f"  - candidates_compact.json")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
