#!/usr/bin/env python3
"""
Intelligent Candidate Discovery & Ranking System (v2 — Semantic)
================================================================
Production-grade ranking system for the Redrob Hackathon.

This is the RANKING STEP that runs within the compute constraints:
  ≤ 5 min wall-clock | ≤ 16 GB RAM | CPU only | No network

Architecture (5-stage pipeline):
  Stage 0 — Load pre-computed artifacts (embeddings, TF-IDF)
  Stage 1 — Honeypot detection & hard-filter
  Stage 2 — Semantic + TF-IDF hybrid retrieval → Top 2000
  Stage 3 — Deep structured scoring (7 dimensions + behavioral multiplier)
  Stage 4 — Score fusion & final ranking
  Stage 5 — Reasoning generation & CSV output

Pre-computation (precompute.py) must be run ONCE before this script.
If no pre-computed artifacts exist, falls back to BM25 + structured scoring.

Usage:
    python rank.py --candidates ./candidates.jsonl --out ./submission.csv
    python rank.py --candidates ./candidates.jsonl --artifacts ./artifacts --out ./submission.csv
"""

import json
import gzip
import csv
import re
import math
import argparse
import time
import os
import pickle
from datetime import datetime, date
from collections import Counter, defaultdict
from pathlib import Path

# Optional imports (available if precompute was run)
try:
    import numpy as np
    from scipy import sparse
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False

# ============================================================
# CONFIGURATION — JD-derived scoring parameters
# ============================================================

# Relevant titles (semantic matching — goes beyond keywords)
STRONG_TITLE_PATTERNS = [
    r'\bai\b', r'\bml\b', r'\bmachine\s*learning\b', r'\bdata\s*scien',
    r'\bnlp\b', r'\bdeep\s*learning\b', r'\bresearch\s*(engineer|scientist)',
    r'\bsoftware\s*engineer', r'\bbackend\s*engineer', r'\bplatform\s*engineer',
    r'\bsearch\s*engineer', r'\bretrieval', r'\branking', r'\brecommendation',
    r'\bfull[\s-]*stack', r'\bsenior\s*engineer', r'\bstaff\s*engineer',
    r'\blead\s*engineer', r'\bprincipal\s*engineer', r'\btech\s*lead',
    r'\bengineering\s*manager', r'\bsde\b', r'\bsse\b',
    r'\bai\s*specialist', r'\bapplied\s*ml', r'\bai\s*research',
]

WEAK_TITLE_PATTERNS = [
    r'\bdata\s*engineer', r'\bdata\s*analyst', r'\bdevops',
    r'\binfra', r'\bcloud', r'\bproduct\s*engineer',
    r'\bjunior\s*ml', r'\bjunior\s*ai', r'\bml\s*intern',
]

# Titles explicitly NOT wanted
ANTI_TITLE_PATTERNS = [
    r'\bhr\b', r'\bhuman\s*resource', r'\bmarketing', r'\baccountant',
    r'\bcivil\s*engineer', r'\bmechanical\s*engineer', r'\bgraphic\s*design',
    r'\bcontent\s*writ', r'\bsales\b', r'\boperations\s*manager',
    r'\bcustomer\s*support', r'\bteacher', r'\bprofessor',
    r'\bfinance\b', r'\blegal\b', r'\bcompliance', r'\baudit',
    r'\bquality\s*assurance', r'\bqa\s*engineer', r'\bmanual\s*test',
    r'\brecruit', r'\badmin', r'\boffice\s*manager',
]

# Premium skills (highest signal for JD match)
PREMIUM_SKILLS = {
    'embeddings', 'sentence-transformers', 'sentence transformers',
    'vector database', 'pinecone', 'weaviate', 'qdrant', 'milvus',
    'faiss', 'elasticsearch', 'opensearch', 'hybrid search',
    'semantic search', 'information retrieval', 'retrieval',
    'ranking', 'learning to rank', 'learning-to-rank', 'ltr',
    'recommendation system', 'recommendation engine', 'recommender',
    'llm', 'large language model', 'fine-tuning', 'fine tuning',
    'lora', 'qlora', 'peft', 'rag',
    'ndcg', 'mrr', 'a/b testing',
    'nlp', 'natural language processing',
    'transformers', 'huggingface', 'hugging face',
    'pytorch', 'tensorflow',
}

# Broader core skills
CORE_SKILLS = PREMIUM_SKILLS | {
    'bge', 'e5', 'openai embeddings', 'dense retrieval',
    'rlhf', 'prompt engineering', 'retrieval augmented generation',
    'text classification', 'named entity recognition', 'ner',
    'sentiment analysis', 'machine learning', 'deep learning',
    'neural network', 'keras', 'scikit-learn', 'sklearn',
    'xgboost', 'lightgbm', 'python', 'fastapi', 'flask', 'django',
    'docker', 'kubernetes', 'mlflow', 'mlops',
    'aws', 'gcp', 'azure', 'ab testing',
}

# Consulting/services companies
CONSULTING_COMPANIES = {
    'tcs', 'infosys', 'wipro', 'accenture', 'cognizant', 'capgemini',
    'hcl', 'hcl technologies', 'tech mahindra', 'mindtree', 'mphasis',
    'deloitte', 'kpmg', 'ey', 'pwc', 'mckinsey', 'bcg', 'bain',
    'cts', 'cognizant technology solutions', 'ltimindtree', 'lti',
    'persistent', 'hexaware', 'niit', 'cyient', 'zensar',
}

# Location preferences
TOP_PREFERRED_LOCATIONS = {
    'pune', 'noida', 'greater noida', 'gurgaon', 'gurugram',
    'new delhi', 'delhi', 'ncr', 'faridabad', 'ghaziabad',
}
PREFERRED_LOCATIONS = TOP_PREFERRED_LOCATIONS | {
    'hyderabad', 'mumbai', 'bangalore', 'bengaluru', 'chennai', 'kolkata',
}

# Production vs research keywords
PRODUCTION_KEYWORDS = [
    'production', 'deployed', 'shipped', 'real users', 'scale',
    'latency', 'throughput', 'sla', 'monitoring', 'a/b test',
    'online', 'serving', 'inference', 'pipeline', 'microservice',
    'api', 'endpoint', 'million users', 'traffic',
]

# BM25 fallback query terms
BM25_QUERY_TERMS = [
    'ai', 'ml', 'machine learning', 'deep learning', 'nlp',
    'embeddings', 'retrieval', 'ranking', 'recommendation',
    'vector', 'search', 'llm', 'fine-tuning', 'lora',
    'python', 'production', 'deployed', 'pytorch', 'tensorflow',
    'transformers', 'huggingface', 'faiss', 'pinecone', 'qdrant',
    'weaviate', 'milvus', 'elasticsearch', 'opensearch',
    'sentence-transformers', 'rag', 'evaluation', 'ndcg',
    'hybrid search', 'semantic search', 'information retrieval',
    'a/b testing', 'product', 'startup',
]


# ============================================================
# STAGE 1: Honeypot Detection
# ============================================================

def detect_honeypot(candidate):
    """
    Detect honeypot candidates with subtly impossible profiles.
    Dataset contains ~80 honeypots with things like:
    - 8 years experience at company founded 3 years ago
    - "expert" proficiency in 10 skills with 0 years used
    Requires 2+ independent impossibility signals.
    """
    reasons = []
    skills = candidate.get('skills', [])
    profile = candidate.get('profile', {})
    career = candidate.get('career_history', [])
    signals = candidate.get('redrob_signals', {})
    yoe = profile.get('years_of_experience', 0)
    
    # Check 1: Expert skills with 0 months duration
    expert_zero = sum(1 for s in skills
                      if s.get('proficiency') == 'expert' and s.get('duration_months', 1) == 0)
    if expert_zero >= 3:
        reasons.append(f"{expert_zero} expert skills with 0 months use")
    
    # Check 2: Extremely high expert count
    expert_count = sum(1 for s in skills if s.get('proficiency') == 'expert')
    if expert_count >= 10:
        reasons.append(f"{expert_count} expert-level skills")
    
    # Check 3: Career history much shorter than claimed experience
    if career:
        total_career_months = sum(c.get('duration_months', 0) for c in career)
        total_career_years = total_career_months / 12.0
        if yoe > 0 and total_career_years > 0 and yoe / total_career_years > 3.0:
            reasons.append(f"Claimed {yoe}yr but career only {total_career_years:.1f}yr")
        
        # Single entry exceeds total experience
        for c in career:
            dur = c.get('duration_months', 0)
            if dur > 0 and yoe > 0 and dur / 12 > yoe * 1.5:
                reasons.append(f"{dur}mo at {c.get('company','')} exceeds {yoe}yr total")
                break
    
    # Check 4: Too many skills for very junior
    if len(skills) > 15 and yoe < 2:
        reasons.append(f"{len(skills)} skills with {yoe}yr exp")
    
    # Check 5: All assessment scores zero
    assessments = signals.get('skill_assessment_scores', {})
    if assessments and len(assessments) >= 5:
        if all(v == 0 for v in assessments.values()):
            reasons.append(f"All {len(assessments)} assessments scored 0")
    
    # Check 6: Non-tech title with extremely many premium AI skills
    title = profile.get('current_title', '').lower()
    is_non_tech = any(re.search(p, title) for p in ANTI_TITLE_PATTERNS)
    if is_non_tech:
        ai_count = sum(1 for s in skills if s.get('name', '').lower().strip() in PREMIUM_SKILLS)
        if ai_count >= 8:
            reasons.append(f"Non-tech title with {ai_count} premium AI skills")
    
    return len(reasons) >= 2, reasons


# ============================================================
# STAGE 2: Retrieval (Semantic + TF-IDF hybrid, or BM25 fallback)
# ============================================================

def build_candidate_text(candidate):
    """Build searchable text from candidate profile (for BM25 fallback)."""
    parts = []
    profile = candidate.get('profile', {})
    parts.append(profile.get('headline', ''))
    parts.append(profile.get('summary', ''))
    parts.append(profile.get('current_title', ''))
    parts.append(profile.get('current_industry', ''))
    for skill in candidate.get('skills', []):
        parts.append(skill.get('name', ''))
    for job in candidate.get('career_history', []):
        parts.append(job.get('title', ''))
        parts.append(job.get('description', ''))
    for cert in candidate.get('certifications', []):
        parts.append(cert.get('name', ''))
    for edu in candidate.get('education', []):
        parts.append(edu.get('field_of_study', ''))
    return ' '.join(parts).lower()


def compute_bm25_score(text, query_terms, k1=1.5, b=0.75, avg_dl=500):
    """Simplified BM25 scoring."""
    words = re.findall(r'\b\w+\b', text)
    dl = len(words)
    tf = Counter(words)
    score = 0.0
    for term in query_terms:
        term_words = term.lower().split()
        if len(term_words) > 1:
            if term.lower() in text:
                freq = text.count(term.lower())
                num = freq * (k1 + 1)
                den = freq + k1 * (1 - b + b * dl / avg_dl)
                score += (num / den) * 3.0
        else:
            freq = tf.get(term_words[0], 0)
            if freq > 0:
                num = freq * (k1 + 1)
                den = freq + k1 * (1 - b + b * dl / avg_dl)
                score += num / den
    return score


def semantic_retrieval(candidate_embeddings, skill_embeddings, jd_embedding,
                       tfidf_matrix, jd_tfidf, valid_indices, top_k=2000):
    """
    Hybrid retrieval combining:
    - Cosine similarity of profile embeddings to JD (weight: 0.35)
    - Cosine similarity of skill embeddings to JD (weight: 0.30)
    - TF-IDF cosine similarity to JD (weight: 0.35)
    """
    # JD has 2 embeddings (full + short); use average
    jd_emb = jd_embedding.mean(axis=0)
    jd_emb = jd_emb / (np.linalg.norm(jd_emb) + 1e-8)
    
    # Cosine similarities (embeddings are already normalized)
    profile_sim = candidate_embeddings[valid_indices] @ jd_emb
    skill_sim = skill_embeddings[valid_indices] @ jd_emb
    
    # TF-IDF cosine similarity
    tfidf_sub = tfidf_matrix[valid_indices]
    tfidf_sim = np.array((tfidf_sub @ jd_tfidf.T).todense()).flatten()
    
    # Normalize each to 0-1
    def normalize(arr):
        mn, mx = arr.min(), arr.max()
        if mx - mn < 1e-8:
            return np.zeros_like(arr)
        return (arr - mn) / (mx - mn)
    
    profile_sim_norm = normalize(profile_sim)
    skill_sim_norm = normalize(skill_sim)
    tfidf_sim_norm = normalize(tfidf_sim)
    
    # Weighted fusion
    hybrid_score = (
        profile_sim_norm * 0.35 +
        skill_sim_norm * 0.30 +
        tfidf_sim_norm * 0.35
    )
    
    # Get top-k indices
    top_local_indices = np.argsort(hybrid_score)[::-1][:top_k]
    top_global_indices = [valid_indices[i] for i in top_local_indices]
    top_scores = hybrid_score[top_local_indices]
    
    return top_global_indices, top_scores


# ============================================================
# STAGE 3: Deep Structured Scoring
# ============================================================

def score_experience_fit(yoe):
    """Score experience match (5-9 ideal)."""
    if 5 <= yoe <= 9:
        # Prefer 6-8 slightly
        if 6 <= yoe <= 8:
            return 1.0
        return 0.95
    elif 4 <= yoe < 5:
        return 0.80
    elif 9 < yoe <= 12:
        return 0.70
    elif 3 <= yoe < 4:
        return 0.45
    elif 12 < yoe <= 15:
        return 0.45
    elif 2 <= yoe < 3:
        return 0.20
    elif yoe > 15:
        return 0.25
    else:
        return 0.05


def score_title_relevance(candidate):
    """Score current and past title relevance."""
    current_title = candidate.get('profile', {}).get('current_title', '').lower()
    all_titles = current_title + ' ' + ' '.join(
        j.get('title', '').lower() for j in candidate.get('career_history', [])
    )
    
    # Anti-pattern on current title
    anti = -0.5 if any(re.search(p, current_title) for p in ANTI_TITLE_PATTERNS) else 0
    
    # Strong patterns across all titles
    strong = sum(1 for p in STRONG_TITLE_PATTERNS if re.search(p, all_titles))
    weak = sum(1 for p in WEAK_TITLE_PATTERNS if re.search(p, all_titles))
    
    score = min(1.0, strong * 0.18 + weak * 0.08) + anti
    return max(0.0, min(1.0, score))


def score_skills_match(candidate):
    """Score skill overlap with JD requirements."""
    premium_hits = 0
    core_hits = 0
    
    for s in candidate.get('skills', []):
        name = s.get('name', '').lower().strip()
        prof = s.get('proficiency', '')
        dur = s.get('duration_months', 0)
        
        if name in PREMIUM_SKILLS:
            premium_hits += 1
            # Extra weight for experienced premium skills
            if dur > 12 and prof in ('advanced', 'expert'):
                premium_hits += 0.5
            elif dur > 6 and prof == 'advanced':
                premium_hits += 0.25
        elif name in CORE_SKILLS:
            core_hits += 1
        else:
            # Fuzzy match for multi-word skills
            for prem in PREMIUM_SKILLS:
                if prem in name or name in prem:
                    premium_hits += 0.3
                    break
    
    premium_score = min(1.0, premium_hits / 5.0)
    core_score = min(1.0, core_hits / 8.0)
    return premium_score * 0.7 + core_score * 0.3


def score_career_quality(candidate):
    """Score career trajectory: product vs services, production experience."""
    career = candidate.get('career_history', [])
    if not career:
        return 0.0
    
    total_months = 0
    product_months = 0
    production_signal = 0
    
    for job in career:
        company = job.get('company', '').lower()
        desc = job.get('description', '').lower()
        dur = job.get('duration_months', 0)
        total_months += dur
        
        is_consulting = any(c in company for c in CONSULTING_COMPANIES)
        if not is_consulting:
            product_months += dur
        
        for kw in PRODUCTION_KEYWORDS:
            if kw in desc:
                production_signal += 1
    
    scores = []
    
    # Product vs consulting ratio
    scores.append(product_months / max(total_months, 1))
    
    # Production experience signal (normalized)
    scores.append(min(1.0, production_signal / 5.0))
    
    # Career stability (avg tenure)
    avg_tenure = total_months / len(career)
    if avg_tenure >= 24:
        scores.append(1.0)
    elif avg_tenure >= 18:
        scores.append(0.8)
    elif avg_tenure >= 12:
        scores.append(0.6)
    else:
        scores.append(0.3)
    
    return sum(scores) / len(scores)


def score_location(candidate):
    """Score location preference."""
    location = candidate.get('profile', {}).get('location', '').lower()
    country = candidate.get('profile', {}).get('country', '').lower()
    relocate = candidate.get('redrob_signals', {}).get('willing_to_relocate', False)
    
    if country != 'india':
        return 0.3 if relocate else 0.1
    
    for city in TOP_PREFERRED_LOCATIONS:
        if city in location:
            return 1.0
    for city in PREFERRED_LOCATIONS:
        if city in location:
            return 0.85
    
    return 0.7 if relocate else 0.5


def score_education(candidate):
    """Score education relevance."""
    education = candidate.get('education', [])
    if not education:
        return 0.3
    
    score = 0.3
    relevant_fields = ['computer science', 'machine learning', 'artificial intelligence',
                       'data science', 'information technology', 'software',
                       'electrical', 'electronics', 'mathematics', 'statistics']
    
    for edu in education:
        field = edu.get('field_of_study', '').lower()
        degree = edu.get('degree', '').lower()
        tier = edu.get('tier', 'unknown')
        
        if any(rf in field for rf in relevant_fields):
            score = max(score, 0.6)
            if any(d in degree for d in ['m.tech', 'm.sc', 'mtech', 'ms', 'mca']):
                score = max(score, 0.8)
            if 'ph.d' in degree or 'phd' in degree:
                score = max(score, 0.85)
        
        if tier == 'tier_1':
            score = min(1.0, score + 0.15)
        elif tier == 'tier_2':
            score = min(1.0, score + 0.05)
    
    return score


# ============================================================
# STAGE 3b: Behavioral Signal Multiplier
# ============================================================

def compute_behavioral_multiplier(candidate):
    """
    Behavioral multiplier (0.3 - 1.2) based on engagement signals.
    Weights emphasize what JD cares about most.
    """
    signals = candidate.get('redrob_signals', {})
    
    components = {}
    
    # Recency
    last_active = signals.get('last_active_date', '')
    if last_active:
        try:
            days = (date(2026, 6, 7) - datetime.strptime(last_active, '%Y-%m-%d').date()).days
            if days <= 7: components['recency'] = 1.0
            elif days <= 30: components['recency'] = 0.95
            elif days <= 90: components['recency'] = 0.8
            elif days <= 180: components['recency'] = 0.5
            else: components['recency'] = 0.2
        except ValueError:
            components['recency'] = 0.5
    else:
        components['recency'] = 0.3
    
    # Open to work
    components['open_to_work'] = 1.0 if signals.get('open_to_work_flag', False) else 0.6
    
    # Recruiter response rate
    rr = signals.get('recruiter_response_rate', 0.0)
    if rr >= 0.8: components['response_rate'] = 1.0
    elif rr >= 0.6: components['response_rate'] = 0.9
    elif rr >= 0.4: components['response_rate'] = 0.75
    elif rr >= 0.2: components['response_rate'] = 0.6
    else: components['response_rate'] = 0.4
    
    # Response time
    rt = signals.get('avg_response_time_hours', 999)
    if rt <= 4: components['response_time'] = 1.0
    elif rt <= 24: components['response_time'] = 0.9
    elif rt <= 72: components['response_time'] = 0.8
    elif rt <= 168: components['response_time'] = 0.6
    else: components['response_time'] = 0.4
    
    # Notice period
    np_days = signals.get('notice_period_days', 90)
    if np_days <= 15: components['notice'] = 1.0
    elif np_days <= 30: components['notice'] = 0.95
    elif np_days <= 60: components['notice'] = 0.8
    elif np_days <= 90: components['notice'] = 0.6
    else: components['notice'] = 0.4
    
    # GitHub
    gh = signals.get('github_activity_score', -1)
    if gh == -1: components['github'] = 0.5
    elif gh >= 60: components['github'] = 1.0
    elif gh >= 30: components['github'] = 0.8
    elif gh >= 10: components['github'] = 0.6
    else: components['github'] = 0.4
    
    # Profile completeness
    pc = signals.get('profile_completeness_score', 50)
    if pc >= 90: components['completeness'] = 1.0
    elif pc >= 75: components['completeness'] = 0.9
    elif pc >= 50: components['completeness'] = 0.7
    else: components['completeness'] = 0.5
    
    # Interview completion
    icr = signals.get('interview_completion_rate', 0.5)
    if icr >= 0.9: components['interview'] = 1.0
    elif icr >= 0.7: components['interview'] = 0.85
    elif icr >= 0.5: components['interview'] = 0.7
    else: components['interview'] = 0.5
    
    # Saved by recruiters
    saved = signals.get('saved_by_recruiters_30d', 0)
    if saved >= 10: components['saved'] = 1.0
    elif saved >= 5: components['saved'] = 0.85
    elif saved >= 1: components['saved'] = 0.7
    else: components['saved'] = 0.5
    
    # Verification
    v = sum([signals.get('verified_email', False), signals.get('verified_phone', False),
             signals.get('linkedin_connected', False)])
    components['verified'] = 0.5 + v * 0.167
    
    weights = {
        'recency': 3.0, 'open_to_work': 1.5, 'response_rate': 2.5,
        'response_time': 1.0, 'notice': 2.0, 'github': 1.5,
        'completeness': 0.5, 'interview': 1.0, 'saved': 1.0, 'verified': 0.5,
    }
    
    weighted_sum = sum(components[k] * weights.get(k, 1.0) for k in components)
    total_weight = sum(weights.get(k, 1.0) for k in components)
    multiplier = weighted_sum / total_weight if total_weight > 0 else 0.5
    
    return 0.3 + multiplier * 0.9


# ============================================================
# STAGE 5: Reasoning Generation
# ============================================================

def generate_reasoning(candidate, rank, sub_scores):
    """Generate specific, non-hallucinated, varied reasoning per candidate."""
    profile = candidate.get('profile', {})
    signals = candidate.get('redrob_signals', {})
    skills = candidate.get('skills', [])
    career = candidate.get('career_history', [])
    
    title = profile.get('current_title', 'Unknown')
    company = profile.get('current_company', '')
    yoe = profile.get('years_of_experience', 0)
    location = profile.get('location', 'Unknown')
    country = profile.get('country', '')
    
    strengths = []
    concerns = []
    
    # Experience
    if 5 <= yoe <= 9:
        strengths.append(f"{yoe:.1f} years in the ideal experience range")
    elif 4 <= yoe <= 12:
        strengths.append(f"{yoe:.1f} years of relevant experience")
    else:
        concerns.append(f"experience ({yoe:.1f}yr) outside the 5-9yr ideal range")
    
    # Title
    title_lower = title.lower()
    if any(re.search(p, title_lower) for p in STRONG_TITLE_PATTERNS):
        strengths.append(f"currently a {title}")
    elif any(re.search(p, title_lower) for p in ANTI_TITLE_PATTERNS):
        concerns.append(f"current title ({title}) doesn't align with AI engineering")
    
    # Key skills
    key_found = [s.get('name', '') for s in skills if s.get('name', '').lower().strip() in PREMIUM_SKILLS]
    if key_found:
        if len(key_found) > 3:
            strengths.append(f"strong skill match with {', '.join(key_found[:3])} and {len(key_found)-3} more core skills")
        else:
            strengths.append(f"relevant skills: {', '.join(key_found)}")
    else:
        core = [s.get('name', '') for s in skills if s.get('name', '').lower().strip() in CORE_SKILLS]
        if core:
            strengths.append(f"some relevant technical skills ({', '.join(core[:3])})")
        else:
            concerns.append("limited direct skill match with JD requirements")
    
    # Production experience
    has_prod = any(
        any(kw in job.get('description', '').lower() for kw in ['production', 'deployed', 'shipped', 'real users', 'scale'])
        for job in career
    )
    if has_prod:
        strengths.append("demonstrated production deployment experience")
    
    # Location
    if country.lower() == 'india':
        if any(c in location.lower() for c in TOP_PREFERRED_LOCATIONS):
            strengths.append(f"based in {location} (preferred location)")
    else:
        concerns.append(f"based outside India ({location}, {country})")
    
    # Behavioral highlights
    rr = signals.get('recruiter_response_rate', 0)
    if rr >= 0.7:
        strengths.append(f"high recruiter response rate ({rr:.0%})")
    elif rr < 0.2:
        concerns.append(f"low recruiter response rate ({rr:.0%})")
    
    gh = signals.get('github_activity_score', -1)
    if gh >= 50:
        strengths.append(f"strong GitHub activity (score: {gh:.0f}/100)")
    
    np_days = signals.get('notice_period_days', 90)
    if np_days <= 30:
        strengths.append(f"can join quickly ({np_days}-day notice)")
    elif np_days > 60:
        concerns.append(f"notice period of {np_days} days")
    
    # Consulting flag
    if any(c in company.lower() for c in CONSULTING_COMPANIES):
        has_product = any(
            not any(c in j.get('company', '').lower() for c in CONSULTING_COMPANIES)
            for j in career
        )
        if not has_product:
            concerns.append("career entirely in consulting/services firms")
    
    # Build reasoning
    parts = []
    if strengths:
        parts.append('; '.join(strengths[:4]))
    if concerns:
        parts.append('Concern: ' + '; '.join(concerns[:2]))
    
    reasoning = '. '.join(parts)
    if not reasoning:
        reasoning = f"{title} with {yoe:.1f} years of experience at {company}."
    
    return reasoning[:300] if len(reasoning) > 300 else reasoning


# ============================================================
# MAIN PIPELINE
# ============================================================

def load_candidates(path):
    """Load candidates from .jsonl, .jsonl.gz, or .json"""
    p = Path(path)
    if p.suffix == '.gz':
        with gzip.open(p, 'rt', encoding='utf-8') as f:
            return [json.loads(line) for line in f if line.strip()]
    elif p.suffix == '.jsonl':
        with open(p, 'r', encoding='utf-8') as f:
            return [json.loads(line) for line in f if line.strip()]
    elif p.suffix == '.json':
        with open(p, 'r', encoding='utf-8') as f:
            return json.load(f)
    raise ValueError(f"Unsupported: {p.suffix}")


def rank_candidates(candidates_path, output_path, artifacts_dir=None, top_n=100):
    """Main ranking pipeline."""
    t0 = time.time()
    
    # ---- Check for pre-computed artifacts ----
    use_semantic = False
    if artifacts_dir and HAS_NUMPY:
        artifacts = Path(artifacts_dir)
        if (artifacts / 'candidate_embeddings.npy').exists():
            use_semantic = True
            print(f"[{time.time()-t0:.1f}s] Found pre-computed artifacts in {artifacts_dir}")
    
    if use_semantic:
        # ---- SEMANTIC MODE: Load pre-computed ----
        print(f"[{time.time()-t0:.1f}s] Loading pre-computed embeddings...")
        candidate_embeddings = np.load(artifacts / 'candidate_embeddings.npy')
        skill_embeddings = np.load(artifacts / 'skill_embeddings.npy')
        jd_embedding = np.load(artifacts / 'jd_embedding.npy')
        tfidf_matrix = sparse.load_npz(artifacts / 'tfidf_matrix.npz')
        jd_tfidf = sparse.load_npz(artifacts / 'jd_tfidf.npz')
        
        with open(artifacts / 'candidates_compact.json', 'r', encoding='utf-8') as f:
            candidates = json.load(f)
        
        with open(artifacts / 'candidate_ids.json', 'r') as f:
            candidate_ids = json.load(f)
        
        print(f"[{time.time()-t0:.1f}s] Loaded {len(candidates)} candidates with embeddings.")
        
        # Stage 1: Honeypot detection
        print(f"[{time.time()-t0:.1f}s] Stage 1: Honeypot detection...")
        valid_indices = []
        honeypot_count = 0
        for i, c in enumerate(candidates):
            is_hp, _ = detect_honeypot(c)
            if not is_hp:
                valid_indices.append(i)
            else:
                honeypot_count += 1
        print(f"[{time.time()-t0:.1f}s] Detected {honeypot_count} honeypots. {len(valid_indices)} remain.")
        
        # Stage 2: Semantic hybrid retrieval
        print(f"[{time.time()-t0:.1f}s] Stage 2: Semantic hybrid retrieval...")
        top_indices, retrieval_scores = semantic_retrieval(
            candidate_embeddings, skill_embeddings, jd_embedding,
            tfidf_matrix, jd_tfidf, valid_indices, top_k=2000
        )
        shortlist = [(retrieval_scores[i], candidates[idx]) for i, idx in enumerate(top_indices)]
        print(f"[{time.time()-t0:.1f}s] Shortlisted {len(shortlist)} candidates.")
    
    else:
        # ---- FALLBACK MODE: BM25 ----
        print(f"[{time.time()-t0:.1f}s] No pre-computed artifacts. Using BM25 fallback...")
        print(f"[{time.time()-t0:.1f}s] Loading candidates from {candidates_path}...")
        candidates = load_candidates(candidates_path)
        print(f"[{time.time()-t0:.1f}s] Loaded {len(candidates)} candidates.")
        
        # Honeypot detection
        print(f"[{time.time()-t0:.1f}s] Stage 1: Honeypot detection...")
        valid = []
        hp_count = 0
        for c in candidates:
            is_hp, _ = detect_honeypot(c)
            if not is_hp:
                valid.append(c)
            else:
                hp_count += 1
        print(f"[{time.time()-t0:.1f}s] Detected {hp_count} honeypots. {len(valid)} remain.")
        
        # BM25 retrieval
        print(f"[{time.time()-t0:.1f}s] Stage 2: BM25 retrieval...")
        bm25_scored = [(compute_bm25_score(build_candidate_text(c), BM25_QUERY_TERMS), c)
                       for c in valid]
        bm25_scored.sort(key=lambda x: x[0], reverse=True)
        shortlist = bm25_scored[:2000]
        print(f"[{time.time()-t0:.1f}s] Shortlisted {len(shortlist)} candidates.")
    
    # ---- Stage 3: Deep structured scoring ----
    print(f"[{time.time()-t0:.1f}s] Stage 3: Deep structured scoring + behavioral signals...")
    
    scored_candidates = []
    for retrieval_score, c in shortlist:
        profile = c.get('profile', {})
        yoe = profile.get('years_of_experience', 0)
        
        # Sub-scores
        exp_score = score_experience_fit(yoe)
        title_score = score_title_relevance(c)
        skills_score = score_skills_match(c)
        career_score = score_career_quality(c)
        location_score = score_location(c)
        education_score = score_education(c)
        
        # Normalize retrieval score
        max_ret = shortlist[0][0] if shortlist else 1.0
        ret_norm = min(1.0, retrieval_score / (max_ret + 1e-8))
        
        # Weighted composite
        raw_score = (
            ret_norm * 0.20 +       # Semantic/TF-IDF retrieval
            title_score * 0.18 +     # Title relevance
            skills_score * 0.25 +    # Skills match (most important)
            exp_score * 0.12 +       # Experience fit
            career_score * 0.15 +    # Career quality
            location_score * 0.05 +  # Location
            education_score * 0.05   # Education
        )
        
        # Behavioral multiplier
        beh_mult = compute_behavioral_multiplier(c)
        final_score = raw_score * beh_mult
        
        sub_scores = {
            'retrieval': ret_norm, 'experience': exp_score, 'title': title_score,
            'skills': skills_score, 'career': career_score, 'location': location_score,
            'education': education_score, 'behavioral': beh_mult,
        }
        
        scored_candidates.append((final_score, c, sub_scores))
    
    # Sort by final score
    scored_candidates.sort(key=lambda x: x[0], reverse=True)
    print(f"[{time.time()-t0:.1f}s] Top score: {scored_candidates[0][0]:.4f}")
    
    # ---- Stage 4: Output ----
    print(f"[{time.time()-t0:.1f}s] Stage 4: Generating reasoning for top {top_n}...")
    top_candidates = scored_candidates[:top_n]
    
    rows = []
    for rank_idx, (raw_final, c, sub_scores) in enumerate(top_candidates):
        rank = rank_idx + 1
        # Monotonically decreasing score
        normalized = round(0.999 - (rank - 1) * (0.999 - 0.300) / (top_n - 1), 4)
        reasoning = generate_reasoning(c, rank, sub_scores)
        
        rows.append({
            'candidate_id': c['candidate_id'],
            'rank': rank,
            'score': normalized,
            'reasoning': reasoning,
        })
    
    # Write CSV
    with open(output_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['candidate_id', 'rank', 'score', 'reasoning'])
        writer.writeheader()
        writer.writerows(rows)
    
    elapsed = time.time() - t0
    print(f"\n{'='*60}")
    print(f"[{elapsed:.1f}s] Done! Wrote {len(rows)} rows to {output_path}")
    print(f"Mode: {'Semantic (pre-computed embeddings)' if use_semantic else 'BM25 fallback'}")
    print(f"\nTop 10 candidates:")
    for r in rows[:10]:
        print(f"  Rank {r['rank']:3d}: {r['candidate_id']} (score: {r['score']}) — {r['reasoning'][:90]}...")
    print(f"{'='*60}")
    
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Rank candidates for Senior AI Engineer JD')
    parser.add_argument('--candidates', type=str, required=True,
                       help='Path to candidates.jsonl or candidates.jsonl.gz')
    parser.add_argument('--artifacts', type=str, default='./artifacts',
                       help='Path to pre-computed artifacts directory')
    parser.add_argument('--out', type=str, default='submission.csv',
                       help='Output CSV path')
    parser.add_argument('--top', type=int, default=100,
                       help='Number of top candidates to output')
    
    args = parser.parse_args()
    rank_candidates(args.candidates, args.out, args.artifacts, args.top)
