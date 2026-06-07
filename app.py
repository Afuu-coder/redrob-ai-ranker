#!/usr/bin/env python3
"""
Intelligent Candidate Discovery — Interactive Sandbox
=====================================================
Streamlit app for judges to explore the ranking system.

Run: streamlit run app.py
"""

import streamlit as st
import json
import csv
import io
import time
import re
from pathlib import Path

# Import ranking engine
import sys
sys.path.insert(0, str(Path(__file__).parent))

# We import the scoring functions from rank.py
from rank import (
    detect_honeypot, score_experience_fit, score_title_relevance,
    score_skills_match, score_career_quality, score_location,
    score_education, compute_behavioral_multiplier, generate_reasoning,
    build_candidate_text, compute_bm25_score, BM25_QUERY_TERMS,
    PREMIUM_SKILLS, CORE_SKILLS, ANTI_TITLE_PATTERNS,
    load_candidates, rank_candidates,
)


# ============================================================
# Page Config
# ============================================================

st.set_page_config(
    page_title="🧠 AI Candidate Ranker — Redrob Hackathon",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 1rem;
        color: white;
        margin-bottom: 2rem;
    }
    .main-header h1 {
        color: white;
        margin: 0;
    }
    .main-header p {
        color: rgba(255,255,255,0.85);
        margin: 0.5rem 0 0 0;
    }
    .metric-card {
        background: #f8f9fa;
        border-radius: 0.5rem;
        padding: 1rem;
        border-left: 4px solid #667eea;
        margin-bottom: 0.5rem;
    }
    .score-bar {
        background: #e9ecef;
        border-radius: 4px;
        height: 8px;
        margin-top: 4px;
    }
    .score-fill {
        background: linear-gradient(90deg, #667eea, #764ba2);
        border-radius: 4px;
        height: 8px;
    }
    .candidate-card {
        border: 1px solid #e0e0e0;
        border-radius: 0.75rem;
        padding: 1.25rem;
        margin-bottom: 1rem;
        transition: box-shadow 0.2s;
    }
    .candidate-card:hover {
        box-shadow: 0 4px 12px rgba(0,0,0,0.1);
    }
    .tag {
        background: #e3e8ff;
        color: #4a5568;
        padding: 2px 8px;
        border-radius: 12px;
        font-size: 0.8rem;
        margin-right: 4px;
        display: inline-block;
        margin-bottom: 4px;
    }
    .tag-premium {
        background: #667eea;
        color: white;
    }
    .concern-tag {
        background: #fff3cd;
        color: #856404;
    }
    div[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #f8f9ff 0%, #eef1ff 100%);
    }
</style>
""", unsafe_allow_html=True)


# ============================================================
# Header
# ============================================================

st.markdown("""
<div class="main-header">
    <h1>🧠 Intelligent Candidate Discovery</h1>
    <p>AI-powered ranking system for the Redrob Data & AI Challenge — Semantic matching, behavioral signals, and structured scoring</p>
</div>
""", unsafe_allow_html=True)


# ============================================================
# Sidebar
# ============================================================

with st.sidebar:
    st.markdown("### 📋 Configuration")
    
    # File upload
    uploaded = st.file_uploader(
        "Upload candidates file",
        type=['json', 'jsonl'],
        help="Upload sample_candidates.json or a .jsonl file"
    )
    
    st.markdown("---")
    st.markdown("### ⚙️ Scoring Weights")
    
    w_skills = st.slider("Skills Match", 0.0, 1.0, 0.25, 0.05)
    w_retrieval = st.slider("Semantic Relevance", 0.0, 1.0, 0.20, 0.05)
    w_title = st.slider("Title Relevance", 0.0, 1.0, 0.18, 0.05)
    w_career = st.slider("Career Quality", 0.0, 1.0, 0.15, 0.05)
    w_exp = st.slider("Experience Fit", 0.0, 1.0, 0.12, 0.05)
    w_location = st.slider("Location", 0.0, 1.0, 0.05, 0.05)
    w_education = st.slider("Education", 0.0, 1.0, 0.05, 0.05)
    
    st.markdown("---")
    st.markdown("### 📖 About")
    st.markdown("""
    **Architecture:**
    1. 🛡️ Honeypot Detection
    2. 🔍 Hybrid Retrieval (Semantic + TF-IDF)
    3. 📊 Multi-signal Scoring (7 dimensions)
    4. 🧬 Behavioral Multiplier
    5. 💬 Reasoning Generation
    
    **Tech Stack:** Python, sentence-transformers, scikit-learn
    
    **Runtime:** ~30s for 100K candidates
    """)


# ============================================================
# Main Content
# ============================================================

if uploaded is not None:
    # Load candidates
    try:
        content = uploaded.read().decode('utf-8')
        if uploaded.name.endswith('.json'):
            candidates = json.loads(content)
        else:
            candidates = [json.loads(line) for line in content.strip().split('\n') if line.strip()]
    except Exception as e:
        st.error(f"Error loading file: {e}")
        st.stop()
    
    st.success(f"✅ Loaded **{len(candidates)}** candidates from `{uploaded.name}`")
    
    # Run pipeline
    tab1, tab2, tab3, tab4 = st.tabs(["🏆 Rankings", "🔎 Candidate Explorer", "📊 Analytics", "⚠️ Honeypots"])
    
    with tab1:
        st.markdown("### 🏆 Ranked Results")
        
        if st.button("🚀 Run Ranking Pipeline", type="primary"):
            with st.spinner("Running ranking pipeline..."):
                t0 = time.time()
                
                # Stage 1: Honeypots
                valid = []
                honeypots = []
                for c in candidates:
                    is_hp, reasons = detect_honeypot(c)
                    if is_hp:
                        honeypots.append((c, reasons))
                    else:
                        valid.append(c)
                
                # Stage 2: BM25 retrieval (no pre-computed artifacts in sandbox)
                bm25_scored = []
                for c in valid:
                    text = build_candidate_text(c)
                    bm25 = compute_bm25_score(text, BM25_QUERY_TERMS)
                    bm25_scored.append((bm25, c))
                
                bm25_scored.sort(key=lambda x: x[0], reverse=True)
                shortlist = bm25_scored[:min(2000, len(bm25_scored))]
                
                # Stage 3: Structured scoring
                scored = []
                max_bm25 = shortlist[0][0] if shortlist else 1.0
                
                for bm25, c in shortlist:
                    profile = c.get('profile', {})
                    yoe = profile.get('years_of_experience', 0)
                    
                    ret_norm = min(1.0, bm25 / (max_bm25 + 1e-8))
                    exp = score_experience_fit(yoe)
                    title = score_title_relevance(c)
                    skills = score_skills_match(c)
                    career = score_career_quality(c)
                    loc = score_location(c)
                    edu = score_education(c)
                    
                    raw = (
                        ret_norm * w_retrieval +
                        title * w_title +
                        skills * w_skills +
                        exp * w_exp +
                        career * w_career +
                        loc * w_location +
                        edu * w_education
                    )
                    
                    beh = compute_behavioral_multiplier(c)
                    final = raw * beh
                    
                    sub = {
                        'retrieval': ret_norm, 'experience': exp, 'title': title,
                        'skills': skills, 'career': career, 'location': loc,
                        'education': edu, 'behavioral': beh,
                    }
                    scored.append((final, c, sub))
                
                scored.sort(key=lambda x: x[0], reverse=True)
                elapsed = time.time() - t0
                
                st.session_state['scored'] = scored
                st.session_state['honeypots'] = honeypots
                st.session_state['elapsed'] = elapsed
        
        if 'scored' in st.session_state:
            scored = st.session_state['scored']
            elapsed = st.session_state['elapsed']
            honeypots = st.session_state['honeypots']
            
            # Summary metrics
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Total Candidates", len(candidates))
            col2.metric("Honeypots Filtered", len(honeypots))
            col3.metric("Top Score", f"{scored[0][0]:.4f}")
            col4.metric("Runtime", f"{elapsed:.2f}s")
            
            st.markdown("---")
            
            # Results table
            top_n = min(50, len(scored))
            for rank_idx in range(top_n):
                final_score, c, sub = scored[rank_idx]
                profile = c.get('profile', {})
                signals = c.get('redrob_signals', {})
                
                reasoning = generate_reasoning(c, rank_idx + 1, sub)
                
                with st.container():
                    col_rank, col_info, col_scores = st.columns([1, 4, 3])
                    
                    with col_rank:
                        if rank_idx < 3:
                            medals = ["🥇", "🥈", "🥉"]
                            st.markdown(f"### {medals[rank_idx]}")
                        else:
                            st.markdown(f"### #{rank_idx + 1}")
                        st.metric("Score", f"{final_score:.4f}")
                    
                    with col_info:
                        st.markdown(f"**{c['candidate_id']}** — {profile.get('current_title', 'N/A')}")
                        st.markdown(f"📍 {profile.get('location', 'N/A')}, {profile.get('country', '')} | "
                                   f"💼 {profile.get('years_of_experience', 0):.1f} years | "
                                   f"🏢 {profile.get('current_company', 'N/A')}")
                        
                        # Skills tags
                        skill_names = [s.get('name', '') for s in c.get('skills', [])]
                        premium_found = [s for s in skill_names if s.lower().strip() in PREMIUM_SKILLS]
                        other_found = [s for s in skill_names if s.lower().strip() in CORE_SKILLS and s.lower().strip() not in PREMIUM_SKILLS]
                        
                        tags_html = ''
                        for s in premium_found[:6]:
                            tags_html += f'<span class="tag tag-premium">{s}</span> '
                        for s in other_found[:4]:
                            tags_html += f'<span class="tag">{s}</span> '
                        st.markdown(tags_html, unsafe_allow_html=True)
                        
                        st.markdown(f"*{reasoning}*")
                    
                    with col_scores:
                        for key, val in sub.items():
                            st.progress(min(1.0, val), text=f"{key}: {val:.2f}")
                
                    st.markdown("---")
            
            # Download CSV
            csv_buffer = io.StringIO()
            writer = csv.DictWriter(csv_buffer, fieldnames=['candidate_id', 'rank', 'score', 'reasoning'])
            writer.writeheader()
            for i, (fs, c, sub) in enumerate(scored[:100]):
                rank = i + 1
                norm_score = round(0.999 - (rank - 1) * (0.999 - 0.300) / 99, 4)
                writer.writerow({
                    'candidate_id': c['candidate_id'],
                    'rank': rank,
                    'score': norm_score,
                    'reasoning': generate_reasoning(c, rank, sub),
                })
            
            st.download_button(
                "📥 Download submission.csv",
                csv_buffer.getvalue(),
                "submission.csv",
                "text/csv",
                type="primary",
            )
    
    with tab2:
        st.markdown("### 🔎 Candidate Explorer")
        
        cand_ids = [c['candidate_id'] for c in candidates]
        selected_id = st.selectbox("Select a candidate", cand_ids)
        
        if selected_id:
            c = next(c for c in candidates if c['candidate_id'] == selected_id)
            profile = c.get('profile', {})
            signals = c.get('redrob_signals', {})
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("#### 👤 Profile")
                st.json({
                    'title': profile.get('current_title', ''),
                    'company': profile.get('current_company', ''),
                    'industry': profile.get('current_industry', ''),
                    'experience': f"{profile.get('years_of_experience', 0)} years",
                    'location': f"{profile.get('location', '')}, {profile.get('country', '')}",
                    'headline': profile.get('headline', ''),
                })
                
                st.markdown("#### 🛠️ Skills")
                for s in c.get('skills', []):
                    prof = s.get('proficiency', 'unknown')
                    dur = s.get('duration_months', 0)
                    name = s.get('name', '')
                    is_premium = name.lower().strip() in PREMIUM_SKILLS
                    emoji = "🌟" if is_premium else "•"
                    st.markdown(f"{emoji} **{name}** — {prof} ({dur}mo)")
            
            with col2:
                st.markdown("#### 📈 Behavioral Signals")
                st.json({k: v for k, v in signals.items() if not isinstance(v, dict)})
                
                st.markdown("#### 💼 Career History")
                for job in c.get('career_history', []):
                    with st.expander(f"{job.get('title', 'N/A')} at {job.get('company', 'N/A')} ({job.get('duration_months', 0)}mo)"):
                        st.write(job.get('description', 'No description'))
                
                st.markdown("#### 🎓 Education")
                for edu in c.get('education', []):
                    st.markdown(f"• {edu.get('degree', '')} in {edu.get('field_of_study', '')} — {edu.get('institution', '')} ({edu.get('tier', '')})")
            
            # Scoring breakdown
            st.markdown("---")
            st.markdown("#### 📊 Scoring Breakdown")
            
            yoe = profile.get('years_of_experience', 0)
            scores_dict = {
                'Experience Fit': score_experience_fit(yoe),
                'Title Relevance': score_title_relevance(c),
                'Skills Match': score_skills_match(c),
                'Career Quality': score_career_quality(c),
                'Location': score_location(c),
                'Education': score_education(c),
                'Behavioral Multiplier': compute_behavioral_multiplier(c),
            }
            
            for name, val in scores_dict.items():
                st.progress(min(1.0, val), text=f"{name}: {val:.3f}")
            
            # Honeypot check
            is_hp, reasons = detect_honeypot(c)
            if is_hp:
                st.error(f"⚠️ HONEYPOT DETECTED: {'; '.join(reasons)}")
            else:
                st.success("✅ Passes honeypot check")
    
    with tab3:
        st.markdown("### 📊 Dataset Analytics")
        
        # Distribution charts
        titles = [c.get('profile', {}).get('current_title', 'Unknown') for c in candidates]
        yoes = [c.get('profile', {}).get('years_of_experience', 0) for c in candidates]
        countries = [c.get('profile', {}).get('country', 'Unknown') for c in candidates]
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("#### Experience Distribution")
            import collections
            exp_buckets = collections.Counter()
            for y in yoes:
                if y < 2: exp_buckets['0-2yr'] += 1
                elif y < 5: exp_buckets['2-5yr'] += 1
                elif y < 9: exp_buckets['5-9yr (ideal)'] += 1
                elif y < 12: exp_buckets['9-12yr'] += 1
                else: exp_buckets['12+yr'] += 1
            
            st.bar_chart(dict(sorted(exp_buckets.items())))
        
        with col2:
            st.markdown("#### Country Distribution")
            country_counts = collections.Counter(countries).most_common(10)
            st.bar_chart(dict(country_counts))
        
        # Skill frequency
        st.markdown("#### Top Skills")
        all_skills = []
        for c in candidates:
            for s in c.get('skills', []):
                name = s.get('name', '').strip()
                if name:
                    all_skills.append(name)
        
        skill_freq = collections.Counter(all_skills).most_common(30)
        st.bar_chart(dict(skill_freq))
    
    with tab4:
        st.markdown("### ⚠️ Honeypot Detection")
        
        if st.button("🔍 Scan All Candidates"):
            with st.spinner("Scanning..."):
                hp_list = []
                for c in candidates:
                    is_hp, reasons = detect_honeypot(c)
                    if is_hp:
                        hp_list.append((c['candidate_id'], c.get('profile', {}).get('current_title', ''), reasons))
                
                st.metric("Honeypots Found", len(hp_list))
                
                if hp_list:
                    for cid, title, reasons in hp_list:
                        st.warning(f"**{cid}** — {title}: {'; '.join(reasons)}")
                else:
                    st.info("No honeypots detected with current thresholds.")

else:
    # Landing page
    st.markdown("""
    ### 🚀 Getting Started
    
    Upload a candidates file (JSON or JSONL) using the sidebar to begin.
    
    **Quick start:**
    1. Upload `sample_candidates.json` (50 candidates)
    2. Click **Run Ranking Pipeline**
    3. Explore results across all tabs
    
    **System Architecture:**
    """)
    
    st.markdown("""
    ```
    100K Candidates
        ↓
    ┌──────────────────┐
    │ Honeypot Filter   │  Stage 0: Detect ~80 impossible profiles
    └──────────────────┘
        ↓
    ┌──────────────────┐
    │ Hybrid Retrieval  │  Stage 1: Sentence-Transformer + TF-IDF → Top 2000
    └──────────────────┘
        ↓
    ┌──────────────────┐
    │ Structured Score  │  Stage 2: Skills + Title + Experience + Career
    │ (7 Dimensions)    │           + Location + Education + Retrieval
    └──────────────────┘
        ↓
    ┌──────────────────┐
    │ Behavioral Mult.  │  Stage 3: Recency + Response Rate + Notice
    │ (10 Signals)      │           + GitHub + Open-to-Work
    └──────────────────┘
        ↓
    ┌──────────────────┐
    │ Reasoning Gen.    │  Stage 4: Specific, non-templated, honest
    └──────────────────┘
        ↓
    📄 submission.csv (Top 100)
    ```
    """)
