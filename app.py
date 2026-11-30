import streamlit as st
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics.pairwise import cosine_similarity
import difflib

# ---------------------------------------------------------
# 1. PAGE CONFIGURATION & CUSTOM STYLING
# ---------------------------------------------------------
st.set_page_config(
    page_title="Anime • Content-Based Anime Recommender",
    page_icon="🎌",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    /* Global Dark Theme Tweaks */
    .stApp {
        background-color: #0e1117;
        color: #fafafa;
    }
    
    /* Hero Banner */
    .hero-box {
        background: linear-gradient(135deg, #1f1c2c 0%, #928dab 100%);
        padding: 2rem 2.5rem;
        border-radius: 16px;
        margin-bottom: 1.5rem;
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.35);
    }
    .hero-title {
        font-size: 2.5rem;
        font-weight: 800;
        color: #ffffff;
        margin: 0;
        letter-spacing: -0.5px;
    }
    .hero-subtitle {
        font-size: 1.05rem;
        color: #e2e8f0;
        margin-top: 0.4rem;
    }

    /* Anime Cards */
    .anime-card {
        background-color: #161b22;
        border: 1px solid #30363d;
        border-radius: 12px;
        padding: 1.25rem;
        height: 100%;
        transition: transform 0.2s ease, border-color 0.2s ease;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
    }
    .anime-card:hover {
        transform: translateY(-4px);
        border-color: #ff4b4b;
    }
    .card-header {
        display: flex;
        justify-content: space-between;
        align-items: flex-start;
        gap: 10px;
        margin-bottom: 0.6rem;
    }
    .anime-title {
        font-size: 1.15rem;
        font-weight: 700;
        color: #ffffff;
        line-height: 1.3;
    }
    .match-badge {
        background: rgba(46, 160, 67, 0.2);
        color: #3fb950;
        border: 1px solid rgba(63, 185, 80, 0.4);
        padding: 2px 8px;
        border-radius: 20px;
        font-size: 0.8rem;
        font-weight: 700;
        white-space: nowrap;
    }
    .meta-row {
        font-size: 0.85rem;
        color: #8b949e;
        margin-bottom: 0.75rem;
    }
    .genre-pill {
        display: inline-block;
        background-color: #21262d;
        color: #c9d1d9;
        border: 1px solid #30363d;
        border-radius: 6px;
        padding: 2px 8px;
        font-size: 0.75rem;
        margin: 2px 4px 2px 0;
    }
    .sim-bar-bg {
        width: 100%;
        background-color: #21262d;
        height: 6px;
        border-radius: 4px;
        margin-top: 12px;
        overflow: hidden;
    }
    .sim-bar-fill {
        height: 100%;
        background: linear-gradient(90deg, #ff4b4b, #ff9068);
        border-radius: 4px;
    }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# 2. DATA LOADING & PREPROCESSING (CACHED)
# ---------------------------------------------------------
def clean_title(t):
    t = str(t)
    for a, b in [("&quot;", ""), ("&#039;", "'"), ("&amp;", "and"), (".hack//", "")]:
        t = t.replace(a, b)
    return t.strip()

@st.cache_data(show_spinner="Loading & cleaning anime catalogue...")
def load_and_clean_data(csv_path="anime.csv"):
    df = pd.read_csv(csv_path)
    df["name"] = df["name"].apply(clean_title)
    df = df.drop_duplicates(subset=["name"]).reset_index(drop=True)
    
    df["episodes_num"] = pd.to_numeric(df["episodes"], errors="coerce")
    df["episodes_num"] = df["episodes_num"].fillna(df["episodes_num"].median())
    
    df["rating_clean"] = df["rating"].fillna(df["rating"].median())
    df["genre"] = df["genre"].fillna("")
    df["type"] = df["type"].fillna("Unknown")
    df["members_log"] = np.log1p(df["members"])
    return df

@st.cache_resource(show_spinner="Building content feature matrix...")
def build_feature_matrix(df, w_genre=1.0, w_type=0.35, w_rating=0.25, w_pop=0.15):
    # 1. Tokenize genres properly (preserving multi-word genres like "Slice of Life")
    tfidf = TfidfVectorizer(
        tokenizer=lambda s: [g.strip().lower() for g in s.split(",") if g.strip()],
        token_pattern=None
    )
    genre_mat = tfidf.fit_transform(df["genre"]).toarray() * w_genre

    # 2. One-hot encode Type (TV, Movie, OVA, etc.)
    type_mat = pd.get_dummies(df["type"], dtype=float).values * w_type

    # 3. Scaled numeric features (Rating & Log Members)
    scaler = MinMaxScaler()
    num_mat = scaler.fit_transform(df[["rating_clean", "members_log"]])
    num_mat[:, 0] *= w_rating
    num_mat[:, 1] *= w_pop

    # Combine all features
    combined_features = np.hstack([genre_mat, type_mat, num_mat])
    return combined_features

def fuzzy_find_title(query, titles):
    if query in titles:
        return query, 100
    matches = difflib.get_close_matches(query, titles, n=1, cutoff=0.4)
    if matches:
        score = int(difflib.SequenceMatcher(None, query.lower(), matches[0].lower()).ratio() * 100)
        return matches[0], score
    return None, 0

def get_recommendations(df, feature_matrix, target_title, top_n=9, type_filter="All", min_rating=0.0):
    idx = df.index[df["name"] == target_title][0]
    target_vec = feature_matrix[idx].reshape(1, -1)
    
    # Compute cosine similarity against all items (fast & memory-safe)
    sim_scores = cosine_similarity(target_vec, feature_matrix).flatten()
    
    res = df.copy()
    res["similarity"] = sim_scores
    
    # Exclude the queried anime itself
    res = res[res.index != idx]
    
    # Apply UI filters
    if type_filter != "All":
        res = res[res["type"] == type_filter]
    if min_rating > 0:
        res = res[res["rating_clean"] >= min_rating]
        
    res = res.sort_values(by="similarity", ascending=False).head(top_n)
    return res

# ---------------------------------------------------------
# 3. MAIN APPLICATION LAYOUT
# ---------------------------------------------------------
try:
    anime_df = load_and_clean_data("anime.csv")
except FileNotFoundError:
    st.error("⚠️ `anime.csv` not found! Please place `anime.csv` in the same folder as `app.py`.")
    st.stop()

# Hero Section
st.markdown("""
<div class="hero-box">
    <h1 class="hero-title">🎌 Anime Recommender</h1>
    <p class="hero-subtitle">Content-based anime discovery powered by TF-IDF Genre Vectorization, Metadata Scaling & Cosine Similarity</p>
</div>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# 4. SIDEBAR CONTROLS (TUNING & FILTERS)
# ---------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Model & Filter Controls")
    
    st.subheader("Feature Weights")
    st.caption("Adjust how much each attribute influences similarity:")
    w_genre = st.slider("Genre Weight (TF-IDF)", 0.1, 2.0, 1.0, 0.05)
    w_type = st.slider("Format Weight (TV/Movie/OVA)", 0.0, 1.0, 0.35, 0.05)
    w_rating = st.slider("MAL Rating Weight", 0.0, 1.0, 0.25, 0.05)
    w_pop = st.slider("Popularity Weight (Members)", 0.0, 1.0, 0.15, 0.05)
    
    st.divider()
    st.subheader("Result Filters")
    type_options = ["All"] + sorted(anime_df["type"].unique().tolist())
    selected_type = st.selectbox("Filter by Format", type_options)
    min_rating = st.slider("Minimum Rating", 0.0, 9.5, 6.0, 0.1)
    top_n = st.slider("Number of Recommendations", 3, 24, 9, 3)

# Build feature matrix with user-selected weights
feature_matrix = build_feature_matrix(anime_df, w_genre, w_type, w_rating, w_pop)

# ---------------------------------------------------------
# 5. SEARCH / SELECTION BAR
# ---------------------------------------------------------
col_search1, col_search2 = st.columns([3, 2])
all_titles = sorted(anime_df["name"].tolist())
default_idx = all_titles.index("Steins;Gate") if "Steins;Gate" in all_titles else 0

with col_search1:
    selected_dropdown = st.selectbox(
        "🔍 Select an Anime from the Catalogue (12,294 titles):",
        options=all_titles,
        index=default_idx
    )

with col_search2:
    fuzzy_input = st.text_input(
        "✨ Or type a title (supports fuzzy matching):",
        placeholder="e.g., Fullmetal Alchemist, Kimi no Na wa..."
    )

# Resolve final target title
target_title = selected_dropdown
if fuzzy_input.strip():
    matched_title, match_score = fuzzy_find_title(fuzzy_input.strip(), all_titles)
    if matched_title:
        target_title = matched_title
        if match_score < 100:
            st.info(f"🔎 Fuzzy matched **'{fuzzy_input}'** → **{matched_title}** ({match_score}% match)")
    else:
        st.warning(f"No close match found for '{fuzzy_input}'. Showing results for **{selected_dropdown}**.")

# ---------------------------------------------------------
# 6. SELECTED ANIME OVERVIEW CARD
# ---------------------------------------------------------
seed_row = anime_df[anime_df["name"] == target_title].iloc[0]

with st.container():
    st.markdown(f"### 📌 Selected Title: **{seed_row['name']}**")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Format", seed_row["type"])
    m2.metric("Episodes", seed_row["episodes"])
    m3.metric("Avg Rating", f"⭐ {seed_row['rating']:.2f}" if pd.notna(seed_row["rating"]) else "N/A")
    m4.metric("Community Members", f"{seed_row['members']:,}")
    
    seed_genres = [g.strip() for g in seed_row["genre"].split(",") if g.strip()]
    pills_html = "".join([f'<span class="genre-pill">{g}</span>' for g in seed_genres])
    st.markdown(f"**Genres:** {pills_html}", unsafe_allow_html=True)

st.divider()

# ---------------------------------------------------------
# 7. RECOMMENDATIONS GRID
# ---------------------------------------------------------
recs = get_recommendations(
    anime_df, feature_matrix, target_title,
    top_n=top_n, type_filter=selected_type, min_rating=min_rating
)

st.markdown(f"### 🎯 Top {len(recs)} Recommendations Similar to *{target_title}*")

if recs.empty:
    st.warning("No recommendations match your current filters. Try lowering the Minimum Rating or setting Format to 'All'.")
else:
    cols_per_row = 3
    rows = [recs.iloc[i:i + cols_per_row] for i in range(0, len(recs), cols_per_row)]
    
    for row_chunk in rows:
        cols = st.columns(cols_per_row)
        for col, (_, anime) in zip(cols, row_chunk.iterrows()):
            sim_pct = min(max(anime["similarity"] * 100, 0), 100)
            rating_str = f"⭐ {anime['rating']:.2f}" if pd.notna(anime["rating"]) else "⭐ N/A"
            genres = [g.strip() for g in anime["genre"].split(",") if g.strip()]
            genre_html = "".join([f'<span class="genre-pill">{g}</span>' for g in genres[:5]])
            
            card_html = f"""
            <div class="anime-card">
                <div>
                    <div class="card-header">
                        <div class="anime-title">{anime['name']}</div>
                        <div class="match-badge">{sim_pct:.1f}% Match</div>
                    </div>
                    <div class="meta-row">
                        <strong>{anime['type']}</strong> • {anime['episodes']} eps • {rating_str} • 👥 {anime['members']:,}
                    </div>
                    <div>{genre_html}</div>
                </div>
                <div class="sim-bar-bg">
                    <div class="sim-bar-fill" style="width: {sim_pct}%;"></div>
                </div>
            </div>
            """
            with col:
                st.markdown(card_html, unsafe_allow_html=True)
        st.write("")  # Vertical spacing between rows

# Optional Expandable Data Table
with st.expander("📊 View Recommendations as Raw Table"):
    display_cols = ["name", "type", "episodes", "rating", "members", "genre", "similarity"]
    st.dataframe(
        recs[display_cols].style.format({"rating": "{:.2f}", "similarity": "{:.4f}", "members": "{:,}"}),
        use_container_width=True
    )