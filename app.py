from tmdb_utils import get_tmdb_poster

import ast
import pickle
from pathlib import Path

import pandas as pd
import streamlit as st

from hybrid_final import hybrid_recommend, find_closest_titles


# ----------------------------------------------------
# Streamlit configuration
# ----------------------------------------------------
st.set_page_config(
    page_title="Hybrid Movie Recommender",
    page_icon="🎬",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "hybrid_recommender.pkl"
METADATA_PATH = BASE_DIR / "movie_display_metadata.csv"


# ----------------------------------------------------
# Load saved recommendation model and display metadata
# ----------------------------------------------------
@st.cache_resource
def load_model():
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


@st.cache_data
def load_movie_metadata():
    metadata = pd.read_csv(METADATA_PATH, low_memory=False)

    metadata["title_key"] = (
        metadata["title"].fillna("").astype(str).str.strip().str.casefold()
    )

    # Primary lookup: TMDB id is a genuine unique key in this CSV, so matching
    # on it (when the recommender gives us one) is exact — no title-text
    # ambiguity, no casing/punctuation mismatches.
    id_index = metadata.set_index("id", drop=False)

    # Fallback lookup for when no id is available (e.g. an older cached
    # results format). Title text is NOT unique — ~3,200 titles repeat
    # across different movies (remakes, sequels sharing a name) — so this
    # is only ever used as a last resort, and it's fine to keep just one
    # row per duplicated title here.
    title_index = metadata.drop_duplicates(subset=["title_key"], keep="first").set_index(
        "title_key", drop=False
    )

    return id_index, title_index


data = load_model()

try:
    movie_metadata_by_id, movie_metadata_by_title = load_movie_metadata()
except FileNotFoundError:
    st.error(
        "movie_display_metadata.csv was not found. "
        "Make sure it is uploaded to the root directory of your GitHub repository."
    )
    st.stop()
except pd.errors.EmptyDataError:
    st.error(
        "movie_display_metadata.csv is empty or contains no readable CSV columns. "
        "Please upload the complete metadata CSV file."
    )
    st.stop()


# ----------------------------------------------------
# Helper functions for displaying metadata
# ----------------------------------------------------
def get_movie_metadata(title, tmdb_id=None):
    """
    Find display metadata for a recommended movie.

    Prefers an exact TMDB-id match (id is a genuine unique key in the CSV,
    so this can never pick the wrong movie). Falls back to title-text
    matching only when no id was supplied by the recommender, in which
    case a repeated title (remakes/sequels sharing a name) may resolve to
    the wrong specific movie.
    """
    if tmdb_id is not None and pd.notna(tmdb_id):
        try:
            tmdb_id_int = int(float(tmdb_id))
        except (TypeError, ValueError):
            tmdb_id_int = None

        if tmdb_id_int is not None and tmdb_id_int in movie_metadata_by_id.index:
            return movie_metadata_by_id.loc[tmdb_id_int]

    title_key = str(title).strip().casefold()

    if title_key in movie_metadata_by_title.index:
        return movie_metadata_by_title.loc[title_key]

    # Last-resort fallback: search for a close title if exact matching fails.
    matches = movie_metadata_by_title[
        movie_metadata_by_title["title_key"].str.contains(
            title_key.replace("(", r"\\(").replace(")", r"\\)"),
            regex=False,
            na=False
        )
    ]

    if not matches.empty:
        return matches.iloc[0]

    return None


def get_genre_names(value):

    if isinstance(value, list):
        return [
            item.get("name", "")
            for item in value
            if isinstance(item, dict) and item.get("name")
        ]

    if value is None or pd.isna(value):
        return []

    if not str(value).strip():
        return []

    try:

        parsed = ast.literal_eval(value)

        if isinstance(parsed, list):
            return [
                item.get("name", "")
                for item in parsed
                if isinstance(item, dict) and item.get("name")
            ]

    except (ValueError, SyntaxError, TypeError):
        pass

    return []


def display_movie_card(rank, item):

    # Extract movie title, recommendation score, and (if present) the TMDB id.
    # hybrid_recommend now returns (title, score, tmdb_id); older cached
    # results or the popularity-only path may still be a 2-tuple or bare
    # title, so all three shapes are handled.
    recommendation_score = None
    tmdb_id = None

    if isinstance(item, tuple):
        if len(item) >= 3:
            title, recommendation_score, tmdb_id = item[0], item[1], item[2]
        elif len(item) == 2:
            title, recommendation_score = item
        else:
            title = item[0]
    else:
        title = item

    # Get movie metadata from CSV — matched by TMDB id when available,
    # which is exact; title-text is only a fallback (see get_movie_metadata).
    metadata = get_movie_metadata(title, tmdb_id=tmdb_id)

    # Prefer the properly-cased title from the metadata CSV for display,
    # since the recommender's own title string is all-lowercase.
    display_title = metadata["title"] if metadata is not None and pd.notna(metadata.get("title")) else title

    st.markdown(f"### {rank}. {display_title}")

    if metadata is None:
        st.warning("Movie details not found in metadata.")
        return

    # Convert metadata to dictionary if it is a pandas Series
    if isinstance(metadata, pd.Series):
        metadata = metadata.to_dict()

    # ------------------------------------------------
    # Poster: fetch live from the TMDB API using the movie's TMDB id.
    # Falls back to the poster_path already stored in the CSV only if
    # the live call fails (e.g. a transient network/rate-limit issue),
    # so a poster still shows rather than nothing at all.
    # ------------------------------------------------
    poster_url = None
    poster_tmdb_id = metadata.get("id")

    if poster_tmdb_id is not None and pd.notna(poster_tmdb_id):
        poster_url = get_tmdb_poster(poster_tmdb_id)

    if not poster_url:
        poster_path = metadata.get("poster_path")
        if poster_path is not None and pd.notna(poster_path) and str(poster_path).strip():
            poster_path = str(poster_path).strip()
            if poster_path.startswith("http://") or poster_path.startswith("https://"):
                poster_url = poster_path
            else:
                poster_url = "https://image.tmdb.org/t/p/w500/" + poster_path.lstrip("/")

    # Create two columns for poster and movie information
    col1, col2 = st.columns([1, 3])

    with col1:
        if poster_url:
            st.image(poster_url, width=180)
        else:
            st.info("Poster unavailable")

    with col2:

        # Release year from CSV
        release_date = metadata.get("release_date")

        if pd.notna(release_date) and str(release_date).strip():
            release_year = str(release_date)[:4]
            st.write(f"**Release Year:** {release_year}")

        # TMDB rating from CSV
        rating = metadata.get("vote_average")

        if pd.notna(rating):
            st.write(f"**TMDB Rating:** ⭐ {rating}/10")

        # Recommendation score
        if recommendation_score is not None:
            st.write(
                f"**Recommendation Score:** {recommendation_score:.4f}"
            )

        # Genres from CSV
        genres = get_genre_names(metadata.get("genres"))

        if genres:
            st.write(f"**Genres:** {', '.join(genres)}")

        # Overview from CSV
        overview = metadata.get("overview")

        if pd.notna(overview) and str(overview).strip():
            st.write(f"**Overview:** {overview}")
        else:
            st.write("**Overview:** Not available")

    st.markdown("---")
# ----------------------------------------------------
# User interface
# ----------------------------------------------------
st.title("🎬 Hybrid Movie Recommendation System")
st.write(
    "Discover movies using Content-Based Filtering, "
    "Collaborative Filtering, and Hybrid Recommendations."
)

with st.container():
    input_col, user_col, count_col = st.columns([2, 1, 1])

    with input_col:
        movie_title = st.text_input(
            "Enter a movie title",
            placeholder="e.g. Toy Story"
        )

    with user_col:
        user_id_input = st.text_input(
            "Enter User ID",
            placeholder="Optional"
        )

    with count_col:
        top_n = st.slider("Number of recommendations", 5, 20, 10)


# ----------------------------------------------------
# Recommendation button
# ----------------------------------------------------
if st.button("🎯 Get Recommendations", type="primary"):
    user_id = (
        int(user_id_input)
        if user_id_input.strip().isdigit()
        else None
    )

    query = movie_title.strip().lower()

    if query:
        if query not in data["title_to_pos"]:
            suggestions = find_closest_titles(query, data["all_titles"])

            if suggestions:
                st.warning(
                    "Movie not found. Showing results using the closest match: "
                    f"**{suggestions[0].title()}**"
                )
                query = suggestions[0]
            else:
                st.error("Movie title not found in the dataset.")
                st.stop()
    else:
        query = None

    # Keep the existing hybrid recommendation call and algorithm unchanged.
    results = hybrid_recommend(
        movie_title=query,
        user_id=user_id,
        top_n=top_n,
        vectors=data["vectors"],
        all_titles=data["all_titles"],
        title_to_pos=data["title_to_pos"],
        pos_to_id=data["pos_to_id"],
        id_to_title=data["id_to_title"],
        user_rating_matrix=data["user_rating_matrix"],
        movie_columns=data["movie_columns"],
        user_index=data["user_index"],
        movieid_to_tmdbid=data["movieid_to_tmdbid"],
        nbrs=data["nbrs"],
        user_rating_counts=data["user_rating_counts"],
        user_means=data["user_means"],
        user_stds=data["user_stds"],
        popularity_table=data["popularity_table"],
    )

    st.divider()

    if results:
        st.subheader("🎬 Recommended Movies")

        for rank, item in enumerate(results, start=1):
            display_movie_card(rank, item)
    else:
        st.warning("No recommendations found.")
