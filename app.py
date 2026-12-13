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

    # Keep the first row if the dataset contains duplicate movie titles.
    metadata = metadata.drop_duplicates(subset=["title_key"], keep="first")

    return metadata.set_index("title_key", drop=False)


data = load_model()

try:
    movie_metadata = load_movie_metadata()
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
def get_movie_metadata(title):
    """Find display metadata using the recommended movie title."""
    title_key = str(title).strip().casefold()

    if title_key in movie_metadata.index:
        return movie_metadata.loc[title_key]

    # Fallback: search for a close title if exact matching fails.
    matches = movie_metadata[
        movie_metadata["title_key"].str.contains(
            title_key.replace("(", r"\\(").replace(")", r"\\)"),
            regex=False,
            na=False
        )
    ]

    if not matches.empty:
        return matches.iloc[0]

    return None


# def get_genre_names(value):
#     """Convert the dataset's genre field into readable genre names."""
#     if pd.isna(value) or not str(value).strip():
#         return []

#     try:
#         parsed = ast.literal_eval(value) if isinstance(value, str) else value
#         if isinstance(parsed, list):
#             return [
#                 item.get("name", "")
#                 for item in parsed
#                 if isinstance(item, dict) and item.get("name")
#             ]
#     except (ValueError, SyntaxError, TypeError):
#         pass

#     return []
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

# def display_movie_card(rank, item):
#     """Display one recommendation with poster and movie information."""

#     if isinstance(item, (list, tuple)) and len(item) >= 2:
#         title = str(item[0]).strip()
#         recommendation_rating = item[1]
#     else:
#         title = str(item).strip()
#         recommendation_rating = None

#     details = get_movie_metadata(title)

#     poster_col, details_col = st.columns([1, 4], gap="large")

#     # ------------------------------------------------
#     # Movie poster
#     # ------------------------------------------------
#     with poster_col:
#         poster_path = ""

#         if details is not None:
#             value = details.get("poster_path", "")
#             if value is not None:
#                 poster_path = str(value).strip()

#         if poster_path.lower() not in ("", "nan", "none", "null"):
#             if poster_path.startswith("http://") or poster_path.startswith("https://"):
#                 poster_url = poster_path
#             else:
#                 poster_url = (
#                     "https://image.tmdb.org/t/p/w500/"
#                     + poster_path.lstrip("/")
#                 )

#             st.image(
#                 poster_url,
#                 use_container_width=True
#             )
#         else:
#             st.info("Poster unavailable")

#     # ------------------------------------------------
#     # Movie details
#     # ------------------------------------------------
#     with details_col:
#         st.markdown(f"### {rank}. {title.title()}")

#         if details is None:
#             st.caption(
#                 "Additional movie information is not available "
#                 "in the metadata file."
#             )
#             return

#         release_date = str(details.get("release_date", "")).strip()

#         release_year = (
#             release_date[:4]
#             if len(release_date) >= 4 and release_date.lower() != "nan"
#             else "Year unavailable"
#         )

#         tmdb_rating = details.get("vote_average", 0)

#         try:
#             tmdb_rating = float(tmdb_rating)
#         except (TypeError, ValueError):
#             tmdb_rating = 0.0

#         info_parts = [release_year]

#         if tmdb_rating > 0:
#             info_parts.append(f"⭐ TMDB rating: {tmdb_rating:.1f}/10")

#         if recommendation_rating is not None:
#             info_parts.append(
#                 f"Your system's score: {recommendation_rating}"
#             )

#         st.caption("  |  ".join(info_parts))

#         # Genres
#         genres = get_genre_names(details.get("genres", ""))

#         if genres:
#             st.write("**Genres:** " + " · ".join(genres))

#         # Overview
#         overview = str(details.get("overview", "")).strip()

#         if overview and overview.lower() not in ("nan", "none"):
#             st.write(overview)
#         else:
#             st.write("**Overview:** Not available.")
def display_movie_card(rank, item):

    # Extract movie title and recommendation score
    if isinstance(item, tuple):
        title, recommendation_score = item
    else:
        title = item
        recommendation_score = None

    # Get movie metadata from CSV
    metadata = get_movie_metadata(title)

    st.markdown(f"### {rank}. {title}")

    if metadata is None:
        st.warning("Movie details not found in metadata.")
        return

    # Convert metadata to dictionary if it is a pandas Series
    if isinstance(metadata, pd.Series):
        metadata = metadata.to_dict()

    # ------------------------------------------------
    # Poster: prefer the poster_path already stored in the CSV
    # (fast, no network call). Fall back to a live TMDB API call
    # only when poster_path is missing, using the TMDB id ("id" column).
    # ------------------------------------------------
    poster_url = None
    poster_path = metadata.get("poster_path")

    if poster_path is not None and pd.notna(poster_path) and str(poster_path).strip():
        poster_path = str(poster_path).strip()
        if poster_path.startswith("http://") or poster_path.startswith("https://"):
            poster_url = poster_path
        else:
            poster_url = "https://image.tmdb.org/t/p/w500/" + poster_path.lstrip("/")
    else:
        tmdb_id = metadata.get("id")
        if tmdb_id is not None and pd.notna(tmdb_id):
            poster_url = get_tmdb_poster(tmdb_id)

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
