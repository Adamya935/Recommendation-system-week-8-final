import requests
import streamlit as st

TMDB_IMAGE_BASE = "https://image.tmdb.org/t/p/w500"


@st.cache_data(show_spinner=False, ttl=60 * 60 * 24)
def get_tmdb_poster(tmdb_id):
    """
    Fetch a movie's poster URL live from the TMDB API, given its TMDB id.
    Returns None if the token is missing, the request fails, or the
    movie has no poster on TMDB — callers should fall back to a local
    poster_path (if any) in that case.

    Cached per tmdb_id for 24h so re-running a search, or re-displaying
    the same recommendations across Streamlit reruns, doesn't re-hit the
    TMDB API for movies it has already fetched.
    """
    try:
        token = st.secrets["TMDB_ACCESS_TOKEN"].strip()
    except (KeyError, FileNotFoundError):
        return None

    try:
        tmdb_id = int(float(tmdb_id))
    except (TypeError, ValueError):
        return None

    url = f"https://api.themoviedb.org/3/movie/{tmdb_id}"
    headers = {
        "Authorization": f"Bearer {token}",
        "accept": "application/json",
    }

    try:
        response = requests.get(url, headers=headers, timeout=5)
        response.raise_for_status()
        payload = response.json()
    except requests.RequestException:
        return None

    poster_path = payload.get("poster_path")
    if not poster_path:
        return None

    return f"{TMDB_IMAGE_BASE}{poster_path}"
