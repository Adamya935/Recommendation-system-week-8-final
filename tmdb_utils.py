import requests
import streamlit as st

TMDB_IMAGE_BASE = "https://image.tmdb.org/t/p/w500"


def get_tmdb_poster(tmdb_id):
    """
    Fetch a movie's poster URL live from the TMDB API, given its TMDB id.
    Returns None if the token is missing, the request fails, or the
    movie has no poster on TMDB. Used only as a fallback when the
    poster_path isn't already present in movie_display_metadata.csv.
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
