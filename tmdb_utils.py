import requests
import streamlit as st


TMDB_BASE_URL = "https://api.themoviedb.org/3/movie/"
IMAGE_BASE_URL = "https://image.tmdb.org/t/p/w500"


@st.cache_data(ttl=86400, show_spinner=False)
def fetch_tmdb_movie(tmdb_id, access_token):
    """
    Fetch movie details from TMDB using its movie ID.

    Results are cached for 24 hours.
    """

    url = f"{TMDB_BASE_URL}{int(tmdb_id)}"

    headers = {
        "Authorization": f"Bearer {access_token}",
        "accept": "application/json"
    }

    try:

        response = requests.get(
            url,
            headers=headers,
            timeout=10
        )

        if response.status_code == 404:
            return None

        response.raise_for_status()

        data = response.json()

        poster_path = data.get("poster_path")

        poster_url = (
            f"{IMAGE_BASE_URL}{poster_path}"
            if poster_path
            else None
        )

        return {
            "id": data.get("id"),
            "title": data.get("title"),
            "poster": poster_url,
            "overview": data.get("overview"),
            "release_date": data.get("release_date"),
            "vote_average": data.get("vote_average"),
            "genres": data.get("genres", [])
        }

    except requests.exceptions.RequestException:
        return None


def get_tmdb_movie_details(tmdb_id):
    """
    Retrieve TMDB details using the token stored in Streamlit Secrets.
    """

    if tmdb_id is None:
        return None

    try:
        access_token = st.secrets["eyJhbGciOiJIUzI1NiJ9.eyJhdWQiOiJhYmQ0YzM2OGRmMWMxNzcyMmUxNThhM2M5YWRkYjM1YSIsIm5iZiI6MTc5NzE3MTE4Ni40MjgsInN1YiI6IjZiMWVhN2YyNTBiYWZkMzMwN2JhZTIwNCIsInNjb3BlcyI6WyJhcGlfcmVhZCJdLCJ2ZXJzaW9uIjoxfQ.5YDT777_2i10T1Oe93hXNryC6_gbbvkRviVUIHZHckM"]

        return fetch_tmdb_movie(
            int(tmdb_id),
            access_token
        )

    except (KeyError, TypeError, ValueError):
        return None




