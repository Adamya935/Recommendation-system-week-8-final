import requests
import streamlit as st

@st.cache_data(ttl=86400)
def get_tmdb_poster(tmdb_id):

    try:
        token = st.secrets["eyJhbGciOiJIUzI1NiJ9.eyJhdWQiOiJhYmQ0YzM2OGRmMWMxNzcyMmUxNThhM2M5YWRkYjM1YSIsIm5iZiI6MTc5NzE3MTE4Ni40MjgsInN1YiI6IjZiMWVhN2YyNTBiYWZkMzMwN2JhZTIwNCIsInNjb3BlcyI6WyJhcGlfcmVhZCJdLCJ2ZXJzaW9uIjoxfQ.5YDT777_2i10T1Oe93hXNryC6_gbbvkRviVUIHZHckM"]

        url = f"https://api.themoviedb.org/3/movie/{int(tmdb_id)}"

        headers = {
            "Authorization": f"Bearer {token}",
            "accept": "application/json"
        }

        response = requests.get(url, headers=headers, timeout=10)
        response.raise_for_status()

        data = response.json()

        poster_path = data.get("poster_path")

        if poster_path:
            return f"https://image.tmdb.org/t/p/w500{poster_path}"

        return None

    except Exception as e:
        print("TMDB poster error:", e)
        return None
