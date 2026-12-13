import requests
import streamlit as st

@st.cache_data(ttl=86400)
def get_tmdb_poster(tmdb_id):

    try:
        token = st.secrets["TMDB_ACCESS_TOKEN"]

        url = f"https://api.themoviedb.org/3/movie/{int(tmdb_id)}"

        headers = {
            "Authorization": f"Bearer {token}",
            "accept": "application/json"
        }

        response = requests.get(url, headers=headers, timeout=15)

        if response.status_code != 200:
            st.error(f"TMDB API Error: {response.status_code}")
            st.code(response.text[:500])
            return None

        data = response.json()
        poster_path = data.get("poster_path")

        if not poster_path:
            st.warning(f"No poster found for TMDB ID: {tmdb_id}")
            return None

        return f"https://image.tmdb.org/t/p/w500{poster_path}"

    except Exception as e:
        st.error(f"TMDB Error: {str(e)}")
        return None
