import requests
import streamlit as st

def get_tmdb_poster(tmdb_id):

    try:
        token = st.secrets["TMDB_ACCESS_TOKEN"]

        url = f"https://api.themoviedb.org/3/movie/{int(tmdb_id)}"

        headers = {
            "Authorization": f"Bearer {token}",
            "accept": "application/json"
        }

        response = requests.get(
            url,
            headers=headers,
            timeout=15
        )

        st.write("TMDB STATUS:", response.status_code)

        if response.status_code != 200:
            st.error("TMDB API response:")
            st.code(response.text[:500])
            return None

        data = response.json()

        poster_path = data.get("poster_path")

        st.write("TMDB POSTER PATH:", poster_path)

        if poster_path:
            return "https://image.tmdb.org/t/p/w500" + poster_path

        return None

    except Exception as e:
        st.error(f"TMDB ERROR: {str(e)}")
        return None
