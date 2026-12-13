import requests
import streamlit as st


import streamlit as st

def get_tmdb_poster(tmdb_id):

    st.success("TMDB_UTILS.PY IS RUNNING")
    st.write("Received TMDB ID:", tmdb_id)

    return "https://image.tmdb.org/t/p/w500/rhIRbceoE9lR4veEXuwCC2wARtG.jpg"
