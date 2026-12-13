
        if genres:
            st.write("**Genres:** " + " · ".join(genres))

        # Overview
        overview = str(details.get("overview", "")).strip()

        if overview and overview.lower() not in ("nan", "none"):
            st.write(overview)
        else:
            st.write("**Overview:** Not available.")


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
