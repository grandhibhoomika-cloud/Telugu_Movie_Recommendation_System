import streamlit as st
import pandas as pd

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load Dataset
df = pd.read_csv("telugu_movies.csv")

# Create Tags
df["tags"] = (
    df["Genre"] + " " +
    df["Hero"] + " " +
    df["Director"]
)

# Convert Text to Vectors
cv = CountVectorizer(max_features=50)

vectors = cv.fit_transform(df["tags"]).toarray()

# Similarity Matrix
similarity = cosine_similarity(vectors)


# Recommendation Function
def recommend(movie):

    movie_index = df[df["Movie"] == movie].index[0]

    distances = similarity[movie_index]

    movies_list = sorted(
        list(enumerate(distances)),
        reverse=True,
        key=lambda x: x[1]
    )[1:6]

    recommendations = []

    for i in movies_list:

        recommendations.append({
            "movie": df.iloc[i[0]]["Movie"],
            "poster": df.iloc[i[0]]["Poster"]
        })

    return recommendations


# Streamlit UI

st.title("🎬 Telugu Movie Recommendation System")

selected_movie = st.selectbox(
    "Select a Movie",
    df["Movie"].values
)

if st.button("Recommend"):

    recommendations = recommend(selected_movie)

from PIL import Image

cols = st.columns(5)

for idx, item in enumerate(recommendations):

    with cols[idx]:

        img = Image.open(item["poster"])

        st.image(img, use_container_width=True)

        st.markdown(
            f"**{item['movie']}**"
        )