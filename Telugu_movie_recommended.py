import pandas as pd
import os

print(os.listdir("posters"))
df = pd.read_csv("telugu_movies.csv")
print(df.head())
df["tags"] = (
    df["Genre"] + " " +
    df["Hero"] + " " +
    df["Director"]
)
print(df[["Movie","Poster"]])
from sklearn.feature_extraction.text import CountVectorizer

cv = CountVectorizer(max_features=50, stop_words="english")

vectors = cv.fit_transform(df["tags"]).toarray()

print(vectors.shape)

from sklearn.metrics.pairwise import cosine_similarity

similarity = cosine_similarity(vectors)

print(similarity.shape)
print(similarity)

def recommend(movie):

    movie_index = df[df["Movie"] == movie].index[0]

    distances = similarity[movie_index]

    movies_list = sorted(
        list(enumerate(distances)),
        reverse=True,
        key=lambda x: x[1]
    )[1:6]

    for i in movies_list:
        print(df.iloc[i[0]].Movie)
recommend("RRR")