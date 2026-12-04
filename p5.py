# Build a content-based recommender system using item features (genres, tags) and evaluate using cosine similarity.
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# 1. Load movies and tags datasets
movies = pd.read_csv("ml-latest-small/movies.csv")
tags = pd.read_csv("ml-latest-small/tags.csv")

# 2. Combine genres and user tags into a single text feature per movie
movie_tags = tags.groupby("movieId")["tag"].apply(lambda x: " ".join(x.astype(str))).reset_index()
movies = movies.merge(movie_tags, on="movieId", how="left")
movies["tag"] = movies["tag"].fillna("")
movies["features"] = movies["genres"].str.replace("|", " ", regex=False) + " " + movies["tag"]

# 3. Convert text features to TF-IDF vectors
tfidf = TfidfVectorizer(stop_words="english")
tfidf_matrix = tfidf.fit_transform(movies["features"])

# 4. Recommend Top-5 similar movies using Cosine Similarity
def recommend(movie_title, top_n=5):
    idx = movies[movies["title"] == movie_title].index[0]
    sim_scores = cosine_similarity(tfidf_matrix[idx], tfidf_matrix).flatten()
    top_indices = np.argsort(sim_scores)[::-1][1 : top_n + 1]  # Exclude the movie itself
    
    recs = movies.iloc[top_indices][["title", "genres"]].copy()
    recs["similarity"] = sim_scores[top_indices]
    return recs

# 5. Run recommendation & evaluate average Cosine Similarity
target_movie = "Toy Story (1995)"
recs = recommend(target_movie, top_n=5)
avg_sim = recs["similarity"].mean()

print(f"Top-5 Content-Based Recommendations for '{target_movie}':")
for rank, row in enumerate(recs.itertuples(), 1):
    print(f"  {rank}. {row.title} | Genres: {row.genres} (Cosine Sim: {row.similarity:.4f})")
print(f"\nAverage Top-5 Cosine Similarity: {avg_sim:.4f}")

# 6. Plot Horizontal Bar Chart of Top-5 Similarity Scores
plt.figure(figsize=(8, 4))
plt.barh(recs["title"][::-1], recs["similarity"][::-1], color="mediumseagreen")
plt.xlabel("Cosine Similarity Score")
plt.title(f"Top-5 Content-Based Recommendations for '{target_movie}'")
plt.xlim(0, 1.0)
plt.tight_layout()
plt.show()

"""
SUMMARY (Practical 5 - Content-Based Recommender System):
1. Approach: Combines movie genres and user-generated tags into a single feature string
   and vectorizes them using TF-IDF (Term Frequency-Inverse Document Frequency).
2. Similarity: Computes Cosine Similarity between the target movie's TF-IDF vector and
   all other movies to rank the most content-similar items.
3. Result: Recommends thematically matching movies (e.g., animation/family titles for
   Toy Story) with high cosine similarity scores, solving the new-item cold-start problem.
"""