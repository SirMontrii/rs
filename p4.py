# Implement non-negative matrix factorisation (NMF) on a dataset and analyse the latent factors for top-N recommendation.
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import NMF

# 1. Load ratings & movie titles, build non-negative User-Item matrix
df = pd.read_csv("ml-latest-small/ratings.csv")[["userId", "movieId", "rating"]].head(20000)
movies = pd.read_csv("ml-latest-small/movies.csv").set_index("movieId")["title"]
R = df.pivot_table(index="userId", columns="movieId", values="rating").fillna(0)

# 2. Fit NMF model (R ≈ W @ H, where W >= 0 and H >= 0)
n_factors = 8
nmf = NMF(n_components=n_factors, init="nndsvda", random_state=42, max_iter=1000)
W = nmf.fit_transform(R.values)   # User-Factor matrix
H = nmf.components_               # Factor-Item matrix
print(f"NMF Reconstruction Error (Frobenius): {nmf.reconstruction_err_:.4f}\n")

# 3. Reconstruct rating matrix & get Top-5 recommendations for User 1
pred_df = pd.DataFrame(np.dot(W, H), index=R.index, columns=R.columns)
u = R.index[0]
unseen = R.columns[R.loc[u] == 0]
top5 = pred_df.loc[u, unseen].sort_values(ascending=False).head(5)

print(f"Top-5 NMF Recommendations for User {u}:")
for rank, (m_id, score) in enumerate(top5.items(), 1):
    print(f"  {rank}. {movies.get(m_id, m_id)} (Predicted Score: {score:.2f})")

# 4. Analyse Latent Factors (Top 3 defining movies per factor)
print("\nLatent Factor Analysis (Top 3 Movies per Factor):")
for f in range(3):
    top_idx = np.argsort(H[f])[::-1][:3]
    titles = [movies.get(R.columns[i], str(R.columns[i])) for i in top_idx]
    print(f"  Factor {f+1}: {', '.join(titles)}")

# 5. Plot Heatmap of first 10 movies across Latent Factors
plt.figure(figsize=(8, 4))
plt.imshow(H[:, :10], aspect="auto", cmap="YlOrRd")
plt.colorbar(label="Factor Weight")
plt.xlabel("Sample Movie Index (First 10 Movies)")
plt.ylabel("Latent Factor")
plt.title("NMF Latent Factor Weights Across Items")
plt.tight_layout()
plt.show()

"""
SUMMARY (Practical 4 - Non-Negative Matrix Factorization):
1. Approach: Factorizes the non-negative User-Item matrix into R ≈ W * H (W >= 0, H >= 0)
   with 8 latent factors using NNDSVDA initialization for fast, stable convergence.
2. Latent Factor Analysis: Non-negativity produces purely additive, interpretable factors
   where each factor groups thematically or popularity-related movies together.
3. Result: Reconstructing W * H ranks unseen movies for Top-N recommendations, and the
   heatmap illustrates the sparse, non-negative item weights across latent factors.
"""