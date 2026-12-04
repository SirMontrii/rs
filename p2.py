# Implement an item-based collaborative filtering recommender and compare its performance with the user-based model.
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import mean_squared_error, mean_absolute_error

# 1. Load ratings & movie titles
df = pd.read_csv("ml-latest-small/ratings.csv")[["userId", "movieId", "rating"]].head(20000)
movies = pd.read_csv("ml-latest-small/movies.csv").set_index("movieId")["title"]

# 2. Train-test split & User-Item matrix
train, test = train_test_split(df, test_size=0.2, random_state=42)
R = train.pivot_table(index="userId", columns="movieId", values="rating")
R_filled = R.fillna(0)
global_mean = train["rating"].mean()

# 3. Compute User-User and Item-Item Cosine Similarity matrices
user_sim = pd.DataFrame(cosine_similarity(R_filled), index=R.index, columns=R.index)
item_sim = pd.DataFrame(cosine_similarity(R_filled.T), index=R.columns, columns=R.columns)

# 4. Prediction functions
def pred_user(u, m):
    if u not in R.index or m not in R.columns: return global_mean
    r = R[m].dropna()
    s = user_sim.loc[u, r.index]
    return np.dot(s, r) / s.abs().sum() if s.abs().sum() > 0 else global_mean

def pred_item(u, m):
    if u not in R.index or m not in R.columns: return global_mean
    r = R.loc[u].dropna()
    s = item_sim.loc[m, r.index]
    return np.dot(s, r) / s.abs().sum() if s.abs().sum() > 0 else global_mean

# 5. Evaluate both models on test set
u_preds = [pred_user(u, m) for u, m in zip(test["userId"], test["movieId"])]
i_preds = [pred_item(u, m) for u, m in zip(test["userId"], test["movieId"])]

u_rmse, u_mae = np.sqrt(mean_squared_error(test["rating"], u_preds)), mean_absolute_error(test["rating"], u_preds)
i_rmse, i_mae = np.sqrt(mean_squared_error(test["rating"], i_preds)), mean_absolute_error(test["rating"], i_preds)

print(f"User-Based CF -> RMSE: {u_rmse:.4f} | MAE: {u_mae:.4f}")
print(f"Item-Based CF -> RMSE: {i_rmse:.4f} | MAE: {i_mae:.4f}\n")

# 6. Top-5 Item-Based Recommendations for User 1
u = R.index[0]
unseen = R.columns[R.loc[u].isna() & (R.count() >= 5)]
recs = sorted([(m, pred_item(u, m)) for m in unseen], key=lambda x: x[1], reverse=True)[:5]

print(f"Top-5 Item-Based Recommended Movies for User {u}:")
for rank, (m_id, score) in enumerate(recs, 1):
    print(f"  {rank}. {movies.get(m_id, m_id)} (Predicted Rating: {score:.2f})")

# 7. Plot Comparison Bar Chart
metrics = ["RMSE", "MAE"]
x = np.arange(len(metrics))
plt.bar(x - 0.18, [u_rmse, u_mae], width=0.35, label="User-Based CF", color="steelblue")
plt.bar(x + 0.18, [i_rmse, i_mae], width=0.35, label="Item-Based CF", color="darkorange")
plt.xticks(x, metrics)
plt.ylabel("Error (Lower is Better)")
plt.title("User-Based vs Item-Based Collaborative Filtering")
plt.legend()
plt.tight_layout()
plt.show()


"""
SUMMARY (Practical 2 - Item-Based vs User-Based CF):
1. Approach: Computes Item-Item Cosine Similarity (on the transposed rating matrix R.T)
   and predicts a user's rating based on movies they have already rated.
2. Comparison: On the same 20% test split, Item-Based CF (RMSE: 0.9160, MAE: 0.7154)
   outperformed User-Based CF (RMSE: 1.0628, MAE: 0.8232), as shown in the bar chart.
3. Conclusion: Item-Based CF is more accurate and scalable because item-item relationships
   remain more stable over time than individual user preferences.
"""