# Implement a graph-based recommender system using a Graph Neural Network (GNN) and analyse user-item interaction patterns.
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import networkx as nx
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score

torch.manual_seed(42)
np.random.seed(42)

# 1. Load positive interactions (rating >= 4.0) for top 50 users & top 80 movies
df = pd.read_csv("ml-latest-small/ratings.csv")
movies = pd.read_csv("ml-latest-small/movies.csv").set_index("movieId")["title"]
df = df[df["rating"] >= 4.0]

top_u = df["userId"].value_counts().head(50).index
top_m = df["movieId"].value_counts().head(80).index
df = df[df["userId"].isin(top_u) & df["movieId"].isin(top_m)].copy()

u2idx = {u: i for i, u in enumerate(df["userId"].unique())}
m2idx = {m: i for i, m in enumerate(df["movieId"].unique())}
idx2m = {i: m for m, i in m2idx.items()}
df["u"], df["m"] = df["userId"].map(u2idx), df["movieId"].map(m2idx)
num_u, num_m = len(u2idx), len(m2idx)

# 2. Analyse User-Item Interaction Patterns
print("=== User-Item Graph Interaction Analysis ===")
print(f"Users: {num_u} | Movies: {num_m} | Positive Interactions (Edges): {len(df)}")
print(f"Avg Movies per User (User Degree): {len(df)/num_u:.2f} | Avg Users per Movie (Item Degree): {len(df)/num_m:.2f}")
top_movie_id = df["movieId"].value_counts().index[0]
print(f"Most Connected Hub Movie: {movies[top_movie_id]} ({df['movieId'].value_counts().iloc[0]} users)\n")

# 3. Train-Test split & build normalized bipartite adjacency matrix (A_norm = D^-0.5 A D^-0.5)
train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)
N = num_u + num_m
A = np.zeros((N, N), dtype=np.float32)
for u, m in zip(train_df["u"], train_df["m"]):
    A[u, num_u + m] = 1.0
    A[num_u + m, u] = 1.0

deg = A.sum(axis=1)
d_inv_sqrt = np.where(deg > 0, np.power(deg, -0.5), 0.0)
A_norm = torch.tensor(d_inv_sqrt[:, None] * A * d_inv_sqrt[None, :], dtype=torch.float32)

# 4. Define 2-Layer LightGCN Model
class LightGCN(nn.Module):
    def __init__(self, num_nodes, emb_dim=32):
        super().__init__()
        self.emb = nn.Embedding(num_nodes, emb_dim)
        nn.init.normal_(self.emb.weight, std=0.1)

    def forward(self, A_norm):
        e0 = self.emb.weight
        e1 = torch.mm(A_norm, e0)           # 1-hop neighborhood aggregation
        e2 = torch.mm(A_norm, e1)           # 2-hop neighborhood aggregation
        return (e0 + e1 + e2) / 3.0         # Layer combination

model = LightGCN(N)
optimizer = torch.optim.Adam(model.parameters(), lr=0.05)

# 5. Train with BPR Loss (positive edges scored higher than random negative edges)
u_train = torch.tensor(train_df["u"].values, dtype=torch.long)
pos_m = torch.tensor(train_df["m"].values, dtype=torch.long)
losses = []

for epoch in range(60):
    model.train()
    optimizer.zero_grad()
    embs = model(A_norm)
    u_emb, m_emb = embs[:num_u], embs[num_u:]
    
    neg_m = torch.randint(0, num_m, (len(u_train),))
    pos_scores = (u_emb[u_train] * m_emb[pos_m]).sum(dim=1)
    neg_scores = (u_emb[u_train] * m_emb[neg_m]).sum(dim=1)
    
    loss = -torch.log(torch.sigmoid(pos_scores - neg_scores) + 1e-8).mean()
    loss.backward()
    optimizer.step()
    losses.append(loss.item())

# 6. Evaluate Link Prediction AUC on Test Set
model.eval()
with torch.no_grad():
    embs = model(A_norm)
    u_emb, m_emb = embs[:num_u], embs[num_u:]
    u_test = torch.tensor(test_df["u"].values, dtype=torch.long)
    m_test = torch.tensor(test_df["m"].values, dtype=torch.long)
    
    seen_all = df.groupby("u")["m"].apply(set).to_dict()
    neg_test = torch.tensor([np.random.choice([m for m in range(num_m) if m not in seen_all[u]])
                             for u in test_df["u"]], dtype=torch.long)
    
    pos_s = (u_emb[u_test] * m_emb[m_test]).sum(dim=1).numpy()
    neg_s = (u_emb[u_test] * m_emb[neg_test]).sum(dim=1).numpy()
    auc = roc_auc_score(np.concatenate([np.ones(len(pos_s)), np.zeros(len(neg_s))]),
                        np.concatenate([pos_s, neg_s]))

print(f"GNN (LightGCN) Test ROC-AUC: {auc:.4f}\n")

# 7. Top-5 Recommended Movies for Sample User 0
seen = set(train_df[train_df["u"] == 0]["m"])
scores = (u_emb[0] @ m_emb.T).numpy()
unseen_recs = sorted([(m, scores[m]) for m in range(num_m) if m not in seen], key=lambda x: x[1], reverse=True)[:5]

print("Top-5 GNN Recommended Movies for Sample User 0:")
for rank, (m_idx, sc) in enumerate(unseen_recs, 1):
    print(f"  {rank}. {movies[idx2m[m_idx]]} (Affinity Score: {sc:.2f})")

# 8. Plot Bipartite User-Item Subgraph & Training Loss Curve
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))

# Left: Bipartite Subgraph (first 4 users & their first 3 movies each)
G = nx.Graph()
sub = train_df[train_df["u"] < 4].groupby("u").head(3)
u_nodes = [f"U{u}" for u in sub["u"].unique()]
m_nodes = [f"M{m}" for m in sub["m"].unique()]
G.add_nodes_from(u_nodes, bipartite=0)
G.add_nodes_from(m_nodes, bipartite=1)
G.add_edges_from([(f"U{u}", f"M{m}") for u, m in zip(sub["u"], sub["m"])])

pos = {n: (0, i) for i, n in enumerate(u_nodes)}
pos.update({n: (1, i * (len(u_nodes) / max(len(m_nodes), 1))) for i, n in enumerate(m_nodes)})
nx.draw(G, pos, ax=ax1, with_labels=True, node_size=600, font_size=8,
        node_color=["steelblue" if n.startswith("U") else "darkorange" for n in G.nodes()])
ax1.set_title("Sample User-Item Bipartite Graph")

# Right: BPR Training Loss Curve
ax2.plot(range(1, 61), losses, color="darkgreen")
ax2.set_xlabel("Epoch")
ax2.set_ylabel("BPR Loss")
ax2.set_title("LightGCN Training Loss")
ax2.grid(True, linestyle="--", alpha=0.6)

plt.tight_layout()
plt.show()


"""
SUMMARY (Practical 8 - Graph-Based Recommender System using GNN):
1. Approach: Models positive user-movie ratings (>= 4.0) as a bipartite graph (50 users,
   80 movies, 2167 edges) and trains a 2-layer LightGCN using BPR loss to learn node embeddings.
2. Interaction Analysis: Users averaged 43.34 liked movies and movies averaged 27.09 users,
   with 'Pulp Fiction (1994)' acting as the most connected hub node (43 users).
3. Result: Achieved a Test ROC-AUC of 0.6827 with BPR loss dropping from ~0.69 to ~0.41 over
   60 epochs, capturing higher-order collaborative signals across the user-item graph.
"""