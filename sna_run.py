import os
import argparse
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import networkx as nx
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor

# =============== Matplotlib Font Setup ==================
def setup_english_fonts():
    """Set up matplotlib to use standard English fonts"""
    plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans", "Liberation Sans", "sans-serif"]
    plt.rcParams["axes.unicode_minus"] = False

# ============================= Utility Functions ==============================
def ensure_outdir(path):
    os.makedirs(path, exist_ok=True)
    return path

def savefig(path):
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()

def print_hline():
    print("-"*72)

# ============================= Data Cleaning ==============================
def load_and_clean_edges(data_path, outdir):
    """
    Read & clean edge table:
      1) Read TXT (tab-separated; ignore # comment lines)
      2) Remove null/invalid values (non-integer)
      3) Remove self-loops (u == v)
      4) Merge duplicate edges, count as weight
      5) Generate before/after cleaning statistics + cleaning effect bar chart
    Returns: clean_edges DataFrame with columns: source, target, weight
    """
    # Read data
    raw = pd.read_csv(
        data_path, sep="\t", comment="#", header=None,
        names=["source", "target"], engine="python"
    )

    # Record original scale
    raw_edges = len(raw)

    # 1) Remove null values
    step1 = raw.dropna(subset=["source", "target"]).copy()

    # 2) Force convert to integer (drop rows that cannot be converted)
    def to_int_safe(s):
        try:
            return int(s)
        except Exception:
            return np.nan
    step1["source"] = step1["source"].apply(to_int_safe)
    step1["target"] = step1["target"].apply(to_int_safe)
    step2 = step1.dropna(subset=["source", "target"]).astype({"source":"int64","target":"int64"})

    # 3) Remove self-loops
    step3 = step2[step2["source"] != step2["target"]].copy()

    # 4) Merge duplicate edges (count multiple interactions as weight)
    grouped = step3.groupby(["source", "target"], as_index=False).size().rename(columns={"size": "weight"})

    # Cleaning statistics
    removed_na = raw_edges - len(step1)
    removed_nonint = len(step1) - len(step2)
    removed_self_loops = len(step2) - len(step3)
    dedup_count = len(step3) - len(grouped)  # Number of duplicate edges merged

    summary = pd.DataFrame({
        "Category": ["Original edges", "Remove nulls", "Remove non-int", "Remove self-loops", "Merge duplicates"],
        "Count": [raw_edges, removed_na, removed_nonint, removed_self_loops, dedup_count]
    })
    # Plot "cleaning effect" bar chart
    plt.figure(figsize=(8,4.5))
    plt.bar(summary["Category"], summary["Count"])
    plt.title("Data Cleaning Effect (Edge Level)")
    plt.xlabel("Step"); plt.ylabel("Number of Affected Edges")
    savefig(os.path.join(outdir, "00_data_cleaning_effect.png"))

    # Edge weight (email count) distribution
    plt.figure(figsize=(7,4.5))
    w = grouped["weight"].values
    plt.hist(w, bins=80)
    plt.yscale("log")
    plt.title("Edge Weight Distribution (Log Y-axis)")
    plt.xlabel("Email Count Between Same Pair (weight)"); plt.ylabel("Frequency (log)")
    savefig(os.path.join(outdir, "00_edge_weight_distribution.png"))

    print_hline()
    print("[Cleaning Statistics]:")
    print(summary.to_string(index=False))
    print(f"Unique edges after cleaning: {len(grouped):,}")
    print_hline()

    return grouped

# ============================= Main Process ==============================
def main(args):
    setup_english_fonts()
    rng_seed = 42
    random.seed(rng_seed)
    np.random.seed(rng_seed)
    outdir = ensure_outdir(args.outdir)

    # ---------- Read + Clean ----------
    clean_edges = load_and_clean_edges(args.data, outdir)
    # Build directed graph (with edge weights)
    G = nx.DiGraph()
    G.add_weighted_edges_from(clean_edges[["source","target","weight"]].itertuples(index=False, name=None))
    num_nodes, num_edges = G.number_of_nodes(), G.number_of_edges()
    print(f"[Graph Scale] Nodes {num_nodes:,}, Directed edges {num_edges:,} (deduplicated, weighted)")

    # ---------- Full Graph Basic Statistics ----------
    in_degs = np.array([d for _, d in G.in_degree()], dtype=np.int64)
    out_degs = np.array([d for _, d in G.out_degree()], dtype=np.int64)

    plt.figure(figsize=(7,5))
    plt.hist(in_degs[in_degs>0], bins=100)
    plt.xscale("log"); plt.yscale("log")
    plt.title("In-degree Distribution (Log-Log)")
    plt.xlabel("In-degree"); plt.ylabel("Frequency")
    savefig(os.path.join(outdir, "01_in_degree_distribution.png"))

    plt.figure(figsize=(7,5))
    plt.hist(out_degs[out_degs>0], bins=100)
    plt.xscale("log"); plt.yscale("log")
    plt.title("Out-degree Distribution (Log-Log)")
    plt.xlabel("Out-degree"); plt.ylabel("Frequency")
    savefig(os.path.join(outdir, "02_out_degree_distribution.png"))

    # ---------- Calculate "strength" (weighted degree) histogram (explains edge weights after cleaning) ----------
    in_strength = np.array([w for _, w in G.in_degree(weight="weight")], dtype=float)
    out_strength = np.array([w for _, w in G.out_degree(weight="weight")], dtype=float)

    plt.figure(figsize=(7,5))
    plt.hist(in_strength[in_strength>0], bins=100)
    plt.xscale("log"); plt.yscale("log")
    plt.title("In-strength Distribution (Log-Log, Weighted by Email Count)")
    plt.xlabel("In-strength (Total Email Count Received)"); plt.ylabel("Frequency")
    savefig(os.path.join(outdir, "03_in_strength_distribution.png"))

    # ---------- Subgraph Sampling (for high-cost operations + visualization) ----------
    seed_node = max(G.degree, key=lambda kv: kv[1])[0]
    UG = G.to_undirected()
    bfs_nodes = list(nx.bfs_tree(UG, seed_node))
    n_sample = min(args.sample, len(bfs_nodes))
    sample_nodes = set(bfs_nodes[:n_sample])
    Gs = G.subgraph(sample_nodes).copy()
    GsU = Gs.to_undirected()
    print(f"[Subgraph] Sampled {Gs.number_of_nodes():,} nodes, {Gs.number_of_edges():,} edges")

    # ---------- PageRank (considering edge weights) ----------
    pr = nx.pagerank(Gs, max_iter=50, weight="weight")
    indeg_sub = dict(Gs.in_degree())
    x = np.array([indeg_sub[n] for n in Gs.nodes()], dtype=float)
    y = np.array([pr[n] for n in Gs.nodes()], dtype=float)

    plt.figure(figsize=(7,5))
    plt.scatter(x + 1e-9, y, s=5, alpha=0.5)
    plt.xscale("log")
    plt.title("In-degree vs PageRank Relationship (Sampled Subgraph)")
    plt.xlabel("In-degree (log scale)"); plt.ylabel("PageRank")
    savefig(os.path.join(outdir, "04_in_degree_vs_pagerank.png"))

    # ---------- Top-PageRank Subgraph ----------
    topk = min(args.topk, Gs.number_of_nodes())
    top_nodes = [n for n, _ in sorted(pr.items(), key=lambda kv: kv[1], reverse=True)[:topk]]
    H = Gs.subgraph(top_nodes).to_undirected().copy()
    pos = nx.spring_layout(H, seed=rng_seed)
    sizes = [300 + 3000*pr[n] for n in H.nodes()]

    plt.figure(figsize=(7,6))
    nx.draw_networkx_nodes(H, pos, node_size=sizes)
    nx.draw_networkx_edges(H, pos, width=0.5, alpha=0.5)
    plt.title(f"Top-{topk} PageRank Node Subgraph (Node Size ∝ PageRank)")
    plt.axis("off")
    savefig(os.path.join(outdir, "05_topk_pagerank_subgraph.png"))

    # ---------- Community Structure (Greedy Modularity; Top 3000 degree nodes induced subgraph) ----------
    deg_total = dict(GsU.degree())
    top_deg_nodes = [n for n, _ in sorted(deg_total.items(), key=lambda kv: kv[1], reverse=True)[:min(3000, len(deg_total))]]
    Hu = GsU.subgraph(top_deg_nodes).copy()
    communities = list(nx.algorithms.community.greedy_modularity_communities(Hu))
    pos2 = nx.spring_layout(Hu, seed=rng_seed)
    plt.figure(figsize=(8,6))
    nx.draw_networkx_nodes(Hu, pos2, node_size=30)
    nx.draw_networkx_edges(Hu, pos2, width=0.2, alpha=0.4)
    plt.title(f"Community Structure (Greedy Modularity), Communities = {len(communities)}")
    plt.axis("off")
    savefig(os.path.join(outdir, "06_community_structure.png"))
    print(f"[Community] Detected communities: {len(communities)}")

    # ---------- Triad Statistics (on smaller random subset) ----------
    small_nodes = set(random.sample(list(Gs.nodes()), k=min(800, Gs.number_of_nodes())))
    Gs_small = Gs.subgraph(small_nodes).copy()
    tc = nx.algorithms.triads.triadic_census(Gs_small)
    tc_items = sorted(tc.items(), key=lambda kv: kv[1], reverse=True)

    plt.figure(figsize=(9,5))
    plt.bar([k for k,_ in tc_items], [v for _,v in tc_items])
    plt.title("Directed Triad Statistics (Small Random Subgraph)")
    plt.xlabel("Triad Type Code"); plt.ylabel("Count")
    plt.xticks(rotation=45, ha="right")
    savefig(os.path.join(outdir, "07_triad_statistics.png"))

    # ---------- Influence Top-20 (PageRank) ----------
    top20 = sorted(pr.items(), key=lambda kv: kv[1], reverse=True)[:20]
    plt.figure(figsize=(10,5))
    plt.bar([str(k) for k,_ in top20], [v for _,v in top20])
    plt.title("Influence Top-20 (PageRank)")
    plt.xlabel("Node ID"); plt.ylabel("PageRank Value")
    plt.xticks(rotation=45, ha="right")
    savefig(os.path.join(outdir, "08_influence_top20_pagerank.png"))

    # ---------- Approximate Betweenness Centrality (Information Bottleneck) ----------
    k_btw = min(args.btw_k, GsU.number_of_nodes())
    btw = nx.betweenness_centrality(GsU, k=k_btw, seed=42)
    btw_series = pd.Series(btw, name="betweenness")
    top_btw = btw_series.sort_values(ascending=False).head(15)

    plt.figure(figsize=(10,5))
    plt.bar([str(int(n)) for n in top_btw.index], top_btw.values)
    plt.title("Potential Information Bottleneck Top-15 (Betweenness Centrality)")
    plt.xlabel("Node ID"); plt.ylabel("Betweenness Centrality")
    plt.xticks(rotation=45, ha="right")
    savefig(os.path.join(outdir, "09_betweenness_centrality_top15.png"))

    # ---------- Feature Construction + Deep Learning Autoencoder Anomaly Detection ----------
    clustering = nx.clustering(GsU)  # Undirected clustering coefficient
    nodes_list = list(Gs.nodes())
    feat_df = pd.DataFrame({
        "node": nodes_list,
        "in_deg": [Gs.in_degree(n) for n in nodes_list],
        "out_deg": [Gs.out_degree(n) for n in nodes_list],
        "in_strength": [Gs.in_degree(n, weight="weight") for n in nodes_list],
        "out_strength": [Gs.out_degree(n, weight="weight") for n in nodes_list],
        "pagerank": [pr[n] for n in nodes_list],
        "clustering": [clustering.get(n, 0.0) for n in nodes_list],
        "btw": [btw.get(n, 0.0) for n in nodes_list],
    })

    # Standardization
    X = feat_df[["in_deg","out_deg","in_strength","out_strength","pagerank","clustering","btw"]].astype(float).values
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)

    # Autoencoder (MLP: 64-16-64), input=output, minimize reconstruction error
    ae = MLPRegressor(hidden_layer_sizes=(64,16,64), activation="relu",
                      random_state=42, max_iter=200, learning_rate="adaptive")
    ae.fit(Xs, Xs)
    X_rec = ae.predict(Xs)
    recon_err = np.mean((Xs - X_rec)**2, axis=1)
    feat_df["recon_error"] = recon_err
    thr = float(np.quantile(recon_err, 0.99))  # P99 threshold
    feat_df["anomaly"] = feat_df["recon_error"] >= thr
    print(f"[Deep Learning] Autoencoder anomaly threshold (P99): {thr:.6f}")

    # Reconstruction error histogram
    plt.figure(figsize=(9,5))
    plt.hist(recon_err, bins=80)
    plt.axvline(thr, linestyle="--")
    plt.title("Autoencoder Reconstruction Error Distribution (Dashed line is P99 threshold)")
    plt.xlabel("Reconstruction MSE"); plt.ylabel("Count")
    savefig(os.path.join(outdir, "10_autoencoder_error_distribution.png"))

    # Anomaly nodes Top-20
    anom_top = feat_df.sort_values("recon_error", ascending=False).head(20)
    plt.figure(figsize=(10,5))
    plt.bar([str(int(x)) for x in anom_top["node"].values], anom_top["recon_error"].values)
    plt.title("Anomaly Nodes Top-20 (by Autoencoder Reconstruction Error)")
    plt.xlabel("Node ID"); plt.ylabel("Reconstruction Error")
    plt.xticks(rotation=45, ha="right")
    savefig(os.path.join(outdir, "11_anomaly_nodes_top20.png"))

    # ---------- Export CSV ----------
    feat_df.to_csv(os.path.join(outdir, "node_comprehensive_metrics_with_anomaly_labels.csv"), index=False)
    anom_top.to_csv(os.path.join(outdir, "anomaly_nodes_top20.csv"), index=False)
    top_btw.to_csv(os.path.join(outdir, "information_bottleneck_top15_betweenness.csv"), header=True)

    # ---------- Completion Message ----------
    print("-"*72)
    print("[Complete] All charts and CSV files have been output to:", os.path.abspath(outdir))
    for f in [
        "00_data_cleaning_effect.png",
        "00_edge_weight_distribution.png",
        "01_in_degree_distribution.png",
        "02_out_degree_distribution.png",
        "03_in_strength_distribution.png",
        "04_in_degree_vs_pagerank.png",
        "05_topk_pagerank_subgraph.png",
        "06_community_structure.png",
        "07_triad_statistics.png",
        "08_influence_top20_pagerank.png",
        "09_betweenness_centrality_top15.png",
        "10_autoencoder_error_distribution.png",
        "11_anomaly_nodes_top20.png",
        "node_comprehensive_metrics_with_anomaly_labels.csv",
        "anomaly_nodes_top20.csv",
        "information_bottleneck_top15_betweenness.csv",
    ]:
        print(" -", f)

# ============================= Entry Point ==============================
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, required=True, help="Path to Email-EuAll.txt")
    parser.add_argument("--sample", type=int, default=12000, help="BFS subgraph node count (for recalculation)")
    parser.add_argument("--topk", type=int, default=200, help="Top-K PageRank visualization node count")
    parser.add_argument("--btw-k", type=int, default=200, help="Approximate betweenness centrality sample source count")
    parser.add_argument("--outdir", type=str, default="outputs_en", help="Output directory")
    args = parser.parse_args()
    main(args)
