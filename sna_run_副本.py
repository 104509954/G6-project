import os
import argparse
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import networkx as nx
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False
# =============== Matplotlib 字体设置 ==================
def setup_chinese_fonts():

    plt.rcParams["font.sans-serif"] = ["SimHei", "Noto Sans CJK SC", "Microsoft YaHei", "PingFang SC", "WenQuanYi Zen Hei"]
    plt.rcParams["axes.unicode_minus"] = False

# ============================= 工具函数 ==============================
def ensure_outdir(path):
    os.makedirs(path, exist_ok=True)
    return path

def savefig(path):
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()

def print_hline():
    print("-"*72)

# ============================= 数据清洗 ==============================
def load_and_clean_edges(data_path, outdir):
    """
    读取 & 清洗边表：
      1) 读取 TXT（tab 分隔；忽略 # 注释行）
      2) 去除空值 / 非法值（非整型）
      3) 去除自环 (u == v)
      4) 合并重复边，计数为权重（weight）
      5) 产出清洗前后统计 + 清洗效果柱状图
    返回：clean_edges DataFrame，列：source, target, weight
    """
    # 读取
    raw = pd.read_csv(
        data_path, sep="\t", comment="#", header=None,
        names=["source", "target"], engine="python"
    )

    # 记录原始规模
    raw_edges = len(raw)

    # 1) 去空值
    step1 = raw.dropna(subset=["source", "target"]).copy()

    # 2) 强制转整型（无法转换的行丢弃）
    def to_int_safe(s):
        try:
            return int(s)
        except Exception:
            return np.nan
    step1["source"] = step1["source"].apply(to_int_safe)
    step1["target"] = step1["target"].apply(to_int_safe)
    step2 = step1.dropna(subset=["source", "target"]).astype({"source":"int64","target":"int64"})

    # 3) 删除自环
    step3 = step2[step2["source"] != step2["target"]].copy()

    # 4) 合并重复边（把多次往来计入 weight）
    grouped = step3.groupby(["source", "target"], as_index=False).size().rename(columns={"size": "weight"})

    # —— 清洗统计
    removed_na = raw_edges - len(step1)
    removed_nonint = len(step1) - len(step2)
    removed_self_loops = len(step2) - len(step3)
    dedup_count = len(step3) - len(grouped)  # 被合并的重复边数量

    summary = pd.DataFrame({
        "类别": ["原始边数", "去空值", "去非整型", "去自环", "合并重复边"],
        "数量": [raw_edges, removed_na, removed_nonint, removed_self_loops, dedup_count]
    })
    # 画“清洗效果”柱状图
    plt.figure(figsize=(8,4.5))
    plt.bar(summary["类别"], summary["数量"])
    plt.title("数据清洗效果（边级别）")
    plt.xlabel("步骤"); plt.ylabel("影响的边数量")
    savefig(os.path.join(outdir, "00_数据清洗效果_边.png"))

    # 边权重（邮件次数）分布
    plt.figure(figsize=(7,4.5))
    w = grouped["weight"].values
    plt.hist(w, bins=80)
    plt.yscale("log")
    plt.title("边权重分布（对数纵轴）")
    plt.xlabel("同一对地址的邮件次数（weight）"); plt.ylabel("频数（对数）")
    savefig(os.path.join(outdir, "00_边权重分布.png"))

    print_hline()
    print("[清洗统计]：")
    print(summary.to_string(index=False))
    print(f"清洗后唯一边数：{len(grouped):,}")
    print_hline()

    return grouped

# ============================= 主流程 ==============================
def main(args):
    setup_chinese_fonts()
    rng_seed = 42
    random.seed(rng_seed)
    np.random.seed(rng_seed)
    outdir = ensure_outdir(args.outdir)

    # ---------- 读取 + 清洗 ----------
    clean_edges = load_and_clean_edges(args.data, outdir)
    # 构建有向图（带边权）
    G = nx.DiGraph()
    G.add_weighted_edges_from(clean_edges[["source","target","weight"]].itertuples(index=False, name=None))
    num_nodes, num_edges = G.number_of_nodes(), G.number_of_edges()
    print(f"[图规模] 节点 {num_nodes:,}，有向边 {num_edges:,}（已去重、带权）")

    # ---------- 全图基础统计 ----------
    in_degs = np.array([d for _, d in G.in_degree()], dtype=np.int64)
    out_degs = np.array([d for _, d in G.out_degree()], dtype=np.int64)

    plt.figure(figsize=(7,5))
    plt.hist(in_degs[in_degs>0], bins=100)
    plt.xscale("log"); plt.yscale("log")
    plt.title("入度分布（对数-对数）")
    plt.xlabel("入度"); plt.ylabel("频数")
    savefig(os.path.join(outdir, "01_入度分布_对数对数.png"))

    plt.figure(figsize=(7,5))
    plt.hist(out_degs[out_degs>0], bins=100)
    plt.xscale("log"); plt.yscale("log")
    plt.title("出度分布（对数-对数）")
    plt.xlabel("出度"); plt.ylabel("频数")
    savefig(os.path.join(outdir, "02_出度分布_对数对数.png"))

    # ---------- 计算“强度”（加权度）直方图（可解释清洗后的边权） ----------
    in_strength = np.array([w for _, w in G.in_degree(weight="weight")], dtype=float)
    out_strength = np.array([w for _, w in G.out_degree(weight="weight")], dtype=float)

    plt.figure(figsize=(7,5))
    plt.hist(in_strength[in_strength>0], bins=100)
    plt.xscale("log"); plt.yscale("log")
    plt.title("入强度分布（对数-对数，按邮件次数加权）")
    plt.xlabel("入强度（收到邮件次数总和）"); plt.ylabel("频数")
    savefig(os.path.join(outdir, "03_入强度分布_对数对数.png"))

    # ---------- 子图抽样（用于高开销运算 + 可视化） ----------
    seed_node = max(G.degree, key=lambda kv: kv[1])[0]
    UG = G.to_undirected()
    bfs_nodes = list(nx.bfs_tree(UG, seed_node))
    n_sample = min(args.sample, len(bfs_nodes))
    sample_nodes = set(bfs_nodes[:n_sample])
    Gs = G.subgraph(sample_nodes).copy()
    GsU = Gs.to_undirected()
    print(f"[子图] 采样 {Gs.number_of_nodes():,} 节点，{Gs.number_of_edges():,} 边")

    # ---------- PageRank（考虑边权） ----------
    pr = nx.pagerank(Gs, max_iter=50, weight="weight")
    indeg_sub = dict(Gs.in_degree())
    x = np.array([indeg_sub[n] for n in Gs.nodes()], dtype=float)
    y = np.array([pr[n] for n in Gs.nodes()], dtype=float)

    plt.figure(figsize=(7,5))
    plt.scatter(x + 1e-9, y, s=5, alpha=0.5)
    plt.xscale("log")
    plt.title("入度 与 PageRank 的关系（采样子图）")
    plt.xlabel("入度（对数刻度）"); plt.ylabel("PageRank")
    savefig(os.path.join(outdir, "04_入度_vs_PageRank.png"))

    # ---------- Top-PageRank 子图 ----------
    topk = min(args.topk, Gs.number_of_nodes())
    top_nodes = [n for n, _ in sorted(pr.items(), key=lambda kv: kv[1], reverse=True)[:topk]]
    H = Gs.subgraph(top_nodes).to_undirected().copy()
    pos = nx.spring_layout(H, seed=rng_seed)
    sizes = [300 + 3000*pr[n] for n in H.nodes()]

    plt.figure(figsize=(7,6))
    nx.draw_networkx_nodes(H, pos, node_size=sizes)
    nx.draw_networkx_edges(H, pos, width=0.5, alpha=0.5)
    plt.title(f"Top-{topk} PageRank 节点子图（节点大小 ∝ PageRank）")
    plt.axis("off")
    savefig(os.path.join(outdir, "05_TopK_PageRank_子图.png"))

    # ---------- 社区结构（贪婪模块度；度最高 3000 节点诱导子图） ----------
    deg_total = dict(GsU.degree())
    top_deg_nodes = [n for n, _ in sorted(deg_total.items(), key=lambda kv: kv[1], reverse=True)[:min(3000, len(deg_total))]]
    Hu = GsU.subgraph(top_deg_nodes).copy()
    communities = list(nx.algorithms.community.greedy_modularity_communities(Hu))
    pos2 = nx.spring_layout(Hu, seed=rng_seed)
    plt.figure(figsize=(8,6))
    nx.draw_networkx_nodes(Hu, pos2, node_size=30)
    nx.draw_networkx_edges(Hu, pos2, width=0.2, alpha=0.4)
    plt.title(f"社区结构（贪婪模块度），社区数 = {len(communities)}")
    plt.axis("off")
    savefig(os.path.join(outdir, "06_社区结构_贪婪模块度.png"))
    print(f"[社区] 检出社区数：{len(communities)}")

    # ---------- 三元组统计（在更小的随机子集上） ----------
    small_nodes = set(random.sample(list(Gs.nodes()), k=min(800, Gs.number_of_nodes())))
    Gs_small = Gs.subgraph(small_nodes).copy()
    tc = nx.algorithms.triads.triadic_census(Gs_small)
    tc_items = sorted(tc.items(), key=lambda kv: kv[1], reverse=True)

    plt.figure(figsize=(9,5))
    plt.bar([k for k,_ in tc_items], [v for _,v in tc_items])
    plt.title("有向三元组统计（小型随机子图）")
    plt.xlabel("三元组类型代码"); plt.ylabel("计数")
    plt.xticks(rotation=45, ha="right")
    savefig(os.path.join(outdir, "07_三元组统计.png"))

    # ---------- 影响力 Top-20（PageRank） ----------
    top20 = sorted(pr.items(), key=lambda kv: kv[1], reverse=True)[:20]
    plt.figure(figsize=(10,5))
    plt.bar([str(k) for k,_ in top20], [v for _,v in top20])
    plt.title("影响力 Top-20（PageRank）")
    plt.xlabel("节点 ID"); plt.ylabel("PageRank 数值")
    plt.xticks(rotation=45, ha="right")
    savefig(os.path.join(outdir, "08_影响力Top20_PageRank.png"))

    # ---------- 近似介数中心性（信息瓶颈） ----------
    k_btw = min(args.btw_k, GsU.number_of_nodes())
    btw = nx.betweenness_centrality(GsU, k=k_btw, seed=42)
    btw_series = pd.Series(btw, name="betweenness")
    top_btw = btw_series.sort_values(ascending=False).head(15)

    plt.figure(figsize=(10,5))
    plt.bar([str(int(n)) for n in top_btw.index], top_btw.values)
    plt.title("潜在信息瓶颈 Top-15（介数中心性）")
    plt.xlabel("节点 ID"); plt.ylabel("介数中心性")
    plt.xticks(rotation=45, ha="right")
    savefig(os.path.join(outdir, "09_介数中心性Top15.png"))

    # ---------- 特征构造 + 深度学习自动编码器异常检测 ----------
    clustering = nx.clustering(GsU)  # 无向聚类系数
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

    # 标准化
    X = feat_df[["in_deg","out_deg","in_strength","out_strength","pagerank","clustering","btw"]].astype(float).values
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)

    # 自动编码器（MLP：64-16-64），输入=输出，最小化重构误差
    ae = MLPRegressor(hidden_layer_sizes=(64,16,64), activation="relu",
                      random_state=42, max_iter=200, learning_rate="adaptive")
    ae.fit(Xs, Xs)
    X_rec = ae.predict(Xs)
    recon_err = np.mean((Xs - X_rec)**2, axis=1)
    feat_df["recon_error"] = recon_err
    thr = float(np.quantile(recon_err, 0.99))  # P99 阈值
    feat_df["anomaly"] = feat_df["recon_error"] >= thr
    print(f"[深度学习] 自动编码器异常阈值（P99）：{thr:.6f}")

    # 重构误差直方图
    plt.figure(figsize=(9,5))
    plt.hist(recon_err, bins=80)
    plt.axvline(thr, linestyle="--")
    plt.title("自动编码器重构误差分布（虚线为 P99 阈值）")
    plt.xlabel("重构 MSE"); plt.ylabel("数量")
    savefig(os.path.join(outdir, "10_自动编码器_误差分布.png"))

    # 异常节点 Top-20
    anom_top = feat_df.sort_values("recon_error", ascending=False).head(20)
    plt.figure(figsize=(10,5))
    plt.bar([str(int(x)) for x in anom_top["node"].values], anom_top["recon_error"].values)
    plt.title("异常节点 Top-20（按自动编码器重构误差）")
    plt.xlabel("节点 ID"); plt.ylabel("重构误差")
    plt.xticks(rotation=45, ha="right")
    savefig(os.path.join(outdir, "11_异常节点Top20_AE.png"))

    # ---------- 导出 CSV ----------
    feat_df.to_csv(os.path.join(outdir, "节点综合指标_含异常标记.csv"), index=False)
    anom_top.to_csv(os.path.join(outdir, "异常节点Top20.csv"), index=False)
    top_btw.to_csv(os.path.join(outdir, "信息瓶颈Top15_介数.csv"), header=True)

    # ---------- 完成提示 ----------
    print("-"*72)
    print("[完成] 所有图表与 CSV 已输出到：", os.path.abspath(outdir))
    for f in [
        "00_数据清洗效果_边.png",
        "00_边权重分布.png",
        "01_入度分布_对数对数.png",
        "02_出度分布_对数对数.png",
        "03_入强度分布_对数对数.png",
        "04_入度_vs_PageRank.png",
        "05_TopK_PageRank_子图.png",
        "06_社区结构_贪婪模块度.png",
        "07_三元组统计.png",
        "08_影响力Top20_PageRank.png",
        "09_介数中心性Top15.png",
        "10_自动编码器_误差分布.png",
        "11_异常节点Top20_AE.png",
        "节点综合指标_含异常标记.csv",
        "异常节点Top20.csv",
        "信息瓶颈Top15_介数.csv",
    ]:
        print(" -", f)

# ============================= 入口 ==============================
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, required=True, help="Email-EuAll.txt 的路径")
    parser.add_argument("--sample", type=int, default=12000, help="BFS 子图节点数（用于重计算）")
    parser.add_argument("--topk", type=int, default=200, help="Top-K PageRank 可视化节点数")
    parser.add_argument("--btw-k", type=int, default=200, help="近似介数中心性采样源数")
    parser.add_argument("--outdir", type=str, default="outputs_cn", help="输出目录")
    args = parser.parse_args()
    main(args)
