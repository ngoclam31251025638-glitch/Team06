"""Chạy toàn bộ thực nghiệm MT1-MT3 trên VN30, lưu kết quả vào results/ và figures/.
Chạy:  python run_experiment.py
"""
import json, random, statistics, time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
from mst_vn30 import *

SEED = 42
random.seed(SEED); np.random.seed(SEED)
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#9c9c9c", "axes.labelcolor": "#333", "xtick.color": "#333", "ytick.color": "#333"})
BLUE, ORANGE, GREY = "#257de0", "#f47230", "#9c9c9c"
R = {}

md = MarketData(); md.load("data/prices_vn30.csv"); md.load_sectors("data/sectors.csv")
R["removed"] = md.clean("drop")
R["outliers"] = md.outliers(0.08)
R["outliers_7pct"] = len(md.outliers(0.07))
R["n_prices"] = len(md.prices); R["n_returns"] = len(md.log_returns())
R["period"] = [md.prices.index[0], md.prices.index[-1]]
build, test = md.split(0.7)
R["build"], R["test"] = build, test
R["n_build"] = len(md.log_returns(*build)); R["n_test"] = len(md.log_returns(*test))

# ---------- Ví dụ 5 mã + bảng Kruskal ----------
ex = build_example_graph(); ks = KruskalMST(); ext = ks.solve(ex)
R["example_trace"] = [[e[0], e[1], round(e[2], 2), a] for e, a in ks.trace]
R["example_total"] = ext.total_weight()
ps = PrimMST(); ps.solve(ex)
R["example_prim_trace"] = [[e[0], e[1], round(e[2], 2), a] for e, a in ps.trace]
ex_sec = {"VCB": "Ngân hàng", "BID": "Ngân hàng", "VHM": "Bất động sản", "HPG": "Vật liệu cơ bản", "FPT": "Công nghệ"}
G = nx.Graph(); G.add_nodes_from(ext.vertices); [G.add_edge(u, v, weight=d) for u, v, d in ext.edges]
pos = {"BID": (0, 0), "VCB": (1, 0), "VHM": (2, 0), "HPG": (3, 0), "FPT": (1, -1)}
col = {"Ngân hàng": BLUE, "Bất động sản": ORANGE, "Vật liệu cơ bản": "#666", "Công nghệ": "#008a17"}
fig, ax = plt.subplots(figsize=(7.5, 3.2), dpi=200)
nx.draw_networkx_edges(G, pos, ax=ax, edge_color=GREY, width=2)
nx.draw_networkx_nodes(G, pos, ax=ax, node_color=[col[ex_sec[v]] for v in G], node_size=[1400 if v == "VCB" else (1000 if v == "VHM" else 700) for v in G], edgecolors="white", linewidths=2)
nx.draw_networkx_labels(G, pos, ax=ax, font_color="white", font_size=9, font_weight="bold")
nx.draw_networkx_edge_labels(G, pos, ax=ax, edge_labels={(u, v): f"{d:.2f}" for u, v, d in ext.edges}, font_size=9, label_pos=0.5, bbox=dict(fc="white", ec="none", pad=1))
from matplotlib.lines import Line2D
ax.legend(handles=[Line2D([0], [0], marker="o", color="w", markerfacecolor=c, markersize=9, label=s) for s, c in col.items()], loc="lower right", frameon=False, fontsize=8)
ax.set_xlim(-0.5, 3.5); ax.set_ylim(-1.5, 0.5); ax.axis("off"); fig.tight_layout()
fig.savefig("figures/fig_example_tree.png", facecolor="white"); plt.close(fig)

# ---------- Đồ thị đầy đủ VN30 (toàn kỳ) ----------
D = md.distance_matrix(); g = Graph.from_distance(D); corr = md.correlation()
R["n_edges"] = len(g.edges)
kt = KruskalMST().solve(g); pt = PrimMST().solve(g)
R["full_tree_edges"] = [[u, v, round(d, 4)] for u, v, d in sorted(kt.edges, key=lambda e: (e[2], e[0], e[1]))]
R["full_total"] = kt.total_weight()
R["full_hubs"] = [(h, kt.degree()[h]) for h in kt.hubs(5)]
R["full_leaves"] = kt.leaves()
R["full_degree_dist"] = {str(k): v for k, v in sorted({d: list(kt.degree().values()).count(d) for d in set(kt.degree().values())}.items())}
R["dfs_from_hub"] = kt.dfs(kt.hubs(1)[0])[0]
R["rho_mean_all"] = float(np.mean([corr.iloc[i, j] for i in range(30) for j in range(i + 1, 30)]))
R["rho_range"] = [float(min(corr.values[np.triu_indices(30, 1)])), float(max(corr.values[np.triu_indices(30, 1)]))]
kt.draw(md.sectors, "figures/fig_mst_vn30.png")

# Heatmap tương quan sắp theo ngành
order = sorted(md.prices.columns, key=lambda t: (md.sectors[t], t))
fig, ax = plt.subplots(figsize=(8, 6.8), dpi=200)
im = ax.imshow(corr.loc[order, order].values, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(30)); ax.set_yticks(range(30)); ax.set_xticklabels(order, rotation=90, fontsize=7); ax.set_yticklabels(order, fontsize=7)
ax.spines[:].set_visible(False); fig.colorbar(im, ax=ax, shrink=0.8, label="Hệ số tương quan ρ")
fig.tight_layout(); fig.savefig("figures/fig_heatmap.png", facecolor="white"); plt.close(fig)

# ---------- MT1 ----------
mt1 = {"same_tree_real": set(kt.edges) == set(pt.edges), "total_diff_real": abs(kt.total_weight() - pt.total_weight())}
Gx = nx.Graph(); [Gx.add_edge(u, v, weight=d) for u, v, d in g.edges]
mt1["networkx_diff_real"] = abs(nx.minimum_spanning_tree(Gx).size(weight="weight") - kt.total_weight())
for name in ("Kruskal", "Prim"):
    pass
def bench(n, reps):
    pts = np.random.rand(n, 8)
    names = [f"S{i:04d}" for i in range(n)]
    gg = Graph(names)
    dm = np.linalg.norm(pts[:, None] - pts[None], axis=2)
    for i in range(n):
        for j in range(i + 1, n):
            gg.add_edge(names[i], names[j], float(dm[i, j]))
    tk, tp = [], []
    for _ in range(reps):
        t = time.perf_counter(); a = KruskalMST().solve(gg); tk.append(time.perf_counter() - t)
        t = time.perf_counter(); b = PrimMST().solve(gg); tp.append(time.perf_counter() - t)
    same = set(a.edges) == set(b.edges)
    return len(gg.edges), statistics.median(tk) * 1000, statistics.median(tp) * 1000, same
rows = []
t_k, t_p = [], []
for _ in range(30):
    t = time.perf_counter(); KruskalMST().solve(g); t_k.append(time.perf_counter() - t)
    t = time.perf_counter(); PrimMST().solve(g); t_p.append(time.perf_counter() - t)
rows.append((30, 435, statistics.median(t_k) * 1000, statistics.median(t_p) * 1000, True))
for n, reps in [(50, 15), (100, 9), (200, 5), (400, 3), (800, 3)]:
    e, a, b, s = bench(n, reps); rows.append((n, e, a, b, s)); print("bench", n, e, round(a, 1), round(b, 1), s, flush=True)
mt1["bench"] = rows
R["mt1"] = mt1
fig, ax = plt.subplots(figsize=(7, 4), dpi=200)
ns = [r[1] for r in rows]
ax.plot(ns, [r[2] for r in rows], "-o", color=BLUE, lw=2, ms=6, label="Kruskal (sắp xếp + Union-Find)")
ax.plot(ns, [r[3] for r in rows], "-s", color=ORANGE, lw=2, ms=6, label="Prim (Min-Heap)")
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("Số cạnh E (log)"); ax.set_ylabel("Thời gian chạy trung vị (ms, log)")
ax.grid(alpha=.25); ax.legend(frameon=False); fig.tight_layout(); fig.savefig("figures/fig_runtime.png", facecolor="white"); plt.close(fig)

# ---------- MT2 ----------
sec = md.sectors
def purity(clusters, labels):
    tot = 0; per = []
    for c in clusters:
        cnt = {}
        for t in c: cnt[labels[t]] = cnt.get(labels[t], 0) + 1
        top, m = max(cnt.items(), key=lambda x: (x[1], x[0])); tot += m; per.append((c, top, m / len(c)))
    return tot / sum(len(c) for c in clusters), per
def edge_same(tree, labels): return sum(labels[u] == labels[v] for u, v, _ in tree.edges) / len(tree.edges)
verts = list(md.prices.columns); labs = [sec[t] for t in verts]
def perm_p(stat_fn, B=5000):
    obs = stat_fn(sec); cnt = 0; null = []
    for _ in range(B):
        sh = labs[:]; random.shuffle(sh); L = dict(zip(verts, sh)); s = stat_fn(L); null.append(s); cnt += s >= obs
    return obs, float(np.mean(null)), (cnt + 1) / (B + 1)
mt2 = {}
o, m, p = perm_p(lambda L: edge_same(kt, L)); mt2["edge"] = [o, m, p]
mt2["k"] = {}
for k in (5, 8, 10):
    cl = kt.clusters(k); o, m, p = perm_p(lambda L: purity(cl, L)[0]); pu, per = purity(cl, sec)
    mt2["k"][k] = {"purity": o, "null": m, "p": p, "sizes": sorted([len(c) for c in cl], reverse=True), "n_ge2": sum(len(c) >= 2 for c in cl)}
cl8 = kt.clusters(8); _, per8 = purity(cl8, sec)
mt2["k8_detail"] = [[c, top, share] for c, top, share in sorted(per8, key=lambda x: -len(x[0]))]
# cây dựng trên đoạn dựng cây - độ ổn định
gb = Graph.from_distance(md.distance_matrix(*build)); tb = KruskalMST().solve(gb)
mt2["build_edge_same"] = edge_same(tb, sec); mt2["build_hubs"] = [(h, tb.degree()[h]) for h in tb.hubs(5)]
mt2["overlap_edges_full_vs_build"] = len({(u, v) for u, v, _ in kt.edges} & {(u, v) for u, v, _ in tb.edges})
R["mt2"] = mt2
tb.draw(md.sectors, "figures/fig_mst_build.png")

# ---------- MT3 ----------
sel = PortfolioSelector()
def mt3_run(ratio, n):
    b, t = md.split(ratio)
    tree = KruskalMST().solve(Graph.from_distance(md.distance_matrix(*b)))
    c_t, r_t = md.correlation(*t), md.log_returns(*t)
    L, H = sel.leaf_portfolio(tree, n), sel.hub_portfolio(tree, n)
    out = {"leaf": L, "hub": H, "leaf_corr": sel.avg_correlation(L, c_t), "hub_corr": sel.avg_correlation(H, c_t),
           "leaf_vol": sel.volatility(L, r_t), "hub_vol": sel.volatility(H, r_t), "n_test": len(r_t)}
    return out, tree, c_t, r_t
main, tree_b, c_t, r_t = mt3_run(0.7, 5)
# nền ngẫu nhiên: 3000 danh mục 5 mã
rc, rv = [], []
for _ in range(3000):
    s = random.sample(verts, 5); rc.append(sel.avg_correlation(s, c_t)); rv.append(sel.volatility(s, r_t))
main["rand_corr_mean"], main["rand_vol_mean"] = float(np.mean(rc)), float(np.mean(rv))
for key, arr in (("corr", rc), ("vol", rv)):
    main[f"leaf_{key}_pct"] = float(np.mean(np.array(arr) <= main[f"leaf_{key}"]))
    main[f"hub_{key}_pct"] = float(np.mean(np.array(arr) <= main[f"hub_{key}"]))
main["leaf_sectors"] = [sec[t] for t in main["leaf"]]; main["hub_sectors"] = [sec[t] for t in main["hub"]]
R["mt3_main"] = main
sweep = []
for ratio in (0.6, 0.7, 0.8):
    for n in (3, 5, 8):
        o, *_ = mt3_run(ratio, n); sweep.append([ratio, n, o["n_test"], o["leaf_corr"], o["hub_corr"], o["leaf_vol"], o["hub_vol"]])
R["mt3_sweep"] = sweep
R["mt3_leaf_win"] = {"corr": sum(r[3] < r[4] for r in sweep), "vol": sum(r[5] < r[6] for r in sweep), "total": len(sweep)}
# Hình MT3
fig, axs = plt.subplots(1, 2, figsize=(9, 3.6), dpi=200)
for ax, arr, key, lab in ((axs[0], rc, "corr", "Tương quan trung bình ρ"), (axs[1], [v * np.sqrt(252) * 100 for v in rv], "vol", "Độ biến động danh mục (%/năm)")):
    ax.hist(arr, bins=40, color="#d0d0d0", edgecolor="white")
    sc = (lambda x: x * np.sqrt(252) * 100) if key == "vol" else (lambda x: x)
    ax.axvline(sc(main["leaf_" + key]), color=BLUE, lw=2.2, label="Danh mục lá")
    ax.axvline(sc(main["hub_" + key]), color=ORANGE, lw=2.2, label="Danh mục hub")
    ax.set_xlabel(lab); ax.set_ylabel("Số danh mục ngẫu nhiên"); ax.legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig("figures/fig_mt3.png", facecolor="white"); plt.close(fig)

json.dump(R, open("results/results.json", "w"), ensure_ascii=False, indent=1, default=float)
print(json.dumps({k: R[k] for k in ("n_prices", "n_returns", "period", "build", "test", "n_build", "n_test", "outliers", "full_total", "full_hubs", "full_degree_dist", "mt1", "mt2", "mt3_main", "mt3_sweep", "mt3_leaf_win")}, ensure_ascii=False, default=float, indent=1))
