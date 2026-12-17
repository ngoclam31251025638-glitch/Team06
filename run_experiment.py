"""Chạy toàn bộ thực nghiệm MT1-MT3 trên VN30, lưu kết quả vào results/ và figures/.
Chạy:  python run_experiment.py
"""
import functools, heapq, json, platform, random, statistics, sys, time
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
col = {k: SECTOR_COLORS[k] for k in ("Ngân hàng", "Bất động sản", "Vật liệu cơ bản", "Công nghệ")}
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
def prim_heapq(g, start=None):
    """Prim dùng heapq (heap cài bằng C) - chỉ để ĐỐI CHỨNG thời gian, không phải bài nộp chính."""
    start = g.vertices[0] if start is None else start
    in_tree, h, chosen = {start}, [], []
    for v, d in g.adj[start]:
        a, b = sorted((start, v)); heapq.heappush(h, (d, a, b))
    while h and len(chosen) < len(g.vertices) - 1:
        d, u, v = heapq.heappop(h)
        if u in in_tree and v in in_tree:
            continue
        new = v if u in in_tree else u
        chosen.append((u, v, d)); in_tree.add(new)
        for w, dw in g.adj[new]:
            if w not in in_tree:
                a, b = sorted((new, w)); heapq.heappush(h, (dw, a, b))
    return chosen

def sort_compares(edges):
    """Đếm số phép so sánh của sorted() (Timsort) khi sắp theo (d, u, v)."""
    cnt = [0]
    def cmp(x, y):
        cnt[0] += 1
        kx, ky = (x[2], x[0], x[1]), (y[2], y[0], y[1])
        return -1 if kx < ky else (1 if kx > ky else 0)
    sorted(edges, key=functools.cmp_to_key(cmp))
    return cnt[0]

def med_time(fn, reps):
    ts = []
    for _ in range(reps):
        t = time.perf_counter(); fn(); ts.append(time.perf_counter() - t)
    return statistics.median(ts) * 1000

def bench_row(gg, n, reps):
    k, p, ph, pd_ = (med_time(lambda: KruskalMST().solve(gg), reps), med_time(lambda: PrimMST().solve(gg), reps),
                     med_time(lambda: prim_heapq(gg), reps), med_time(lambda: PrimDenseMST().solve(gg), reps))
    a, b, c = KruskalMST(), PrimMST(), PrimDenseMST()
    ta, tb, tc = a.solve(gg), b.solve(gg), c.solve(gg)
    same = set(ta.edges) == set(tb.edges) == set(tc.edges) == set(prim_heapq(gg))
    ops = {"k_sort_cmp": sort_compares(gg.edges), "k_examined": a.stats["edges_examined"], "k_hops": a.stats["uf_hops"],
           "p_push": b.stats["push"], "p_pop": b.stats["pop"], "p_cmp": b.stats["heap_compares"], "d_scans": c.stats["array_scans"]}
    return [n, len(gg.edges), k, p, same, ph, pd_, ops]

def bench(n, reps):
    pts = np.random.rand(n, 8)
    names = [f"S{i:04d}" for i in range(n)]
    gg = Graph(names)
    dm = np.linalg.norm(pts[:, None] - pts[None], axis=2)
    for i in range(n):
        for j in range(i + 1, n):
            gg.add_edge(names[i], names[j], float(dm[i, j]))
    return bench_row(gg, n, reps)
rows = [bench_row(g, 30, 30)]
print("bench", rows[0][:7], flush=True)
for n, reps in [(50, 15), (100, 9), (200, 5), (400, 3), (800, 3)]:
    r_ = bench(n, reps); rows.append(r_); print("bench", r_[:7], flush=True)
mt1["bench"] = rows
# Phép thử có NHIỀU cạnh bằng nhau: trọng số nguyên 1..3
rng2 = random.Random(2026)
tie_ok = nx_ok = True; tied = []
for _ in range(200):
    n_ = rng2.randint(3, 40); nm = [f"S{i:03d}" for i in range(n_)]; gt = Graph(nm)
    for i in range(n_):
        for j in range(i + 1, n_): gt.add_edge(nm[i], nm[j], rng2.randint(1, 3))
    ts = [set(S().solve(gt).edges) for S in (KruskalMST, PrimMST, PrimDenseMST)]
    tie_ok &= ts[0] == ts[1] == ts[2]
    Gt = nx.Graph(); [Gt.add_edge(u, v, weight=d) for u, v, d in gt.edges]
    nx_ok &= abs(nx.minimum_spanning_tree(Gt).size(weight="weight") - sum(d for *_, d in ts[0])) < 1e-9
    from collections import Counter
    cw = Counter(d for *_, d in gt.edges); tied.append(sum(c for c in cw.values() if c > 1) / len(gt.edges))
mt1["tie_test"] = {"graphs": 200, "same_tree": bool(tie_ok), "networkx_total_ok": bool(nx_ok), "tied_edge_share": float(np.mean(tied))}
# Thực tế: trên đồ thị VN30 thật có cạnh nào trùng khoảng cách không?
mt1["real_ties"] = len(g.edges) - len({d for *_, d in g.edges})
mt1["same_tree_dense_real"] = set(PrimDenseMST().solve(g).edges) == set(kt.edges)
mt1["prim_from_all_starts_same"] = all(set(PrimMST().solve(g, v).edges) == set(kt.edges) for v in g.vertices)
R["mt1"] = mt1
R["env"] = {"python": sys.version.split()[0], "platform": platform.platform(), "numpy": np.__version__, "networkx": nx.__version__,
            "reps_median": "30 lần (VN30), 15/9/5/3/3 lần (50..800 đỉnh)", "seed": SEED}
fig, ax = plt.subplots(figsize=(7, 4), dpi=200)
ns = [r[1] for r in rows]
ax.plot(ns, [r[2] for r in rows], "-o", color=BLUE, lw=2, ms=6, label="Kruskal (sorted + Union-Find)")
ax.plot(ns, [r[3] for r in rows], "-s", color=ORANGE, lw=2, ms=6, label="Prim, MinHeap tự cài")
ax.plot(ns, [r[5] for r in rows], "-^", color="#008a17", lw=2, ms=6, label="Prim, heapq (đối chứng)")
ax.plot(ns, [r[6] for r in rows], "-d", color="#7a4fc9", lw=2, ms=6, label="Prim mảng O(V²)")
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("Số cạnh E (log)"); ax.set_ylabel("Thời gian chạy trung vị (ms, log)")
ax.grid(alpha=.25); ax.legend(frameon=False, fontsize=8); fig.tight_layout(); fig.savefig("figures/fig_runtime.png", facecolor="white"); plt.close(fig)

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
# ======================================================================
# BỔ SUNG SAU NHẬN XÉT (dùng bộ sinh số ngẫu nhiên riêng rng2 để KHÔNG đổi các số đã có ở trên)
# ======================================================================
from math import comb
rng2 = random.Random(2027)
ext = {}
# --- (a) 4 phiên return vượt 7%: có phải giảm sàn?
lr = md.log_returns()
big = [[d, t, float(lr.loc[d, t])] for d in lr.index for t in lr.columns if abs(lr.loc[d, t]) > 0.07]
ext["big_returns"] = big; ext["floor_logret"] = float(np.log(0.93))

# --- (b) Độ nhạy theo cách phân ngành
fine = {}
for t in verts:
    if sec[t] == "Ngân hàng": fine[t] = "Ngân hàng"
    elif t in ("SSI", "TCX"): fine[t] = "Dịch vụ tài chính"
    elif sec[t] == "Bất động sản": fine[t] = "Bất động sản"
    elif t in ("MCH", "MSN", "SAB", "VNM"): fine[t] = "Thực phẩm và đồ uống"
    elif t == "MWG": fine[t] = "Bán lẻ"
    elif t in ("VJC", "VPL"): fine[t] = "Du lịch và giải trí"
    elif t == "FPT": fine[t] = "Công nghệ thông tin"
    elif t == "HPG": fine[t] = "Tài nguyên cơ bản"
    elif t == "GVR": fine[t] = "Hóa chất"
    elif t == "BSR": fine[t] = "Năng lượng"
    elif t == "GAS": fine[t] = "Dịch vụ hạ tầng"
fin = {t: ("Tài chính" if sec[t] in ("Ngân hàng", "Chứng khoán") else sec[t]) for t in verts}
def edge_test(tree, L, B=5000):
    labs_ = [L[t] for t in verts]; obs = edge_same(tree, L); cnt = 0; null = []
    for _ in range(B):
        sh = labs_[:]; rng2.shuffle(sh); v = edge_same(tree, dict(zip(verts, sh))); null.append(v); cnt += v >= obs
    sizes = {}
    for t in verts: sizes[L[t]] = sizes.get(L[t], 0) + 1
    exp = sum(comb(c, 2) for c in sizes.values()) / comb(30, 2)
    return {"groups": len(sizes), "same": obs, "n_same": round(obs * 29), "perm_mean": float(np.mean(null)), "analytic_expect": exp, "p": (cnt + 1) / (B + 1)}
ext["sens"] = {"Gộp 8 nhóm (bản chính)": edge_test(kt, sec), "Tài chính gộp (7 nhóm)": edge_test(kt, fin), "StockBiz chi tiết (11 nhóm)": edge_test(kt, fine)}

# --- (c) ARI / NMI cho cắt k - 1 cạnh dài nhất (= single linkage)
def ari_nmi(clusters, L):
    lab = {t: i for i, c in enumerate(clusters) for t in c}
    a = [lab[t] for t in verts]; b = [L[t] for t in verts]
    ct = {}
    for x, y in zip(a, b): ct[(x, y)] = ct.get((x, y), 0) + 1
    ra, rb = {}, {}
    for (x, y), c in ct.items(): ra[x] = ra.get(x, 0) + c; rb[y] = rb.get(y, 0) + c
    n = len(a); sij = sum(comb(c, 2) for c in ct.values()); sa = sum(comb(c, 2) for c in ra.values()); sb = sum(comb(c, 2) for c in rb.values())
    exp = sa * sb / comb(n, 2); mx = (sa + sb) / 2
    ari = (sij - exp) / (mx - exp) if mx != exp else 0.0
    H = lambda d: -sum(c / n * np.log(c / n) for c in d.values())
    mi = sum(c / n * np.log(c * n / (ra[x] * rb[y])) for (x, y), c in ct.items())
    nmi = mi / ((H(ra) + H(rb)) / 2) if H(ra) + H(rb) > 0 else 0.0
    return float(ari), float(nmi)
ext["cluster_ari"] = {}
for k in (5, 8, 10):
    cl = kt.clusters(k); ari, nmi = ari_nmi(cl, sec); aris = []; nmis = []
    labs_ = [sec[t] for t in verts]
    for _ in range(2000):
        sh = labs_[:]; rng2.shuffle(sh); a_, n_ = ari_nmi(cl, dict(zip(verts, sh))); aris.append(a_); nmis.append(n_)
    ext["cluster_ari"][str(k)] = {"ari": ari, "nmi": nmi, "ari_null": float(np.mean(aris)), "nmi_null": float(np.mean(nmis)),
                                  "ari_p": (sum(x >= ari for x in aris) + 1) / 2001, "nmi_p": (sum(x >= nmi for x in nmis) + 1) / 2001}

# --- (d) Độ ổn định: hai cửa sổ KHÔNG giao nhau (nửa đầu / nửa sau của 63 return)
dates = list(lr.index); half = len(dates) // 2
w1 = (dates[0], dates[half - 1]); w2 = (dates[half], dates[-1])
# md.distance_matrix nhận ngày của PRICES; return ngày d tính từ giá ngày d-1 => dùng ngày return làm biên là hợp lệ
t1 = KruskalMST().solve(Graph.from_distance(md.distance_matrix(*w1))); t2 = KruskalMST().solve(Graph.from_distance(md.distance_matrix(*w2)))
e1 = {(u, v) for u, v, _ in t1.edges}; e2 = {(u, v) for u, v, _ in t2.edges}
ext["stability"] = {"w1": list(w1), "w2": list(w2), "n1": len(md.log_returns(*w1)), "n2": len(md.log_returns(*w2)),
                    "shared": len(e1 & e2), "jaccard": len(e1 & e2) / len(e1 | e2), "random_expect": 29 * 29 / 435,
                    "sector_edge_w1": edge_same(t1, sec), "sector_edge_w2": edge_same(t2, sec)}
# phép thử hoán vị: hai cây ngẫu nhiên có bao nhiêu cạnh chung?
allp = [(a, b) for i, a in enumerate(sorted(verts)) for b in sorted(verts)[i + 1:]]
def rand_tree(): 
    gr = Graph(sorted(verts))
    for a, b in allp: gr.add_edge(a, b, rng2.random())
    return {(u, v) for u, v, _ in KruskalMST().solve(gr).edges}
base = rng2.sample(sorted(e1), len(e1)); rt = [len(e1 & rand_tree()) for _ in range(500)]
ext["stability"]["random_tree_shared_mean"] = float(np.mean(rt)); ext["stability"]["random_tree_shared_max"] = int(max(rt))

# --- (e) Trung tâm: bậc / betweenness / closeness trên cây toàn kỳ
Gt_ = nx.Graph(); [Gt_.add_edge(u, v, weight=d) for u, v, d in kt.edges]
bet = nx.betweenness_centrality(Gt_); clo = nx.closeness_centrality(Gt_)
top = lambda dct, k=5: [[t, round(float(v), 3)] for t, v in sorted(dct.items(), key=lambda x: (-x[1], x[0]))[:k]]
deg_ = kt.degree()
ext["centrality"] = {"degree": [[t, deg_[t]] for t in kt.hubs(5)], "degree4": sorted(t for t in verts if deg_[t] == 4),
                     "betweenness": top(bet), "closeness": top(clo)}

# --- (f) Loại nhân tố thị trường (xấp xỉ: trung bình 30 mã, vì không có VN-Index)
mkt = lr.mean(axis=1).values; resid = {}
for t in verts:
    y = lr[t].values; X = np.column_stack([np.ones(len(mkt)), mkt]); beta = np.linalg.lstsq(X, y, rcond=None)[0]; resid[t] = y - X @ beta
import pandas as pd
rdf = pd.DataFrame(resid, index=lr.index)[list(md.prices.columns)]
rc_ = np.clip(rdf.corr().values, -1, 1); Dm = np.sqrt(2 * (1 - rc_)); Dm = (Dm + Dm.T) / 2; np.fill_diagonal(Dm, 0)
Dr = pd.DataFrame(Dm, index=rdf.columns, columns=rdf.columns); tr = KruskalMST().solve(Graph.from_distance(Dr))
er = {(u, v) for u, v, _ in tr.edges}; ef = {(u, v) for u, v, _ in kt.edges}
ext["market_factor"] = {"shared_with_full": len(er & ef), "sector_edge": edge_same(tr, sec), "hubs": [(h, tr.degree()[h]) for h in tr.hubs(5)],
                        "edge_test": edge_test(tr, sec, 2000)}

# --- (g) MT3: đối chứng KHÔNG dùng cây (tương quan thấp nhất trên đoạn dựng) + toàn bộ 30 mã chia đều
def mincorr_portfolios(cb, n):
    avg = {t: float(np.mean([cb.loc[t, u] for u in verts if u != t])) for t in verts}
    simple = sorted(verts, key=lambda t: (avg[t], t))[:n]
    greedy = [min(verts, key=lambda t: (avg[t], t))]
    while len(greedy) < n:
        cand = [t for t in verts if t not in greedy]
        greedy.append(min(cand, key=lambda t: (np.mean([cb.loc[t, u] for u in greedy]), t)))
    return simple, greedy
ctrl = []
for ratio in (0.6, 0.7, 0.8):
    for n in (3, 5, 8):
        b_, t_ = md.split(ratio); cb = md.correlation(*b_); ct_, rt_ = md.correlation(*t_), md.log_returns(*t_)
        tr_ = KruskalMST().solve(Graph.from_distance(md.distance_matrix(*b_))); L = sel.leaf_portfolio(tr_, n)
        sim, gre = mincorr_portfolios(cb, n)
        ctrl.append({"ratio": ratio, "n": n, "leaf_corr": sel.avg_correlation(L, ct_), "leaf_vol": sel.volatility(L, rt_),
                     "min_corr": sel.avg_correlation(sim, ct_), "min_vol": sel.volatility(sim, rt_),
                     "greedy_corr": sel.avg_correlation(gre, ct_), "greedy_vol": sel.volatility(gre, rt_),
                     "leaf": L, "greedy": gre, "simple": sim})
all30_vol = sel.volatility(verts, r_t); all30_corr = float(np.mean(c_t.values[np.triu_indices(30, 1)]))
ext["mt3_ctrl"] = {"rows": ctrl, "all30_vol": all30_vol, "all30_corr": all30_corr,
                   "main": next(r for r in ctrl if r["ratio"] == 0.7 and r["n"] == 5),
                   "leaf_beats_simple": sum(r["leaf_corr"] < r["min_corr"] for r in ctrl),
                   "leaf_beats_greedy": sum(r["leaf_corr"] < r["greedy_corr"] for r in ctrl),
                   "overlap_leaf_greedy_main": len(set(next(r for r in ctrl if r["ratio"] == 0.7 and r["n"] == 5)["leaf"]) & set(next(r for r in ctrl if r["ratio"] == 0.7 and r["n"] == 5)["greedy"])),
                   "se_rel_vol": 1 / np.sqrt(2 * (len(r_t) - 1))}
R["ext"] = ext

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
