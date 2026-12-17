"""
Cấu trúc mạng lưới thị trường và đa dạng hóa danh mục bằng cây bao trùm nhỏ nhất (MST)
Môn: Cấu trúc dữ liệu và giải thuật (Python) - Nhóm 6

Cài đặt theo đúng tên hàm / tham số / kiểu trả về trong đặc tả phiên bản 2.

QUY ƯỚC CHUNG
1. Đỉnh = chuỗi mã cổ phiếu ("VCB").
2. Cạnh = tuple (u, v, d), u < v (so sánh chuỗi), d là khoảng cách (float).
3. Thứ tự xét cạnh = sắp theo (d, u, v) -> Kruskal và Prim ra CÙNG một cây.
4. Không làm tròn khi tính; chỉ round() khi in / vẽ.
5. Danh sách kề adj: dict[str, list[tuple[str, float]]].
6. Dữ liệu: CSV 'date' + 30 cột mã (giá đã điều chỉnh), ngày 'YYYY-MM-DD', start/end tính cả hai đầu.
"""
from abc import ABC, abstractmethod

import numpy as np
import pandas as pd

Edge = tuple  # (u: str, v: str, d: float)

# Màu cố định theo ngành: mọi hình trong báo cáo dùng chung bảng màu này
SECTOR_COLORS = {
    "Ngân hàng": "#257de0", "Bất động sản": "#f47230", "Tiêu dùng - Bán lẻ": "#00b894",
    "Chứng khoán": "#f2a600", "Dầu khí": "#6a4ce2", "Vật liệu cơ bản": "#666666",
    "Du lịch - Vận tải": "#ee7fac", "Công nghệ": "#008a17",
}


# ----------------------------------------------------------------------
# Dữ liệu thị trường
# ----------------------------------------------------------------------
class MarketData:
    """Đọc giá -> làm sạch -> log return -> tương quan -> khoảng cách."""

    def __init__(self):
        self.prices = None   # DataFrame: index = ngày (str), cột = mã
        self.sectors = {}    # dict[str, str]: {mã: ngành}

    def load(self, path: str) -> None:
        """Đọc CSV (cột 'date' + các mã) vào self.prices, index là ngày, sắp tăng dần."""
        df = pd.read_csv(path, index_col="date")
        df.index = df.index.astype(str)
        self.prices = df.sort_index().astype(float)

    def load_sectors(self, path: str) -> None:
        """Đọc CSV 2 cột (ticker, sector) vào self.sectors."""
        df = pd.read_csv(path)
        self.sectors = dict(zip(df["ticker"], df["sector"]))

    def clean(self, method: str = "drop") -> list:
        """Xử lý ngày thiếu giá, sửa self.prices tại chỗ.

        method: "drop"  = bỏ ngày có mã thiếu giá
                "ffill" = điền giá ngày trước (tối đa 3 ngày liên tiếp)
        -> list[str] các mã bị loại vì thiếu quá nhiều dữ liệu (> 20% số ngày).
        """
        if method not in ("drop", "ffill"):
            raise ValueError("method phải là 'drop' hoặc 'ffill'")
        p = self.prices
        missing_ratio = p.isna().mean()
        removed = sorted(missing_ratio[missing_ratio > 0.20].index)
        p = p.drop(columns=removed)
        if method == "ffill":
            p = p.ffill(limit=3)
        self.prices = p.dropna(axis=0, how="any")
        return removed

    def outliers(self, threshold: float = 0.08) -> list:
        """Tìm log return bất thường (|r| > threshold; biên HOSE là ±7%, nên vượt
        8% thường là giá chưa điều chỉnh cổ tức / tách cổ phiếu).
        -> list[(ngày: str, mã: str, r: float)]."""
        r = self.log_returns()
        out = []
        for date, row in r.iterrows():
            for t, x in row.items():
                if abs(x) > threshold:
                    out.append((date, t, float(x)))
        return out

    def split(self, ratio: float = 0.7) -> tuple:
        """Chia THEO THỜI GIAN (không xáo trộn) thành hai đoạn không giao nhau.
        -> ((start_dựng_cây, end_dựng_cây), (start_kiểm_tra, end_kiểm_tra)).
        Ngày của log return: đoạn dựng cây gồm các return có ngày thuộc đoạn đó."""
        dates = list(self.log_returns().index)
        k = int(len(dates) * ratio)
        if k < 2 or len(dates) - k < 2:
            raise ValueError("Không đủ dữ liệu để chia")
        return (dates[0], dates[k - 1]), (dates[k], dates[-1])

    def log_returns(self, start: str = None, end: str = None):
        """-> DataFrame log return ln(P_t / P_{t-1}), cắt theo [start, end] (cả hai đầu)."""
        r = np.log(self.prices / self.prices.shift(1)).iloc[1:]
        return r.loc[start:end]

    def correlation(self, start: str = None, end: str = None):
        """-> DataFrame tương quan ρ (n x n), tính trên [start, end]."""
        return self.log_returns(start, end).corr()

    def distance_matrix(self, start: str = None, end: str = None):
        """-> DataFrame khoảng cách d = sqrt(2 * (1 - ρ)), n x n, trên [start, end].
        ρ được np.clip(-1, 1) trước khi tính; đường chéo = 0; ma trận đối xứng."""
        rho = np.clip(self.correlation(start, end).to_numpy(), -1.0, 1.0)
        d = np.sqrt(2.0 * (1.0 - rho))
        d = (d + d.T) / 2.0           # triệt sai số làm tròn -> đối xứng tuyệt đối
        np.fill_diagonal(d, 0.0)
        cols = self.prices.columns
        return pd.DataFrame(d, index=cols, columns=cols)


# ----------------------------------------------------------------------
# Đồ thị đầy đủ
# ----------------------------------------------------------------------
class Graph:
    """Đồ thị đầy đủ, vô hướng, có trọng số."""

    def __init__(self, vertices: list):
        self.vertices = list(vertices)                 # list[str]
        self.edges = []                                # list[Edge], mỗi cạnh một lần
        self.adj = {v: [] for v in vertices}           # dict[str, list[(str, float)]]

    def add_edge(self, u: str, v: str, d: float) -> None:
        """Thêm cạnh vào edges (theo quy ước u < v) và vào adj hai chiều."""
        if u == v:
            raise ValueError("Không cho phép khuyên (u == v)")
        if u > v:
            u, v = v, u
        d = float(d)
        self.edges.append((u, v, d))
        self.adj[u].append((v, d))
        self.adj[v].append((u, d))

    @classmethod
    def from_distance(cls, D) -> "Graph":
        """D: DataFrame khoảng cách -> Graph có n(n-1)/2 cạnh (mỗi cặp một lần)."""
        names = list(D.columns)
        g = cls(names)
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                g.add_edge(names[i], names[j], float(D.iloc[i, j]))
        return g


# ----------------------------------------------------------------------
# Cấu trúc phụ trợ: Union-Find và Min-Heap
# ----------------------------------------------------------------------
class UnionFind:
    """Rừng các tập rời nhau: nén đường đi + gộp theo hạng -> gần O(1)."""

    def __init__(self, items: list):
        self.parent = {x: x for x in items}
        self.rank = {x: 0 for x in items}
        self.hops = 0                                  # số bước đi lên khi find (để đo)

    def find(self, x: str) -> str:
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
            self.hops += 1
        while self.parent[x] != root:                  # nén đường đi
            self.parent[x], x = root, self.parent[x]
        return root

    def union(self, a: str, b: str) -> bool:
        """Gộp 2 cụm. True nếu gộp được; False nếu đã cùng cụm (tạo chu trình)."""
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1
        return True


class MinHeap:
    """Min-Heap nhị phân tự cài trên list; so sánh phần tử bằng toán tử < của tuple."""

    def __init__(self):
        self._a = []
        self.compares = 0                              # số phép so sánh (để đo)

    def __len__(self):
        return len(self._a)

    def push(self, item) -> None:
        a = self._a
        a.append(item)
        i = len(a) - 1
        while i > 0:                                   # sift-up
            p = (i - 1) // 2
            self.compares += 1
            if a[i] < a[p]:
                a[i], a[p] = a[p], a[i]
                i = p
            else:
                break

    def pop(self):
        a = self._a
        if not a:
            raise IndexError("pop từ heap rỗng")
        top = a[0]
        last = a.pop()
        if a:
            a[0] = last
            i, n = 0, len(a)
            while True:                                # sift-down
                l, r, m = 2 * i + 1, 2 * i + 2, i
                if l < n:
                    self.compares += 1
                    if a[l] < a[m]:
                        m = l
                if r < n:
                    self.compares += 1
                    if a[r] < a[m]:
                        m = r
                if m == i:
                    break
                a[i], a[m] = a[m], a[i]
                i = m
        return top


# ----------------------------------------------------------------------
# Bộ giải MST
# ----------------------------------------------------------------------
class MSTSolver(ABC):
    def __init__(self):
        self.trace = []  # ghi từng bước: (cạnh, "Lấy" | "Bỏ") để làm bảng Kruskal
        self.stats = {}  # số thao tác đếm được sau mỗi lần solve (để so sánh công bằng)

    @abstractmethod
    def solve(self, g: Graph) -> "Tree":
        """Trả về Tree có n - 1 cạnh. Cả hai thuật toán dùng đúng chữ ký này."""


class KruskalMST(MSTSolver):
    def solve(self, g: Graph) -> "Tree":
        self.trace = []
        uf = UnionFind(g.vertices)
        chosen = []
        examined = 0
        for e in sorted(g.edges, key=lambda e: (e[2], e[0], e[1])):  # (d, u, v)
            u, v, _ = e
            examined += 1
            if uf.union(u, v):
                chosen.append(e)
                self.trace.append((e, "Lấy"))
                if len(chosen) == len(g.vertices) - 1:
                    break
            else:
                self.trace.append((e, "Bỏ"))
        if len(chosen) != len(g.vertices) - 1:
            raise ValueError("Đồ thị không liên thông")
        self.stats = {"edges_examined": examined, "uf_hops": uf.hops}
        return Tree(g.vertices, chosen)


class PrimMST(MSTSolver):
    def solve(self, g: Graph, start: str = None) -> "Tree":
        """start=None -> lấy g.vertices[0]. Dùng Min-Heap tự cài."""
        self.trace = []
        start = g.vertices[0] if start is None else start
        in_tree = {start}
        heap = MinHeap()
        for v, d in g.adj[start]:
            u1, v1 = sorted((start, v))
            heap.push((d, u1, v1))
        chosen = []
        pushes, pops = len(heap), 0
        while heap and len(chosen) < len(g.vertices) - 1:
            d, u, v = heap.pop()
            pops += 1
            if u in in_tree and v in in_tree:
                self.trace.append(((u, v, d), "Bỏ"))
                continue
            new = v if u in in_tree else u
            chosen.append((u, v, d))
            self.trace.append(((u, v, d), "Lấy"))
            in_tree.add(new)
            for w, dw in g.adj[new]:
                if w not in in_tree:
                    a, b = sorted((new, w))
                    heap.push((dw, a, b))
                    pushes += 1
        if len(chosen) != len(g.vertices) - 1:
            raise ValueError("Đồ thị không liên thông")
        self.stats = {"push": pushes, "pop": pops, "heap_compares": heap.compares}
        return Tree(g.vertices, chosen)


class PrimDenseMST(MSTSolver):
    """Prim dạng mảng, O(V^2), không dùng heap. Hợp với đồ thị đầy đủ (E ≈ V^2 / 2):
    mỗi vòng quét mảng key một lần để tìm cạnh ngắn nhất nối cây với đỉnh ngoài cây."""

    def solve(self, g: Graph, start: str = None) -> "Tree":
        self.trace = []
        start = g.vertices[0] if start is None else start
        in_tree = {start}
        key = {v: None for v in g.vertices}            # key[v] = cạnh (d, u, v) tốt nhất nối v với cây
        for w, d in g.adj[start]:
            a, b = sorted((start, w))
            key[w] = (d, a, b)
        chosen, scans = [], 0
        while len(chosen) < len(g.vertices) - 1:
            best = None
            for v in g.vertices:                       # quét mảng: O(V)
                scans += 1
                if v not in in_tree and key[v] is not None and (best is None or key[v] < key[best]):
                    best = v
            if best is None:
                raise ValueError("Đồ thị không liên thông")
            d, a, b = key[best]
            chosen.append((a, b, d))
            self.trace.append(((a, b, d), "Lấy"))
            in_tree.add(best)
            for w, dw in g.adj[best]:                  # cập nhật key của các đỉnh còn lại
                if w not in in_tree:
                    a2, b2 = sorted((best, w))
                    if key[w] is None or (dw, a2, b2) < key[w]:
                        key[w] = (dw, a2, b2)
        self.stats = {"array_scans": scans}
        return Tree(g.vertices, chosen)


# ----------------------------------------------------------------------
# Cây kết quả
# ----------------------------------------------------------------------
class Tree:
    def __init__(self, vertices: list, edges: list):
        self.vertices = list(vertices)       # list[str]
        self.edges = list(edges)             # list[Edge], đúng n - 1 cạnh
        self.adj = {v: [] for v in vertices}
        for u, v, d in edges:
            self.adj[u].append((v, d))
            self.adj[v].append((u, d))

    def total_weight(self) -> float:
        return sum(d for _, _, d in self.edges)

    def degree(self) -> dict:
        """-> {mã: bậc}."""
        return {v: len(self.adj[v]) for v in self.vertices}

    def leaves(self) -> list:
        """-> list[str] các mã có bậc 1, sắp theo tên."""
        deg = self.degree()
        return sorted(v for v in self.vertices if deg[v] == 1)

    def hubs(self, k: int = 1) -> list:
        """-> k mã có bậc cao nhất. Bằng bậc thì xếp theo tên mã."""
        deg = self.degree()
        return sorted(self.vertices, key=lambda v: (-deg[v], v))[:k]

    def dfs(self, start: str) -> tuple:
        """-> (thứ_tự_thăm: list[str], cha: dict[str, str | None]). Cài đặt bằng ngăn xếp.
        LƯU Ý: parent[v] = u được ghi ngay khi đẩy v vào ngăn xếp. Điều này chỉ đúng vì
        đầu vào là CÂY (mỗi đỉnh chỉ có một đường tới gốc). Trên đồ thị có chu trình,
        cha của v phải được ghi khi v được thăm thật sự."""
        order, parent = [], {start: None}
        stack = [start]
        visited = set()
        while stack:
            u = stack.pop()
            if u in visited:
                continue
            visited.add(u)
            order.append(u)
            # đẩy theo thứ tự giảm dần để mã nhỏ hơn được thăm trước
            for v, _ in sorted(self.adj[u], key=lambda x: x[0], reverse=True):
                if v not in visited:
                    parent[v] = u
                    stack.append(v)
        return order, parent

    def clusters(self, k: int) -> list:
        """Cắt k - 1 cạnh dài nhất -> list gồm k list mã (mỗi list là một cụm)."""
        if not 1 <= k <= len(self.vertices):
            raise ValueError("k phải nằm trong [1, n]")
        by_len = sorted(self.edges, key=lambda e: (-e[2], e[0], e[1]))
        cut = {(u, v) for u, v, _ in by_len[:k - 1]}
        kept = Tree(self.vertices, [e for e in self.edges if (e[0], e[1]) not in cut])
        seen, groups = set(), []
        for s in sorted(self.vertices):
            if s in seen:
                continue
            comp, _ = kept.dfs(s)
            seen.update(comp)
            groups.append(sorted(comp))
        return groups

    def draw(self, sectors: dict = None, path: str = None, title: str = None) -> None:
        """sectors: {mã: tên ngành} để tô màu. None = một màu.
        path: nếu có thì lưu ảnh, nếu không thì plt.show()."""
        import matplotlib
        if path:
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import networkx as nx

        G = nx.Graph()
        G.add_nodes_from(self.vertices)
        for u, v, d in self.edges:
            G.add_edge(u, v, weight=d)
        pos = nx.kamada_kawai_layout(G)
        deg = self.degree()
        names = sorted(set(sectors.values())) if sectors else []
        if sectors:
            order = sorted(names, key=lambda s: (-sum(1 for t in self.vertices if sectors.get(t) == s), s))
            col_of = {s: SECTOR_COLORS.get(s, "#9c9c9c") for s in order}   # màu CỐ ĐỊNH theo ngành (mọi hình dùng chung)
            colors = [col_of[sectors[v]] for v in self.vertices]
        else:
            colors = ["#257de0"] * len(self.vertices)
        fig, ax = plt.subplots(figsize=(11, 8), dpi=200)
        nx.draw_networkx_edges(G, pos, ax=ax, edge_color="#9c9c9c", width=1.4)
        nx.draw_networkx_nodes(G, pos, ax=ax, node_color=colors,
                               node_size=[260 + 190 * deg[v] for v in self.vertices],
                               edgecolors="white", linewidths=1.5)
        nx.draw_networkx_labels(G, pos, ax=ax, font_size=7, font_color="white", font_weight="bold")
        if sectors:
            from matplotlib.lines import Line2D
            ax.legend(handles=[Line2D([0], [0], marker="o", color="w", markerfacecolor=col_of[s],
                                      markersize=10, label=s) for s in order],
                      loc="lower right", frameon=False, fontsize=9)
        if title:
            ax.set_title(title, fontsize=12)
        ax.axis("off")
        fig.tight_layout()
        if path:
            fig.savefig(path, facecolor="white")
            plt.close(fig)
        else:
            plt.show()


# ----------------------------------------------------------------------
# Chọn danh mục
# ----------------------------------------------------------------------
class PortfolioSelector:
    def leaf_portfolio(self, tree: Tree, n: int) -> list:
        """n mã lá. Tiêu chí: cạnh nối vào lá dài nhất trước (lá càng 'xa' cây càng ít
        tương quan); bằng nhau thì xếp theo tên mã."""
        leaf_edge = {}
        for u, v, d in tree.edges:
            for x in (u, v):
                if len(tree.adj[x]) == 1:
                    leaf_edge[x] = d
        return sorted(leaf_edge, key=lambda x: (-leaf_edge[x], x))[:n]

    def hub_portfolio(self, tree: Tree, n: int) -> list:
        """n mã bậc cao nhất."""
        return tree.hubs(n)

    def avg_correlation(self, tickers: list, corr) -> float:
        """Trung bình ρ của mọi cặp trong tickers. corr = correlation() trên đoạn KIỂM TRA."""
        vals = [float(corr.loc[a, b]) for i, a in enumerate(tickers) for b in tickers[i + 1:]]
        return float(np.mean(vals))

    def volatility(self, tickers: list, returns) -> float:
        """Độ lệch chuẩn lợi suất danh mục chia đều trọng số (theo ngày).
        returns = log_returns() trên đoạn KIỂM TRA."""
        return float(returns[tickers].mean(axis=1).std(ddof=1))


# ----------------------------------------------------------------------
# KIỂM TRA CHUNG (ví dụ 5 mã trong tài liệu)
# ----------------------------------------------------------------------
EXAMPLE_VERTICES = ["VCB", "BID", "VHM", "HPG", "FPT"]
EXAMPLE_CORR = {
    ("BID", "VCB"): 0.80, ("VCB", "VHM"): 0.50, ("HPG", "VCB"): 0.40,
    ("FPT", "VCB"): 0.30, ("BID", "VHM"): 0.45, ("BID", "HPG"): 0.35,
    ("BID", "FPT"): 0.25, ("HPG", "VHM"): 0.48, ("FPT", "VHM"): 0.20,
    ("FPT", "HPG"): 0.28,
}


def build_example_graph() -> Graph:
    g = Graph(EXAMPLE_VERTICES)
    for (a, b), rho in EXAMPLE_CORR.items():
        u, v = sorted((a, b))
        g.add_edge(u, v, (2 * (1 - rho)) ** 0.5)
    return g


def check_solver(solver: MSTSolver) -> None:
    g = build_example_graph()
    assert len(g.edges) == 10, "đồ thị 5 mã phải có 10 cạnh"
    tree = solver.solve(g)
    assert len(tree.edges) == 4, "cây 5 đỉnh phải có 4 cạnh"
    assert abs(tree.total_weight() - 3.83) < 0.01, "tổng d phải ≈ 3.83"
    assert tree.hubs(1) == ["VCB"]
    assert tree.leaves() == ["BID", "FPT", "HPG"]
    print(type(solver).__name__, "OK")


if __name__ == "__main__":
    check_solver(KruskalMST())
    check_solver(PrimMST())
    check_solver(PrimDenseMST())
