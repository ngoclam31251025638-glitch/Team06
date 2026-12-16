"""Ghi lại trạng thái Union-Find (Kruskal) và Min-Heap (Prim) từng bước trên ví dụ 5 mã -> results/trace_example.json"""
import json
from mst_vn30 import *

g = build_example_graph()
f = lambda x: round(x, 2)

# Kruskal + Union-Find
uf = UnionFind(g.vertices); steps = []; n = 0
for u, v, d in sorted(g.edges, key=lambda e: (e[2], e[0], e[1])):
    ra, rb = uf.find(u), uf.find(v)
    ok = uf.union(u, v)
    groups = {}
    for x in g.vertices: groups.setdefault(uf.find(x), []).append(x)
    steps.append({"edge": f"{u}-{v}", "d": f(d), "root_u": ra, "root_v": rb, "action": "Lấy" if ok else "Bỏ",
                  "parent": {x: uf.parent[x] for x in g.vertices}, "groups": sorted(sorted(s) for s in groups.values())})
    n += ok
    if n == 4: break

# Prim + Min-Heap (xuất phát từ BID)
start = "BID"; in_tree = {start}; heap = MinHeap(); psteps = []
for v, d in g.adj[start]:
    a, b = sorted((start, v)); heap.push((d, a, b))
psteps.append({"event": "Khởi tạo: đẩy các cạnh của BID", "tree": [start], "heap": [[f(d), a, b] for d, a, b in heap._a]})
chosen = 0
while heap and chosen < 4:
    d, u, v = heap.pop()
    if u in in_tree and v in in_tree:
        psteps.append({"event": f"Lấy ra {u}-{v} ({f(d)}): cả hai đầu đã trong cây → Bỏ", "tree": sorted(in_tree), "heap": [[f(x), a, b] for x, a, b in heap._a]}); continue
    new = v if u in in_tree else u
    chosen += 1; in_tree.add(new)
    for w, dw in g.adj[new]:
        if w not in in_tree:
            a, b = sorted((new, w)); heap.push((dw, a, b))
    psteps.append({"event": f"Lấy ra {u}-{v} ({f(d)}) → Lấy, thêm {new}; đẩy các cạnh của {new}", "tree": sorted(in_tree), "heap": [[f(x), a, b] for x, a, b in heap._a]})
json.dump({"kruskal": steps, "prim": psteps}, open("results/trace_example.json", "w"), ensure_ascii=False, indent=1)
for s in steps: print(s["edge"], s["d"], s["action"], s["groups"])
for s in psteps: print(s["event"], s["tree"], len(s["heap"]))
