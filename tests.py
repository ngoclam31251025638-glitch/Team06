"""Kiểm thử đơn vị. Chạy:  python tests.py   (hoặc  python -m unittest tests -v)"""
import random
import unittest

import networkx as nx

from mst_vn30 import (Graph, KruskalMST, PrimMST, PrimDenseMST, UnionFind, MinHeap, Tree,
                      build_example_graph, EXAMPLE_VERTICES)

SOLVERS = (KruskalMST, PrimMST, PrimDenseMST)


def random_graph(n, rng, integer_weights=None):
    names = [f"S{i:03d}" for i in range(n)]
    g = Graph(names)
    for i in range(n):
        for j in range(i + 1, n):
            w = rng.randint(1, integer_weights) if integer_weights else rng.random()
            g.add_edge(names[i], names[j], w)
    return g


class TestUnionFind(unittest.TestCase):
    def test_union_find(self):
        uf = UnionFind(list("abcd"))
        self.assertTrue(uf.union("a", "b"))
        self.assertFalse(uf.union("b", "a"))          # đã cùng cụm
        self.assertEqual(uf.find("a"), uf.find("b"))
        self.assertNotEqual(uf.find("a"), uf.find("c"))


class TestMinHeap(unittest.TestCase):
    def test_pop_theo_thu_tu(self):
        rng = random.Random(1)
        xs = [(rng.random(), "a", "b") for _ in range(200)]
        h = MinHeap()
        for x in xs:
            h.push(x)
        self.assertEqual([h.pop() for _ in range(len(xs))], sorted(xs))
        with self.assertRaises(IndexError):
            h.pop()


class TestMST(unittest.TestCase):
    def test_vi_du_5_ma(self):
        for S in SOLVERS:
            t = S().solve(build_example_graph())
            self.assertEqual(len(t.edges), 4)
            self.assertAlmostEqual(t.total_weight(), 3.83, delta=0.01)

    def test_do_thi_khong_lien_thong(self):
        g = Graph(["A", "B", "C", "D"])
        g.add_edge("A", "B", 1.0)
        g.add_edge("C", "D", 1.0)
        for S in SOLVERS:
            with self.assertRaises(ValueError):
                S().solve(g)

    def test_do_thi_1_va_2_dinh(self):
        for S in SOLVERS:
            self.assertEqual(S().solve(Graph(["A"])).edges, [])
            g = Graph(["A", "B"]); g.add_edge("A", "B", 2.5)
            self.assertEqual(S().solve(g).edges, [("A", "B", 2.5)])

    def test_trong_so_nguyen_nhieu_canh_bang_nhau(self):
        """Trọng số nguyên 1..3 -> rất nhiều cạnh bằng nhau; 3 bộ giải vẫn ra CÙNG một cây
        nhờ thứ tự toàn phần (d, u, v) và tổng bằng NetworkX."""
        rng = random.Random(7)
        for _ in range(30):
            g = random_graph(rng.randint(3, 25), rng, integer_weights=3)
            trees = [set(S().solve(g).edges) for S in SOLVERS]
            self.assertEqual(trees[0], trees[1]); self.assertEqual(trees[0], trees[2])
            G = nx.Graph(); [G.add_edge(u, v, weight=d) for u, v, d in g.edges]
            self.assertAlmostEqual(sum(d for *_, d in trees[0]), nx.minimum_spanning_tree(G).size(weight="weight"))

    def test_prim_xuat_phat_tu_moi_dinh(self):
        rng = random.Random(3)
        g = random_graph(30, rng, integer_weights=5)
        ref = set(KruskalMST().solve(g).edges)
        for start in g.vertices:
            self.assertEqual(set(PrimMST().solve(g, start).edges), ref)
            self.assertEqual(set(PrimDenseMST().solve(g, start).edges), ref)

    def test_dfs_tham_du_moi_dinh(self):
        t = KruskalMST().solve(build_example_graph())
        order, parent = t.dfs("VCB")
        self.assertEqual(sorted(order), sorted(EXAMPLE_VERTICES))
        self.assertIsNone(parent["VCB"])
        self.assertEqual(order, ["VCB", "BID", "FPT", "VHM", "HPG"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
