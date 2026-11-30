import unittest
from cluster_search import Term, Cluster, build_clusters, optimize_clusters
from test_seed_recall import FakeProbe

def term(label,kind="tiab"):
    return Term(label,kind,(label,),frozenset({1,2}),1.)

class TestClusterSearch(unittest.TestCase):
    def test_text_mesh_same_concept(self):
        rows=[{"Term":"depression","Score":1,"Consensus ranks":"1, 2"},
              {"Term":"sleep quality","Score":.9,"Consensus ranks":"1, 2"}]
        mesh=[{"Term":"Depression","Major topic":1,"Consensus ranks":"1, 2"},
              {"Term":"Humans","Major topic":0,"Consensus ranks":"1, 2"}]
        groups,mode=build_clusters(rows,mesh,"depression and sleep quality")
        self.assertEqual(len(groups),2)
        self.assertTrue(any({t.kind for t in g.terms}=={"tiab","mh"} for g in groups))
        self.assertFalse(any(t.label=="Humans" for g in groups for t in g.terms))
    def test_single_concept_allowed(self):
        groups=[Cluster("depression",[term("depression"),term("Depression","mh")])]
        p=FakeProbe({'"depression"[tiab]':{"1"},'"Depression"[mh]':{"2"}})
        r=optimize_clusters(groups,{"1","2"},p)
        self.assertEqual(r.status,"complete")
        self.assertEqual(r.found,{"1","2"})
        self.assertIn(" OR ",r.query)
        self.assertNotIn("\nAND\n",r.query)
    def test_and_reduces_hits(self):
        groups=[Cluster("sleep",[term("sleep")]),Cluster("depression",[term("depression")]),
                Cluster("other",[term("other")])]
        a='"sleep"[tiab]'; b='"depression"[tiab]'; c='"other"[tiab]'
        q=f"({a})\nAND\n({b})"
        p=FakeProbe({a:{"1","2"},b:{"1","2"},c:{"1"}},
                    {q:10,f"({a})":500,f"({b})":600})
        r=optimize_clusters(groups,{"1","2"},p)
        self.assertEqual(r.status,"complete")
        self.assertEqual(r.total,10)
        self.assertEqual(r.query,q)
    def test_no_unrelated_or_fallback(self):
        groups=[Cluster("sleep",[term("sleep")]),Cluster("depression",[term("depression")])]
        p=FakeProbe({'"sleep"[tiab]':{"1"},'"depression"[tiab]':{"2"}})
        r=optimize_clusters(groups,{"1","2"},p)
        self.assertEqual(r.status,"exhausted")
        self.assertEqual(len(r.found),1)
        self.assertNotIn(" OR ",r.query)
    def test_budget_retains_verified_best(self):
        groups=[Cluster("sleep",[term("sleep")])]
        p=FakeProbe({'"sleep"[tiab]':{"1","2"}},budget=2)
        r=optimize_clusters(groups,{"1","2"},p)
        self.assertEqual(r.status,"complete")
        self.assertEqual(r.precision_status,"budget")
        self.assertEqual(r.found,{"1","2"})

if __name__=="__main__":
    unittest.main()
