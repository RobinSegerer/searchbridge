import unittest
from comprehensive_search import draft_strategy, diagnose, Draft
from seed_recall import query_for
from test_seed_recall import FakeProbe

class TestComprehensiveSearch(unittest.TestCase):
    def test_ranked_harvest_and_mesh_retained(self):
        rows=[{"Term":"sleep quality","Score":1,"Documents":2},
              {"Term":"depression","Score":.9,"Documents":2},
              {"Term":"depressive symptoms","Score":.8,"Documents":1},
              {"Term":"test","Score":100,"Documents":20}]
        mesh=[{"Term":"Depression","Documents":2,"Major topic":1},
              {"Term":"Humans","Documents":20,"Major topic":0}]
        d=draft_strategy(rows,mesh,"beliebige deutschsprachige Frage")
        q=query_for(d.blocks)
        self.assertIn('"Depression"[mh]',q)
        self.assertIn('"depression"[tiab]',q)
        self.assertIn('"sleep quality"[tiab]',q)
        self.assertIn("\nAND\n",q)
        self.assertNotIn('"test"[tiab]',q)
        self.assertNotIn("Humans",q)
    def test_no_second_question_filter(self):
        rows=[{"Term":x,"Documents":3,"Score":1} for x in ["general knowledge","crystallized intelligence","Flynn effect","cohort differences","IQ test scores"]]
        mesh=[{"Term":"Intelligence","Documents":3,"Major topic":2},
              {"Term":"Intelligence Tests","Documents":2,"Major topic":1}]
        d=draft_strategy(rows,mesh,"Hat das Allgemeinwissen über die letzten Jahrzehnte abgenommen?")
        other=draft_strategy(rows,mesh,"Unrelated foreign-language wording")
        self.assertEqual(d.blocks,other.blocks)
        self.assertEqual(d.supplementary,other.supplementary)
        self.assertTrue(any(c.endswith("[mh]") for b in d.blocks for c in b))
        for row in rows+mesh:
            self.assertTrue(any(r["Term"]==row["Term"] and r["Clause"] for r in d.terms))
    def test_comprehensive_mixed_blocks_from_ranked_terms(self):
        rows=[{"Term":x,"Documents":5,"Score":1} for x in [
            "general knowledge","Flynn effect","crystallized intelligence",
            "reverse Flynn effect","factual knowledge","secular trends","cohort differences"]]
        mesh=[{"Term":x,"Documents":5,"Major topic":3} for x in ["Intelligence","Intelligence Tests"]]
        class Encoder:
            def embed(self,labels,batch_size=32):
                for label in labels:
                    if label in {"Flynn effect","reverse Flynn effect","secular trends","cohort differences"}:
                        yield (0.,1.)
                    else:
                        yield (1.,0.)
        d=draft_strategy(rows,mesh,"Hat das Allgemeinwissen abgenommen?",Encoder())
        q=query_for(d.blocks)
        self.assertEqual(len(d.blocks),2)
        for r in rows:
            self.assertIn('"'+r["Term"]+'"[tiab]',q)
        for r in mesh:
            self.assertIn('"'+r["Term"]+'"[mh]',q)
        self.assertEqual(len(d.supplementary),0)
    def test_diagnose_keeps_all_terms_even_when_not_unique(self):
        d=Draft([["a","b","m"],["c"]],["topic","context"],[],"test")
        p=FakeProbe({"a":{"1"},"b":{"2"},"m":{"2"},"c":{"1","2"}})
        r=diagnose(d,{"1","2"},p)
        self.assertEqual(r.query,"(a OR b OR m)\nAND\n(c)")
        self.assertEqual(r.found,{"1","2"})
        self.assertEqual(r.terms[0]["Status"],"Necessary for retrieved seeds")
        self.assertEqual(r.terms[0]["Lost PMIDs"],"1")
        self.assertEqual(r.terms[1]["Status"],"No unique seed contribution")
        self.assertEqual(r.terms[2]["Status"],"No unique seed contribution")
        self.assertEqual(r.terms[3]["Status"],"Only clause in block")
    def test_missing_seed_does_not_change_query(self):
        d=Draft([["a","b"],["c"]],["topic","context"],[],"test")
        r=diagnose(d,{"1","2"},FakeProbe({"a":{"1"},"b":{"2"},"c":{"1"}}))
        self.assertEqual(r.query,query_for(d.blocks))
        self.assertEqual(r.found,{"1"})
        self.assertEqual(r.blocks[1]["Missing PMIDs"],"2")
    def test_no_seed_still_counts_hits(self):
        d=Draft([["a","b"]],["topic"],[],"test")
        r=diagnose(d,set(),FakeProbe({}))
        self.assertFalse(r.verified)
        self.assertIsNotNone(r.total)
        self.assertEqual(r.terms[0]["Status"],"No retrieved seeds to assess")
    def test_budget_does_not_erase_strategy(self):
        d=Draft([["a","b"]],["topic"],[],"test")
        r=diagnose(d,{"1"},FakeProbe({"a":{"1"}},budget=2))
        self.assertEqual(r.status,"partial")
        self.assertEqual(r.query,query_for(d.blocks))
        self.assertEqual(r.found,{"1"})

if __name__=="__main__":
    unittest.main()
