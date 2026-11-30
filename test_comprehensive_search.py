import unittest
from comprehensive_search import draft_strategy, diagnose, Draft
from seed_recall import query_for
from test_seed_recall import FakeProbe

class TestComprehensiveSearch(unittest.TestCase):
    def test_question_relevance_and_mesh_retained(self):
        rows=[{"Term":"sleep quality","Score":1,"Documents":2},
              {"Term":"depression","Score":.9,"Documents":2},
              {"Term":"depressive symptoms","Score":.8,"Documents":1},
              {"Term":"blood pressure","Score":100,"Documents":20}]
        mesh=[{"Term":"Depression","Documents":2,"Major topic":1},
              {"Term":"Humans","Documents":20,"Major topic":0}]
        d=draft_strategy(rows,mesh,"What is the association between sleep quality and depression?")
        q=query_for(d.blocks)
        self.assertIn('"Depression"[mh]',q)
        self.assertIn('"depression"[tiab]',q)
        self.assertIn('"sleep quality"[tiab]',q)
        self.assertIn("\nAND\n",q)
        self.assertNotIn("blood pressure",q)
        self.assertNotIn("Humans",q)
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

    def test_german_multifacet_general_knowledge_question(self):
        question="Hat das Allgemeinwissen über die letzten Jahrzehnte abgenommen? Was sagen IQ test resultate? Welche Erklärungen werden diskutiert?"
        labels=["general knowledge","factual knowledge","crystallized intelligence",
                "Flynn effect","reverse Flynn effect","secular trends","cohort differences",
                "IQ test scores","intelligence tests","intelligence quotient","blood pressure"]
        rows=[{"Term":x,"Score":1,"Documents":3} for x in labels]
        mesh=[{"Term":"Intelligence","Documents":3,"Major topic":2},
              {"Term":"Intelligence Tests","Documents":3,"Major topic":2},
              {"Term":"Humans","Documents":3,"Major topic":0}]
        d=draft_strategy(rows,mesh,question)
        q=query_for(d.blocks)
        self.assertIn('"general knowledge"[tiab]',q)
        self.assertIn('"factual knowledge"[tiab]',q)
        self.assertIn('"crystallized intelligence"[tiab]',q)
        self.assertIn('"Flynn effect"[tiab]',q)
        self.assertIn('"secular trends"[tiab]',q)
        self.assertIn('"Intelligence"[mh]',q)
        self.assertIn("\nAND\n",q)
        self.assertNotIn("blood pressure",q)
        self.assertNotIn("Humans",q)
        self.assertNotIn('"intelligence tests"[tiab]',q)
        self.assertTrue(any('"Intelligence Tests"[mh]' in clauses for _,clauses in d.supplementary))
        self.assertTrue(any('"intelligence tests"[tiab]' in clauses for _,clauses in d.supplementary))

if __name__=="__main__":
    unittest.main()
