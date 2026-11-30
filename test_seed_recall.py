import re
import unittest
from unittest.mock import Mock, patch
from seed_recall import Candidate, optimize, PubMedProbe, BudgetReached, SearchError

class FakeProbe:
    def __init__(self, hits, totals=None, budget=1000):
        self.hits=hits
        self.totals=totals or {}
        self.calls=0
        self.budget=budget
        self.warnings=[]
    def tick(self):
        if self.calls>=self.budget:
            raise BudgetReached("test budget")
        self.calls+=1
    def matching(self, query, pmids):
        self.tick()
        blocks=query.split("\nAND\n")
        result=set(pmids)
        for b in blocks:
            clauses=b.strip("()").split(" OR ")
            union=set().union(*(self.hits.get(t,set()) for t in clauses))
            result &= union
        return frozenset(result)
    def count(self, query):
        self.tick()
        return self.totals.get(query,100+len(query))

class TestSeedRecall(unittest.TestCase):
    def test_baseline_complete(self):
        p=FakeProbe({"a":{"1","2"}})
        r=optimize([["a"]],[[]],{"1","2"},p)
        self.assertEqual(r.status,"complete")
        self.assertEqual(r.calls,2)
        self.assertEqual(r.query,"(a)")
    def test_missing_from_two_blocks(self):
        p=FakeProbe({"a":{"1"},"b":{"1"},"x":{"2"},"y":{"2"}})
        r=optimize([["a"],["b"]],[[Candidate("x")],[Candidate("y")]],{"1","2"},p)
        self.assertEqual(r.status,"complete")
        self.assertEqual([h["Recovered"] for h in r.history],[1,1,2])
        self.assertEqual(r.query,"(a OR x)\nAND\n(b OR y)")
    def test_fewer_hits_tie_break(self):
        p=FakeProbe({"a":{"1"},"x":{"2"},"y":{"2"}},{"(a OR x)":1000,"(a OR y)":20})
        r=optimize([["a"]],[[Candidate("x"),Candidate("y")]],{"1","2"},p)
        self.assertEqual(r.query,"(a OR y)")
        self.assertEqual(r.total,20)
    def test_exhausted_not_success(self):
        p=FakeProbe({"a":{"1"},"x":{"1"}})
        r=optimize([["a"]],[[Candidate("x")]],{"1","2"},p)
        self.assertEqual(r.status,"exhausted")
        self.assertEqual(r.found,{"1"})
    def test_budget_not_success(self):
        p=FakeProbe({"a":{"1"},"x":{"2"}},budget=2)
        r=optimize([["a"]],[[Candidate("x")]],{"1","2"},p)
        self.assertEqual(r.status,"budget")
        self.assertEqual(r.query,"(a)")
        self.assertEqual(r.found,{"1"})
    def test_pmid_intersection_only(self):
        session=Mock()
        response=session.post.return_value
        response.status_code=200
        response.json.return_value={"esearchresult":{"count":"1","idlist":["2"]}}
        p=PubMedProbe(session=session)
        with patch("seed_recall.time.sleep"):
            self.assertEqual(p.matching('"depression"[tiab]',{"1","2"}),{"2"})
        params=session.post.call_args.kwargs["data"]
        self.assertEqual(params["retmax"],2)
        self.assertEqual(params["term"],'("depression"[tiab]) AND (1[uid] OR 2[uid])')
    def test_inconsistent_intersection(self):
        session=Mock()
        session.post.return_value.status_code=200
        session.post.return_value.json.return_value={"esearchresult":{"count":"2","idlist":["2"]}}
        p=PubMedProbe(session=session)
        with patch("seed_recall.time.sleep"), self.assertRaises(SearchError):
            p.matching("term",{"1","2"})

if __name__=="__main__":
    unittest.main()
