import unittest
from capped_search import select_capped, Candidate
from cluster_validation import build_plan, validate_plan
from seed_recall import query_for, BudgetReached
from test_query_redundancy import SetProbe

def row(label):
    return {"Term":label,"Documents":2,"Score":1}

class TestCappedSearch(unittest.TestCase):
    def plan(self):
        return build_plan([row(x) for x in ["sleep quality","sleep disturbance","sleep duration",
            "depression","depressive symptoms","depressive disorder"]],[],
            question="What is the relationship between sleep and depression?")
    def test_cap_even_if_all_seeds_found(self):
        p=self.plan()
        groups=[g for g in p.groups if g.required]
        self.assertEqual(len(groups),2)
        # Construct independent extra records in the broad first clause
        # of both blocks; narrower terms still find the two known items.
        a,b=[g.clauses() for g in groups]
        sets={c:{"1","2"} for c in a+b}
        extra={str(i) for i in range(10,8010)}
        sets[a[0]]|=extra
        sets[b[0]]|=extra
        r=validate_plan(p,{"1","2"},SetProbe(sets))
        self.assertEqual(r.cap_status,"verified")
        self.assertLessEqual(r.total,7500)
        self.assertEqual(r.found,{"1","2"})
        self.assertEqual(len(r.final_blocks),2)
        self.assertIn("\nAND\n",r.query)
        self.assertGreaterEqual(sum(map(len,r.final_blocks)),3)
        self.assertGreater(r.over_cap_total,7500)

    def test_impossible_cap_never_exports(self):
        p=self.plan()
        sets={c:set(map(str,range(1,8002))) for g in p.groups for c in g.clauses()}
        r=validate_plan(p,{"1","2"},SetProbe(sets))
        self.assertEqual(r.cap_status,"not_met")
        self.assertEqual(r.query,"")
        self.assertIsNone(r.total)
        self.assertGreater(r.over_cap_total,7500)

    def test_prefer_seed_recall_then_breadth(self):
        p=self.plan()
        groups=[g for g in p.groups if g.required]
        a,b=[g.clauses() for g in groups]
        extra=set(map(str,range(20,9000)))
        sets={c:{"1","2","3"} for c in a+b}
        sets[a[0]]|=extra
        sets[b[0]]|=extra
        probe=SetProbe(sets)
        initial_blocks=tuple(tuple(g.clauses()) for g in groups)
        initial=Candidate((0,1),initial_blocks,len(probe.records(query_for(initial_blocks))),frozenset({"1","2","3"}))
        r=select_capped(groups,[0,1],{"1","2","3"},probe,{},initial,required=(0,1))
        self.assertIsNotNone(r.best)
        self.assertEqual(r.best.found,{"1","2","3"})
        self.assertEqual(r.best.indices,(0,1))
        self.assertLessEqual(r.best.total,7500)
        self.assertGreaterEqual(sum(map(len,r.best.blocks)),3)

    def test_without_seeds_still_enforces_cap(self):
        p=self.plan()
        sets={c:set(map(str,range(1,8002))) for g in p.groups for c in g.clauses()}
        r=validate_plan(p,set(),SetProbe(sets))
        self.assertEqual(r.query,"")
        self.assertEqual(r.cap_status,"not_met")
        self.assertFalse(r.verified)

if __name__=="__main__":
    unittest.main()
