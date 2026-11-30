import re
import unittest
from query_redundancy import plausible_subsumption, simplify
from seed_recall import query_for, BudgetReached
from cluster_validation import build_plan, validate_plan

class SetProbe:
    def __init__(self,sets,budget=1000):
        self.sets=sets
        self.budget=budget
        self.calls=0
        self.warnings=[]
    def _tick(self):
        if self.calls>=self.budget:
            raise BudgetReached("test budget")
        self.calls+=1
    def records(self,q):
        if " NOT " in q:
            a,b=q.split(" NOT ",1)
            return self.records(a)-self.records(b)
        return set.intersection(*(set.union(set(),*(self.sets.get(c,set()) for c in b.strip("()").split(" OR "))) for b in q.split("\nAND\n")))
    def count(self,q):
        self._tick()
        return len(self.records(q))
    def matching(self,q,pmids):
        self._tick()
        return frozenset(self.records(q)&set(pmids))

class TestRedundancy(unittest.TestCase):
    def test_contiguous_and_directional(self):
        self.assertTrue(plausible_subsumption('"iq"[tiab]','"mean iq score*"[tiab]'))
        self.assertTrue(plausible_subsumption('"intelligence test*"[tiab]','"intelligence tests score*"[tiab]'))
        self.assertFalse(plausible_subsumption('"test* score*"[tiab]','"score test"[tiab]'))
        self.assertFalse(plausible_subsumption('"intelligence"[tiab]','"intelligence*"[tiab]'))
        self.assertFalse(plausible_subsumption('"intelligence"[tiab]','"Intelligence"[mh]'))
        self.assertFalse(plausible_subsumption('"secular"[tiab]','"secular trend*"[tiab]'))
        self.assertFalse(plausible_subsumption('"flynn"[tiab]','"flynn effect*"[tiab]'))
    def test_preserve_hits_and_mesh(self):
        iq='"iq"[tiab]'; test='"iq test*"[tiab]'; scores='"iq test score*"[tiab]'
        mh='"Intelligence"[mh]'; time='"Flynn effect*"[tiab]'
        blocks=[[test,scores,iq,mh],[time]]
        p=SetProbe({iq:{"1","2","3"},test:{"1","2"},scores:{"1"},mh:{"4"},time:{"1","2","3","4"}})
        r=simplify(blocks,{"1","2"},p,frozenset({"1","2"}),4)
        self.assertEqual(r.blocks,[[iq,mh],[time]])
        self.assertEqual(len(r.rows),2)
        self.assertTrue(all(x["Covered by"]==iq for x in r.rows))
        self.assertEqual(len(p.records(query_for(r.blocks))),4)
    def test_seed_only_redundancy_not_enough(self):
        a='"iq"[tiab]'; b='"iq test*"[tiab]'
        p=SetProbe({a:{"1","2"},b:{"1","3"}})
        r=simplify([[a,b]],{"1","2"},p,frozenset({"1","2"}),3)
        self.assertEqual(r.blocks,[[a,b]])
        self.assertEqual(r.rows,[])
    def test_warning_keeps_clause(self):
        a='"iq"[tiab]'; b='"iq test*"[tiab]'
        p=SetProbe({a:{"1","2"},b:{"1"}})
        p.warnings=[{"Query":f"({b}) NOT ({a})"}]
        r=simplify([[a,b]],{"1","2"},p,frozenset({"1","2"}),2)
        self.assertEqual(r.blocks,[[a,b]])
    def test_empty_clause_and_budget_keep_original(self):
        a='"iq"[tiab]'; b='"iq test*"[tiab]'
        for p in [SetProbe({a:{"1"},b:set()}),SetProbe({a:{"1"},b:{"1"}},budget=1)]:
            r=simplify([[a,b]],{"1"},p,frozenset({"1"}),1)
            self.assertEqual(r.blocks,[[a,b]])
    def test_integration_preserves_cluster_membership(self):
        a='"iq"[tiab]'; b='"iq test*"[tiab]'; m='"Intelligence"[mh]'
        rows=[{"Term":"iq","Documents":2},{"Term":"iq test*","Documents":1}]
        mesh=[{"Term":"Intelligence","Documents":2}]
        plan=build_plan(rows,mesh)
        r=validate_plan(plan,{"1","2"},SetProbe({a:{"1","2","3"},b:{"1"},m:{"2"}}))
        self.assertEqual(r.status,"complete")
        self.assertEqual(r.found,{"1","2"})
        self.assertEqual(r.total,3)
        self.assertIn(b,r.original_final_query)
        self.assertNotIn(b,r.query)
        self.assertIn(m,r.query)
        self.assertIn(b,r.groups[0].clauses())
        self.assertEqual(len(r.redundancy_rows),1)

if __name__=="__main__":
    unittest.main()
