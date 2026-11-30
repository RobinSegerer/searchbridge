import unittest
from cluster_validation import build_plan, validate_plan
from test_seed_recall import FakeProbe

def row(label,docs=3,ranks="1, 2"):
    return {"Term":label,"Documents":docs,"Score":1,"Major topic":1,"Consensus ranks":ranks}

class Encoder:
    def embed(self,labels,batch_size=32):
        for label in labels:
            if label.lower() in {"general knowledge","factual knowledge","crystallized intelligence","intelligence","information subtest"}:
                yield (1.,0.,0.)
            elif label.lower() in {"flynn effect","secular trends","reverse flynn effect","cohort effects"}:
                yield (0.,1.,0.)
            else:
                yield (0.,0.,1.)

class TestClusterValidation(unittest.TestCase):
    def test_top40_and_mesh_assignment(self):
        rows=[row("general knowledge"),row("factual knowledge"),row("Flynn effect"),row("secular trends")]
        rows += [row("concept"+str(i)) for i in range(45)]
        p=build_plan(rows,[row("Intelligence"),row("Humans")],Encoder())
        self.assertEqual(sum(t.kind=="tiab" for g in p.groups for t in g.items),40)
        self.assertEqual(len([t for t in p.reserve if t.kind=="tiab"]),9)
        mixed=next(g for g in p.groups if any(t.label=="Intelligence" for t in g.items))
        self.assertTrue(any(t.label=="general knowledge" for t in mixed.items))
        self.assertFalse(any(t.label=="Humans" for g in p.groups for t in g.items))

    def test_select_only_full_coverage_blocks(self):
        p=build_plan([row(x) for x in ["general knowledge","factual knowledge","Flynn effect","secular trends","education"]],
                     [row("Intelligence")],Encoder())
        hits={}
        for g in p.groups:
            for c in g.clauses():
                hits[c]={"1"} if "education" in c else {"1","2"}
        r=validate_plan(p,{"1","2"},FakeProbe(hits))
        self.assertEqual(r.initial_found,{"1"})
        self.assertEqual(r.found,{"1","2"})
        self.assertEqual(r.status,"complete")
        self.assertEqual(r.selection,"AND")
        self.assertEqual(len(r.selected),2)
        self.assertIn('"Intelligence"[mh]',r.query)
        self.assertIn('"factual knowledge"[tiab]',r.query)
        self.assertNotIn("education",r.query)
        self.assertTrue(any(x["Status"]=="Would exclude seeds" and x["Missing PMIDs"]=="2" for x in r.block_rows))

    def test_or_fallback_is_not_mislabeled_and(self):
        p=build_plan([row("general knowledge"),row("Flynn effect")],[],Encoder())
        hits={'"general knowledge"[tiab]':{"1"},'"Flynn effect"[tiab]':{"2"}}
        r=validate_plan(p,{"1","2"},FakeProbe(hits))
        self.assertEqual(r.found,{"1","2"})
        self.assertEqual(r.selection,"OR")
        self.assertNotIn("\nAND\n",r.query)
        self.assertIn(" OR ",r.query)
        self.assertTrue(all(x["Status"]=="OR fallback (selected)" for x in r.block_rows))

    def test_related_reserve_can_restore_block_coverage(self):
        rows=[row("general knowledge")]+[row("concept"+str(i)) for i in range(39)]+[row("information subtest",1,"2")]
        p=build_plan(rows,[],Encoder())
        hits={'"general knowledge"[tiab]':{"1"},'"information subtest"[tiab]':{"2"}}
        r=validate_plan(p,{"1","2"},FakeProbe(hits),{1:"1",2:"2"})
        self.assertEqual(r.selection,"AND")
        self.assertEqual(r.status,"complete")
        self.assertIn('"information subtest"[tiab]',r.query)
        self.assertTrue(any("information subtest" in x["Added during recovery"] for x in r.block_rows))

    def test_incomplete_coverage_reported(self):
        p=build_plan([row("general knowledge")],[],None)
        r=validate_plan(p,{"1","2"},FakeProbe({'"general knowledge"[tiab]':{"1"}}))
        self.assertEqual(r.status,"incomplete")
        self.assertEqual(r.found,{"1"})
        self.assertEqual(r.selection,"OR")

    def test_budget_reports_unverified_block_selection(self):
        p=build_plan([row("general knowledge"),row("Flynn effect")],[],None)
        r=validate_plan(p,{"1","2"},FakeProbe({},budget=1))
        self.assertEqual(r.status,"partial")
        self.assertTrue(r.initial_verified)
        self.assertEqual(r.selected,[])
        self.assertNotEqual(r.selection,"AND")

    def test_no_pmids_no_false_certification(self):
        p=build_plan([row("general knowledge")],[],None)
        r=validate_plan(p,set(),FakeProbe({}))
        self.assertEqual(r.status,"unverified")
        self.assertFalse(r.verified)
        self.assertEqual(r.selected,[])

if __name__=="__main__":
    unittest.main()
