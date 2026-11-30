import unittest
from iterative_cluster_search import run_iterations, cluster_terms
from cluster_validation import vocabulary
from test_query_redundancy import SetProbe

def row(term):
    return {"Term":term,"Documents":2,"Hybrid RRF":1.0}

class Encoder:
    def embed(self,labels,batch_size=32):
        for x in labels:
            yield (1.,0.) if x.lower().startswith("sleep") else (0.,1.)

class TestIterations(unittest.TestCase):
    def inputs(self):
        tiab=[row("sleep variant "+str(i)) for i in range(15)]
        tiab += [row("depression variant "+str(i)) for i in range(15)]
        tiab += [row("sleep additional "+str(i)) for i in range(5)]
        tiab += [row("depression additional "+str(i)) for i in range(5)]
        tiab += [row("sleep later "+str(i)) for i in range(10)]
        mesh=[row("Sleep descriptor "+str(i)) for i in range(5)]
        mesh += [row("Depression descriptor "+str(i)) for i in range(5)]
        mesh += [row("Sleep extra "+str(i)) for i in range(5)]
        mesh += [row("Depression later "+str(i)) for i in range(5)]
        return tiab,mesh

    def test_expands_exact_rank_prefixes_until_full_recall(self):
        t,m=self.inputs()
        all_terms=vocabulary(t,"tiab")+vocabulary(m,"mh")
        sets={c:({"1","2"} if "additional" in c else {"1"}) for v in all_terms for c in v.clauses()}
        p=SetProbe(sets)
        r=run_iterations(t,m,{"1","2"},p,Encoder())
        self.assertEqual(r.status,"complete")
        self.assertEqual([(a.tiab,a.mesh) for a in r.attempts],[(30,10),(40,15)], [(a.query,a.found,a.total) for a in r.attempts])
        self.assertEqual(r.attempts[0].found,{"1"})
        self.assertEqual(r.best.found,{"1","2"})
        self.assertEqual(r.best.iteration,2)
        self.assertEqual(sum(len(g.items) for g in r.best.groups),55)
        self.assertEqual(len(r.best.groups),2)
        self.assertIn("\nAND\n",r.best.query)
        self.assertIn('"Sleep descriptor 0"[mh]',r.best.query)
        self.assertNotIn("later",r.best.query)

    def test_cap_prevents_early_stop(self):
        t,m=self.inputs()
        all_terms=vocabulary(t,"tiab")+vocabulary(m,"mh")
        # All terms already cover the seeds, but each query is above cap.
        sets={c:set(map(str,range(1,8002))) for v in all_terms for c in v.clauses()}
        r=run_iterations(t,m,{"1","2"},SetProbe(sets),Encoder(),max_rounds=2)
        self.assertEqual(len(r.attempts),2)
        self.assertEqual(r.status,"incomplete")
        self.assertIsNone(r.best)

    def test_redundancy_before_clustering(self):
        t=[row("sleep quality"),row("sleep quality score"),row("depression")]
        m=[row("Depression")]
        sets={'"sleep quality"[tiab]':{"1","2","3"},'"sleep quality score"[tiab]':{"1"},
              '"depression"[tiab]':{"1","2"},'"Depression"[mh]':{"1","2"}}
        r=run_iterations(t,m,{"1","2"},SetProbe(sets),Encoder())
        self.assertEqual(r.status,"complete")
        self.assertNotIn('"sleep quality score"[tiab]',r.best.query)
        self.assertIn('"Depression"[mh]',r.best.query)
        self.assertEqual(len(r.best.removed),1)

    def test_all_clusters_and_no_posthoc_block_removal(self):
        t=[row("sleep quality"),row("depression")]
        sets={'"sleep quality"[tiab]':{"1"},'"depression"[tiab]':{"2"}}
        r=run_iterations(t,[],{"1","2"},SetProbe(sets),Encoder())
        self.assertEqual(r.status,"incomplete")
        self.assertIsNone(r.best)
        self.assertIn("\nAND\n",r.attempts[0].query)
        self.assertEqual(r.attempts[0].total,0)
        self.assertEqual(len(r.attempts),1)

    def test_stop_at_first_full_validated_iteration(self):
        t,m=self.inputs()
        sets={c:{"1","2"} for v in vocabulary(t,"tiab")+vocabulary(m,"mh") for c in v.clauses()}
        r=run_iterations(t,m,{"1","2"},SetProbe(sets),Encoder())
        self.assertEqual(r.status,"complete")
        self.assertEqual(len(r.attempts),1)

    def test_hard_four_cluster_limit_and_unassigned_audit(self):
        class ManyEncoder:
            def embed(self,labels,batch_size=32):
                for x in labels:
                    j=["sleep","depression","education","nutrition","exercise","memory","housing"].index(x)
                    yield tuple(float(i==j) for i in range(7))
        rows=[row(x) for x in ["sleep","depression","education","nutrition","exercise","memory","housing"]]
        sets={c:{"1","2"} for t in vocabulary(rows,"tiab") for c in t.clauses()}
        r=run_iterations(rows,[],{"1","2"},SetProbe(sets),ManyEncoder())
        self.assertEqual(r.status,"complete")
        self.assertLessEqual(len(r.best.groups),4)
        self.assertEqual(len(r.best.groups),4)
        self.assertEqual(len(r.best.omitted),3)
        self.assertEqual(r.best.query.count("\nAND\n"),3)

    def test_reduces_three_clusters_and_omits_unrelated_terms(self):
        class ThreeEncoder:
            def embed(self,labels,batch_size=32):
                for x in labels:
                    j=0 if x.startswith("sleep") else 1 if x.startswith("depression") else 2
                    yield tuple(float(i==j) for i in range(3))
        rows=[row("sleep quality"),row("depression symptoms"),row("sleep duration"),
              row("depression disorder"),row("unrelated context")]
        sets={c:({"1"} if "unrelated" in c else {"1","2"}) for t in vocabulary(rows,"tiab") for c in t.clauses()}
        r=run_iterations(rows,[],{"1","2"},SetProbe(sets),ThreeEncoder())
        self.assertEqual(r.status,"complete")
        self.assertEqual([len(a.groups) for a in r.attempts],[3,2])
        self.assertEqual(r.best.iteration,1)
        self.assertEqual(r.best.stage,"Reduce clusters")
        self.assertNotIn("unrelated context",r.best.query)
        self.assertTrue(any(x["Term"]=="unrelated context" for x in r.best.omitted))

    def test_new_terms_extend_existing_cores(self):
        class ThreeEncoder:
            def embed(self,labels,batch_size=32):
                for x in labels:
                    j=0 if x.lower().startswith("sleep") else 1 if x.lower().startswith("depression") else 2
                    yield tuple(float(i==j) for i in range(3))
        t,m=self.inputs()
        t[39]=row("unrelated new concept")
        sets={c:({"1","2"} if "additional" in c else {"1"}) for v in vocabulary(t,"tiab")+vocabulary(m,"mh") for c in v.clauses()}
        r=run_iterations(t,m,{"1","2"},SetProbe(sets),ThreeEncoder())
        self.assertEqual(r.status,"complete")
        self.assertEqual(r.best.iteration,2)
        self.assertEqual(len(r.best.groups),2)
        self.assertIn("sleep additional",r.best.query)
        self.assertIn("depression additional",r.best.query)
        self.assertNotIn("unrelated new concept",r.best.query)
        self.assertTrue(any(x["Term"]=="unrelated new concept" for x in r.best.omitted))

if __name__=="__main__":
    unittest.main()
