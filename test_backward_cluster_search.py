import unittest
from math import sqrt
from backward_cluster_search import run_backward, display_candidate, ranked_candidates, candidate_eligible
from test_query_redundancy import SetProbe
from cluster_validation import vocabulary

def row(x):
    return {"Term":x,"Documents":2,"Hybrid RRF":1.0}

class Encoder:
    def embed(self,labels,batch_size=32):
        for label in labels:
            l=label.lower()
            if l.startswith("question"):
                yield (0.8,0.6,0.,0.,0.)
            elif l.startswith("sleep"):
                yield (1.,0.,0.,0.,0.)
            elif l.startswith("depression"):
                yield (0.,1.,0.,0.,0.)
            elif l.startswith("nutrition"):
                yield (0.,0.,1.,0.,0.)
            elif l.startswith("exercise"):
                yield (0.,0.,0.,1.,0.)
            else:
                yield (0.,0.,0.,0.,1.)

class BackwardTests(unittest.TestCase):
    def test_remove_lowest_mean_relevance_keep_blocks_fixed(self):
        t=[row(x) for x in ["sleep quality","sleep duration","depression","nutrition"]]
        m=[row("Sleep"),row("Depression")]
        terms=vocabulary(t,"tiab")+vocabulary(m,"mh")
        sets={c:({"1"} if "nutrition" in c else {"1","2"}) for v in terms for c in v.clauses()}
        r=run_backward(t,m,{"1","2"},SetProbe(sets),Encoder(),question="Question: sleep and depression")
        self.assertEqual(r.status,"complete")
        self.assertEqual([len(a.groups) for a in r.attempts],[3,2,1])
        self.assertEqual(r.attempts[0].found,{"1"})
        self.assertEqual(r.best.found,{"1","2"})
        removed=r.attempts[1].removed_block
        self.assertEqual(removed.label,"nutrition")
        self.assertEqual(removed.relevance,0.)
        initial={b.id:b.clauses() for b in r.initial_blocks}
        self.assertTrue(all(b.clauses()==initial[b.id] for b in r.best.groups))
        self.assertIn('"Depression"[mh]',r.best.query)

    def test_removal_is_mean_not_sum_or_frequency(self):
        class ScoredEncoder:
            def embed(self,labels,batch_size=32):
                for l in labels:
                    if l=="Question":
                        yield (1.,0.,0.,0.)
                    elif l.startswith("alpha"):
                        yield (.55,sqrt(1-.55**2),0.,0.)
                    elif l.startswith("beta"):
                        yield (.8,0.,sqrt(1-.8**2),0.)
                    else:
                        yield (.1,0.,0.,sqrt(1-.1**2))
        t=[row(x) for x in ["alpha one","alpha two","alpha three","beta","gamma"]]
        terms=vocabulary(t,"tiab")
        sets={c:({"1","2"} if "beta" in c else {"1"}) for v in terms for c in v.clauses()}
        r=run_backward(t,[],{"1","2"},SetProbe(sets),ScoredEncoder(),question="Question")
        self.assertEqual(r.status,"incomplete")
        self.assertEqual([a.removed_block.label for a in r.attempts[1:]],["gamma","alpha one"])
        self.assertAlmostEqual(r.attempts[2].removed_block.relevance,.55)
        self.assertEqual(len(r.best.groups),3)
        self.assertEqual(r.best.found,{"1"})
        self.assertEqual(r.attempts[-1].found,{"1","2"})

    def test_measure_over_cap_for_curve_but_never_validate(self):
        t=[row("sleep"),row("depression"),row("nutrition")]
        sets={'"sleep"[tiab]':set(map(str,range(1,8002))),
              '"depression"[tiab]':set(map(str,range(1,8002))),'"nutrition"[tiab]':{"1"}}
        r=run_backward(t,[],{"1","2"},SetProbe(sets),Encoder(),question="Question")
        self.assertEqual(len(r.attempts),3)
        self.assertGreater(r.attempts[-1].total,7500)
        self.assertNotEqual(r.status,"complete")
        self.assertEqual(r.best.total,1)

    def test_initial_all_clusters_and_final_at_most_four(self):
        t=[row(x) for x in ["sleep","depression","nutrition","exercise","housing"]]
        sets={c:{"1","2"} for v in vocabulary(t,"tiab") for c in v.clauses()}
        r=run_backward(t,[],{"1","2"},SetProbe(sets),Encoder(),question="Question")
        self.assertEqual(len(r.initial_blocks),5)
        self.assertEqual(len(r.attempts[0].groups),5)
        self.assertEqual(len(r.best.groups),4)
        self.assertEqual(r.best.iteration,2)

    def test_no_verified_seeds_is_not_complete(self):
        t=[row("sleep"),row("depression")]
        sets={c:{"9"} for v in vocabulary(t,"tiab") for c in v.clauses()}
        r=run_backward(t,[],set(),SetProbe(sets),Encoder(),question="Question")
        self.assertEqual(r.status,"unverified")
        self.assertEqual(r.best.total,1)

    def test_display_over_cap_when_no_eligible_query(self):
        t=[row("sleep"),row("depression")]
        sets={c:set(map(str,range(1,8002))) for v in vocabulary(t,"tiab") for c in v.clauses()}
        r=run_backward(t,[],{"1","2"},SetProbe(sets),Encoder(),question="Question")
        self.assertIsNone(r.best)
        self.assertNotEqual(r.status,"complete")
        shown=display_candidate(r)
        self.assertEqual(shown.total,8001)
        self.assertEqual(shown.found,{"1","2"})
        self.assertIn("\nAND\n",shown.query)

    def test_display_zero_hit_diagnostic(self):
        t=[row("sleep"),row("depression")]
        r=run_backward(t,[],{"1","2"},SetProbe({}),Encoder(),question="Question")
        self.assertIsNone(r.best)
        self.assertEqual(display_candidate(r).total,0)
        self.assertTrue(display_candidate(r).query)

    def test_display_preserves_certified_choice(self):
        t=[row("sleep"),row("depression")]
        sets={c:{"1","2"} for v in vocabulary(t,"tiab") for c in v.clauses()}
        r=run_backward(t,[],{"1","2"},SetProbe(sets),Encoder(),question="Question")
        self.assertEqual(r.status,"complete")
        self.assertIs(display_candidate(r),r.best)

    def test_top_three_prioritize_cap_over_full_recall_and_exclude_single(self):
        t=[row(x) for x in ["sleep","depression","nutrition","exercise","housing"]]
        # Monotonic nested sets: more AND blocks narrow retrieval.
        sets={'"sleep"[tiab]':set(map(str,range(1,100001))),
              '"depression"[tiab]':set(map(str,range(1,9001))),
              '"nutrition"[tiab]':set(map(str,range(1,5001))),
              '"exercise"[tiab]':set(map(str,range(1,401))),
              '"housing"[tiab]':{"1"}}
        r=run_backward(t,[],{"1","2","8000"},SetProbe(sets),Encoder(),question="Question")
        self.assertEqual(len(r.attempts),5)
        self.assertEqual(r.attempts[-1].total,100000)
        self.assertEqual(r.attempts[-1].found,{"1","2","8000"})
        top=ranked_candidates(r)
        self.assertEqual(len(top),3)
        self.assertTrue(all(len(a.groups)>=2 for a in top))
        self.assertTrue(candidate_eligible(top[0]))
        self.assertLessEqual(top[0].total,7500)
        self.assertEqual(r.status,"incomplete")
        self.assertIs(r.best,top[0])
        self.assertIs(display_candidate(r),top[0])
        self.assertEqual(len({a.query for a in top}),3)
        self.assertEqual([a.total for a in r.attempts],sorted(a.total for a in r.attempts))

    def test_fewer_hits_break_equal_recall_ties(self):
        t=[row(x) for x in ["sleep","depression","nutrition"]]
        sets={'"sleep"[tiab]':set(map(str,range(1,100001))),
              '"depression"[tiab]':set(map(str,range(1,1001))),
              '"nutrition"[tiab]':{"1","2","3"}}
        r=run_backward(t,[],{"1","2"},SetProbe(sets),Encoder(),question="Question")
        self.assertEqual([a.total for a in ranked_candidates(r)],[3,1000])
        self.assertEqual(r.status,"complete")
        self.assertEqual(r.best.total,3)

if __name__=="__main__":
    unittest.main()
