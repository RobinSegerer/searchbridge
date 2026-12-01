import unittest
from types import SimpleNamespace
from collections import Counter
from itertools import combinations
from research_discovery import (features, fit_expected, sampled_network,
    run_discovery, latest_review_year, checked_count, SYNTHESIS, mesh, score_review_pairs, harvest_candidates)
from seed_recall import SearchError
import re

def record(i,terms):
    return SimpleNamespace(fields={"ID":[str(i)],"MH":terms})

class Encoder:
    def embed(self,labels,batch_size=32):
        for label in labels:
            yield (0.,1.) if label=="Animal Experimentation" else (1.,0.)

class Probe:
    def __init__(self):
        self.calls=0
        self.warnings=[]
    def count(self,q):
        self.calls+=1
        terms=re.findall(r'"([^"]+)"\[mh:noexp\]',q)
        if not terms:return 100000
        if len(terms)==1:return 500
        if 'NOT (' in q and '"Review"[pt]' in q:return 35
        if "systematic[sb]" in q:
            if "2005/01/01" in q:return 0
            return 1
        return 0

class DiscoveryTests(unittest.TestCase):
    def test_disjoint_species_not_compatible(self):
        records={str(i):record(i,["Self Concept","Humans"]) for i in range(10)}
        records.update({str(i):record(i,["Animal Experimentation","Animals"]) for i in range(10,20)})
        labels=["Self Concept","Animal Experimentation"]
        freq,edges,profiles=sampled_network(records,labels)
        x,common,incompatible=features(*labels,labels,edges,profiles,{"Self Concept":(1.,0.),"Animal Experimentation":(0.,1.)})
        self.assertTrue(incompatible)
        self.assertEqual(x[2],0)
        self.assertEqual(common,0)

    def test_calibration_predicts_positive_bounded_counts(self):
        labels=["a","b","c","d","e","f"]
        pairs=list(combinations(labels,2))
        fp={p:([.5,.4,.7,.5],2,False) for p in pairs}
        predicted,model=fit_expected({p:10 for p in pairs},fp,{t:100 for t in labels},1000)
        self.assertIsNotNone(predicted)
        self.assertAlmostEqual(predicted(("a","b")),10,places=2)
        self.assertGreaterEqual(model["Dispersion"],1)

    def test_benign_empty_warning_is_valid_zero(self):
        p=Probe()
        p.warnings=[{"Query":"q","Warning type":"OutputMessage","Details":"['No items found.']"}]
        self.assertEqual(checked_count(p,"q"),100000)
        p.warnings.append({"Query":"q","Warning type":"PhraseNotFound","Details":"unknown"})
        with self.assertRaises(SearchError):checked_count(p,"q")

    def test_full_discovery_with_sampled_network_and_measured_counts(self):
        labels=["Self Concept","Depression","Anxiety","Social Support","Resilience, Psychological","Memory","Emotions","Education"]
        records=[record(i,[labels[i%8],labels[(i+1)%8],"Humans","Adult"]) for i in range(1,65)]
        def fetch(q,n):
            return SimpleNamespace(records=records,candidate_count=len(records))
        p=Probe()
        out=run_discovery(labels[:2],2000,2010,50,6,p,fetch,Encoder())
        self.assertTrue(out.complete,out.error)
        self.assertEqual(len(out.pairs),13)
        self.assertEqual(out.model["Calibration pairs"],15)
        self.assertTrue(out.edges)
        self.assertTrue(out.bridges)
        self.assertTrue(all(r["Primary query"] and r["Review query"] for r in out.pairs))
        self.assertTrue(any("Latest synthesis publication year" in r for r in out.pairs))

    def test_latest_year_uses_cumulative_windows(self):
        class YearProbe:
            warnings=[]
            def count(self,q):
                match=re.search(r'"(\d{4})/01/01"\[dp\]',q)
                return int(not match or int(match.group(1))<=2016)
        self.assertEqual(latest_review_year(YearProbe(),"topic",2000,2020),2016)

    def test_count_based_review_ranking_without_model(self):
        rows=[{"Non-review records":100,"Evidence syntheses":0,"Compatible":False},
              {"Non-review records":500,"Evidence syntheses":20,"Compatible":True},
              {"Non-review records":200,"Evidence syntheses":None}]
        score_review_pairs(rows)
        self.assertGreater(rows[0]["Review opportunity score"],rows[1]["Review opportunity score"])
        self.assertEqual(rows[0]["Review ranking basis"],"Count only")
        self.assertEqual(rows[2]["Review ranking basis"],"Incomplete PubMed counts")
        self.assertIsNone(rows[2]["Evidence syntheses"])

    def test_failed_calibration_does_not_hide_measured_pairs(self):
        labels=["Self Concept","Depression","Anxiety","Social Support","Resilience, Psychological","Memory","Emotions","Education"]
        records=[record(i,[labels[i%8],labels[(i+1)%8],"Humans","Adult"]) for i in range(1,65)]
        class BrokenCalibration(Probe):
            def count(self,q):
                terms=re.findall(r'"([^"]+)"\[mh:noexp\]',q)
                if len(terms)==2 and "Self Concept" not in terms and "Depression" not in terms:
                    raise SearchError("Simulated calibration query warning")
                return super().count(q)
        out=run_discovery(labels[:2],2000,2010,50,6,BrokenCalibration(),
                          lambda q,n:SimpleNamespace(records=records,candidate_count=len(records)),Encoder())
        self.assertEqual(len(out.pairs),13)
        self.assertTrue(all(r["Non-review records"]==35 for r in out.pairs))
        self.assertTrue(all(r["Review opportunity score"]>0 for r in out.pairs))
        self.assertTrue(all(r["Expected non-review"] is None for r in out.pairs))
        self.assertTrue(out.warnings)

    def test_failed_synthesis_counts_are_not_zero(self):
        labels=["Self Concept","Depression","Anxiety","Social Support","Resilience, Psychological","Memory","Emotions","Education"]
        records=[record(i,[labels[i%8],labels[(i+1)%8],"Humans","Adult"]) for i in range(1,65)]
        class BrokenSynthesis(Probe):
            def count(self,q):
                if "systematic[sb]" in q and '"Review"[pt]' not in q:
                    raise SearchError("Simulated synthesis filter warning")
                return super().count(q)
        out=run_discovery(labels[:2],2000,2010,50,6,BrokenSynthesis(),
                          lambda q,n:SimpleNamespace(records=records,candidate_count=len(records)),Encoder())
        self.assertEqual(len(out.pairs),13)
        self.assertFalse(out.complete)
        self.assertTrue(all(r["Non-review records"]==35 and r["Evidence syntheses"] is None for r in out.pairs))
        self.assertTrue(all(r["Review opportunity score"] is None for r in out.pairs))

    def test_harvest_without_review_filters_or_model(self):
        def fetch(q,n):
            self.assertNotIn("systematic[sb]",q)
            self.assertNotIn(" NOT ",q)
            if '"Self Concept"[mh:noexp]' not in q:
                raise SearchError("Simulated second-hop failure")
            return SimpleNamespace(records=[record(1,["Self Concept","Humans","Depression","Anxiety"]),
                                             record(2,["Self Concept","Humans","Depression","Memory"])],
                                   candidate_count=200)
        out,records,pool=harvest_candidates(["Self Concept"],2000,2010,50,6,fetch)
        self.assertEqual(len(records),2)
        self.assertEqual(set(pool),{"Depression","Anxiety","Memory"})
        self.assertEqual(out.samples[0]["Distinct candidate terms"],3)
        self.assertEqual(out.samples[0]["MeSH-indexed"],2)
        self.assertTrue(out.warnings)
        self.assertFalse(out.error)

    def test_no_embeddings_still_measures_review_pairs(self):
        labels=["Self Concept","Depression","Anxiety","Social Support","Resilience, Psychological","Memory","Emotions","Education"]
        records=[record(i,[labels[i%8],labels[(i+1)%8],"Humans","Adult"]) for i in range(1,65)]
        out=run_discovery(labels[:2],2000,2010,50,6,Probe(),
                          lambda q,n:SimpleNamespace(records=records,candidate_count=len(records)),None)
        self.assertTrue(out.complete,out.error)
        self.assertEqual(len(out.pairs),13)
        self.assertTrue(all(r["Review opportunity score"]>0 for r in out.pairs))
        self.assertEqual(out.model["Status"],"Semantic embeddings unavailable; count-only analysis")

if __name__=="__main__":
    unittest.main()
