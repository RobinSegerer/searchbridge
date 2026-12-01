import unittest
from types import SimpleNamespace
from mesh_tree_discovery import (cluster_members,missing_neighbors,relevant_parents,
    harvest_landscape,measure_landscape,measure_missing,REVIEW_FILTER,
    simple_landscape,zero_branch_terms,SIMPLE_REVIEW_FILTER,anchored_queries,anchored_review_count)
from seed_recall import SearchError

def record(i,terms):return SimpleNamespace(fields={"ID":[str(i)],"MH":terms})

class Probe:
    warnings=[]
    def __init__(self):self.queries=[]
    def count(self,q):
        self.queries.append(q)
        if " NOT (" not in q and "systematic[sb]" in q:return 2
        if '"Missing"[mh:noexp]' in q and '"Self Concept"[mh:noexp]' in q:return 0
        if q.count("[mh:noexp]")==0:return 100000
        if q.count("[mh:noexp]")==1:return 1000
        return 50

class TreeDiscoveryTests(unittest.TestCase):
    def test_polyhierarchy(self):
        pos={"X":["F01.100.200","F02.300.400"],"Y":["F01.100.300"],"Z":[]}
        self.assertEqual(cluster_members(pos,2),{"F01.100":["X","Y"],"F02.300":["X"]})
        self.assertEqual(cluster_members(pos,1),{"F01":["X","Y"],"F02":["X"]})

    def test_missing_uses_only_real_neighbor_positions(self):
        pos={"X":["F01.100.200"],"Y":["F01.100.300"]}
        self.assertEqual(relevant_parents("F01.100",pos),["F01.100","F01.100.200","F01.100.300"])
        rows=missing_neighbors("F01.100",pos,[
            {"MeSH":"X","Tree":"F01.100.200","Parent":"F01.100"},
            {"MeSH":"Missing","Tree":"F01.100.400","Parent":"F01.100"},
            {"MeSH":"Child of X","Tree":"F01.100.200.100","Parent":"F01.100.200"},
            {"MeSH":"Unrelated","Tree":"F02.100.200","Parent":"F02.100"}])
        self.assertEqual([r["MeSH"] for r in rows],["Missing","Child of X"])
        self.assertEqual(rows[0]["Neighbor of"],"X; Y")

    def test_measure_and_cluster_union(self):
        records=[record(1,["Self Concept","X","Y","Humans"]),record(2,["Self Concept","X"]),
                 record(2,["Self Concept","X"])]
        out=harvest_landscape(["Self Concept"],2010,2025,50,10,2,
              lambda q,n:SimpleNamespace(records=records,candidate_count=500,translation="translated"),
              positions_fn=lambda labels:{"X":["F01.100.200","F02.300"],"Y":["F01.100.300"]},
              labels_fn=lambda trees:{t:"Branch "+t for t in trees})
        self.assertEqual(out.sample["MeSH-indexed"],2)
        self.assertEqual(out.terms[0]["Sample co-occurrence"],2)
        self.assertEqual(len(out.groups),2)
        p=Probe()
        measure_landscape(out,p)
        self.assertTrue(all(r.get("Non-review co-occurrence") is not None for r in out.terms))
        self.assertIn('"X"[mh:noexp] OR "Y"[mh:noexp]',out.clusters[0]["Review query"])
        rows=measure_missing(out,"F01.100",[{"MeSH":"Missing","Neighbor of":"X; Y"}],p)
        self.assertEqual(rows[0]["Non-review co-occurrence"],0)
        self.assertEqual(rows[0]["Peer comparison terms"],2)
        self.assertEqual(rows[0]["Gap status"],"Potential gap — zero despite cluster expectation")
        self.assertEqual(rows[0]["Expected (cluster peer baseline)"],50)

    def test_unknown_count_is_not_zero(self):
        class Fail(Probe):
            def count(self,q):raise SearchError("Failed query")
        records=[record(1,["Self Concept","X"])]
        out=harvest_landscape(["Self Concept"],2010,2025,50,10,2,
            lambda q,n:SimpleNamespace(records=records,candidate_count=1),
            positions_fn=lambda labels:{"X":["F01.100"]},labels_fn=lambda trees:{})
        measure_landscape(out,Fail())
        self.assertIsNone(out.terms[0]["Systematic review / meta-analysis"])
        self.assertFalse(out.terms[0]["Review lead"])
        self.assertTrue(out.errors)

    def test_simple_counts_include_all_publication_types(self):
        records=[record(1,["Self Concept","X","Y","Humans"]),record(2,["Self Concept","X"])]
        p=Probe()
        out=simple_landscape(["Self Concept"],2010,2025,50,10,1,
            lambda q,n:SimpleNamespace(records=records,candidate_count=2),p,
            positions_fn=lambda labels:{"X":["F01.100","F02.200"],"Y":["F01.300"]},
            labels_fn=lambda trees:{t:t for t in trees})
        self.assertTrue(out.sample["Complete indexed corpus"])
        self.assertEqual(out.terms[0]["Co-occurrences"],2)
        self.assertEqual(out.terms[1]["Co-occurrences"],1)
        self.assertEqual(out.clusters[0]["Co-occurrences"],2)
        self.assertEqual(out.clusters[0]["Systematic reviews / meta-analyses"],2)
        self.assertTrue(all(" NOT " not in q for q in p.queries))
        self.assertTrue(all(SIMPLE_REVIEW_FILTER in q for q in p.queries))
        self.assertEqual(len(out.groups),2)

    def test_missing_complete_corpus_requires_no_extra_counts(self):
        records=[record(1,["Self Concept","X","Y"])]
        p=Probe()
        out=simple_landscape(["Self Concept"],2010,2025,50,10,1,
            lambda q,n:SimpleNamespace(records=records,candidate_count=1),p,
            positions_fn=lambda labels:{"X":["F01.100"],"Y":["F01.300"]},
            labels_fn=lambda trees:{})
        before=len(p.queries)
        result=zero_branch_terms(out,"F01",[{"MeSH":"X"},{"MeSH":"Y"},{"MeSH":"Z"}],p)
        self.assertEqual(result["Zero co-occurrences"],1)
        self.assertEqual(result["Rows"][0]["MeSH"],"Z")
        self.assertEqual(len(p.queries),before)

    def test_missing_incomplete_sample_verifies_all_unobserved(self):
        records=[record(1,["Self Concept","X"])]
        p=Probe()
        out=simple_landscape(["Self Concept"],2010,2025,50,10,1,
            lambda q,n:SimpleNamespace(records=records,candidate_count=500),p,
            positions_fn=lambda labels:{"X":["F01.100"]},labels_fn=lambda trees:{})
        class ZeroProbe(Probe):
            def count(self,q):
                if '"Unknown"[mh:noexp]' in q:raise SearchError("Failed query")
                return 4 if '"Present"[mh:noexp]' in q else 0
        result=zero_branch_terms(out,"F01",[{"MeSH":x} for x in ["X","Missing","Present","Unknown","Missing2"]],ZeroProbe())
        self.assertEqual([r["MeSH"] for r in result["Rows"]],["Missing","Missing2"])
        self.assertEqual(result["Unverified"],1)
        self.assertEqual(result["Positive outside sample"],1)
        self.assertEqual(result["Checked candidates"],3)

    def test_anchor_is_mandatory_for_each_or_member_and_review_filter(self):
        pair,review=anchored_queries(["Adverse Childhood Experiences"],2010,2025,
                                     ["Mental Disorders","Depressive Disorder","Anxiety Disorders"])
        expected='(("Adverse Childhood Experiences"[mh:noexp])) AND ("Mental Disorders"[mh:noexp] OR "Depressive Disorder"[mh:noexp] OR "Anxiety Disorders"[mh:noexp]) AND (("2010/01/01"[dp] : "2025/12/31"[dp]) AND medline[sb])'
        self.assertEqual(pair,expected)
        self.assertEqual(review,"("+expected+") AND ("+SIMPLE_REVIEW_FILTER+")")
        pair2,review2=anchored_queries(["Self Concept","Depression"],2010,2025,["Anxiety"])
        self.assertIn('("Self Concept"[mh:noexp]) AND ("Depression"[mh:noexp])',pair2)
        self.assertIn('("Anxiety"[mh:noexp])',review2)

    def test_impossible_review_counts_are_unverified(self):
        p=Probe()
        errors=[]
        self.assertIsNone(anchored_review_count(p,SIMPLE_REVIEW_FILTER,1,5,errors,"term"))
        self.assertIsNone(anchored_review_count(p,SIMPLE_REVIEW_FILTER,5,1,errors,"cluster"))
        self.assertEqual(len(errors),2)
        self.assertEqual(anchored_review_count(p,SIMPLE_REVIEW_FILTER,5,5,errors,"ok"),2)

if __name__=="__main__":unittest.main()
