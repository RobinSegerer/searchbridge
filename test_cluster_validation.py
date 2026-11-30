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
        p=build_plan(rows,[row("Intelligence"),row("Humans")],Encoder(),mesh_metadata={"Intelligence":{"scope":"general knowledge"}})
        self.assertEqual(sum(t.kind=="tiab" for g in p.groups for t in g.items),40)
        self.assertEqual(len([t for t in p.reserve if t.kind=="tiab"]),9)
        mixed=next(g for g in p.groups if any(t.label=="Intelligence" for t in g.items))
        self.assertTrue(any(t.label=="general knowledge" for t in mixed.items))
        self.assertFalse(any(t.label=="Humans" for g in p.groups for t in g.items))

    def test_select_only_full_coverage_blocks(self):
        p=build_plan([row(x) for x in ["general knowledge","factual knowledge","Flynn effect","secular trends","education"]],
                     [row("Intelligence")],Encoder(),mesh_metadata={"Intelligence":{"scope":"general knowledge"}})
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

    def test_incompatible_clusters_do_not_become_or(self):
        p=build_plan([row("general knowledge"),row("Flynn effect")],[],Encoder())
        hits={'"general knowledge"[tiab]':{"1"},'"Flynn effect"[tiab]':{"2"}}
        r=validate_plan(p,{"1","2"},FakeProbe(hits))
        self.assertEqual(r.found,set())
        self.assertEqual(r.selection,"AND")
        self.assertEqual(r.status,"incomplete")
        self.assertIn("\nAND\n",r.query)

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
        self.assertEqual(r.selection,"AND")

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
        self.assertEqual(r.cap_status,"verified")

    def test_reported_iq_split_is_merged_without_embeddings(self):
        labels=["iq test*","iq test score*","iq score*","iq","iq points",
                "mean iq","intelligence test*","intelligence test score*",
                "intelligence","general intelligence","generational iq",
                "iq gains","iq rise","secular trends","Flynn effect",
                "iq decline","iq change","iq trends"]
        p=build_plan([row(x) for x in labels],
                     [row(x) for x in ["Intelligence","Intelligence Tests","Software","Capital Punishment"]])
        iq=[g for g in p.groups if any(t.label=="iq" for t in g.items)][0]
        self.assertIn("intelligence",{t.label for t in iq.items})
        self.assertIn("Intelligence Tests",{t.label for t in iq.items})
        self.assertNotIn("Flynn effect",{t.label for t in iq.items})
        trends=[g for g in p.groups if any(t.label=="Flynn effect" for t in g.items)][0]
        self.assertIn("iq decline",{t.label for t in trends.items})
        self.assertIn("secular trends",{t.label for t in trends.items})
        for label in ["Software","Capital Punishment"]:
            g=next(g for g in p.groups if any(t.label==label for t in g.items))
            self.assertFalse(g.eligible)
        # Even a supplementary heading with full coverage must not be ANDed.
        hits={c:{"1","2"} for g in p.groups for c in g.clauses()}
        r=validate_plan(p,{"1","2"},FakeProbe(hits))
        self.assertEqual(r.status,"complete")
        self.assertEqual(r.selection,"AND")
        self.assertNotIn('"Software"[mh]',r.query)
        self.assertNotIn('"Capital Punishment"[mh]',r.query)
        self.assertIn('"iq"[tiab]',r.query)
        self.assertIn('"intelligence"[tiab]',r.query)
        self.assertEqual(len(r.selected),2)

    def test_entry_term_bridges_dissimilar_embeddings(self):
        class SplitEncoder:
            def embed(self,labels,batch_size=32):
                for i,label in enumerate(labels):
                    yield (1.,0.,0.) if label=="heart attack" else (0.,1.,0.) if label=="myocardial infarction" else (0.,0.,1.)
        p=build_plan([row("heart attack"),row("myocardial infarction")],
                     [row("Myocardial Infarction")],SplitEncoder(),
                     mesh_metadata={"Myocardial Infarction":{"entries":["Heart Attack","Myocardial Infarction"]}})
        self.assertEqual(len(p.groups),1)
        self.assertEqual(len(p.groups[0].items),3)

    def test_cooccurrence_alone_does_not_assign_mesh(self):
        class MisleadingEncoder:
            def embed(self,labels,batch_size=32):
                for _ in labels:
                    yield (1.,0.)
        p=build_plan([row("iq"),row("intelligence tests")],
                     [row("Software")],MisleadingEncoder())
        software=next(g for g in p.groups if any(t.label=="Software" for t in g.items))
        self.assertFalse(software.eligible)

    def test_recover_temporal_cluster_even_if_iq_already_complete(self):
        rows=[row("iq"),row("Flynn effect")]+[row("concept"+str(i)) for i in range(38)]+[row("secular trends",1,"2")]
        p=build_plan(rows,[],Encoder())
        hits={'"iq"[tiab]':{"1","2"},'"Flynn effect"[tiab]':{"1"},'"secular trends"[tiab]':{"2"}}
        r=validate_plan(p,{"1","2"},FakeProbe(hits),{1:"1",2:"2"})
        self.assertEqual(r.status,"complete")
        self.assertEqual(r.selection,"AND")
        self.assertIn('"iq"[tiab]',r.query)
        self.assertIn('"Flynn effect"[tiab]',r.query)
        self.assertIn('"secular trends"[tiab]',r.query)
        self.assertEqual(len(r.selected),2)

    def test_actual_reported_harvest_structure(self):
        from cluster_validation import check_concept_integrity, CLUSTER_ENGINE_VERSION
        from concept_similarity import role
        labels=["intelligence test*","intelligence test* score*","intelligence",
                "intelligence scores","mean intelligence test","average intelligence",
                "general intelligence","test* score*","test* score change*",
                "iq test score*","score change*","iq score*","mean iq score*",
                "iq test*","iq tests measure","standardization samples","standardized test*",
                "assess*","tests measure","generational iq test","iq","analyses revealed",
                "analyses","empirical","indicators","flynn effect*","flynn","iq trends",
                "trend*","decreas*","declin*","points per decade","per decade",
                "recent evidence suggests","recent","secular trend*","ability level*",
                "abilit*","cognitive","generational"]
        mesh=["Intelligence Tests","Intelligence","Software","Cohort Studies",
              "Longitudinal Studies","Environment","Cognition","Austria","Germany",
              "Switzerland","Birth Cohort","Body Height","Capital Punishment",
              "Denmark","Educational Status","Education, Special",
              "Gene-Environment Interaction","Intellectual Disability",
              "Language","Racial Groups","Sex Factors"]
        class MisleadingEncoder:
            def embed(self,labels,batch_size=32):
                # Even identical embeddings cannot override explicit concept
                # conflicts or admit a role-incompatible MeSH assignment.
                for label in labels:
                    yield (1.,0.)
        p=build_plan([row(x) for x in labels],[row(x) for x in mesh],MisleadingEncoder(),
                     mesh_metadata={"Software":{"scope":"Computer programs"}})
        check_concept_integrity(p.groups)
        iq_groups=[g for g in p.groups if any(role(t.label)=="intelligence" for t in g.items)]
        self.assertEqual(len(iq_groups),1)
        self.assertIn("iq",{t.label for t in iq_groups[0].items})
        self.assertIn("intelligence",{t.label for t in iq_groups[0].items})
        self.assertNotIn("Software",{t.label for t in iq_groups[0].items})
        self.assertNotIn("generational iq test",{t.label for t in iq_groups[0].items})
        self.assertTrue(CLUSTER_ENGINE_VERSION.startswith("3.4"))
    def test_ace_radicalization_question_preserves_two_facets(self):
        q="How is the link between adverse childhood experiences (ACEs) and extremist radicalization explained in the existing literature, and what psychological processes are discussed as vulnerability factors for extremist radicalization?"
        labels=["extremism","violent extremism","counter* violent extremism","extremist*",
                "violent extremist*","extremist attitudes","extremist outcomes",
                "extremist groups","extremist acts","extremist ideolog*","radicalization",
                "radicalization process*","adverse childhood experiences","childhood experiences",
                "adverse childhood","childhood","childhood adversity","violent radicalization",
                "violent","radicalisation","radicalized","radicalized individuals",
                "psychological","psychological vulnerabilities","abuse","violence","radical",
                "radicalised","radicalised youth*","terrorist*","terrorist violence","youth*",
                "adolescent*","experience*","militant extremist","militant*","mental health",
                "psychopathological","adverse","trauma*"]
        mesh=["Adverse Childhood Experiences","Violence","Adolescent Behavior","Mental Disorders","Mental Health"]
        p=build_plan([row(x) for x in labels],[row(x) for x in mesh],question=q)
        groups=[g for g in p.groups if g.required]
        self.assertEqual(len(groups),2)
        self.assertIn('"Adverse Childhood Experiences"[mh]',groups[0].clauses())
        self.assertIn('"childhood adversity"[tiab]',groups[0].clauses())
        self.assertIn('"radicalisation"[tiab]',groups[1].clauses())
        self.assertIn('"extremist*"[tiab]',groups[1].clauses())
        for g in groups:
            self.assertNotIn('"violent"[tiab]',g.clauses())
            self.assertNotIn('"childhood"[tiab]',g.clauses())
            self.assertNotIn('"psychological"[tiab]',g.clauses())
        hits={c:{"1"} for c in groups[0].clauses()}
        hits.update({c:{"1","2"} for c in groups[1].clauses()})
        r=validate_plan(p,{"1","2"},FakeProbe(hits))
        self.assertEqual(r.selection,"AND")
        self.assertEqual(r.status,"incomplete")
        self.assertEqual(r.found,{"1"})
        self.assertIn("\nAND\n",r.query)
        self.assertNotIn('"Violence"[mh]',r.query)
        self.assertNotIn('"extremist*"[tiab]',r.final_blocks[0])
        self.assertNotIn('"Adverse Childhood Experiences"[mh]',r.final_blocks[1])

if __name__=="__main__":
    unittest.main()
