"""Explicit staged workflow for ontology-based research discovery."""
from datetime import date
from urllib.parse import urlencode
import copy
import json
import pandas as pd
import streamlit as st
import altair as alt
from mesh_tree_discovery import (VERSION,harvest_landscape,measure_landscape,measure_missing,
    missing_neighbors,relevant_parents,child_positions,label_positions,branch_labels)
from mesh_expansion import lookup_exact_descriptor,MeSHError
from pubmed_proximity import fetch_pubmed_candidates
from research_discovery_ui import _suggest_descriptors
from seed_recall import PubMedProbe
from server_secrets import secret

@st.cache_data(ttl=86400,show_spinner=False)
def _positions(labels):return label_positions(labels)
@st.cache_data(ttl=86400,show_spinner=False)
def _names(trees):return branch_labels(trees)
@st.cache_data(ttl=86400,show_spinner=False)
def _children(parents):return child_positions(parents)
def _csv(label,rows,filename):
    if rows:
        st.download_button(label,pd.DataFrame(rows).to_csv(index=False).encode("utf-8-sig"),
                           filename,"text/csv",key="tree_"+filename)
def _table(rows,cols):
    if not rows:
        st.info("No entries for this selection.")
        return
    df=pd.DataFrame(rows)
    st.dataframe(df[[c for c in cols if c in df]],hide_index=True,use_container_width=True)
def _url(q):return "https://pubmed.ncbi.nlm.nih.gov/?"+urlencode({"term":q})
def _links(row):
    for name,q in [("Non-review records",row.get("Non-review query")),("Systematic reviews / meta-analyses",row.get("Review query"))]:
        if q:
            st.markdown("["+name+" in PubMed]("+_url(q)+")")
            with st.expander("Query — "+name):
                st.code(q,language="text")
def _probe(budget):
    return PubMedProbe(email=secret("NCBI_EMAIL"),api_key=secret("NCBI_API_KEY"),budget=budget)
def _sort(rows,key):
    return sorted(rows,key=lambda r:(r.get(key) is None,-(r.get(key) or 0),r.get("MeSH",r.get("Cluster",""))))

def _apply(slot):
    value=st.session_state.get("tree_suggestion_"+slot)
    if value:
        st.session_state["tree_anchor_"+slot]=value
        st.session_state.pop("tree_suggestions_"+slot,None)

def render():
    st.subheader("Research Discovery Lab")
    st.caption(VERSION+" | 1. Harvest → 2. Map to official MeSH branches → 3. Measure review coverage → 4. Explore missing neighboring concepts")
    st.markdown("The MeSH hierarchy defines the clusters. No embeddings, statistical clustering or generative AI are used.")
    with st.form("tree_harvest_form"):
        a=st.text_input("Target MeSH descriptor",value="Adverse Childhood Experiences",key="tree_anchor_a")
        b=st.text_input("Second target descriptor (optional, AND)",value="",key="tree_anchor_b")
        c,d=st.columns(2)
        start=c.number_input("Start publication year",1900,date.today().year,2010,key="tree_start")
        end=d.number_input("End publication year",1900,date.today().year,date.today().year,key="tree_end")
        sample=st.slider("Number of PubMed records to harvest",50,1000,300,50,key="tree_sample")
        limit=st.slider("Top harvested descriptors to measure",10,80,40,10,key="tree_limit")
        depth=st.selectbox("MeSH branch depth",options=[1,2,3,4],index=1,
            format_func=lambda n:{1:"1 — broad headings",2:"2 — thematic branches (recommended)",3:"3 — more specific branches",4:"4 — fine-grained branches"}[n],key="tree_depth")
        st.caption("The target corpus uses exact non-exploded MeSH headings and the chosen publication period. A second target restricts the corpus using AND. Common check tags are excluded from the candidate list.")
        find=st.form_submit_button("Find MeSH descriptors")
        harvest=st.form_submit_button("1. Harvest and map MeSH terms",type="primary")
    if find or harvest:
        anchors=[]
        errors=[]
        for slot,value in [("a",a),("b",b)]:
            if not value.strip():continue
            try:
                _,label=lookup_exact_descriptor(value.strip())
                anchors.append(label)
                if find:st.session_state["tree_suggestions_"+slot]=(value.strip(),[label])
            except MeSHError as exc:
                if harvest:errors.append(str(exc))
                try:
                    suggestions=_suggest_descriptors(value.strip())
                    st.session_state["tree_suggestions_"+slot]=(value.strip(),[t for t,_ in suggestions])
                except (ValueError,RuntimeError) as exc:
                    st.warning("Descriptor suggestions unavailable: "+str(exc))
        if harvest:
            st.session_state.pop("tree_landscape",None)
            st.session_state.pop("tree_missing_options",None)
            st.session_state.pop("tree_missing_results",None)
            try:
                if not a.strip():raise ValueError("Enter a target descriptor.")
                if errors:raise ValueError("Select verified MeSH descriptors below before harvesting.")
                with st.spinner("Retrieving indexed records and assigning official tree numbers…"):
                    out=harvest_landscape(anchors,int(start),int(end),sample,limit,depth,
                      lambda q,n:fetch_pubmed_candidates(q,n,secret("NCBI_EMAIL"),secret("NCBI_API_KEY")),
                      positions_fn=lambda labels:_positions(tuple(labels)),labels_fn=lambda trees:_names(tuple(trees)))
                st.session_state["tree_landscape"]=out
            except (ValueError,RuntimeError) as exc:st.error(str(exc))
    for slot,value in [("a",a),("b",b)]:
        saved=st.session_state.get("tree_suggestions_"+slot)
        if saved and saved[0]==value.strip():
            if saved[1]:
                st.selectbox("Suggested heading for "+slot.upper(),saved[1],key="tree_suggestion_"+slot)
                st.button("Use selected heading for "+slot.upper(),key="tree_use_"+slot,on_click=_apply,args=(slot,))
                st.caption("Related MeSH headings are not necessarily synonyms. Choose the intended concept.")
            else:st.info("No suggestions found for "+value)
    out=st.session_state.get("tree_landscape")
    if out is None:return
    st.divider()
    st.markdown("### 1. Co-occurrence explorer")
    st.caption("Target: "+" AND ".join(out.anchors)+f" | {out.start}–{out.end} | Tree depth {out.depth}")
    a1,a2,a3,a4=st.columns(4)
    a1.metric("PubMed hits",out.sample.get("PubMed total",0))
    a2.metric("Retrieved records",out.sample.get("Retrieved",0))
    a3.metric("Indexed records",out.sample.get("MeSH-indexed",0))
    a4.metric("Distinct candidates",out.sample.get("Distinct candidate descriptors",0))
    st.caption("Candidate frequencies describe the relevance-sorted sample. The selected top terms receive exact unrestricted counts within the date and MEDLINE scope in step 3.")
    with st.expander("Harvest query and translation"):
        st.code(out.query,language="text")
        st.code(out.sample.get("Translation",""),language="text")
    _table(out.terms,["MeSH","Sample co-occurrence","Selected","Tree numbers","Clusters","Global non-review","Non-review co-occurrence","Expected (independence)","Observed / expected"])
    _csv("Download harvested terms",out.terms,"mesh_harvest.csv")
    st.markdown("### 2. Official MeSH clusters")
    st.caption("The first N levels of each tree number define a cluster. A descriptor may belong to multiple branches. Unmapped terms remain in the term table; no branch is guessed.")
    _table(out.clusters,["Tree","Cluster","Descriptors","Members","Non-review co-occurrence","Systematic review / meta-analysis"])
    if not out.groups:
        st.warning("No official tree clusters could be assigned. Inspect the diagnostic information below; the harvested terms are retained.")
    if not out.terms:
        st.warning("No candidate descriptors were harvested. Check the target and date range.")
    if out.terms and st.button("3. Count co-occurrences and review coverage",type="primary",key="tree_measure"):
        progress=st.empty()
        probe=_probe(650)
        try:
            updated=copy.deepcopy(out)
            measure_landscape(updated,probe,progress.info)
            st.session_state["tree_landscape"]=updated
            st.session_state.pop("tree_missing_results",None)
            out=updated
        finally:
            probe.close()
            progress.empty()
    measured=[r for r in out.terms if r["Selected"] and "Non-review co-occurrence" in r]
    if measured:
        st.markdown("### 3. Systematic review opportunities")
        st.caption("Counts use exact MeSH co-occurrence. Cluster counts are UNION counts over harvested members, not sums; clusters may overlap. Reviews include systematic-review and meta-analysis filters, excluding recognizable protocols. Remaining articles are non-review records, not screened primary studies.")
        clusters=_sort(out.clusters,"Systematic review / meta-analysis")
        _table(clusters,["Tree","Cluster","Descriptors","Non-review co-occurrence","Systematic review / meta-analysis"])
        if any(r.get("Systematic review / meta-analysis") is not None for r in clusters):
            data=pd.DataFrame(clusters).dropna(subset=["Systematic review / meta-analysis"])
            st.altair_chart(alt.Chart(data).mark_bar().encode(
                y=alt.Y("Cluster:N",sort="-x"),x=alt.X("Systematic review / meta-analysis:Q"),
                tooltip=["Tree:N","Cluster:N","Non-review co-occurrence:Q","Systematic review / meta-analysis:Q"]).properties(height=max(200,min(600,25*len(data)))),use_container_width=True)
        min_n=st.number_input("Minimum non-review co-occurrences",0,100000,10,step=5,key="tree_min_n")
        only_zero=st.checkbox("Only terms without verified systematic-review / meta-analysis hits",key="tree_only_zero")
        display=[r for r in measured if (r.get("Non-review co-occurrence") or 0)>=min_n and
                 (not only_zero or r.get("Systematic review / meta-analysis")==0)]
        display.sort(key=lambda r:(r.get("Systematic review / meta-analysis") is None,
            r.get("Systematic review / meta-analysis") or 0,-(r.get("Non-review co-occurrence") or 0),r["MeSH"]))
        _table(display,["MeSH","Clusters","Non-review co-occurrence","Systematic review / meta-analysis",
                        "Expected (independence)","Observed / expected","Review fraction (%)"])
        _csv("Download term review coverage",measured,"mesh_review_coverage.csv")
        _csv("Download cluster review coverage",clusters,"cluster_review_coverage.csv")
    if out.groups:
        st.markdown("### 4. Explore a thematic cluster")
        tree=st.selectbox("MeSH branch",list(out.groups),
            format_func=lambda k:next((r["Cluster"]+" ("+k+")" for r in out.clusters if r["Tree"]==k),k),key="tree_cluster")
        members=out.groups[tree]
        st.caption("Official branch membership for harvested terms. Sort by review count to see established review topics; sort by non-review co-occurrence to identify under-synthesized topics.")
        selected_terms=[r for r in out.terms if r["MeSH"] in members]
        _table(_sort(selected_terms,"Systematic review / meta-analysis"),["MeSH","Tree numbers","Sample co-occurrence",
            "Non-review co-occurrence","Systematic review / meta-analysis","Observed / expected"])
        if measured:
            term=st.selectbox("Inspect measured concept",members,key="tree_term_inspect")
            row=next(r for r in selected_terms if r["MeSH"]==term)
            _links(row)
            cluster=next(r for r in out.clusters if r["Tree"]==tree)
            st.markdown("**Cluster-level search strings**")
            _links(cluster)
        st.markdown("#### Missing elements in this branch")
        st.caption("Search official immediate siblings and children of the harvested terms. Candidates absent from the measured panel are not automatically gaps: verify them in the full PubMed scope first.")
        if st.button("Find neighboring MeSH descriptors",key="tree_find_neighbors"):
            try:
                with st.spinner("Reading official MeSH tree relationships…"):
                    parents=relevant_parents(tree,{t:out.positions[t] for t in members})
                    children=_children(tuple(parents))
                    rows=missing_neighbors(tree,{t:out.positions[t] for t in members},children,
                        exclude=out.anchors+[r["MeSH"] for r in out.terms])
                    # Include terms already seen in the sample but not measured:
                    # they are also useful as low-frequency neighbors.
                    if not rows:
                        rows=missing_neighbors(tree,{t:out.positions[t] for t in members},children,
                            exclude=out.anchors+[r["MeSH"] for r in out.terms if r["Selected"]])
                st.session_state["tree_missing_options"]=(tree,rows)
                st.session_state.pop("tree_missing_results",None)
            except (ValueError,RuntimeError) as exc:st.warning("Official neighbor lookup unavailable: "+str(exc))
        options=st.session_state.get("tree_missing_options")
        if options and options[0]==tree:
            rows=options[1]
            _table(rows,["MeSH","Tree positions","Neighbor of","Related observed terms"])
            if rows:
                labels=[r["MeSH"] for r in rows]
                chosen=st.multiselect("Select up to 25 neighboring concepts to verify",labels,
                    default=labels[:min(10,len(labels))],max_selections=25,key="tree_missing_select_"+tree)
                if st.button("Measure missing elements",key="tree_measure_missing",disabled=not measured or not chosen):
                    p=_probe(100)
                    msg=st.empty()
                    try:
                        results=measure_missing(out,tree,[r for r in rows if r["MeSH"] in chosen],p,msg.info)
                        st.session_state["tree_missing_results"]=(tree,results)
                    finally:
                        p.close()
                        msg.empty()
                if not measured:st.info("Run step 3 first to establish the cluster comparison counts.")
            else:st.info("No unmeasured direct siblings or children were found in this branch.")
        result=st.session_state.get("tree_missing_results")
        if result and result[0]==tree:
            rows=result[1]
            st.caption("Peer expectation = independence expectation × median observed/expected ratio among at least two measured cluster members, capped by marginal counts. This is an exploratory benchmark, not a significance test.")
            _table(rows,["MeSH","Neighbor of","Global non-review","Non-review co-occurrence","Expected (independence)",
                "Expected (cluster peer baseline)","Observed / peer expected","Systematic review / meta-analysis","Gap status"])
            if rows:
                name=st.selectbox("Inspect neighboring concept",[r["MeSH"] for r in rows],key="tree_missing_inspect")
                _links(next(r for r in rows if r["MeSH"]==name))
            _csv("Download missing-element analysis",rows,"mesh_missing_elements.csv")
    with st.expander("Methods, limitations and diagnostics"):
        st.markdown("Counts are bibliographic records, not eligible studies. Candidate nomination is sample-dependent; current MeSH tree placement is used for the selected historical period. Exact non-exploded headings omit broader, narrower and unindexed literature. MeSH indexing conventions can generate apparent gaps. A zero review count is not proof of absence: verify with synonym-expanded TIAB searches and other databases.")
        if out.errors:st.dataframe(out.errors,hide_index=True,use_container_width=True)
        st.download_button("Download landscape audit",json.dumps(vars(out),ensure_ascii=False,indent=2),
                           "mesh_landscape_audit.json","application/json",key="tree_audit")
