"""Four-table MeSH co-occurrence explorer."""
from datetime import date
from urllib.parse import urlencode
import json
import pandas as pd
import streamlit as st
from mesh_tree_discovery import (VERSION,simple_landscape,zero_branch_terms,
    full_branch_members,label_positions,branch_labels)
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
def _members(tree):return full_branch_members(tree)
def _csv(label,rows,filename):
    if rows:
        st.download_button(label,pd.DataFrame(rows).to_csv(index=False).encode("utf-8-sig"),
                           filename,"text/csv",key="tree_simple_"+filename)
def _table(rows,cols):
    if not rows:
        st.info("No entries for this selection.")
        return
    df=pd.DataFrame(rows)
    st.dataframe(df[[c for c in cols if c in df]],hide_index=True,use_container_width=True)
def _url(q):return "https://pubmed.ncbi.nlm.nih.gov/?"+urlencode({"term":q})
def _probe(budget):
    return PubMedProbe(email=secret("NCBI_EMAIL"),api_key=secret("NCBI_API_KEY"),budget=budget)
def _sort(rows,key):
    return sorted(rows,key=lambda r:(r.get(key) is None,-(r.get(key) or 0),r.get("MeSH",r.get("Cluster",""))))
def _apply(slot):
    value=st.session_state.get("tree_simple_suggestion_"+slot)
    if value:
        st.session_state["tree_simple_anchor_"+slot]=value
        st.session_state.pop("tree_simple_suggestions_"+slot,None)

def render():
    st.subheader("Research Discovery Lab")
    st.caption(VERSION)
    with st.form("tree_simple_form"):
        a=st.text_input("Target MeSH descriptor",value="Adverse Childhood Experiences",key="tree_simple_anchor_a")
        b=st.text_input("Second target descriptor (optional, AND)",value="",key="tree_simple_anchor_b")
        with st.expander("Search settings"):
            c,d=st.columns(2)
            start=c.number_input("Start publication year",1900,date.today().year,1900,key="tree_simple_start")
            end=d.number_input("End publication year",1900,date.today().year,date.today().year,key="tree_simple_end")
            sample=st.select_slider("Maximum records to harvest",options=[100,300,500,1000,2000,5000,10000],value=1000,key="tree_simple_sample")
            limit=st.slider("Top MeSH descriptors to measure",10,150,50,10,key="tree_simple_limit")
            depth=st.selectbox("MeSH cluster depth",options=[1,2,3,4],index=0,
                format_func=lambda n:{1:"1 — broad branches (e.g. F01)",2:"2 — thematic sub-branches",3:"3 — more specific",4:"4 — fine-grained"}[n],key="tree_simple_depth")
        find=st.form_submit_button("Find MeSH descriptors")
        run=st.form_submit_button("Analyse MeSH co-occurrences",type="primary")
    if find or run:
        anchors=[]
        errors=[]
        for slot,value in [("a",a),("b",b)]:
            if not value.strip():continue
            try:
                _,label=lookup_exact_descriptor(value.strip())
                anchors.append(label)
                if find:st.session_state["tree_simple_suggestions_"+slot]=(value.strip(),[label])
            except MeSHError as exc:
                if run:errors.append(str(exc))
                try:
                    suggestions=_suggest_descriptors(value.strip())
                    st.session_state["tree_simple_suggestions_"+slot]=(value.strip(),[t for t,_ in suggestions])
                except (ValueError,RuntimeError) as exc:
                    st.warning("Descriptor suggestions unavailable: "+str(exc))
        if run:
            st.session_state.pop("tree_simple_result",None)
            st.session_state.pop("tree_simple_missing",None)
            progress=st.empty()
            probe=None
            try:
                if not a.strip():raise ValueError("Enter a target descriptor.")
                if errors:raise ValueError("Choose verified MeSH descriptors below.")
                if int(start)>int(end):raise ValueError("Start year must not exceed end year.")
                probe=_probe(1200)
                out=simple_landscape(anchors,int(start),int(end),sample,limit,depth,
                  lambda q,n:fetch_pubmed_candidates(q,n,secret("NCBI_EMAIL"),secret("NCBI_API_KEY")),
                  probe,positions_fn=lambda labels:_positions(tuple(labels)),
                  labels_fn=lambda trees:_names(tuple(trees)),progress=progress.info)
                st.session_state["tree_simple_result"]=out
            except (ValueError,RuntimeError) as exc:st.error(str(exc))
            finally:
                if probe:probe.close()
                progress.empty()
    for slot,value in [("a",a),("b",b)]:
        saved=st.session_state.get("tree_simple_suggestions_"+slot)
        if saved and saved[0]==value.strip():
            if saved[1]:
                st.selectbox("Suggested MeSH heading for "+slot.upper(),saved[1],key="tree_simple_suggestion_"+slot)
                st.button("Use selected heading for "+slot.upper(),key="tree_simple_use_"+slot,on_click=_apply,args=(slot,))
            else:st.info("No suggestions found for "+value)
    out=st.session_state.get("tree_simple_result")
    if out is None:return
    st.markdown("**"+" AND ".join(out.anchors)+f" | {out.start}–{out.end}**")
    st.caption(f'{out.sample.get("PubMed total",0):,} indexed PubMed hits · {out.sample.get("MeSH-indexed",0):,} unique indexed records retrieved · {out.sample.get("Distinct candidate descriptors",0):,} candidate descriptors · {out.sample.get("Selected for exact counts",0):,} selected for counting')
    if not out.sample.get("Complete indexed corpus"):
        st.caption("Candidate terms are nominated from a limited, relevance-sorted sample; their displayed co-occurrence counts are full PubMed counts in the chosen scope.")
    else:
        st.caption("The full indexed corpus was retrieved. Co-occurrences are counted from unique records.")
    if out.errors:
        st.warning("Some queries or tree lookups could not be verified. Missing counts are blank, never zero. See diagnostics below.")
    measured=[r for r in out.terms if r.get("Selected")]
    tabs=st.tabs(["1. MeSH terms","2. MeSH clusters","3. Systematic reviews","4. Missing MeSH terms"])
    with tabs[0]:
        st.caption("Target AND individual MeSH descriptor. Counts include all publication types.")
        rows=_sort(measured,"Co-occurrences")
        _table(rows,["MeSH","Co-occurrences","Clusters"])
        _csv("Download measured MeSH terms",rows,"mesh_terms.csv")
        if len(out.terms)>len(measured):
            with st.expander("All harvested terms (sample frequencies)"):
                _table(out.terms,["MeSH","Sample co-occurrence","Selected"])
                _csv("Download all harvested terms",out.terms,"mesh_sample.csv")
    with tabs[1]:
        st.caption("Target AND (observed members of the MeSH branch linked by OR). Each publication counts once within a cluster; branches can overlap.")
        rows=_sort(out.clusters,"Co-occurrences")
        _table(rows,["Cluster","Tree","Co-occurrences","Descriptors","Members"])
        _csv("Download cluster counts",rows,"mesh_clusters.csv")
    with tabs[2]:
        target=" AND ".join(out.anchors)
        st.markdown("**"+target+" AND (MeSH cluster terms) AND (Systematic reviews / meta-analyses)**")
        st.caption("Each review query requires the target and at least one of the listed cluster descriptors. Counts are restricted to the same date range and MEDLINE scope.")
        st.metric("Review hits for the target alone",out.sample.get("Target review hits") if out.sample.get("Target review hits") is not None else "Not verified")
        st.caption("Every cluster review count must be no greater than this reference count.")
        clusters=_sort(out.clusters,"Systematic reviews / meta-analyses")
        _table(clusters,["Cluster","Tree","Co-occurrences","Systematic reviews / meta-analyses","Descriptors","Members"])
        _csv("Download cluster review counts",clusters,"mesh_cluster_reviews.csv")
        if clusters:
            options=[r["Tree"] for r in clusters]
            tree=st.selectbox("Review counts for terms in cluster",options,
                format_func=lambda t:next(r["Cluster"]+" ("+t+")" for r in clusters if r["Tree"]==t),key="tree_simple_review_cluster")
            terms=[r for r in measured if r["MeSH"] in out.groups[tree]]
            st.caption("Terms with zero review-filter hits appear first, ordered by co-occurrences.")
            terms.sort(key=lambda r:(r.get("Systematic reviews / meta-analyses") is None,
                r.get("Systematic reviews / meta-analyses") or 0,-(r.get("Co-occurrences") or 0),r["MeSH"]))
            _table(terms,["MeSH","Co-occurrences","Systematic reviews / meta-analyses"])
            cluster=next(r for r in clusters if r["Tree"]==tree)
            if cluster.get("Review query"):
                st.markdown("[Open exact cluster review search in PubMed]("+_url(cluster["Review query"])+")")
                with st.expander("Exact query used for this cluster",expanded=True):
                    st.code(cluster["Review query"],language="text")
            if terms:
                name=st.selectbox("Inspect review query for a single MeSH term",[r["MeSH"] for r in terms],key="tree_simple_review_term")
                term=next(r for r in terms if r["MeSH"]==name)
                st.markdown("[Open exact term review search in PubMed]("+_url(term["Review query"])+")")
                with st.expander("Exact query used for this term"):
                    st.code(term["Review query"],language="text")
            _csv("Download selected cluster term review counts",terms,"mesh_term_reviews.csv")
    with tabs[3]:
        st.caption("Official descriptors anywhere below the selected tree position (including the root), with verified zero target co-occurrences in the selected indexed PubMed corpus. Not merely absent from the harvested sample.")
        if out.groups:
            ordered=_sort(out.clusters,"Co-occurrences")
            tree=st.selectbox("MeSH cluster to check",[r["Tree"] for r in ordered],
                format_func=lambda t:next(r["Cluster"]+" ("+t+")" for r in ordered if r["Tree"]==t),key="tree_simple_missing_cluster")
            if st.button("Find all missing terms in this cluster",type="primary",key="tree_simple_check_missing"):
                progress=st.empty()
                p=None
                try:
                    with st.spinner("Loading official MeSH branch…"):
                        members=_members(tree)
                    if not members:raise ValueError("No official descriptors returned for this branch.")
                    p=_probe(900)
                    result=zero_branch_terms(out,tree,members,p,progress.info)
                    previous=st.session_state.get("tree_simple_missing",{})
                    st.session_state["tree_simple_missing"]={**previous,tree:result}
                except (ValueError,RuntimeError) as exc:st.warning(str(exc))
                finally:
                    if p:p.close()
                    progress.empty()
            result=st.session_state.get("tree_simple_missing",{}).get(tree)
            if result:
                st.caption(f'{result["Official descriptors"]:,} official descriptors · {result["Zero co-occurrences"]:,} verified zero-hit terms · {result["Unverified"]:,} not verified')
                if result["Unverified"]:
                    st.warning("The check is incomplete. Unverified descriptors are excluded from the zero-hit list.")
                _table(result["Rows"],["MeSH","Co-occurrences","Tree numbers"])
                _csv("Download verified missing terms",result["Rows"],"mesh_missing_terms.csv")
        else:st.info("No official clusters available.")
    with st.expander("Queries, scope and diagnostics"):
        st.caption("Exact non-exploded MeSH, selected dates and MEDLINE-indexed records. Common check tags and some generic method headings are excluded. Current MeSH tree placement is used. Zero counts do not establish absence of research outside this indexed scope.")
        st.code(out.query,language="text")
        st.code(out.sample.get("Translation",""),language="text")
        if out.errors:st.dataframe(out.errors,hide_index=True,use_container_width=True)
        st.download_button("Download full analysis",json.dumps(vars(out),ensure_ascii=False,indent=2),
                           "mesh_analysis.json","application/json",key="tree_simple_audit")
