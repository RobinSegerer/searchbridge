"""Streamlit Research Discovery Lab."""
from datetime import date
from urllib.parse import urlencode
import json
import re
import altair as alt
import pandas as pd
import streamlit as st
from research_discovery import VERSION, run_discovery, harvest_candidates
from pubmed_proximity import fetch_pubmed_candidates
from mesh_expansion import lookup_exact_descriptor, MeSHError
from term_harvesting import ranked_mesh, COMMON_CHECK_TAGS
from semantic_ranking import load_fastembed_model, EmbeddingError
from seed_recall import PubMedProbe
from server_secrets import secret

@st.cache_resource(show_spinner=False)
def _encoder():
    return load_fastembed_model()

@st.cache_data(ttl=3600,show_spinner=False)
def _suggest_descriptors(text):
    """Nominate observed MeSH headings from a small topical PubMed sample.
    These are suggestions, not automatic synonym mappings. Final input is
    always verified through exact NLM descriptor lookup."""
    words=re.findall(r"[^\W_]+",text,flags=re.UNICODE)
    if not words or len(words)>20 or len(text)>300:
        raise ValueError("Enter a short concept or phrase.")
    phrase=" ".join(words)
    query='("'+phrase+'"[tiab] OR ('+" AND ".join('"'+w+'"[tiab]' for w in words)+')) AND medline[sb]'
    retrieval=fetch_pubmed_candidates(query,100,secret("NCBI_EMAIL"),secret("NCBI_API_KEY"))
    rows=ranked_mesh(retrieval.records,top_n=30,exclude_check_tags=True).rows
    return [(r["MeSH descriptor"],r["Indexed records"]) for r in rows
            if r["MeSH descriptor"].casefold() not in COMMON_CHECK_TAGS][:15]

def _apply_descriptor(slot):
    key="discovery_"+slot
    selected=st.session_state.get("discovery_suggest_"+slot)
    if selected:
        st.session_state[key]=selected
        st.session_state.pop("discovery_suggestions_"+slot,None)

def _find_candidates(slot,raw):
    if not raw.strip():
        return
    try:
        _,label=lookup_exact_descriptor(raw.strip())
        rows=[(label,None)]
    except MeSHError:
        rows=_suggest_descriptors(raw.strip())
    st.session_state["discovery_suggestions_"+slot]=(raw.strip(),rows)

def _csv(label,rows,name):
    if rows:
        st.download_button(label,pd.DataFrame(rows).to_csv(index=False).encode("utf-8-sig"),
                           name,"text/csv",key="discovery_"+name)

def _pubmed(q):
    return "https://pubmed.ncbi.nlm.nih.gov/?"+urlencode({"term":q})

def _table(rows,cols):
    if not rows:
        st.info("No measured candidates available.")
        return
    data=pd.DataFrame(rows)
    st.dataframe(data[[c for c in cols if c in data]],hide_index=True,use_container_width=True,
                 column_config={c:st.column_config.NumberColumn(c,format="%.2f")
                                for c in ("Expected non-review","Primary residual","Primary gap score","Expected syntheses","Review deficit","Review opportunity score","Semantic similarity","Species overlap","Age overlap") if c in data})

def _details(rows,key):
    if not rows:return
    i=st.selectbox("Inspect candidate",list(range(len(rows))),format_func=lambda i:rows[i]["A"]+" + "+rows[i]["B"],key=key)
    r=rows[i]
    a,b=st.columns(2)
    a.metric("Non-review records",r["Non-review records"] if r["Non-review records"] is not None else "Not verified")
    b.metric("Evidence synthesis filter hits",r["Evidence syntheses"] if r["Evidence syntheses"] is not None else "Not verified")
    st.caption("These are bibliographic counts, not screened eligible studies or verified reviews.")
    st.markdown("[Open non-review records in PubMed]("+_pubmed(r["Primary query"])+") · [Open evidence syntheses]("+_pubmed(r["Review query"])+")")
    if r.get("Broader review query"):
        st.markdown("[Check broader MeSH + literal TIAB review search]("+_pubmed(r["Broader review query"])+")")
    with st.expander("Exact PubMed queries",expanded=False):
        st.code(r["Primary query"],language="text")
        st.code(r["Review query"],language="text")
        if r.get("Broader review query"):
            st.code(r["Broader review query"],language="text")

def _network(out):
    if not out.edges:return
    import math
    network_terms=[r for r in out.terms if r.get("Anchor") or r.get("Selected candidate",True)]
    nodes=[r["MeSH"] for r in network_terms]
    # Deterministic circular layout; no suggestion that spatial distances
    # are semantic distances. Anchor nodes are distinguished.
    positions={t:(math.cos(2*math.pi*i/len(nodes)),math.sin(2*math.pi*i/len(nodes))) for i,t in enumerate(nodes)}
    edge_rows=[]
    for r in out.edges[:100]:
        a,b=r["A"],r["B"]
        x,y=positions[a]; x2,y2=positions[b]
        edge_rows.append(dict(r,x=x,y=y,x2=x2,y2=y2))
    n=pd.DataFrame([dict(r,x=positions[r["MeSH"]][0],y=positions[r["MeSH"]][1]) for r in network_terms])
    edges=alt.Chart(pd.DataFrame(edge_rows)).mark_rule(opacity=.35).encode(
        x=alt.X("x:Q",axis=None),y=alt.Y("y:Q",axis=None),
        x2="x2:Q",y2="y2:Q",strokeWidth=alt.StrokeWidth("Sample co-occurrence:Q",scale=alt.Scale(range=[.4,5]),legend=None),
        tooltip=["A:N","B:N","Sample co-occurrence:Q"])
    points=alt.Chart(n).mark_circle(opacity=.9).encode(x=alt.X("x:Q",axis=None),y=alt.Y("y:Q",axis=None),
        size=alt.Size("Sample documents:Q",scale=alt.Scale(range=[60,700])),
        color=alt.Color("Anchor:N"),tooltip=["MeSH:N","Sample documents:Q","Human-only sample:Q","Animal-only sample:Q"])
    text=alt.Chart(n).mark_text(dy=-12,fontSize=10).encode(x="x:Q",y="y:Q",text="MeSH:N")
    st.altair_chart((edges+points+text).properties(height=500).interactive(),use_container_width=True)
    st.caption("Circular display of the 100 strongest sampled co-occurrences. Distance in the drawing is not semantic distance.")

def render():
    st.subheader("Research Discovery Lab")
    st.caption("Primary Research Gaps · Systematic Review Opportunities · Review Update Opportunities")
    st.caption(VERSION+" | Exploratory PubMed/MeSH analysis; no generative AI or additional API key required.")
    with st.form("discovery_form"):
        a=st.text_input("MeSH concept A",value="Self Concept",key="discovery_a")
        b=st.text_input("MeSH concept B (optional)",value="",key="discovery_b")
        st.caption("Enter a concept in your own words or a preferred MeSH label. Use Find MeSH descriptors to choose a suitable heading. Analysis uses only verified exact descriptors ([mh:noexp]).")
        c1,c2=st.columns(2)
        end=c2.number_input("End publication year",min_value=1900,max_value=date.today().year,value=date.today().year,key="discovery_end")
        start=c1.number_input("Start publication year",min_value=1900,max_value=date.today().year,value=2010,key="discovery_start")
        sample=st.slider("Records per anchor / neighbor corpus",50,1000,300,50,key="discovery_sample")
        limit=st.slider("Candidate MeSH descriptors",5,30,12,1,key="discovery_limit")
        find=st.form_submit_button("Find MeSH descriptors")
        preview=st.form_submit_button("Preview harvested MeSH terms")
        submitted=st.form_submit_button("Discover research gaps",type="primary")
    if find:
        with st.spinner("Finding matching or related MeSH headings…"):
            for slot,raw in [("a",a),("b",b)]:
                if not raw.strip():
                    continue
                try:
                    _find_candidates(slot,raw)
                except (ValueError,RuntimeError) as exc:
                    st.warning("MeSH suggestions unavailable: "+str(exc))
    if submitted or preview:
        st.session_state.pop("discovery_result",None)
        anchors=[]
        progress=st.empty()
        probe=None
        try:
            if not a.strip():raise ValueError("Provide concept A.")
            if start>end:raise ValueError("Start year must precede or equal end year.")
            with st.spinner("Verifying MeSH descriptors and loading semantic model…"):
                missing=False
                for slot,x in [("a",a),("b",b)]:
                    if x.strip():
                        try:
                            _,label=lookup_exact_descriptor(x.strip())
                            if label not in anchors:anchors.append(label)
                        except MeSHError:
                            missing=True
                            st.warning(f"'{x}' is not an exact preferred MeSH label, or could not be verified. Choose a suggested descriptor below.")
                            _find_candidates(slot,x)
                if missing:
                    raise ValueError("Select the intended MeSH descriptors before running the analysis.")
                enc=None
                if submitted:
                    try:
                        enc=_encoder()
                    except EmbeddingError as exc:
                        st.warning("Semantic model unavailable. Continuing with observed counts: "+str(exc))
            email,api_key=secret("NCBI_EMAIL"),secret("NCBI_API_KEY")
            probe=PubMedProbe(email=email,api_key=api_key,budget=360)
            def fetch(q,n):
                return fetch_pubmed_candidates(q,n,email,api_key)
            if preview:
                out,_,pool=harvest_candidates(anchors,int(start),int(end),int(sample),int(limit),fetch,progress.info)
                out.model={"Status":"Harvesting preview only","Selected candidates":len(pool)}
            else:
                out=run_discovery(anchors,int(start),int(end),int(sample),int(limit),probe,fetch,enc,progress=progress.info)
            st.session_state["discovery_result"]=out
        except (ValueError,MeSHError,EmbeddingError,RuntimeError) as exc:
            st.error(str(exc))
        finally:
            if probe is not None:probe.close()
            progress.empty()
    for slot,raw in [("a",a),("b",b)]:
        saved=st.session_state.get("discovery_suggestions_"+slot)
        if not saved or saved[0]!=raw.strip():
            continue
        _,options=saved
        if options:
            counts=dict(options)
            st.selectbox("Suggested MeSH descriptors for concept "+slot.upper(),list(counts),
                         format_func=lambda t: t if counts[t] is None else f"{t} ({counts[t]} sampled records)",
                         key="discovery_suggest_"+slot)
            st.button("Use selected descriptor for "+slot.upper(),key="discovery_apply_"+slot,on_click=_apply_descriptor,args=(slot,))
            st.caption("Related headings from a PubMed sample are suggestions, not confirmed synonyms. Check the intended meaning before choosing.")
        else:
            st.info("No candidate headings found. Try a shorter phrase or another synonym.")
    out=st.session_state.get("discovery_result")
    if out is None:return
    st.markdown("**"+ " + ".join(out.anchors)+f" · {out.start}–{out.end}**")
    if out.error:st.warning("Analysis incomplete: "+out.error)
    if out.warnings:
        with st.expander("PubMed query diagnostics (including failed counts)"):
            st.code("\n".join(out.warnings),language="text")
    if out.complete:st.success("Pair count analysis completed.")
    st.caption(f"{out.calls} live PubMed count requests. Network features use relevance-sorted samples; count queries use unrestricted matching records in the stated date range and MEDLINE scope.")
    st.markdown("#### Harvested MeSH candidates")
    st.caption("Actual descriptors from retrieved MeSH-indexed records, before semantic filtering. Anchor co-occurrences count unique sampled records containing the candidate and at least one anchor.")
    c1,c2,c3=st.columns(3)
    anchor_samples=[r for r in out.samples if r.get("Source")=="Anchor"]
    c1.metric("Anchor records retrieved",sum(r.get("Retrieved",0) for r in anchor_samples))
    c2.metric("Anchor records with MeSH",sum(r.get("MeSH-indexed",0) for r in anchor_samples))
    c3.metric("Selected candidates",sum(bool(r.get("Selected candidate")) for r in out.terms))
    _table(out.samples,["Concept","Source","Total search hits","Retrieved","MeSH-indexed","Distinct candidate terms","Status","Query","PubMed translation"])
    candidates=[r for r in out.terms if not r.get("Anchor")]
    _table(candidates,["MeSH","Sample documents","Anchor co-occurrences","Selected candidate"])
    _csv("Download all harvested MeSH terms",candidates,"harvested_mesh.csv")
    if out.model.get("Status")=="Harvesting preview only":
        st.info("Preview complete. Use Discover research gaps to measure candidate pair counts and fit the model.")
        return
    primary,review,update,network,audit=st.tabs(["Primary Research Gaps","Systematic Review Opportunities","Review Update Opportunities","Concept Network","Methods & Audit"])
    with primary:
        st.caption("Unexpectedly weak links: compatible concept pairs with a sufficiently high model-based expected count and a negative residual.")
        rows=sorted([r for r in out.pairs if r["Primary gap score"]>0],key=lambda r:-r["Primary gap score"])
        if not rows:st.info("No qualifying negative-residual candidates in the measured panel, or insufficient calibration.")
        _table(rows,["A","B","Non-review records","Expected non-review","Primary residual","Primary gap score","Semantic similarity","Shared neighbors","Species overlap","Age overlap"])
        if out.pairs:
            data=pd.DataFrame(out.pairs)
            if data["Expected non-review"].notna().any():
                chart=alt.Chart(data).mark_circle(size=80).encode(
                    x=alt.X("Expected non-review:Q",scale=alt.Scale(type="symlog"),title="Expected non-review records"),
                    y=alt.Y("Non-review records:Q",scale=alt.Scale(type="symlog"),title="Observed non-review records"),
                    color=alt.Color("Compatible:N"),tooltip=["A:N","B:N","Non-review records:Q","Expected non-review:Q","Primary residual:Q","Primary gap score:Q"])
                maxv=max(1.,float(data["Expected non-review"].max()),float(data["Non-review records"].max()))
                diagonal=alt.Chart(pd.DataFrame({"x":[0,maxv],"y":[0,maxv]})).mark_line(strokeDash=[5,4],color="gray").encode(x="x:Q",y="y:Q")
                st.altair_chart((chart+diagonal).properties(height=330),use_container_width=True)
        _details(rows,"discovery_primary_detail")
        if out.bridges:
            st.markdown("#### Three-concept bridges")
            st.caption("Measured bilateral and triple co-occurrences. A small triple count is a hypothesis lead, not proof of mediation or a gap.")
            _table(out.bridges,["Candidate","A + candidate","B + candidate","A + B + candidate","Evidence syntheses"])
            _csv("Download bridge candidates",out.bridges,"bridges.csv")
        _csv("Download primary gap candidates",rows,"primary_gaps.csv")
    with review:
        st.caption("Explore the measured co-occurrence counts and evidence synthesis hits first. The contextual expectation model adds an optional ranking bonus; it never hides measured pairs.")
        measured=[r for r in out.pairs if r["Non-review records"] is not None and r["Evidence syntheses"] is not None]
        observed=[r for r in measured if r["Non-review records"]>0]
        gaps=[r for r in measured if r["Non-review records"]>=10 and r["Evidence syntheses"]==0]
        c1,c2,c3=st.columns(3)
        c1.metric("Pairs with both counts",f"{len(measured)}/{len(out.pairs)}")
        c2.metric("Pairs with non-review records",len(observed))
        c3.metric("≥10 records, no synthesis hits",len(gaps))
        if not out.pairs:
            st.warning("No candidate pairs could be constructed. Check the sample retrieval and the error above; this does not mean no review opportunities exist.")
        elif not measured:
            st.warning("No pair has both counts verified. Partial counts and the actual queries remain visible below. Missing counts are not zero.")
        elif not observed:
            st.info("All verified pairs have zero non-review hits in the selected MEDLINE/date scope. Try a broader date range or another MeSH descriptor.")
        min_records=st.number_input("Minimum non-review records (display filter)",min_value=0,max_value=100000,value=0,step=5,key="discovery_review_min")
        zero_only=st.checkbox("Show only pairs with zero verified synthesis hits",value=False,key="discovery_review_zero")
        rows=[r for r in out.pairs if (r["Non-review records"] is None and not zero_only and min_records==0)
              or (r["Non-review records"] is not None and r["Non-review records"]>=min_records
                  and (not zero_only or r["Evidence syntheses"]==0))]
        rows.sort(key=lambda r:(r["Review opportunity score"] is None,
                     -(r["Review opportunity score"] or 0),-(r["Non-review records"] or 0),
                     -(r.get("All indexed records") or 0),r["A"],r["B"]))
        _table(rows,["A","B","Sample co-occurrence","All indexed records","Non-review records","Evidence syntheses",
                     "Review burden (%)","Expected non-review","Primary residual","Expected syntheses","Review deficit",
                     "Review opportunity score","Review ranking basis","Species conflict","Systematic review hits","Meta-analysis hits",
                     "Scoping review hits","Protocol hits","Broader review hits"])
        if not rows and out.pairs:
            st.info("No pairs satisfy the current display filter. Reset the filter to inspect all measured and partial counts.")
        if measured:
            chart=alt.Chart(pd.DataFrame(measured)).mark_circle(size=90).encode(
                x=alt.X("Non-review records:Q",scale=alt.Scale(type="symlog")),
                y=alt.Y("Evidence syntheses:Q",scale=alt.Scale(type="symlog")),
                color=alt.Color("Review opportunity score:Q"),tooltip=["A:N","B:N","Non-review records:Q","Evidence syntheses:Q","Review opportunity score:Q"])
            st.altair_chart(chart.properties(height=320),use_container_width=True)
        st.caption("Ranking starts with log(1 + non-review count) / (1 + synthesis hits), then rewards unexpectedly high co-occurrence and a shortage of syntheses relative to local peers when these estimates are available. A zero synthesis count is a lead, not proof of a review gap. Filter hits are not screened studies or confirmed reviews.")
        _details(rows,"discovery_review_detail")
        _csv("Download review opportunities",rows,"review_opportunities.csv")
    with update:
        rows=sorted([r for r in out.pairs if r.get("Latest synthesis publication year") is not None],key=lambda r:-(r.get("Non-review records after latest review year") or 0))
        st.caption("Among up to eight shortlisted pairs: number of non-review records published in calendar years after the latest synthesis publication year. This is NOT a count since the last search date; verify the actual review search date and scope before proposing an update.")
        _table(rows,["A","B","Evidence syntheses","Latest synthesis publication year","Non-review records after latest review year","Broader review hits"])
        _details(rows,"discovery_update_detail")
        _csv("Download update candidates",rows,"review_updates.csv")
    with network:
        _network(out)
        _table(out.terms,["MeSH","Sample documents","Anchor","Human-only sample","Animal-only sample"])
        _table(out.edges,["A","B","Sample co-occurrence"])
        _csv("Download network nodes",out.terms,"nodes.csv")
        _csv("Download network edges",out.edges,"edges.csv")
    with audit:
        st.markdown("**Model**")
        st.json(out.model)
        st.caption("Ridge Poisson regression with independence offset, semantic similarity, resource allocation (shared neighbors), species and age overlap; calibration pairs exclude the anchors. Dispersion scales residuals. No calibrated significance or historical validation is claimed. Sampled context and candidate selection can bias expectations. The review score starts with a count-based ranking and adds bonuses for a positive primary residual and local synthesis deficit when available.")
        _table(out.samples,["Concept","Source","Total search hits","Retrieved","MeSH-indexed","Query"])
        _csv("Download sample provenance",out.samples,"samples.csv")
        _csv("Download all measured pairs and queries",out.pairs,"all_pairs.csv")
        st.download_button("Download full JSON audit",json.dumps({"anchors":out.anchors,"start":out.start,"end":out.end,"model":out.model,"samples":out.samples,"terms":out.terms,"edges":out.edges,"pairs":out.pairs,"bridges":out.bridges,"warnings":out.warnings,"error":out.error,"complete":out.complete},ensure_ascii=False,indent=2),"research_discovery_audit.json","application/json",key="discovery_json")
        if out.warnings:st.warning("\n".join(out.warnings))
