"""Consensus seed retrieval and evidence-based term harvesting."""
import csv
import io
import math
import re
import time
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
import requests
import streamlit as st
from server_secrets import secret
from auto_query import group_text
from seed_recall import PubMedProbe
from backward_cluster_search import run_backward, display_candidate, ranked_candidates, candidate_eligible, ENGINE_VERSION as CLUSTER_ENGINE_VERSION, HIT_CAP, DEFAULT_TIAB, DEFAULT_MESH, MAX_FINAL_CLUSTERS
from concept_similarity import load_mesh_metadata
from semantic_ranking import (load_fastembed_model, rerank_title_terms,
    EmbeddingError, MAX_EMBED_CANDIDATES)

@st.cache_data(ttl=86400, max_entries=24, show_spinner=False)
def _mesh_concept_metadata(labels):
    return load_mesh_metadata(labels)

@st.cache_resource(show_spinner=False)
def _consensus_encoder():
    return load_fastembed_model("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")

@st.cache_data(ttl=3600, max_entries=24, show_spinner=False)
def _hybrid_rows(rows, focus, mode, weight, score_key, label):
    return rerank_title_terms(rows, focus=focus, encoder=_consensus_encoder(),
        mode=mode, semantic_weight=weight, top_n=len(rows), term_key='Term',
        score_key=score_key, base_rank_label=label)

def apply_ranking(rows, focus, mode, weight, score_key, label):
    if mode == 'Statistical' or not rows:
        return rows
    pool = rows[:MAX_EMBED_CANDIDATES]
    if len(rows) > len(pool):
        st.caption(f'Semantic ranking covers the top {len(pool)} of {len(rows)} statistical candidates; the remainder is retained below them.')
    try:
        with st.spinner('Computing local semantic ranking…'):
            ranked = _hybrid_rows(pool, focus, mode.lower(), weight, score_key, label)
        return ranked + [dict(r, **{'Rank':i, 'Semantic similarity':'', 'Semantic rank':'', label:i, 'Hybrid RRF':'', 'MMR score':''}) for i,r in enumerate(rows[len(pool):],len(pool)+1)]
    except (EmbeddingError, ValueError) as exc:
        st.warning(f'Semantic ranking unavailable; showing statistical ranking. {exc}')
        return rows


STOP = set("""a an the and or of in on for to with by from as at is are was were be been being
this that these those it its their our we they have has had can could may might
not but than then such also using used use study studies research results
 findings method methods participants data analysis significant significantly
 between among across into during after before which who what how whether""".split())
BASE = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"

def norm(s):
    return re.sub(r"[\W_]+", "", s.casefold())

def doi_norm(s):
    return re.sub(r"^(https?://(dx\.)?doi\.org/|doi:\s*)", "", (s or "").strip(), flags=re.I).lower()

def terms(text):
    out = Counter()
    for segment in re.split(r"[.!?;:\n,()]", text.lower()):
        tokens = re.findall(r"[a-z][a-z0-9]*(?:-[a-z0-9]+)*", segment)
        for n in (1, 2, 3):
            for i in range(len(tokens)-n+1):
                words = tokens[i:i+n]
                if any(w in STOP or len(w)<2 for w in words):
                    continue
                out[" ".join(words)] += 1
    return out

def retrieve(query, key, limit):
    papers, seen, page, calls = [], set(), 0, 0
    while len(papers)<limit and calls<10:
        if calls:
            time.sleep(1.1)
        r = requests.get("https://api.consensus.app/v1/search",
            headers={"x-api-key": key}, params={"query":query,"page":page,
            "page_size":min(100,limit-len(papers))}, timeout=45)
        if not r.ok:
            raise RuntimeError(f"Consensus HTTP {r.status_code}")
        data = r.json()
        batch = data["results"]
        calls += 1
        for p in batch:
            ident = doi_norm(p.get("doi")) or norm(p.get("title") or "") or p.get("paper_id")
            if ident and ident not in seen:
                seen.add(ident)
                papers.append(p)
        nxt = data.get("next_page")
        if not batch or data.get("is_end") or nxt is None or nxt<=page:
            break
        page = nxt
    return papers[:limit], calls

def rank_terms(papers, field, title_weight, min_df):
    df, tf, score, sources = Counter(), Counter(), Counter(), defaultdict(list)
    for i,p in enumerate(papers,1):
        t = terms(p.get("title") or "") if field!="Abstract" else Counter()
        a = terms(p.get("abstract") or "") if field!="Title" else Counter()
        combined = t+a
        for term,count in combined.items():
            df[term]+=1
            tf[term]+=count
            score[term]+=(1+math.log(t[term]))*title_weight if t[term] else 0
            score[term]+=(1+math.log(a[term])) if a[term] else 0
            sources[term].append(i)
    n=len(papers)
    rows=[{"Term":t,"Documents":d,"Occurrences":tf[t],
           "Score":round(score[t]*(1+math.log((n+1)/(d+1)))/max(n,1),4),
           "Consensus ranks":", ".join(map(str,sources[t]))}
          for t,d in df.items() if d>=min_df]
    return sorted(rows,key=lambda r:(-r["Score"],-r["Documents"],r["Term"]))

def pubmed_request(session, endpoint, params):
    time.sleep(.36)
    r=session.post(BASE+endpoint,data={"db":"pubmed","tool":"searchbridge",**params},timeout=35)
    r.raise_for_status()
    return r

def mesh_match(papers, progress, email="", api_key=""):
    matches, headings, major, sources = [], Counter(), Counter(), defaultdict(list)
    indexed=0
    with requests.Session() as session:
        common={"email":email} if email else {}
        if api_key:
            common["api_key"]=api_key
        for i,p in enumerate(papers,1):
            title=p.get("title") or ""
            doi=doi_norm(p.get("doi"))
            match={"Rank":i,"Title":title,"DOI":doi,"PMID":"","Status":"Not found","PubMed title":"","PubMed abstract":""}
            try:
                probes=[]
                if doi: probes.append((f'"{doi}"[aid]',"DOI"))
                if title: probes.append(('"'+title.replace('"',' ')+'"[ti]',"Title"))
                article=None
                for query,mode in probes:
                    ids=pubmed_request(session,"esearch.fcgi",{**common,"term":query,"retmode":"json","retmax":10}).json()["esearchresult"]["idlist"]
                    if not ids: continue
                    root=ET.fromstring(pubmed_request(session,"efetch.fcgi",{**common,"id":",".join(ids),"retmode":"xml"}).content)
                    candidates=[]
                    for record in root.findall("PubmedArticle"):
                        rt=record.find(".//ArticleTitle")
                        exact_title=rt is not None and norm("".join(rt.itertext()))==norm(title)
                        dois=[doi_norm(x.text) for x in record.findall(".//ArticleId") if x.get("IdType")=="doi"]
                        if (mode=="DOI" and doi in dois) or (mode=="Title" and exact_title and (not doi or not dois or doi in dois)):
                            candidates.append(record)
                    if len(candidates)==1:
                        article=candidates[0]
                        break
                    if len(candidates)>1:
                        match["Status"]="Ambiguous"
                        break
                if article is not None:
                    match["PMID"]=article.findtext(".//MedlineCitation/PMID","")
                    match["PubMed title"]="".join(article.find(".//ArticleTitle").itertext()) if article.find(".//ArticleTitle") is not None else ""
                    match["PubMed abstract"]=" ".join("".join(x.itertext()) for x in article.findall(".//Abstract/AbstractText"))
                    descriptors=article.findall(".//MeshHeading/DescriptorName")
                    match["Status"]="Matched via "+mode if descriptors else "Matched; no MeSH"
                    if descriptors:
                        indexed+=1
                    unique={d.text for d in descriptors if d.text}
                    maj={d.text for d in descriptors if d.text and d.get("MajorTopicYN")=="Y"}
                    headings.update(unique)
                    major.update(maj)
                    for t in unique: sources[t].append(i)
            except (requests.RequestException, ValueError, KeyError, ET.ParseError) as exc:
                match["Status"]="Lookup error: "+type(exc).__name__
            matches.append(match)
            progress(i/len(papers))
    rows=[{"Term":t,"Documents":n,"Major topic":major[t],
           "% indexed":round(100*n/max(indexed,1),1),
           "Consensus ranks":", ".join(map(str,sources[t]))}
          for t,n in headings.items()]
    return sorted(rows,key=lambda r:(-r["Documents"],-r["Major topic"],r["Term"])),matches,indexed

def download(label, rows, name):
    if rows:
        buf=io.StringIO()
        writer=csv.DictWriter(buf,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        st.download_button(label,buf.getvalue(),name,"text/csv",key="consensus_dl_"+name)

def _display_value(value):
    if isinstance(value, dict):
        return str(value.get("name") or value.get("title") or value.get("display_name") or "")
    if isinstance(value, list):
        return "; ".join(filter(None, (_display_value(x) for x in value)))
    return str(value or "")


def render():
    st.subheader("Consensus-Assisted Search & Term Harvesting")
    st.caption("Find seed papers, rank their vocabulary and generate a concept-based PubMed search with a hard limit of 7,500 hits.")
    with st.form("consensus_seed"):
        query=st.text_area("Research question",height=90)
        key=secret("CONSENSUS_API_KEY")
        limit=st.number_input("Maximum seed papers",min_value=5,max_value=100,value=30)
        submitted=st.form_submit_button("Retrieve Consensus papers",type="primary",disabled=not key)
    if not key:
        st.info("Configure CONSENSUS_API_KEY in Streamlit secrets to retrieve papers.")
    if submitted:
        if not query.strip():
            st.warning("Enter a research question.")
        else:
            try:
                with st.spinner("Retrieving Consensus papers…"):
                    papers,calls=retrieve(query.strip(),key,int(limit))
                st.session_state["consensus_corpus"]=(query.strip(),papers,calls)
                for k in ("consensus_mesh","consensus_overview","consensus_simple_concepts",
                          "consensus_auto_result","consensus_auto_signature","consensus_recall_result"):
                    st.session_state.pop(k,None)
            except (requests.RequestException,RuntimeError,ValueError,KeyError) as exc:
                st.error("Retrieval failed: "+(str(exc) if isinstance(exc,RuntimeError) else type(exc).__name__))
                return
    if "consensus_corpus" not in st.session_state:
        return
    q,papers,calls=st.session_state["consensus_corpus"]
    if not papers:
        st.info("No seed papers returned. Try rephrasing the question.")
        return
    if "consensus_mesh" not in st.session_state:
        bar=st.progress(0.0,text="Matching seed papers in PubMed and harvesting MeSH…")
        try:
            st.session_state["consensus_mesh"]=mesh_match(
                papers,lambda x:bar.progress(x,text="Matching seed papers in PubMed…"),
                secret("NCBI_EMAIL"),secret("NCBI_API_KEY"))
        finally:
            bar.empty()
    mesh,matches,indexed=st.session_state["consensus_mesh"]
    with st.expander("Term ranking",expanded=True):
        mode="Hybrid"
        st.markdown("**Hybrid ranking**")
        weight=st.slider("Semantic weight (hybrid ranking)",0.0,1.0,0.6,0.05,key="consensus_rank_weight")
        st.caption("Hybrid = weighted reciprocal rank fusion of semantic similarity and TF-IDF (TIAB) or document frequency (MeSH). All available terms, including rare ones, are retained.")
    rank_sig=(CLUSTER_ENGINE_VERSION,q,mode,weight,tuple((str(m.get("PMID","")),m.get("Rank")) for m in matches))
    if st.session_state.get("consensus_rank_signature")!=rank_sig or "consensus_overview" not in st.session_state:
        corpus=[dict(p) for p in papers]
        for m in matches:
            ix=int(m["Rank"])-1
            if 0<=ix<len(corpus):
                for field,label in (("title","PubMed title"),("abstract","PubMed abstract")):
                    if m.get(label):
                        corpus[ix][field]=m[label]
        grouped=group_text(rank_terms(corpus,"Title + abstract",2.0,1))
        text_rows=apply_ranking(grouped,q,mode,weight,"Score","TF-IDF rank")
        mesh_rows=apply_ranking(mesh,q,mode,weight,"Documents","Frequency rank")
        st.session_state["consensus_overview"]=(text_rows,mesh_rows)
        st.session_state["consensus_rank_signature"]=rank_sig
        st.session_state.pop("consensus_auto_signature",None)
    text_rows,mesh_rows=st.session_state["consensus_overview"]
    by_rank={m["Rank"]:m for m in matches}
    records=[]
    for i,p in enumerate(papers,1):
        m=by_rank.get(i,{})
        records.append({"Rank":i,"Title":p.get("title") or m.get("PubMed title",""),
            "Abstract":p.get("abstract") or m.get("PubMed abstract",""),
            "Authors":_display_value(p.get("authors") or p.get("author_names")),
            "Year":p.get("publish_year") or p.get("year") or "",
            "Journal":_display_value(p.get("journal") or p.get("journal_name") or p.get("venue")),
            "DOI":p.get("doi") or "","Database":"Consensus",
            "PMID":m.get("PMID",""),"PubMed match":m.get("Status","Not checked")})
    st.caption("Research question: "+q)
    c1,c2,c3=st.columns(3)
    c1.metric("Consensus papers",len(papers))
    c2.metric("Verified PubMed records",len({str(m["PMID"]) for m in matches if m.get("PMID")}))
    c3.metric("MeSH-indexed seeds",indexed)
    paper_tab,text_tab,mesh_tab=st.tabs(["Seed papers","Title / abstract terms","MeSH terms"])
    with paper_tab:
        st.dataframe(records,hide_index=True,use_container_width=True,height=320)
        download("Download seed papers",records,"consensus_seeds.csv")
    with text_tab:
        if mode!="Statistical" and text_rows and not any(isinstance(r.get("Semantic similarity"),(int,float)) for r in text_rows):
            st.warning("Semantic ranking unavailable: statistical fallback is active.")
        view=[{"Rank":i,"Term":r["Term"],"Word variants":", ".join(r.get("Variants",[r["Term"]])),
               "Search forms":", ".join(r.get("Patterns",[r["Term"]])),
               "Documents":r["Documents"],"TF-IDF":r["Score"],"TF-IDF rank":r.get("TF-IDF rank"),
               "Semantic similarity":r.get("Semantic similarity"),"Semantic rank":r.get("Semantic rank"),"Hybrid RRF":r.get("Hybrid RRF"),
               "Consensus ranks":r["Consensus ranks"]} for i,r in enumerate(text_rows,1)]
        st.dataframe(view,hide_index=True,use_container_width=True,height=320)
        st.caption(f"{len(view)} ranked term families; this ranking is the direct input to the search builder.")
        download("Download title / abstract terms",view,"consensus_terms.csv")
    with mesh_tab:
        if mesh_rows:
            if mode!="Statistical" and not any(isinstance(r.get("Semantic similarity"),(int,float)) for r in mesh_rows):
                st.warning("Semantic ranking unavailable: frequency fallback is active.")
            view=[{"Rank":i,"MeSH term":r["Term"],"Documents":r["Documents"],
                   "Major topic":r["Major topic"],"% indexed":r["% indexed"],"Frequency rank":r.get("Frequency rank"),
                   "Semantic similarity":r.get("Semantic similarity"),"Semantic rank":r.get("Semantic rank"),"Hybrid RRF":r.get("Hybrid RRF"),
                   "Consensus ranks":r["Consensus ranks"]} for i,r in enumerate(mesh_rows,1)]
            st.dataframe(view,hide_index=True,use_container_width=True,height=320)
            download("Download MeSH terms",view,"consensus_mesh.csv")
        else:
            st.info("No assigned MeSH descriptors found for the matched papers.")
    render_auto(q,papers,text_rows,mesh_rows,matches)


def render_auto(question,papers,text_rows,mesh_rows,matches):
    st.markdown("#### Automatic search strategy")
    st.caption("Search engine: "+CLUSTER_ENGINE_VERSION)
    st.caption("Cluster seed-derived TIAB and MeSH vocabulary once, then measure the entire backward-elimination path. Compare the three highest-ranked AND strategies; single-block results are shown only for comparison.")
    target={str(m["PMID"]) for m in matches if re.fullmatch(r"[1-9]\d*",str(m.get("PMID","")))}
    with st.expander("Initial vocabulary",expanded=False):
        tiab_limit=st.number_input("Top hybrid-ranked TIAB families",min_value=10,max_value=150,value=DEFAULT_TIAB,step=10,key="consensus_backward_tiab")
        mesh_limit=st.number_input("Top hybrid-ranked MeSH descriptors",min_value=5,max_value=60,value=DEFAULT_MESH,step=5,key="consensus_backward_mesh")
        st.caption("Only vocabulary harvested from the seed papers is used, including observed word variants and derived truncations. No new terms are generated.")
    sig=(CLUSTER_ENGINE_VERSION,question,tuple(sorted(target)),st.session_state.get("consensus_rank_signature"),tiab_limit,mesh_limit)
    if st.session_state.get("consensus_auto_signature")!=sig:
        st.session_state.pop("consensus_recall_result",None)
        st.session_state["consensus_auto_signature"]=sig
    hybrid_ok=all(not rows or any(isinstance(r.get("Hybrid RRF"),(int,float)) for r in rows)
                  for rows in (text_rows,mesh_rows))
    if not hybrid_ok:
        st.warning("Hybrid ranking unavailable. The search generator requires the hybrid-ranked vocabulary; retry after the embedding model is available.")
        if st.button("Retry hybrid ranking",key="consensus_retry_hybrid"):
            st.session_state.pop("consensus_overview",None)
            st.session_state.pop("consensus_rank_signature",None)
            st.rerun()
    button=st.button("Generate and validate clustered PubMed search",type="primary",key="consensus_auto_generate",disabled=not hybrid_ok)
    st.caption(f"{len(target)} verified PubMed seeds out of {len(papers)} Consensus papers. Validated strategy: 2–{MAX_FINAL_CLUSTERS} concept blocks and at most {HIT_CAP:,} hits.")
    if button:
        st.session_state.pop("consensus_recall_result",None)
        with st.spinner("Preparing semantic clustering…"):
            try:
                encoder=_consensus_encoder()
            except EmbeddingError as exc:
                st.error("Semantic clustering unavailable: "+str(exc))
                return
            metadata,errors=_mesh_concept_metadata(tuple(r["Term"] for r in mesh_rows[:int(mesh_limit)])) if mesh_rows else ({},[])
            if errors or (mesh_rows and not metadata):
                st.info("MeSH metadata incomplete. Actual assigned descriptors are still included; clustering uses available term evidence.")
        bar=st.progress(0.0,text="Preparing ranked vocabulary…")
        status=st.empty()
        probe=PubMedProbe(email=secret("NCBI_EMAIL"),api_key=secret("NCBI_API_KEY"),budget=480,
                          progress=lambda n,max_n:bar.progress(n/max_n,text=f"PubMed requests: {n}/{max_n}"))
        try:
            result=run_backward(text_rows,mesh_rows,target,probe,encoder,metadata,question,
                progress=lambda step,k,n:status.info(f"Backward elimination, step {step}: {k} of {n} clusters remaining"),
                tiab_limit=int(tiab_limit),mesh_limit=int(mesh_limit))
            st.session_state["consensus_recall_result"]=result
        finally:
            probe.close()
            bar.empty()
            status.empty()
    result=st.session_state.get("consensus_recall_result")
    if result is None:
        return
    if result.status=="complete":
        st.success(result.message)
    else:
        st.warning(result.message or "No complete strategy verified.")
    st.caption(f"Initial vocabulary: {result.tiab} TIAB families and {result.mesh} MeSH descriptors before filtering and redundancy checks.")
    # Compare the strongest distinct AND candidates, not the broad
    # one-block end point. Noncompliant drafts are clearly marked.
    candidates=ranked_candidates(result)
    best=display_candidate(result)
    if best is not None:
        st.markdown("#### Top search strings" if candidates else "#### Measured diagnostic search string")
        if len(candidates)<3:
            st.caption(f"{len(candidates)} distinct positive-hit, warning-free AND strategies available. Single-block queries are diagnostic only.")
        shown_candidates=candidates or [best]
        if candidates:
            comparison=[{"Rank":i+1,"AND blocks":len(a.groups),"PubMed hits":a.total,
                         "Seeds found":f"{len(a.found)}/{len(target)}" if target else "Not verified",
                         "Recall (%)":round(100*len(a.found)/len(target),1) if target else None,
                         "Status":("Validated" if target and a.found==target and candidate_eligible(a)
                                   else "Within constraints — draft" if candidate_eligible(a)
                                   else "Outside constraints — diagnostic")}
                        for i,a in enumerate(candidates)]
            st.dataframe(comparison,hide_index=True,use_container_width=True)
            download("Download candidate comparison",comparison,"consensus_top_searches.csv")
        for idx,a in enumerate(shown_candidates,1):
            validated=bool(target and a.found==target and candidate_eligible(a))
            title=(f"Search string {idx} — {len(a.groups)} blocks · {a.total:,} hits" if candidates else
                   f"Diagnostic — {len(a.groups)} blocks · {a.total:,} hits")
            with st.expander(title,expanded=idx==1):
                if validated:
                    st.success("All verified seeds retrieved within constraints.")
                reasons=[]
                if target and a.found!=target:
                    reasons.append(f"{len(target-a.found)} verified seed papers missing")
                if not target:
                    reasons.append("No verified seed IDs")
                if a.total>HIT_CAP:
                    reasons.append(f"Exceeds {HIT_CAP:,}-hit cap")
                if a.total==0:
                    reasons.append("Zero PubMed hits")
                if len(a.groups)>MAX_FINAL_CLUSTERS:
                    reasons.append(f"More than {MAX_FINAL_CLUSTERS} concept blocks")
                if len(a.groups)<2:
                    reasons.append("Single concept only; no AND")
                if a.warning:
                    reasons.append(a.warning)
                if reasons:
                    st.warning("Draft / diagnostic: "+"; ".join(reasons)+".")
                st.caption(f"Seed recall: {len(a.found)}/{len(target)} ({100*len(a.found)/len(target):.1f}%)" if target else "Seed recall not verified")
                st.code(a.query,language="text")
                st.download_button("Download search string",a.query,
                    f"consensus_search_{idx}{'' if validated else '_draft'}.txt",
                    key=f"consensus_recall_download_{idx}")
        if candidates:
            st.caption("Ranking: compliant AND strategies first, then seed recall, then fewer PubMed hits. Over-cap alternatives are never considered validated.")
    elif result.initial_blocks:
        from seed_recall import query_for
        q=query_for([b.clauses() for b in result.initial_blocks])
        st.markdown("#### Initial search string (not validated)")
        st.warning("No PubMed query could be fully measured. The initial search is shown for manual testing.")
        st.code(q,language="text")
        st.download_button("Download unverified draft",q,"consensus_unverified_draft.txt",key="consensus_recall_download")
    else:
        st.warning("No search string could be constructed. See the error or vocabulary information above.")
    if result.attempts:
        import altair as alt
        import pandas as pd
        st.markdown("#### Retrieval by number of AND blocks")
        chart_rows=[{"Blocks":len(a.groups),"PubMed hits":a.total,
                     "Seed recall (%)":100*len(a.found)/len(target) if target else None,
                     "Seeds":f"{len(a.found)}/{len(target)}" if target else "Not verified",
                     "Added block":next((b.label for b in a.groups if b.id not in
                        {g.id for g in result.attempts[j+1].groups}),"") if j+1<len(result.attempts) else "Starting block(s)",
                     "Query warning":a.warning or "None"}
                    for j,a in enumerate(result.attempts)]
        chart_data=pd.DataFrame(chart_rows)
        x=alt.X("Blocks:Q",title="Number of OR blocks connected by AND",axis=alt.Axis(tickMinStep=1,format="d"))
        line=alt.Chart(chart_data).mark_line(point=True).encode(
            x=x,y=alt.Y("PubMed hits:Q",scale=alt.Scale(type="symlog",constant=1),title="PubMed hits (symlog scale)"),
            tooltip=["Blocks:Q","PubMed hits:Q","Seeds:N","Added block:N","Query warning:N"])
        cap_line=alt.Chart(pd.DataFrame({"Limit":[HIT_CAP]})).mark_rule(strokeDash=[5,4],color="#bf4848").encode(y="Limit:Q")
        st.altair_chart((line+cap_line).properties(height=280),use_container_width=True)
        st.caption("Actual unrestricted PubMed counts; dashed line = 7,500 hits. Read from left to right: each point adds the next block in descending topic relevance. The symlog axis displays both zero and very large counts.")
        if target:
            recall=alt.Chart(chart_data).mark_line(point=True).encode(
                x=x,y=alt.Y("Seed recall (%):Q",scale=alt.Scale(domain=[0,100]),title="Verified seed recall (%)"),
                tooltip=["Blocks:Q","Seeds:N","Seed recall (%):Q","Added block:N"])
            st.altair_chart(recall.properties(height=190),use_container_width=True)
        download("Download retrieval curve",chart_rows,"consensus_retrieval_curve.csv")
    rows=[{"Step":a.iteration,"Removed cluster":f"C{a.removed_block.id}: {a.removed_block.label}" if a.removed_block else "None (initial)",
           "Removed mean relevance":round(a.removed_block.relevance,4) if a.removed_block else None,
           "Clusters remaining":len(a.groups),"Retained clauses":sum(len(g.clauses()) for g in a.groups),
           "Seeds found":len(a.found) if target else None,"Verified seeds":len(target),
           "PubMed hits":a.total,"Within cap":0<a.total<=HIT_CAP,
           "Query warning":a.warning,"Selected":a is best,"Query":a.query} for a in result.attempts]
    if rows:
        with st.expander("Backward elimination history"):
            st.dataframe(rows,hide_index=True,use_container_width=True,column_config={"Query":st.column_config.TextColumn("Search string",width="large")})
            download("Download elimination history",rows,"consensus_backward_history.csv")
    if result.initial_blocks:
        st.markdown("#### Concept clusters and topic relevance")
        st.caption("Mean relevance = arithmetic mean of the cosine similarities between individual term-family embeddings and the research-question embedding. The clusters are frozen before retrieval. Lower-scoring blocks are removed first; the number of terms does not determine removal.")
        selected={g.id for g in best.groups} if best else set()
        removed_steps={a.removed_block.id:a.iteration for a in result.attempts if a.removed_block}
        overview=[{"Cluster":f"C{g.id}","Label":g.label,"Mean relevance":round(g.relevance,4),
                   "TIAB families":sum(t.kind=="tiab" for t in g.items),
                   "MeSH descriptors":sum(t.kind=="mh" for t in g.items),
                   "Removed at step":removed_steps.get(g.id),"In selected strategy":g.id in selected,
                   "Search block":" OR ".join(g.clauses())}
                  for g in sorted(result.initial_blocks,key=lambda g:-g.relevance)]
        st.dataframe(overview,hide_index=True,use_container_width=True)
        download("Download cluster relevance",overview,"consensus_cluster_relevance.csv")
        with st.expander("Cluster membership"):
            membership=[{"Cluster":f"C{g.id}","Term":t.label,"Type":t.kind.upper(),"Hybrid rank":t.rank,
                         "Documents":t.docs,"Topic relevance":round(result.term_relevance[t.kind,t.label],4),
                         "Search forms":" OR ".join(t.clauses()),"In selected strategy":g.id in selected}
                        for g in result.initial_blocks for t in g.items]
            st.dataframe(membership,hide_index=True,use_container_width=True)
            download("Download cluster membership",membership,"consensus_cluster_membership.csv")
    if result.removed or result.filtered:
        with st.expander("Removed redundancies and filtered vocabulary"):
            if result.removed:
                st.dataframe(result.removed,hide_index=True,use_container_width=True)
                download("Download redundancy audit",result.removed,"consensus_redundancy.csv")
            if result.filtered:
                st.dataframe(result.filtered,hide_index=True,use_container_width=True)
    shown=best or (result.attempts[-1] if result.attempts else None)
    if shown:
        with st.expander("Per-paper seed recall",expanded=bool(target and shown.found!=target)):
            audit=[{"Rank":m["Rank"],"Title":m["Title"],"PMID":m["PMID"],
                    "Status":("Found" if str(m["PMID"]) in shown.found else "Missing") if str(m["PMID"]) in target else "Not verified"}
                   for m in matches]
            st.dataframe(audit,hide_index=True,use_container_width=True)
            download("Download seed recall audit",audit,"consensus_seed_recall.csv")
    if result.warnings:
        with st.expander("PubMed query warnings"):
            st.dataframe(result.warnings,use_container_width=True)
    st.caption(f"{result.calls} PubMed requests. Seed recall is not independent sensitivity validation.")
