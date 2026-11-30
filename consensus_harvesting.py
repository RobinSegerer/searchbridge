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
from cluster_search import build_clusters, optimize_clusters
from semantic_ranking import (load_fastembed_model, rerank_title_terms,
    EmbeddingError, MAX_EMBED_CANDIDATES)

@st.cache_resource(show_spinner=False)
def _consensus_encoder():
    return load_fastembed_model()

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
    st.subheader("Consensus Term Harvesting")
    st.caption("Find seed papers, harvest their vocabulary and generate a compact, PubMed-tested search strategy.")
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
    if "consensus_overview" not in st.session_state:
        grouped=group_text(rank_terms(papers,"Title + abstract",2.0,1))
        frequent=[r for r in grouped if r["Documents"]>=min(2,len(papers))]
        text_rows=apply_ranking(frequent or grouped,q,"Hybrid",.6,"Score","TF-IDF rank")
        mesh_rows=apply_ranking(mesh,q,"Hybrid",.6,"Documents","Frequency rank")
        st.session_state["consensus_overview"]=(text_rows,mesh_rows)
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
        view=[{"Term":r["Term"],"Word variants":", ".join(r.get("Variants",[r["Term"]])),
               "Search forms":", ".join(r.get("Patterns",[r["Term"]])),
               "Documents":r["Documents"],"Score":r["Score"],
               "Consensus ranks":r["Consensus ranks"]} for r in text_rows]
        st.dataframe(view,hide_index=True,use_container_width=True,height=320)
        st.caption(f"{len(view)} ranked term families; rare terms remain available to the optimizer.")
        download("Download title / abstract terms",view,"consensus_terms.csv")
    with mesh_tab:
        if mesh_rows:
            view=[{"MeSH term":r["Term"],"Documents":r["Documents"],
                   "Major topic":r["Major topic"],"% indexed":r["% indexed"],
                   "Consensus ranks":r["Consensus ranks"]} for r in mesh_rows]
            st.dataframe(view,hide_index=True,use_container_width=True,height=320)
            download("Download MeSH terms",view,"consensus_mesh.csv")
        else:
            st.info("No assigned MeSH descriptors found for the matched papers.")
    render_auto(q,papers,2.0,min(2,len(papers)),mesh,matches)


def render_auto(question,papers,title_weight,min_df,mesh,matches):
    st.markdown("#### Automatic search strategy")
    st.caption("Group informative harvested TIAB and MeSH terms by conceptual similarity (OR), then test and combine suitable blocks (AND) in PubMed. No mandatory PICO dimensions.")
    target={str(m["PMID"]) for m in matches if re.fullmatch(r"[1-9]\d*",str(m.get("PMID","")))}
    sig=("cluster-v1",question,tuple(sorted(target)))
    if st.session_state.get("consensus_auto_signature")!=sig:
        st.session_state.pop("consensus_recall_result",None)
        st.session_state.pop("consensus_clusters",None)
        st.session_state["consensus_auto_signature"]=sig
    previous=st.session_state.get("consensus_recall_result")
    resume=previous is not None and previous.target==frozenset(target) and previous.history and (
        previous.status in ("budget","error") or getattr(previous,"precision_status","") in ("budget","error"))
    button=st.button("Continue search optimization" if resume else "Generate optimized PubMed search string",
                     type="primary",key="consensus_auto_generate")
    if button and not target:
        bar=st.progress(0.0,text="Retrying PubMed matching…")
        try:
            mesh,matches,indexed=mesh_match(papers,bar.progress,secret("NCBI_EMAIL"),secret("NCBI_API_KEY"))
            st.session_state["consensus_mesh"]=(mesh,matches,indexed)
            st.session_state.pop("consensus_overview",None)
        finally:
            bar.empty()
        target={str(m["PMID"]) for m in matches if re.fullmatch(r"[1-9]\d*",str(m.get("PMID","")))}
        st.session_state["consensus_auto_signature"]=("cluster-v1",question,tuple(sorted(target)))
    if not target:
        st.warning("No verified PubMed seeds available. Generate will retry PubMed matching; see match statuses in Seed papers.")
        return
    st.caption(f"{len(target)} verified PubMed seeds out of {len(papers)} Consensus papers.")
    if button:
        # Keep actual PubMed text and seed ranks; use Consensus text if no
        # PubMed abstract is available. No manually specified concepts.
        corpus=[dict(p) for p in papers]
        for m in matches:
            rank=int(m["Rank"])
            if 1<=rank<=len(corpus) and str(m.get("PMID","")) in target:
                for field,label in (("title","PubMed title"),("abstract","PubMed abstract")):
                    if m.get(label):
                        corpus[rank-1][field]=m[label]
        budget=min(1200,480+(previous.calls if resume else 0))
        bar=st.progress(0.0,text="Grouping informative search terms…")
        probe=PubMedProbe(email=secret("NCBI_EMAIL"),api_key=secret("NCBI_API_KEY"),budget=budget,
                          progress=lambda n,max_n:bar.progress(n/max_n,text=f"Testing PubMed queries: {n}/{max_n}"))
        try:
            with st.spinner("Grouping title/abstract and MeSH vocabulary…"):
                grouped=group_text(rank_terms(corpus,"Title + abstract",title_weight,1))
                try:
                    encoder=_consensus_encoder()
                except EmbeddingError:
                    encoder=None
                groups,mode=build_clusters(grouped,mesh,question,encoder)
                st.session_state["consensus_clusters"]=(groups,mode)
            if not groups:
                st.warning("No informative vocabulary could be harvested.")
                return
            result=optimize_clusters(groups,target,probe,previous=previous if resume else None)
            st.session_state["consensus_recall_result"]=result
        except (RuntimeError,ValueError) as exc:
            st.error("Calibration failed: "+str(exc))
        finally:
            probe.close()
            bar.empty()
        if st.session_state.get("consensus_recall_result") is not None:
            st.rerun()
    result=st.session_state.get("consensus_recall_result")
    if result is None or result.target!=frozenset(target):
        return
    n=len(target)
    c1,c2,c3=st.columns(3)
    c1.metric("Seed recall · initial",f"{len(result.baseline_found)}/{n} ({100*len(result.baseline_found)/n:.1f}%)" if result.history else "Not verified")
    c2.metric("Seed recall · calibrated",f"{len(result.found)}/{n} ({100*len(result.found)/n:.1f}%)" if result.history else "Not verified")
    c3.metric("Total PubMed hits",f"{result.total:,}" if result.total is not None else "Not verified",
              delta=f"{result.total-result.baseline_total:+,}" if result.total is not None and result.baseline_total is not None else None,delta_color="off")
    if result.status=="complete":
        st.success("100% of the verified seed PMIDs recovered.")
        if getattr(result,"precision_status","")=="finished":
            st.caption("No further improvement found among tested cluster combinations and term changes (not a global minimum).")
        else:
            st.warning("Full recall verified, but hit-count minimization is incomplete. "+result.message)
    else:
        st.warning("100% seed recall not demonstrated. "+result.message)
    if result.baseline_total and result.total is not None:
        change=100*(result.baseline_total-result.total)/result.baseline_total
        st.caption(f"Net hit reduction relative to initial query: {change:+.1f}% (not measured precision).")
    st.caption(f"{result.calls} ESearch requests; {max(0,len(result.history)-1)} accepted query changes. Only clusters supported by live seed coverage are retained in a full-recall strategy. This is calibration on the same seeds, not independent sensitivity validation.")
    if result.history:
        st.code(result.query,language="text")
        st.download_button("Download PubMed search string",result.query,"consensus_calibrated_query.txt",key="consensus_recall_download")
        with st.expander("Iteration history and query changes",expanded=False):
            st.dataframe(result.history,use_container_width=True)
            download("Export iteration history",result.history,"consensus_recall_iterations.csv")
        audit=[]
        for m in matches:
            pmid=str(m.get("PMID",""))
            audit.append({"Consensus rank":m["Rank"],"Title":m["Title"],"DOI":m["DOI"],"PMID":pmid,
                          "Match status":m["Status"],"Initial retrieval":("Found" if pmid in result.baseline_found else "Missing") if pmid in target else "Not verified",
                          "Final retrieval":("Found" if pmid in result.found else "Missing") if pmid in target else "Not verified",
                          })
        with st.expander("Per-paper recall audit",expanded=result.status!="complete"):
            st.dataframe(audit,use_container_width=True)
            download("Export per-paper recall audit",audit,"consensus_recall_papers.csv")
    if "consensus_clusters" in st.session_state:
        groups,mode=st.session_state["consensus_clusters"]
        with st.expander("Automatically grouped terms"):
            st.caption("Grouping method: "+mode+". Semantic similarity suggests related terms; it does not establish synonymy.")
            st.dataframe([{"Concept":g.label,"TIAB terms":", ".join(t.label for t in g.terms if t.kind=="tiab"),"MeSH terms":", ".join(t.label for t in g.terms if t.kind=="mh")} for g in groups],hide_index=True,use_container_width=True)
    if result.warnings:
        with st.expander("PubMed query warnings (inspect before use)"):
            st.dataframe(result.warnings,use_container_width=True)
            download("Export PubMed warnings",result.warnings,"consensus_recall_warnings.csv")
