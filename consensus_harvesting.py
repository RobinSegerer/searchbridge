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
from cluster_validation import build_plan, validate_plan, CLUSTER_ENGINE_VERSION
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
        if frequent:
            # Keep rare observed vocabulary available for missing-seed recovery.
            text_rows += [r for r in grouped if r["Documents"]<min(2,len(papers))]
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
        st.caption(f"{len(view)} ranked term families; this ranking is the direct input to the search builder.")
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
    render_auto(q,papers,text_rows,mesh_rows,matches)


def render_auto(question,papers,text_rows,mesh_rows,matches):
    st.markdown("#### Automatic search strategy")
    st.caption("Search engine: "+CLUSTER_ENGINE_VERSION)
    st.caption("Cluster ranked TIAB and MeSH terms; preserve explicitly stated relationship concepts, and validate the AND strategy in PubMed without a global OR fallback.")
    target={str(m["PMID"]) for m in matches if re.fullmatch(r"[1-9]\d*",str(m.get("PMID","")))}
    sig=(CLUSTER_ENGINE_VERSION,question,tuple(sorted(target)))
    if st.session_state.get("consensus_auto_signature")!=sig:
        st.session_state.pop("consensus_recall_result",None)
        st.session_state.pop("consensus_cluster_plan",None)
        st.session_state["consensus_auto_signature"]=sig
    button=st.button("Generate and validate clustered PubMed search",type="primary",key="consensus_auto_generate")
    st.caption(f"{len(target)} verified PubMed seeds out of {len(papers)} Consensus papers. Unmatched papers are not in the recall denominator.")
    if button:
        st.session_state.pop("consensus_recall_result",None)
        st.session_state.pop("consensus_cluster_plan",None)
        with st.spinner("Clustering TIAB vocabulary and assigning MeSH…"):
            try:
                encoder=_consensus_encoder()
            except EmbeddingError:
                encoder=None
            metadata,metadata_errors=_mesh_concept_metadata(tuple(r["Term"] for r in mesh_rows[:60])) if mesh_rows else ({},[])
            try:
                plan=build_plan(text_rows,mesh_rows,encoder,mesh_metadata=metadata,question=question)
            except ValueError as exc:
                st.error(str(exc))
                return
            if metadata_errors:
                plan.notes.append("NLM MeSH metadata lookup incomplete: "+", ".join(metadata_errors)+". Unconfirmed descriptors are assigned conservatively.")
        if not plan.groups:
            st.warning("No usable harvested terms.")
            return
        st.session_state["consensus_cluster_plan"]=plan
        bar=st.progress(0.0,text="Testing every concept block in PubMed…")
        probe=PubMedProbe(email=secret("NCBI_EMAIL"),api_key=secret("NCBI_API_KEY"),budget=480,
                          progress=lambda n,max_n:bar.progress(n/max_n,text=f"PubMed validation: {n}/{max_n}"))
        try:
            mapping={int(m["Rank"]):str(m["PMID"]) for m in matches if str(m.get("PMID","")) in target}
            result=validate_plan(plan,target,probe,mapping)
            st.session_state["consensus_recall_result"]=result
        finally:
            probe.close()
            bar.empty()
    plan=st.session_state.get("consensus_cluster_plan")
    result=st.session_state.get("consensus_recall_result")
    if plan is None or result is None:
        return
    st.caption("Clustering: "+plan.mode+". Similarity is not proof of synonymy; review the blocks before use.")
    for note in plan.notes:
        st.info(note)
    a,b,c=st.columns(3)
    a.metric("Candidate clusters AND · seeds",f"{len(result.initial_found)}/{len(target)}" if target and result.initial_verified else "Not verified")
    b.metric("Final seed recall",f"{len(result.found)}/{len(target)} ({100*len(result.found)/len(target):.1f}%)" if result.verified and target else "Not verified")
    c.metric("Final PubMed hits",f"{result.total:,}" if result.total is not None else "Not verified")
    if result.verified and result.found==target:
        if result.selection=="AND":
            st.success(f"All {len(target)} verified seeds retrieved. {len(result.selected)} block(s) can be used together without losing any of these seeds.")
        elif result.selection=="OR":
            st.warning(f"All {len(target)} verified seeds retrieved by an OR fallback, not by an AND combination of independently covering concepts.")
        else:
            st.warning("The initial query retrieved all verified seeds, but block selection was interrupted.")
    elif result.verified:
        st.warning(f"{len(target-result.found)} verified seed papers are still missing. The strategy is incomplete; the required concept structure has not been discarded.")
    else:
        st.warning("No fully verified final strategy. Check PubMed matching and diagnostic status.")
    if result.message:
        st.caption(result.message)
    st.markdown("#### Concept blocks and seed coverage")
    if result.block_rows:
        st.caption("Cluster vocabulary before final redundancy cleanup; all original terms remain available for review.")
        import pandas as pd
        rows=pd.DataFrame(result.block_rows)
        def highlight(row):
            status=row["Status"]
            color=("#dcefe2" if status in ("AND-compatible (selected)","Required concept (selected)") else
                   "#fff0cc" if status in ("OR fallback (selected)","Supplementary MeSH (OR fallback)") else
                   "#e8e8e8" if status=="Supplementary vocabulary (review)" else
                   "#f6dddd" if status=="Would exclude seeds" else "")
            return ["background-color: "+color+"; color: #202020" if color else "" for _ in row]
        st.dataframe(rows.style.apply(highlight,axis=1),hide_index=True,use_container_width=True,
                     column_config={"Query":st.column_config.TextColumn("OR block",width="large")})
        download("Download all blocks and seed coverage",result.block_rows,"consensus_cluster_coverage.csv")
    if result.query:
        st.markdown("#### Final search string" if result.status=="complete" and result.selection=="AND" else "#### Incomplete / unverified search draft")
        if result.selection=="AND":
            st.caption("Explicit relationship concepts remain AND-connected even when some seeds are missing. Other questions use validated concept blocks. Redundant TIAB clauses are removed only after live PubMed checks; MeSH is preserved.")
        if "[mh]" not in result.query:
            st.warning("No assigned MeSH is present in the selected strategy. MeSH-containing blocks that exclude seeds are not forced into the AND query.")
        st.code(result.query,language="text")
        st.download_button("Download PubMed search string",result.query,"consensus_cluster_query.txt",key="consensus_recall_download")
    if result.redundancy_rows:
        st.caption(f"{len(result.redundancy_rows)} redundant TIAB clauses removed; original PubMed hit count and seed IDs retained.")
        with st.expander("Verified redundancy cleanup"):
            st.dataframe(result.redundancy_rows,hide_index=True,use_container_width=True)
            download("Download redundancy audit",result.redundancy_rows,"consensus_redundancy.csv")
            st.caption("Selected query before cleanup")
            st.code(result.original_final_query,language="text")
    if result.redundancy_message:
        st.info(result.redundancy_message)
    with st.expander("Initial query: candidate clusters AND"):
        st.code(result.initial_query,language="text")
    with st.expander("Cluster membership and vocabulary"):
        retained_by_block={i:set(b) for i,b in zip(result.selected,result.final_blocks)} if result.selection=="AND" else {}
        membership=[{"Block":i+1,"Concept":g.label,"Term":t.label,"Type":t.kind.upper(),
                     "Harvest rank":t.rank,"Documents":t.docs,
                     "Search forms":" OR ".join(t.clauses()),
                     "Selected":i in result.selected,"Retained search forms":" OR ".join(c for c in t.clauses() if c in retained_by_block.get(i,set(t.clauses()))) if i in result.selected else "","AND candidate":g.eligible,"Added during recovery":t.label in g.expanded}
                    for i,g in enumerate(result.groups) for t in g.items]
        st.dataframe(membership,hide_index=True,use_container_width=True)
        download("Download cluster membership",membership,"consensus_cluster_membership.csv")
    if result.term_rows:
        with st.expander("Term necessity in final search"):
            st.caption("Necessary means that removing one OR clause loses at least one currently retrieved seed. Other clauses are retained.")
            rows=sorted(result.term_rows,key=lambda r:(r["Status"]!="Necessary for retrieved seeds",r["Concept"],r["Search term"]))
            st.dataframe(rows,hide_index=True,use_container_width=True)
            download("Download term necessity",rows,"consensus_term_necessity.csv")
    with st.expander("Per-paper seed recall",expanded=bool(target and result.verified and result.found!=target)):
        audit=[{"Rank":m["Rank"],"Title":m["Title"],"PMID":m["PMID"],
                "Status":("Found" if str(m["PMID"]) in result.found else "Missing") if result.verified and str(m["PMID"]) in target else "Not verified"}
               for m in matches]
        st.dataframe(audit,hide_index=True,use_container_width=True)
        download("Download seed recall audit",audit,"consensus_seed_recall.csv")
    if result.warnings:
        with st.expander("PubMed query warnings"):
            st.dataframe(result.warnings,use_container_width=True)
            download("Download PubMed warnings",result.warnings,"consensus_recall_warnings.csv")
    st.caption(f"{result.calls} PubMed requests. Full seed recall is not independent sensitivity validation.")
