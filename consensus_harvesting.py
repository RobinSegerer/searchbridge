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
from server_secrets import secret, status
from auto_query import suggest_concepts, group_text, select_terms, format_block, build_query, content_words, CHECKTAGS
from seed_recall import PubMedProbe, Candidate, optimize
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

def render():
    st.subheader("Consensus-assisted search strategy development")
    st.caption("Exploratory seed corpus; no LLM generation. Official MeSH requires a separate, free PubMed lookup.")
    with st.form("consensus_seed"):
        query=st.text_area("Research question",height=90)
        key=secret("CONSENSUS_API_KEY")
        st.caption("Consensus: "+status("CONSENSUS_API_KEY"))
        limit=st.number_input("Maximum seed papers",min_value=5,max_value=100,value=30)
        auto_mesh=st.checkbox("Automatically match papers in PubMed and harvest assigned MeSH",value=True)
        submitted=st.form_submit_button("Retrieve Consensus papers",type="primary")
    if submitted:
        if not query.strip() or not key.strip():
            st.warning("Enter a research question. The CONSENSUS_API_KEY must be configured in server secrets.")
        else:
            try:
                with st.spinner("Retrieving Consensus papers…"):
                    papers,calls=retrieve(query,key,int(limit))
                st.session_state["consensus_corpus"]=(query,papers,calls)
                st.session_state.pop("consensus_mesh",None)
                st.session_state.pop("consensus_focus",None)
                for k in ("consensus_auto_concepts","consensus_auto_result","consensus_auto_editor","consensus_auto_signature","consensus_recall_result"):
                    st.session_state.pop(k,None)
                if papers and auto_mesh:
                    with st.spinner("Matching Consensus seeds against PubMed…"):
                        bar=st.progress(0.0)
                        try:
                            st.session_state["consensus_mesh"]=mesh_match(papers,bar.progress,secret("NCBI_EMAIL"),secret("NCBI_API_KEY"))
                        finally:
                            bar.empty()
                for i in range(6):
                    st.session_state.pop(f"consensus_free_{i}",None)
                    st.session_state.pop(f"consensus_mesh_{i}",None)
            except (requests.RequestException,RuntimeError,ValueError,KeyError) as exc:
                st.error("Retrieval failed: "+(str(exc) if isinstance(exc,RuntimeError) else type(exc).__name__))
    if "consensus_corpus" not in st.session_state: return
    q,papers,calls=st.session_state["consensus_corpus"]
    st.write(f"{len(papers)} seed papers · {calls} API calls · {sum(bool(p.get('abstract')) for p in papers)} abstracts")
    st.caption("Retrieved for: "+q)
    if not papers: return
    with st.expander("Inspect seed papers"):
        records=[{"Rank":i,"Title":p.get("title"),"Abstract":p.get("abstract"),"DOI":p.get("doi"),"Year":p.get("publish_year")} for i,p in enumerate(papers,1)]
        st.dataframe(records,use_container_width=True)
        download("Export seed corpus",records,"consensus_seeds.csv")
    field=st.radio("Text source",["Title + abstract","Title","Abstract"],horizontal=True,key="consensus_field")
    weight=st.slider("Title weight",1.0,4.0,2.0,key="consensus_weight")
    min_df=st.slider("Minimum document frequency",1,max(2,min(10,len(papers))),min(2,len(papers)),key="consensus_df")
    rows=rank_terms(papers,field,weight,min_df)
    mode=st.radio("Ranking method",["Statistical","Semantic","Hybrid"],index=2,horizontal=True,key="consensus_rank_mode")
    focus=st.text_input("Semantic target concept",value=q,key="consensus_focus",disabled=mode=="Statistical")
    semantic_weight=st.slider("Semantic weight in hybrid ranking",0.0,1.0,0.6,0.05,key="consensus_sem_weight",disabled=mode!="Hybrid")
    rows=apply_ranking(rows,focus,mode,semantic_weight,"Score","TF-IDF rank")
    st.markdown("#### Free-text candidates")
    st.dataframe(rows[:200],use_container_width=True)
    download("Export all ranked text terms",rows,"consensus_terms.csv")
    st.markdown("#### Assigned MeSH descriptors")
    email=secret("NCBI_EMAIL")
    st.caption("NCBI: "+status("NCBI_API_KEY"))
    if st.button("Match seed papers in PubMed",key="consensus_match"):
        bar=st.progress(0.0)
        try:
            st.session_state["consensus_mesh"]=mesh_match(papers,bar.progress,email,secret("NCBI_API_KEY"))
            st.session_state.pop("consensus_recall_result",None)
        finally:
            bar.empty()
    mesh=[]
    if "consensus_mesh" in st.session_state:
        mesh,matches,indexed=st.session_state["consensus_mesh"]
        mesh=apply_ranking(mesh,focus,mode,semantic_weight,"Documents","Frequency rank")
        st.write(f"{sum(bool(m['PMID']) for m in matches)}/{len(papers)} matched; {indexed} with MeSH.")
        st.dataframe(mesh,use_container_width=True)
        with st.expander("Matching audit"):
            st.dataframe(matches,use_container_width=True)
        download("Export MeSH ranking",mesh,"consensus_mesh.csv")
        download("Export matching audit",matches,"consensus_matches.csv")
    raw_mesh, raw_matches, _ = st.session_state.get("consensus_mesh",([],[],0))
    render_auto(q,papers,weight,min_df,raw_mesh,raw_matches)
    st.markdown("#### Manual PubMed query builder")
    count=st.number_input("Number of concept blocks",1,6,2,key="consensus_block_count")
    blocks=[]
    for i in range(int(count)):
        st.markdown(f"**Concept {i+1}**")
        free_options=[r["Term"] for r in rows[:200]]
        free_key=f"consensus_free_{i}"
        if free_key in st.session_state:
            st.session_state[free_key]=[t for t in st.session_state[free_key] if t in free_options]
        free=st.multiselect("Text terms",free_options,key=free_key)
        mesh_options=[r["Term"] for r in mesh]
        mesh_key=f"consensus_mesh_{i}"
        if mesh_key in st.session_state:
            st.session_state[mesh_key]=[t for t in st.session_state[mesh_key] if t in mesh_options]
        controlled=st.multiselect("MeSH descriptors",mesh_options,key=mesh_key)
        parts=[f'"{t}"[tiab]' for t in free]+[f'"{t}"[mh]' for t in controlled]
        if parts: blocks.append("("+" OR ".join(parts)+")")
    if blocks:
        if len(blocks)<count: st.warning("Some concept blocks are empty and omitted.")
        result="\nAND\n".join(blocks)
        st.code(result,language="text")
        st.download_button("Download draft query",result,"consensus_query.txt",key="consensus_query_dl")
    st.caption("Ranking uses log term frequency, smoothed corpus IDF and adjustable title weight. Semantic ranking uses local MiniLM cosine similarity; hybrid ranking uses weighted reciprocal rank fusion (RRF). No additional API key. The automatic builder additionally groups English lemmas and compresses observed inflections. Validate both drafts against known relevant studies.")


def render_auto(question,papers,title_weight,min_df,mesh,matches):
    st.markdown("#### Automatic compact search strategy")
    st.caption("Observed title/abstract terms and assigned MeSH only. Suggested concept boundaries and semantic relevance are heuristic, not eligibility decisions.")
    labels=st.text_area("Concept blocks (one per line; edit the automatic suggestions)",
        value="\n".join(suggest_concepts(question)),key="consensus_auto_concepts",height=100)
    concepts=list(dict.fromkeys(x.strip() for x in labels.splitlines() if x.strip()))[:6]
    c1,c2,c3=st.columns(3)
    with c1:
        text_n=st.number_input("Text families per concept",1,15,6,key="consensus_auto_text_n")
    with c2:
        mesh_n=st.number_input("MeSH per concept",0,10,3,key="consensus_auto_mesh_n")
    with c3:
        use_semantic=st.checkbox("Local semantic expansion",value=True,key="consensus_auto_semantic")
    if not mesh:
        st.info("No verified MeSH descriptors yet. Match seed papers in PubMed to add controlled vocabulary.")
    if len(concepts)<2:
        st.warning("At least two distinct search dimensions are required. Edit the concept blocks above.")
        return
    if len({frozenset(content_words(c)) for c in concepts})!=len(concepts):
        st.warning("Concept blocks must describe distinct dimensions, not duplicate word variants.")
        return
    sig=(tuple(concepts),int(text_n),int(mesh_n),use_semantic,title_weight,min_df,tuple((r["Term"],r["Documents"],r.get("Major topic",0)) for r in mesh))
    regenerate=st.button("Generate / regenerate compact query",key="consensus_auto_generate",type="primary")
    if not concepts:
        st.warning("Enter at least one concept.")
        return
    if regenerate or "consensus_auto_result" not in st.session_state or st.session_state.get("consensus_auto_signature")!=sig:
        # Aggregate inflection variants before applying the document-frequency cutoff.
        grouped=[r for r in group_text(rank_terms(papers,"Title + abstract",title_weight,1)) if r["Documents"]>=min_df]
        # MeSH major-topic weighting is secondary to document frequency.
        mesh_rows=[dict(r, **{"Auto MeSH score": r["Documents"] + .5*r.get("Major topic",0)}) for r in mesh]
        mesh_rows.sort(key=lambda r:(-r["Auto MeSH score"],r["Term"]))
        blocks=[]
        details=[]
        used_text=set()
        used_mesh=set()
        with st.spinner("Ranking observed vocabulary by concept…"):
            for concept in concepts:
                # Avoid placing the same term into multiple AND-connected concepts.
                pool=[r for r in grouped if r["Term"] not in used_text]
                mpool=[r for r in mesh_rows if r["Term"] not in used_mesh]
                ranked=apply_ranking(pool,concept,"Hybrid",.8,"Score","TF-IDF rank") if use_semantic else pool
                ranked_mesh=apply_ranking(mpool,concept,"Hybrid",.8,"Auto MeSH score","Frequency rank") if use_semantic and mpool and mesh_n else mpool
                selected=select_terms(pool,concept,int(text_n),ranked=ranked)
                controlled=select_terms(mpool,concept,int(mesh_n),mesh=True,ranked=ranked_mesh) if mesh_n else []
                used_text.update(r["Term"] for r in selected)
                used_mesh.update(r["Term"] for r in controlled)
                blocks.append(format_block(selected,controlled))
                for kind,chosen in (("Title/abstract",selected),("MeSH",controlled)):
                    for r in chosen:
                        details.append({"Concept":concept,"Type":kind,"Observed term":r["Term"],
                            "Query term(s)":" OR ".join(r.get("Patterns",[r["Term"]])),
                            "Observed variants":", ".join(r.get("Variants",[r["Term"]])),
                            "Documents":r["Documents"],"Semantic similarity":r.get("Semantic similarity",""),
                            "Consensus ranks":r.get("Consensus ranks","")})
        st.session_state["consensus_auto_result"]=(blocks,details)
        st.session_state["consensus_auto_signature"]=sig
        st.session_state.pop("consensus_auto_editor",None)
        st.session_state.pop("consensus_recall_result",None)
    blocks,details=st.session_state["consensus_auto_result"]
    if details:
        with st.expander("Audit: selected terms, original variants and seed-paper ranks",expanded=False):
            st.dataframe(details,use_container_width=True)
            download("Export automatic term audit",details,"consensus_auto_audit.csv")
    query=build_query(blocks)
    if not query:
        st.warning("No complete draft: no sufficiently relevant observed terms for "+", ".join(c for c,b in zip(concepts,blocks) if not b)+". Adjust concept labels or minimum document frequency.")
        return
    draft=st.text_area("Editable PubMed draft (OR within blocks; AND between blocks)",value=query,key="consensus_auto_editor",height=240)
    st.download_button("Download compact PubMed query",draft,"consensus_auto_query.txt",key="consensus_auto_download")
    st.caption("Truncation is limited to observed regular inflections with a sufficiently long shared prefix. MeSH descriptors remain exact and explode by default. Verify recall with known relevant papers and inspect PubMed Search Details.")

    render_seed_recall(concepts,blocks,query,papers,matches,mesh,title_weight,use_semantic)


def render_seed_recall(concepts,blocks,query,papers,matches,mesh,title_weight,use_semantic):
    st.markdown("#### Iterative PubMed seed-recall calibration")
    st.caption("Hard constraint: recover 100% of verified seed PMIDs across at least two independent dimensions. Then minimize the unrestricted PubMed hit count and remove redundant vocabulary. PMIDs are never included in the exported strategy.")
    frameworks={
        "Flexible (PICO / PCC / SPIDER / other)":["Exposure / intervention / concept","Outcome / evaluation / second concept","Population / sample","Context / setting","Comparison","Design / research type"],
        "PICO":["Population","Intervention / exposure","Comparison","Outcome"],
        "PCC":["Population","Concept","Context"],
        "SPIDER":["Sample","Phenomenon of interest","Design","Evaluation","Research type"],
        "PECO":["Population","Exposure","Comparison","Outcome"],
        "Other (custom dimensions)":[f"Dimension {i}" for i in range(1,7)]
    }
    framework=st.selectbox("Question framework",list(frameworks),key="consensus_precision_framework")
    roles=frameworks[framework]
    if len(concepts)>len(roles):
        st.warning("Select a framework with enough dimensions or consolidate the concept blocks.")
        return
    assignments=[]
    for i,concept in enumerate(concepts):
        default=i
        if framework=="PICO":
            default=[1,3,0,2][i]
        elif framework=="PCC":
            default=[1,2,0][i]
        elif framework=="SPIDER":
            default=[1,3,0,2,4][i]
        elif framework=="PECO":
            default=[1,3,0,2][i]
        assignments.append(st.selectbox(f"Dimension for: {concept}",roles,index=default,
            key=f"consensus_precision_role_{framework}_{i}_{concept}"))
    st.caption("These are provisional role assignments, not automatically validated PICO/PCC/SPIDER classifications. Correct them if necessary.")
    if len(set(assignments))!=len(assignments):
        st.warning("Assign distinct roles to all concept blocks.")
        return
    framework_sig=(framework,tuple(zip(concepts,assignments)))
    if st.session_state.get("consensus_precision_framework_sig")!=framework_sig:
        st.session_state.pop("consensus_recall_result",None)
        st.session_state["consensus_precision_framework_sig"]=framework_sig
    valid=[m for m in matches if re.fullmatch(r"[1-9]\d*",str(m.get("PMID","")))]
    target={str(m["PMID"]) for m in valid}
    unresolved=[m for m in matches if not m.get("PMID")]
    if not target:
        st.info("Match the Consensus seeds in PubMed first; no verified target set is available.")
        return
    st.write(f"{len(target)} distinct verified PMIDs out of {len(papers)} Consensus seeds.")
    if unresolved:
        st.caption(f"{len(unresolved)} seeds without verified PMIDs are not in the denominator. Not found does not prove absence from PubMed.")
        if any(str(m.get("Status","")).startswith(("Lookup error","Ambiguous")) for m in unresolved):
            st.warning("Some matches are ambiguous or failed. Retry matching or verify them manually; even 100% recall of the verified set will not resolve those records.")
    st.caption("Calibration starts from the automatically generated concept blocks above, not manually edited query text. All selected dimensions remain mandatory. Expansion is followed by live removal and replacement tests, even if the initial query already recovers all seeds.")
    budget=st.number_input("Maximum PubMed requests per calibration run",30,1200,240,30,key="consensus_recall_budget")
    previous=st.session_state.get("consensus_recall_result")
    can_resume=previous is not None and previous.target==frozenset(target) and (previous.status in ("budget","error") or getattr(previous,"precision_status","") in ("budget","error")) and bool(previous.history)
    run=st.button("Test and iteratively optimize in PubMed",type="primary",key="consensus_recall_run")
    resume=st.button("Continue from last verified strategy",key="consensus_recall_resume") if can_resume else False
    if run or resume:
        start_query=previous.query if resume else query
        start_blocks=start_query.split("\nAND\n") if resume else blocks
        if resume:
            st.caption("Continuing from the last verified strategy; increase the request budget if the prior run stopped without an accepted change.")
        # Use PubMed's actual title/abstract when available, preserving the
        # original Consensus rank for source tracing; otherwise retain seed text.
        corpus=[dict(p) for p in papers]
        rank_to_pmid={}
        for m in valid:
            rank=int(m["Rank"])
            rank_to_pmid[rank]=str(m["PMID"])
            if 1<=rank<=len(corpus):
                for field,label in (("title","PubMed title"),("abstract","PubMed abstract")):
                    if m.get(label):
                        corpus[rank-1][field]=m[label]
        bar=st.progress(0.0,text="Preparing topical candidates")
        probe=PubMedProbe(email=secret("NCBI_EMAIL"),api_key=secret("NCBI_API_KEY"),budget=int(budget),
                          progress=lambda n,max_n:bar.progress(n/max_n,text=f"PubMed ESearch request {n}/{max_n}"))
        try:
            # Probe the baseline before ranking thousands of terms unnecessarily.
            initial=probe.matching(start_query,target)
            pools=[]
            if True:  # alternatives also needed when baseline has full recall
                text_pool=group_text(rank_terms(corpus,"Title + abstract",title_weight,1))
                text_pool=[r for r in text_pool if any(int(x) in rank_to_pmid for x in r["Consensus ranks"].split(",") if x.strip().isdigit())]
                mesh_pool=sorted((dict(r, **{"Recall score":r["Documents"]+.5*r.get("Major topic",0)}) for r in mesh),key=lambda r:-r["Recall score"])
                for concept in concepts:
                    anchor=content_words(concept)
                    ranked=apply_ranking(text_pool,concept,"Hybrid",.8,"Score","TF-IDF rank") if use_semantic else text_pool
                    ranked_mesh=apply_ranking(mesh_pool,concept,"Hybrid",.8,"Recall score","Frequency rank") if use_semantic else mesh_pool
                    # Lexical overlap or local semantic relevance; generic check
                    # tags are not allowed without an explicit matching concept.
                    pool=[]
                    for rows,is_mesh in ((ranked,False),(ranked_mesh,True)):
                        for r in rows:
                            overlap=bool(anchor & content_words(r["Term"]))
                            similarity=r.get("Semantic similarity")
                            anchor_words=content_words(r["Term"])
                            if len(anchor)>1 and len(anchor_words)==1 and not (isinstance(similarity,(int,float)) and similarity>=.65):
                                continue
                            if not overlap and not (isinstance(similarity,(int,float)) and similarity>=.55):
                                continue
                            if is_mesh and r["Term"].lower() in CHECKTAGS and not overlap:
                                continue
                            ranks=frozenset(int(x) for x in str(r.get("Consensus ranks","")).split(",") if x.strip().isdigit())
                            for term in ([r["Term"]] if is_mesh else list(dict.fromkeys(r.get("Patterns",[r["Term"]])+r.get("Variants",[])))):
                                if '"' not in term:
                                    pool.append(Candidate(f'"{term}"[{"mh" if is_mesh else "tiab"}]',ranks))
                                    if is_mesh:
                                        pool.append(Candidate(f'"{term}"[mh:noexp]',ranks))
                    pools.append(list(dict.fromkeys(pool)))
            # The generated blocks contain only quoted term clauses; the
            # internal OR delimiters never include user-edited Boolean syntax.
            parsed=[b[1:-1].split(" OR ") for b in start_blocks]
            # Do not offer the same clause as a synonym for multiple dimensions.
            owners=defaultdict(set)
            for i,pool in enumerate(pools):
                for c in pool:
                    owners[c.clause].add(i)
            pools=[[c for c in pool if len(owners[c.clause])==1] for pool in pools]
            result=optimize(parsed,pools,target,probe,rank_to_pmid,refine=True)
            if resume and result.history:
                if result.baseline_found!=previous.found:
                    st.warning("PubMed coverage changed since the last run; the audit starts anew with the current live baseline.")
                else:
                    prior=list(previous.history)
                    offset=len(prior)-1
                    result.history=prior+[dict(h,Step=h["Step"]+offset) for h in result.history[1:]]
                    result.baseline_found=previous.baseline_found
                    result.baseline_total=previous.baseline_total
                    result.calls+=previous.calls
            elif resume and not result.history:
                st.warning("Continuation could not verify the starting query; the previous audit is retained.")
                result=previous
            st.session_state["consensus_recall_result"]=result
        except (RuntimeError,ValueError) as exc:
            if not resume:
                st.session_state.pop("consensus_recall_result",None)
            st.error("Calibration failed: "+str(exc))
        finally:
            probe.close()
            bar.empty()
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
        st.success("100% of the verified seed PMIDs recovered across all required dimensions.")
        if getattr(result,"precision_status","")=="finished":
            st.caption("No further improvement found in the tested deletion and replacement neighborhood (not a global minimum).")
        else:
            st.warning("Full recall verified, but hit-count minimization is incomplete. "+result.message)
    else:
        st.warning("100% seed recall not demonstrated. "+result.message)
    st.caption(f"{result.calls} ESearch requests; {max(0,len(result.history)-1)} accepted query changes (expansion, removal, or replacement). No dimension was removed. This is calibration on the same seeds, not independent sensitivity validation.")
    if result.history:
        with st.expander("Iteration history and query changes",expanded=True):
            st.dataframe(result.history,use_container_width=True)
            download("Export iteration history",result.history,"consensus_recall_iterations.csv")
        audit=[]
        for m in matches:
            pmid=str(m.get("PMID",""))
            audit.append({"Consensus rank":m["Rank"],"Title":m["Title"],"DOI":m["DOI"],"PMID":pmid,
                          "Match status":m["Status"],"Initial retrieval":("Found" if pmid in result.baseline_found else "Missing") if pmid in target else "Not verified",
                          "Final retrieval":("Found" if pmid in result.found else "Missing") if pmid in target else "Not verified",
                          "Blocking concepts":", ".join(assignments[i]+": "+concepts[i] for i,b in enumerate(result.block_coverage) if pmid in target and pmid not in b)})
        with st.expander("Per-paper recall audit",expanded=result.status!="complete"):
            st.dataframe(audit,use_container_width=True)
            download("Export per-paper recall audit",audit,"consensus_recall_papers.csv")
        st.caption("Required dimensions: "+" · ".join(f"{a}: {c}" for c,a in zip(concepts,assignments)))
        st.code(result.query,language="text")
        st.download_button("Download calibrated PubMed search",result.query,"consensus_calibrated_query.txt",key="consensus_recall_download")
    if result.warnings:
        with st.expander("PubMed query warnings (inspect before use)"):
            st.dataframe(result.warnings,use_container_width=True)
            download("Export PubMed warnings",result.warnings,"consensus_recall_warnings.csv")
