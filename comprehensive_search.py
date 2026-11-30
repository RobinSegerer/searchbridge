"""Relevance-first search drafting; PubMed is used for diagnosis, not pruning."""
from dataclasses import dataclass, field
from auto_query import content_words, CHECKTAGS
from semantic_ranking import _unit, _dot
from seed_recall import query_for, SearchError, BudgetReached
from cluster_search import GENERIC_MESH

@dataclass
class Draft:
    blocks: list
    labels: list
    terms: list
    mode: str
    notes: list = field(default_factory=list)
    supplementary: list = field(default_factory=list)

@dataclass
class Diagnosis:
    query: str
    target: frozenset
    found: frozenset = frozenset()
    total: int | None = None
    verified: bool = False
    terms: list = field(default_factory=list)
    blocks: list = field(default_factory=list)
    status: str = "not_tested"
    message: str = ""
    calls: int = 0
    warnings: list = field(default_factory=list)

# Use the actual ranked harvest as the source of truth. The original question
# already informs the upstream ranking; no second question-similarity gate.
GENERIC_TEXT=set("test tests score scores result results study studies research analysis data sample samples group groups effect effects factor factors model models level levels measure measures assessment difference differences change changes performance participants significant age ages time year years".split())

def draft_strategy(text_rows, mesh_rows, question="", encoder=None):
    """Build from the same ranked TIAB and MeSH rows that are displayed.
    Cluster semantic/lexical neighbors, retain vocabulary within selected
    blocks and expose remaining groups separately. Never prune by seed recall.
    """
    candidates=[]
    excluded=[]
    for rows,kind,limit in ((text_rows,"tiab",60),(mesh_rows,"mh",35)):
        usable=[]
        for i,r in enumerate(rows):
            label=str(r.get("Term","")).strip()
            words=content_words(label)
            if not words or '"' in label or int(r.get("Documents",0))<1:
                continue
            if kind=="mh" and label.lower() in CHECKTAGS|GENERIC_MESH:
                excluded.append((label,kind,"Generic check tag or methodology"))
                continue
            if kind=="tiab" and len(words)==1 and words<=GENERIC_TEXT:
                excluded.append((label,kind,"Generic isolated word"))
                continue
            forms=tuple(dict.fromkeys(r.get("Patterns") or [label])) if kind=="tiab" else (label,)
            forms=tuple(f for f in forms if f and '"' not in f)
            if forms:
                usable.append(dict(label=label,kind=kind,words=words,forms=forms,
                                   docs=int(r["Documents"]),source_rank=i+1,
                                   major=int(r.get("Major topic",0)),vector=()))
        if not usable:
            continue
        maxdocs=max(r["docs"] for r in usable)
        # Rank position comes directly from the displayed hybrid ranking.
        # MeSH has its own quota and can never be crowded out by text terms.
        for i,r in enumerate(usable):
            r["rank_score"]=.75/(1+i/15)+.20*r["docs"]/maxdocs+.05*min(1,r["major"]/max(1,r["docs"]))
            if i<limit:
                candidates.append(r)
            else:
                excluded.append((r["label"],kind,"Below ranked candidate limit"))
    if not candidates:
        return Draft([],[],[],"ranked harvest",["No usable harvested terms."])
    mode="ranked harvest + lexical grouping"
    if encoder is not None:
        try:
            vectors=[_unit(v) for v in encoder.embed([r["label"] for r in candidates],batch_size=32)]
            if len(vectors)!=len(candidates) or len({len(v) for v in vectors})!=1:
                raise ValueError("Invalid embeddings")
            for r,v in zip(candidates,vectors):
                r["vector"]=v
            mode="ranked harvest + semantic / lexical grouping"
        except Exception:
            pass
    def affinity(a,b):
        x,y=a["words"],b["words"]
        if x==y:
            return 1.
        sim=_dot(a["vector"],b["vector"]) if a["vector"] and b["vector"] else 0.
        overlap=len(x&y)/max(1,len(x|y))
        # Morphological variants and nested phrases with substantive shared
        # vocabulary; a generic shared word alone is insufficient.
        shared=(x&y)-GENERIC_TEXT
        if shared and (x<=y or y<=x):
            if min(len(x),len(y))>=2 or (min(len(x),len(y))==1 and max(len(x),len(y))<=3):
                return max(.76,sim)
        if sim>=.60 or (sim>=.46 and overlap>=.34 and shared):
            return sim
        return 0.
    pools=[]
    ordered=sorted(candidates,key=lambda r:(-r["rank_score"],r["source_rank"],r["label"],r["kind"]))
    for r in ordered:
        matches=[(affinity(r,p[0]),i) for i,p in enumerate(pools)]
        fit,i=max(matches,default=(0,-1))
        if fit:
            pools[i].append(r)
        else:
            pools.append([r])
    def group_score(p):
        kinds={r["kind"] for r in p}
        return p[0]["rank_score"]+.16*(len(kinds)==2)+.055*min(6,len(p)-1)
    pools.sort(key=lambda p:(-group_score(p),p[0]["label"]))
    # Keep the strongest few independent concepts as a suggested AND query.
    # Do not blindly AND dozens of narrower or unrelated concepts.
    main=[]
    for p in pools:
        if not main or (len(main)<3 and group_score(p)>=.55 and
                        not any(affinity(p[0],q[0]) for q in main)):
            main.append(p)
    # When substantive MeSH is present, make sure at least one such group
    # appears in the main search, even when no textual synonym was clustered.
    def contains(p,kind):
        return any(r["kind"]==kind for r in p)
    for kind in ("mh","tiab"):
        if not any(contains(p,kind) for p in main):
            candidate=next((p for p in pools if contains(p,kind)),None)
            if candidate is not None and candidate not in main:
                main.append(candidate)
    # Include additional compatible phrases in the main OR blocks when the
    # similarity is clear relative to the other main concepts. Preserve every
    # remaining group as a separate suggestion rather than dropping it.
    for p in list(pools):
        if p in main:
            continue
        matches=sorted(((max(affinity(p[0],r) for r in q[:4]),i) for i,q in enumerate(main)),reverse=True)
        if matches and matches[0][0]>=.60 and (len(matches)==1 or matches[0][0]-matches[1][0]>=.08):
            main[matches[0][1]].extend(p)
            pools.remove(p)
    blocks=[]; labels=[]; audit=[]; additional=[]
    for p in pools:
        included=p in main
        label=p[0]["label"]
        clauses=[]
        for r in p:
            for f in r["forms"]:
                clause=f'"{f}"[{r["kind"]}]'
                if clause in clauses:
                    continue
                clauses.append(clause)
                audit.append({"Concept":label,"Term":r["label"],"Clause":clause,
                              "Type":r["kind"].upper(),"Harvest rank":r["source_rank"],
                              "Documents":r["docs"],"Included":included,
                              "Role":"Main strategy" if included else "Additional concept block"})
        if included:
            blocks.append(clauses)
            labels.append(label)
        else:
            additional.append((label,clauses))
    for label,kind,reason in excluded:
        audit.append({"Concept":"","Term":label,"Clause":"","Type":kind.upper(),
                      "Harvest rank":None,"Documents":None,"Included":False,"Role":reason})
    notes=[]
    if encoder is None or "semantic" not in mode:
        notes.append("Semantic grouping unavailable: using ranked vocabulary and lexical grouping. Review concept boundaries.")
    if not any("[mh]" in c for b in blocks for c in b):
        notes.append("No substantive assigned MeSH terms were available in the ranked harvest.")
    if additional:
        notes.append("Additional harvested concept blocks are shown separately so they do not automatically restrict the main search with AND.")
    return Draft(blocks,labels,audit,mode,notes,additional)

def diagnose(draft,pmids,probe):
    """Leave-one-clause-out tests relative to the fixed full query.
    A term is necessary only for the particular retrieved seed set if removing
    it from its OR block loses at least one retrieved seed. Never change query.
    """
    target=frozenset(str(p) for p in pmids)
    out=Diagnosis(query_for(draft.blocks),target)
    try:
        out.found=probe.matching(out.query,target) if target else frozenset()
        out.total=probe.count(out.query)
        out.verified=bool(target)
        for i,b in enumerate(draft.blocks):
            label=draft.labels[i]
            hits=probe.matching(query_for([b]),target) if target else frozenset()
            out.blocks.append({"Concept":label,"Seed papers matched":len(hits),
                               "Missing PMIDs":", ".join(sorted(target-hits)),
                               "Verified seeds":len(target)})
            for j,c in enumerate(b):
                row={"Concept":label,"Search term":c,"Status":"Not tested","Seeds lost":None,"Lost PMIDs":""}
                if len(b)==1:
                    row["Status"]="Only clause in block"
                elif not target or not out.found:
                    row["Status"]="No retrieved seeds to assess"
                else:
                    test=[list(x) for x in draft.blocks]
                    test[i]=b[:j]+b[j+1:]
                    remaining=probe.matching(query_for(test),target)
                    if not remaining<=out.found:
                        raise SearchError("Unexpected non-monotonic result during clause removal.")
                    lost=out.found-remaining
                    row.update({"Status":"Necessary for retrieved seeds" if lost else "No unique seed contribution",
                                "Seeds lost":len(lost),"Lost PMIDs":", ".join(sorted(lost))})
                out.terms.append(row)
        out.status="complete"
    except (BudgetReached,SearchError) as exc:
        out.status="partial"
        out.message=str(exc)
    finally:
        out.calls=getattr(probe,"calls",0)
        out.warnings=list(getattr(probe,"warnings",[]))
    return out
