"""Relevance-first search drafting; PubMed is used for diagnosis, not pruning."""
from dataclasses import dataclass, field
from auto_query import content_words, suggest_concepts, CHECKTAGS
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

def draft_strategy(text_rows, mesh_rows, question, encoder=None):
    """Use question concepts as soft topical anchors, not required PICO slots.

    Relevance gates precede ranking; retain qualifying families, including MeSH,
    regardless of whether they uniquely retrieve a seed. Bounds are for UI/API
    usability, never a target for minimal query length.
    """
    qwords=content_words(question)
    anchors=list(dict.fromkeys(c for c in suggest_concepts(question) if content_words(c)))
    aw=[content_words(c) for c in anchors]
    # Treat a question with no reliable split as one soft anchor.
    if not anchors:
        anchors=[question]
        aw=[qwords]
    candidates=[]
    for rows,kind in ((text_rows,"tiab"),(mesh_rows,"mh")):
        usable=[]
        for r in rows:
            label=str(r["Term"]).strip()
            words=content_words(label)
            if not words or '"' in label:
                continue
            # Checktags and methodology are not substantive unless asked for.
            if kind=="mh" and label.lower() in CHECKTAGS|GENERIC_MESH and not words<=qwords:
                continue
            docs=int(r.get("Documents",0))
            if docs<1:
                continue
            raw=float(r.get("Score",0)) if kind=="tiab" else docs+.5*float(r.get("Major topic",0))
            forms=tuple(dict.fromkeys(r.get("Patterns",[label]))) if kind=="tiab" else (label,)
            forms=tuple(f for f in forms if f and '"' not in f)
            if forms:
                usable.append(dict(label=label,words=words,kind=kind,forms=forms,docs=docs,raw=raw))
        usable.sort(key=lambda r:(-r["raw"],-r["docs"],r["label"]))
        scale=max((r["raw"] for r in usable),default=1) or 1
        maxdocs=max((r["docs"] for r in usable),default=1)
        # Include lexical matches even below the statistical shortlist.
        pool=[r for i,r in enumerate(usable) if i<(350 if kind=="tiab" else 200) or r["words"]&qwords]
        for r in pool:
            r["info"]=.55*r["raw"]/scale+.45*r["docs"]/maxdocs
            candidates.append(r)
    mode="lexical"
    vectors=[]
    if encoder is not None and candidates:
        try:
            vectors=[_unit(v) for v in encoder.embed([question]+anchors+[r["label"] for r in candidates],batch_size=32)]
            if len(vectors)!=1+len(anchors)+len(candidates) or len({len(v) for v in vectors})!=1:
                raise ValueError("Invalid embeddings")
            mode="semantic + lexical"
        except Exception:
            vectors=[]
            mode="lexical (embedding unavailable)"
    groups=[[] for _ in anchors]
    extra=[]
    for idx,r in enumerate(candidates):
        w=r["words"]
        v=vectors[1+len(anchors)+idx] if vectors else ()
        scores=[]
        for j,a in enumerate(aw):
            sim=_dot(v,vectors[1+j]) if vectors else 0.
            overlap=len(w&a)/max(1,len(w|a))
            exact=w==a
            # An entire anchor or a multiword subphrase is evidence; a lone
            # shared word in a phrase is not enough unless embeddings agree.
            lexical=exact or (bool(a) and a<=w) or (len(w)>=2 and w<=a) or (r["kind"]=="mh" and bool(w) and w<=a)
            eligible=lexical or sim>=.59 or (overlap>=.34 and sim>=.44)
            if len(anchors)==1 and not vectors and w<=qwords:
                eligible=True
            relevance=max(.88 if exact else .72 if lexical else 0.,sim,.6*overlap)
            scores.append((eligible,relevance,j,sim))
        choices=[x for x in scores if x[0]]
        if not choices:
            continue
        _,rel,j,sim=max(choices,key=lambda x:(x[1],x[3],-x[2]))
        r=dict(r,relevance=rel,semantic=sim,rank=.78*rel+.22*r["info"],vector=v)
        groups[j].append(r)
    # For an unsplit question, derive distinct concepts from selected terms.
    # Merge only similar terms, and do not force a number of concept blocks.
    if len(anchors)==1 and groups[0]:
        pools=[]
        for r in sorted(groups[0],key=lambda r:(-r["rank"],-r["docs"],r["label"])):
            best=None
            for i,p in enumerate(pools):
                a=p[0]
                x,y=r["words"],a["words"]
                sim=_dot(r["vector"],a["vector"]) if r["vector"] and a["vector"] else 0.
                if x==y or sim>=.73 or (sim>=.61 and len(x&y)/max(1,len(x|y))>=.5):
                    score=1. if x==y else sim
                    if best is None or score>best[0]:
                        best=(score,i)
            if best is None:
                pools.append([r])
            else:
                pools[best[1]].append(r)
        # Prefer question-explicit clusters, avoid AND-ing lexical fragments
        # of a concept already represented. Keep other candidates in the audit.
        chosen=[]
        represented=set()
        for p in pools:
            overlap=p[0]["words"]&qwords
            if not chosen or (overlap-represented and len(chosen)<4):
                chosen.append(p)
                represented.update(overlap)
        # Related candidates not assigned to a selected block are reviewable,
        # not automatically AND-connected (which would create arbitrary filters).
        extra=[r for p in pools if p not in chosen for r in p]
        groups=chosen
        anchors=[p[0]["label"] for p in chosen]
    blocks=[]
    labels=[]
    audit=[]
    notes=[]
    for anchor,pool in zip(anchors,groups):
        if not pool:
            notes.append("No qualifying harvested terms for: "+anchor)
            continue
        pool.sort(key=lambda r:(-r["rank"],-r["docs"],r["label"]))
        # Separate generous limits; TIAB can never crowd out relevant MeSH.
        selected=[]
        for kind,limit in (("tiab",20),("mh",12)):
            relevant=[r for r in pool if r["kind"]==kind]
            selected.extend(relevant[:limit])
            extra.extend(relevant[limit:])
        clauses=[]
        for r in selected:
            for f in r["forms"]:
                clause=f'"{f}"[{r["kind"]}]'
                if clause not in clauses:
                    clauses.append(clause)
                    audit.append({"Concept":anchor,"Term":r["label"],"Clause":clause,"Type":r["kind"].upper(),
                                  "Relevance":round(r["relevance"],3),"Documents":r["docs"],"Included":True})
        if clauses:
            blocks.append(clauses)
            labels.append(anchor)
    if extra:
        notes.append(f"{len(extra)} additional relevant candidates are listed in the relevance audit but not automatically AND-linked or included beyond the per-block limits.")
    for r in extra:
        audit.append({"Concept":"Additional candidate","Term":r["label"],"Clause":" OR ".join(f'"{f}"[{r["kind"]}]' for f in r["forms"]),
                      "Type":r["kind"].upper(),"Relevance":round(r["relevance"],3),"Documents":r["docs"],"Included":False})
    if not any("[mh]" in c for b in blocks for c in b):
        notes.append("No relevant assigned MeSH descriptor could be integrated. Review the MeSH table; unrelated headings are not forced into the strategy.")
    if not vectors:
        notes.append("Semantic matching unavailable; lexical relevance only. Synonyms may be missed.")
    return Draft(blocks,labels,audit,mode,notes)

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
