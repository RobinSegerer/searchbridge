"""Relevance-first search drafting; PubMed is used for diagnosis, not pruning."""
from dataclasses import dataclass, field
import re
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

# A small bilingual retrieval lexicon for high-value academic concepts.
# These expressions guide ranking only; exported clauses must be observed.
ANCHOR_ALIASES=[
    (r"\ballgemeinwissen\b|\bgeneral knowledge\b|\bcrystallized intelligence\b|\bkristallin\w* intelligenz\b",
     "general knowledge; factual knowledge; crystallized intelligence; cultural knowledge; knowledge acquisition; Allgemeinwissen"),
    (r"\biq\b|\bintelligenztest\w*\b|\bintelligence test\w*\b|\biq.test\w*\b",
     "IQ; intelligence tests; intelligence quotient; intelligence test scores; cognitive ability; psychometric testing"),
    (r"\bwortschatz\b|\bvocabulary\b","vocabulary; verbal knowledge; vocabulary knowledge; Wortschatz"),
    (r"\blesekompetenz\b|\breading comprehension\b","reading comprehension; reading literacy; Lesekompetenz"),
    (r"\bgedächtnis\b|\bmemory\b","memory; memory performance; Gedächtnis"),
    (r"\bdepression\b|\bdepressiv\w*\b","depression; depressive symptoms; depressive disorder"),
]
TREND=re.compile(r"\b(?:jahrzehnt\w*|jahre[n]?|abgenommen|zugenommen|rückgang|anstieg|zeittrend\w*|zeitlich\w*|historisch\w*|generation\w*|decade\w*|secular trend\w*|cohort trend\w*|over time|historical trend\w*|generational change)\b",re.I)
TREND_ANCHOR="secular trends; cohort differences; cohort effects; generational differences; historical change; score changes; time trends; birth cohort; longitudinal trends; score decline; score increase"
COGNITIVE_TREND_ANCHOR=TREND_ANCHOR+"; Flynn effect; reverse Flynn effect"
EXPLANATION_ANCHOR="explanations; determinants; causes; causal mechanisms; causal pathways; environmental influences; explanatory factors; contributing factors"
EXPLANATION=re.compile(r"^\s*(?:welche erklärung\w*|was sind (?:die )?ursachen|warum|what explanations|what causes|why|which explanations|what factors explain|how can .* be explained)\b",re.I)
EVIDENCE=re.compile(r"^\s*(?:was sagen|was zeigen|welche ergebnisse|what do .* (?:show|say|suggest)|what does .* (?:show|say|suggest)|what evidence)\b",re.I)

def _alias(text):
    matches=[label for pattern,label in ANCHOR_ALIASES if re.search(pattern,text,re.I)]
    return "; ".join(matches) if matches else text

def question_anchors(question):
    """Keep substantive first question distinct from supporting evidence and
    explanatory follow-ups. Generic explanations are not required AND filters."""
    sentences=[s.strip() for s in re.split(r"[?!;\n]+",question) if s.strip()]
    main=sentences[0] if sentences else question
    topical=[]; optional=[]
    trend=bool(TREND.search(main))
    for s in sentences or [main]:
        if EXPLANATION.search(s):
            optional.append(EXPLANATION_ANCHOR)
            continue
        if s!=main and EVIDENCE.search(s):
            optional.append(_alias(s))
            continue
        if TREND.search(s):
            trend=True
        # Explicit aliases identify the substantive construct, not a question
        # about the construct's direction of change.
        for part in suggest_concepts(s):
            topical.append(_alias(part))
    topical=list(dict.fromkeys(t for t in topical if content_words(t)))
    if trend and topical:
        cognitive=any(re.search(pattern,question,re.I) for pattern,_ in ANCHOR_ALIASES[:2])
        topical.append(COGNITIVE_TREND_ANCHOR if cognitive else TREND_ANCHOR)
    return topical or [main], list(dict.fromkeys(optional))

def draft_strategy(text_rows, mesh_rows, question, encoder=None):
    """Use question concepts as soft topical anchors, not required PICO slots.

    Relevance gates precede ranking; retain qualifying families, including MeSH,
    regardless of whether they uniquely retrieve a seed. Bounds are for UI/API
    usability, never a target for minimal query length.
    """
    qwords=content_words(question)
    anchors,optional_anchors=question_anchors(question)
    core_count=len(anchors)
    anchors+=optional_anchors
    aw=[content_words(c) for c in anchors]
    # Treat a question with no reliable split as one soft anchor.
    if not anchors:
        anchors=[question]
        aw=[qwords]
    qwords |= set().union(*aw)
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
    # Embed each alias separately; long synonym lists obscure individual
    # concept meaning and can penalize specialized equivalent phrases.
    focuses=[]
    focus_indices=[]
    for a in anchors:
        parts=list(dict.fromkeys(x.strip() for x in a.split(";") if x.strip()))
        focus_indices.append(list(range(1+len(focuses),1+len(focuses)+len(parts))))
        focuses.extend(parts)
    if encoder is not None and candidates:
        try:
            vectors=[_unit(v) for v in encoder.embed([question]+focuses+[r["label"] for r in candidates],batch_size=32)]
            if len(vectors)!=1+len(focuses)+len(candidates) or len({len(v) for v in vectors})!=1:
                raise ValueError("Invalid embeddings")
            mode="semantic + lexical"
        except Exception:
            vectors=[]
            mode="lexical (embedding unavailable)"
    groups=[[] for _ in anchors]
    extra=[]
    for idx,r in enumerate(candidates):
        w=r["words"]
        v=vectors[1+len(focuses)+idx] if vectors else ()
        scores=[]
        for j,a in enumerate(aw):
            sim=max((_dot(v,vectors[k]) for k in focus_indices[j]),default=0.) if vectors else 0.
            overlap=len(w&a)/max(1,len(w|a))
            exact=w==a
            # An entire anchor or a multiword subphrase is evidence; a lone
            # shared word in a phrase is not enough unless embeddings agree.
            alias_words=[content_words(part) for part in anchors[j].split(";")]
            alias_match=any(x and (x==w or (len(x)>=2 and x<=w)) for x in alias_words)
            lexical=alias_match or exact or (bool(a) and a<=w) or (len(w)>=2 and w<=a) or (r["kind"]=="mh" and bool(w) and w<=a)
            eligible=lexical or sim>=.48 or (overlap>=.25 and sim>=.36)
            if len(anchors)==1 and not vectors and w<=qwords:
                eligible=True
            relevance=max(.94 if alias_match or exact else .72 if lexical else 0.,sim,.6*overlap)
            scores.append((eligible,relevance,j,sim))
        choices=[x for x in scores if x[0]]
        if not choices:
            continue
        _,rel,j,sim=max(choices,key=lambda x:(x[1],x[3],-x[2]))
        r=dict(r,relevance=rel,semantic=sim,rank=.78*rel+.22*r["info"],vector=v)
        groups[j].append(r)
    # For an unsplit question, derive distinct concepts from selected terms.
    # Merge only similar terms, and do not force a number of concept blocks.
    if len(anchors)==1 and groups[0] and ";" not in anchors[0]:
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
    supplementary=[]
    for group_index,(anchor,pool) in enumerate(zip(anchors,groups)):
        optional=bool(optional_anchors) and group_index>=core_count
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
                                  "Relevance":round(r["relevance"],3),"Documents":r["docs"],"Included":not optional,"Role":"Supplementary" if optional else "Main strategy"})
        if clauses:
            if optional:
                supplementary.append((anchor,clauses))
            else:
                blocks.append(clauses)
                labels.append(anchor)
    if extra:
        notes.append(f"{len(extra)} additional relevant candidates are listed in the relevance audit but not automatically AND-linked or included beyond the per-block limits.")
    for r in extra:
        audit.append({"Concept":"Additional candidate","Term":r["label"],"Clause":" OR ".join(f'"{f}"[{r["kind"]}]' for f in r["forms"]),
                      "Type":r["kind"].upper(),"Relevance":round(r["relevance"],3),"Documents":r["docs"],"Included":False,"Role":"Additional candidate"})
    if not any("[mh]" in c for b in blocks for c in b):
        notes.append("No relevant assigned MeSH descriptor could be integrated. Review the MeSH table; unrelated headings are not forced into the strategy.")
    if not vectors:
        notes.append("Semantic matching unavailable; lexical relevance and limited bilingual aliases only. Synonyms may be missed.")
    if optional_anchors:
        notes.append("Evidence follow-up questions are treated as supplementary searches rather than mandatory AND filters. Explanatory follow-ups are optional and are not forced into the main query.")
    return Draft(blocks,labels,audit,mode,notes,supplementary)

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
