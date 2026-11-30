"""Simple expanding ranked vocabulary search. No block selection or OR fallback."""
from dataclasses import dataclass, field
from copy import deepcopy
from functools import lru_cache
from cluster_validation import vocabulary, Group
from concept_similarity import strong_link, conflicts, normalized, role
from question_facets import tokens, parse_facets, assign_facets
from semantic_ranking import _unit, _dot
from query_redundancy import plausible_subsumption
from seed_recall import query_for, SearchError, BudgetReached

ENGINE_VERSION="4.0 — iterative ranked clustering"
HIT_CAP=7500
MAX_ROUNDS=8
MAX_REDUNDANCY_CHECKS=100

@dataclass
class Attempt:
    iteration: int
    tiab: int
    mesh: int
    groups: list
    query: str
    found: frozenset
    total: int
    removed: list = field(default_factory=list)
    filtered: list = field(default_factory=list)
    mode: str = ""
    warning: str = ""

@dataclass
class IterationResult:
    target: frozenset
    attempts: list = field(default_factory=list)
    best: Attempt | None = None
    status: str = "incomplete"
    message: str = ""
    calls: int = 0
    warnings: list = field(default_factory=list)

@lru_cache(maxsize=4096)
def _token_key(label):
    return frozenset(tokens(label))

def _link(a,b):
    if conflicts(a,b):
        return False
    return strong_link(a,b) or bool(_token_key(a.label) and _token_key(a.label)==_token_key(b.label))

def _similarity(a,b):
    if conflicts(a,b):
        return 0.
    if _link(a,b):
        return 1.
    x,y=normalized(a.label),normalized(b.label)
    lex=len(x&y)/max(1,len(x|y))
    if a.vector and b.vector:
        sem=max(0.,_dot(a.vector,b.vector))
        return max(lex,sem)
    return lex

def _warned(probe,q):
    return any(w.get("Query")==q for w in getattr(probe,"warnings",[]))

def _prepare(rows_t,rows_m,encoder,metadata,vector_cache):
    terms=vocabulary(rows_t,"tiab")+vocabulary(rows_m,"mh")
    filtered=[]
    for rows,kind in ((rows_t,"tiab"),(rows_m,"mh")):
        labels={(t.rank,t.label) for t in terms if t.kind==kind}
        for i,r in enumerate(rows,1):
            if (i,str(r.get("Term","")).strip()) not in labels:
                filtered.append({"Type":kind.upper(),"Rank":i,"Term":r.get("Term",""),
                                 "Reason":"Invalid, duplicate, generic check tag or generic isolated term"})
    for t in terms:
        m=metadata.get(t.label,{})
        t.entry_words=tuple(normalized(x) for x in m.get("entries",[]) if normalized(x))
        t.trees=tuple(m.get("trees",[]))
    missing=list(dict.fromkeys(t.label for t in terms if t.label not in vector_cache))
    if encoder is not None and missing:
        vec=[_unit(v) for v in encoder.embed(missing,batch_size=32)]
        if len(vec)!=len(missing) or len({len(v) for v in vec})!=1:
            raise ValueError("Invalid embedding output")
        vector_cache.update(zip(missing,vec))
    for t in terms:
        t.vector=vector_cache.get(t.label,())
    return terms,filtered

def _deduplicate(terms,probe,pair_cache,question="",encoder=None):
    """Before clustering, remove only directly subsumed same-concept TIAB
    alternatives. Verify zero unique records in PubMed; preserve MeSH."""
    removed=[]
    # Directly recognized explicit facets protect compound terms belonging
    # to different concepts; do not use these facets to select or drop blocks.
    facets=parse_facets(question)
    assignments=assign_facets(terms,facets,encoder) if facets else [None]*len(terms)
    positions={id(t):i for i,t in enumerate(terms)}
    pairs=[(t,c) for t in terms if t.kind=="tiab" for c in t.clauses()]
    retained={c for _,c in pairs}
    for narrow_t,narrow in sorted(pairs,key=lambda p:(len(p[1]),p[1])):
        if narrow not in retained:
            continue
        for broad_t,broad in sorted(pairs,key=lambda p:(len(p[1]),p[1])):
            if broad not in retained or not plausible_subsumption(broad,narrow):
                continue
            if conflicts(broad_t,narrow_t) or role(broad_t.label)!=role(narrow_t.label):
                continue
            a,b=assignments[positions[id(broad_t)]],assignments[positions[id(narrow_t)]]
            if a is not None and b is not None and a!=b:
                continue
            if not (_link(broad_t,narrow_t) or _similarity(broad_t,narrow_t)>=.65):
                continue
            key=(narrow,broad)
            if key not in pair_cache:
                if len(pair_cache)>=MAX_REDUNDANCY_CHECKS:
                    continue
                diff=f"({narrow}) NOT ({broad})"
                pair_cache[key]=(probe.count(diff)==0 and not _warned(probe,diff)
                    and probe.count(narrow)>0 and not _warned(probe,narrow)
                    and probe.count(broad)>0 and not _warned(probe,broad))
            if pair_cache[key]:
                retained.remove(narrow)
                removed.append({"Removed clause":narrow,"Covered by":broad,
                                "Reason":"Zero unique PubMed records; same concept"})
                break
    for t in terms:
        if t.kind=="tiab":
            t.forms=tuple(f for f in t.forms if f'"{f}"[tiab]' in retained)
    return [t for t in terms if t.forms],removed

def cluster_terms(terms):
    """Joint TIAB+MeSH constrained average-linkage clustering.
    Choose a cut by silhouette among feasible partitions with >=2 clusters.
    Never force dissimilar or explicitly incompatible terms into one block.
    """
    n=len(terms)
    if not n:
        return []
    sim=[[1. if i==j else _similarity(a,b) for j,b in enumerate(terms)] for i,a in enumerate(terms)]
    clusters=[[i] for i in range(n)]
    blocked=[[conflicts(a,b) for b in terms] for a in terms]
    links=[[i!=j and _link(a,b) for j,b in enumerate(terms)] for i,a in enumerate(terms)]
    def compatible(a,b):
        return not any(blocked[i][j] for i in a for j in b)
    # Must-links bridge spelling/inflection variants and known equivalents.
    changed=True
    while changed:
        changed=False
        for i in range(len(clusters)):
            for j in range(i+1,len(clusters)):
                a,b=clusters[i],clusters[j]
                if compatible(a,b) and any(links[x][y] for x in a for y in b):
                    a.extend(b); del clusters[j]; changed=True; break
            if changed:
                break
    def silhouette(partition):
        if len(partition)<2:
            return -1.
        scores=[]
        for a in partition:
            for i in a:
                if len(a)==1:
                    scores.append(0.); continue
                inside=sum(1-sim[i][j] for j in a if i!=j)/(len(a)-1)
                outside=min(sum(1-sim[i][j] for j in b)/len(b) for b in partition if b is not a)
                scores.append((outside-inside)/max(inside,outside,1e-12))
        return sum(scores)/n
    choices=[]
    # Keep the most coherent feasible cut; favor a smaller number of
    # substantive blocks modestly, without forcing unrelated merges.
    while len(clusters)>1:
        best=(-1.,-1,-1)
        for i,a in enumerate(clusters):
            for j in range(i+1,len(clusters)):
                b=clusters[j]
                if compatible(a,b):
                    score=sum(sim[x][y] for x in a for y in b)/(len(a)*len(b))
                    if score>best[0]:
                        best=(score,i,j)
        score,i,j=best
        # Do not let duplicated lexical families inflate silhouette and
        # split near-identical semantic clusters (including TIAB vs MeSH).
        if len(clusters)<=8 and (score<.82 or len(clusters)==2):
            choices.append((silhouette(clusters)-.012*len(clusters),deepcopy(clusters)))
        if score<.42 or len(clusters)==2:
            break
        clusters[i].extend(clusters[j]); del clusters[j]
    if choices:
        clusters=max(choices,key=lambda p:(p[0],-len(p[1])))[1]
    groups=[]
    for ids in clusters:
        items=sorted((terms[i] for i in ids),key=lambda t:(t.rank,t.kind!="tiab"))
        groups.append(Group(items,items[0].label))
    return sorted(groups,key=lambda g:(min(t.rank for t in g.items),g.label))

def run_iterations(text_rows,mesh_rows,pmids,probe,encoder=None,metadata=None,
                   question="",progress=None,max_rounds=MAX_ROUNDS):
    """Use exact ranked prefixes; rebuild every iteration from scratch.
    Stop only at full seed recall AND <=7500 unrestricted hits, or a bound.
    Every resulting cluster is AND-linked, never selected away post hoc."""
    target=frozenset(str(p) for p in pmids)
    out=IterationResult(target)
    metadata=metadata or {}
    vectors={}
    pair_cache={}
    previous=None
    try:
        for i in range(max_rounds):
            nt,nm=min(30+10*i,len(text_rows)),min(10+5*i,len(mesh_rows))
            if (nt,nm)==previous:
                out.message="Ranked vocabulary exhausted."
                break
            previous=(nt,nm)
            if progress:
                progress(i+1,nt,nm)
            mode="semantic + lexical average linkage" if encoder is not None else "lexical fallback"
            try:
                terms,filtered=_prepare(text_rows[:nt],mesh_rows[:nm],encoder,metadata,vectors)
            except Exception as exc:
                out.status="partial"
                out.message="Semantic clustering failed: "+type(exc).__name__+". Previous verified draft retained, if available."
                break
            if not terms:
                continue
            terms,removed=_deduplicate(terms,probe,pair_cache,question,encoder)
            groups=cluster_terms(terms)
            if not groups:
                continue
            q=query_for([g.clauses() for g in groups])
            total=probe.count(q)
            found=probe.matching(q,target) if target and total else frozenset()
            ids=" OR ".join(x+"[uid]" for x in sorted(target))
            warning="PubMed query warning" if _warned(probe,q) or (target and _warned(probe,f"({q}) AND ({ids})")) else ""
            attempt=Attempt(i+1,nt,nm,groups,q,found,total,removed,filtered,mode,warning)
            out.attempts.append(attempt)
            # Warnings may reflect invalid phrases: don't certify these.
            if 0<total<=HIT_CAP and not warning:
                score=(len(found),sum(len(g.clauses()) for g in groups),-i)
                if out.best is None or score>(len(out.best.found),sum(len(g.clauses()) for g in out.best.groups),1-out.best.iteration):
                    out.best=attempt
                if target and found==target:
                    out.best=attempt
                    out.status="complete"
                    out.message="All verified seeds retrieved within the hit cap."
                    break
                if not target:
                    out.status="unverified"
                    out.message="Hit cap checked; no verified seed IDs available."
                    break
        else:
            out.message=f"Iteration limit ({max_rounds}) reached."
        if out.status!="complete" and target:
            if out.best is not None:
                out.message+=" Best within-cap draft retained; full seed recall not reached."
            else:
                out.message+=" No warning-free positive-hit query within the cap was verified."
    except (BudgetReached,SearchError) as exc:
        out.status="partial"
        out.message=str(exc)+" Best verified within-cap draft retained, if available."
    finally:
        out.calls=getattr(probe,"calls",0)
        out.warnings=list(getattr(probe,"warnings",[]))
    return out
