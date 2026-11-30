"""Expanding ranked vocabulary with at most four stable concept blocks."""
from dataclasses import dataclass, field
from copy import deepcopy
from functools import lru_cache
from cluster_validation import vocabulary, Group
from concept_similarity import strong_link, conflicts, normalized, role
from question_facets import tokens, parse_facets, assign_facets
from semantic_ranking import _unit, _dot
from query_redundancy import plausible_subsumption
from seed_recall import query_for, SearchError, BudgetReached

ENGINE_VERSION="4.1 — adaptive concept clusters"
HIT_CAP=7500
MAX_ROUNDS=8
MAX_CLUSTERS=4
MIN_CLUSTERS=2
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
    stage: str = ""
    omitted: list = field(default_factory=list)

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

def _natural_clusters(terms):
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

def _key(t):
    return t.kind,t.label

def _priority(g):
    # Stable hybrid-rank evidence, with modest support for coherent vocabulary.
    ranks=[t.rank for t in g.items]
    return (sum(1/(5+r) for r in ranks),-min(ranks),len(ranks))

def cluster_terms(terms,max_clusters=MAX_CLUSTERS,previous=None,
                  question="",encoder=None,audit=None):
    """Retain at most max_clusters coherent concept cores. On later rounds,
    match the existing cores to the expanded ranked vocabulary; never create
    a new AND block simply because a new term has appeared. When reducing k,
    reassign omitted core terms only when supported by a remaining concept.
    """
    if not terms:
        return []
    max_clusters=max(1,min(MAX_CLUSTERS,max_clusters))
    facets=parse_facets(question)
    ass=assign_facets(terms,facets,encoder) if facets else [None]*len(terms)
    facet_of={_key(t):a for t,a in zip(terms,ass)}
    current={_key(t):t for t in terms}
    if previous:
        cores=[Group([current[_key(t)] for t in g.items if _key(t) in current],g.label)
               for g in previous]
        cores=[g for g in cores if g.items]
        if not cores:
            cores=_natural_clusters(terms)
    else:
        cores=_natural_clusters(terms)
    def facet(g):
        counts={}
        for t in g.items:
            a=facet_of.get(_key(t))
            if a is not None:
                counts[a]=counts.get(a,0)+1
        if not counts:
            return None
        return max(counts,key=lambda a:(counts[a],-a))
    # Keep explicit relationship concepts if they are represented. Other
    # clusters compete on hybrid ranks and number of relevant alternatives.
    ordered=sorted(cores,key=_priority,reverse=True)
    kept=[]
    for a in range(len(facets)):
        matches=[g for g in ordered if facet(g)==a]
        if matches and len(kept)<max_clusters:
            kept.append(matches[0])
    for g in ordered:
        if len(kept)>=max_clusters:
            break
        if g not in kept:
            # Do not make two obligatory blocks from one explicit concept.
            a=facet(g)
            if a is not None and any(facet(h)==a for h in kept):
                continue
            kept.append(g)
    if not kept:
        return []
    # Fixed representatives avoid gradual semantic drift through chains of
    # newly assigned words. Existing memberships are preserved when possible.
    anchors=[]
    for g in kept:
        ranked=sorted(g.items,key=lambda t:(-sum(_similarity(t,u) for u in g.items)/len(g.items),t.rank,t.kind))
        anchors.append(ranked[:min(4,len(ranked))])
    assigned={_key(t) for g in kept for t in g.items}
    for t in sorted(terms,key=lambda t:(t.rank,t.kind!="tiab",t.label)):
        if _key(t) in assigned:
            continue
        scores=[]
        for j,g in enumerate(kept):
            a,b=facet_of.get(_key(t)),facet(g)
            if a is not None and b is not None and a!=b:
                continue
            if any(conflicts(t,u) for u in g.items):
                continue
            sims=[_similarity(t,u) for u in anchors[j]]
            linked=any(_link(t,u) for u in g.items)
            score=.55*max(sims)+.45*sum(sims)/len(sims)
            if linked:
                score=1.
            # A term cannot enter a block solely because it occurs in the
            # same seeds. Require a direct concept link or strong similarity.
            if linked or (max(sims)>=.60 and score>=.52):
                scores.append((score,j))
        scores.sort(reverse=True)
        if scores and (len(scores)==1 or scores[0][0]-scores[1][0]>=.07):
            kept[scores[0][1]].items.append(t)
            assigned.add(_key(t))
        elif audit is not None:
            audit.append({"Type":t.kind.upper(),"Rank":t.rank,"Term":t.label,
                          "Reason":"No sufficiently clear match to a retained concept block"})
    for g in kept:
        g.items.sort(key=lambda t:(t.rank,t.kind!="tiab",t.label))
    return sorted(kept,key=lambda g:(min(t.rank for t in g.items),g.label))

def run_iterations(text_rows,mesh_rows,pmids,probe,encoder=None,metadata=None,
                   question="",progress=None,max_rounds=MAX_ROUNDS):
    """Rank prefixes expand 30/10, 40/15, ...; retain existing concept
    cores, reduce k if recall is incomplete, reassign or omit outliers.
    Each full AND query is measured; no global OR fallback."""
    target=frozenset(str(p) for p in pmids)
    out=IterationResult(target)
    metadata=metadata or {}
    vectors={}
    pair_cache={}
    previous=None
    previous_groups=None
    def measure(i,nt,nm,groups,removed,filtered,omitted,mode,stage):
        q=query_for([g.clauses() for g in groups])
        total=probe.count(q)
        found=probe.matching(q,target) if target and total else frozenset()
        ids=" OR ".join(x+"[uid]" for x in sorted(target))
        warning="PubMed query warning" if _warned(probe,q) or (target and _warned(probe,f"({q}) AND ({ids})")) else ""
        attempt=Attempt(i+1,nt,nm,groups,q,found,total,removed,filtered,mode,warning,stage,omitted)
        out.attempts.append(attempt)
        if 0<total<=HIT_CAP and not warning:
            score=(len(found),len(groups)>=MIN_CLUSTERS,sum(len(g.clauses()) for g in groups),-i)
            if out.best is None or score>(len(out.best.found),len(out.best.groups)>=MIN_CLUSTERS,sum(len(g.clauses()) for g in out.best.groups),1-out.best.iteration):
                out.best=attempt
            if target and found==target:
                out.best=attempt
                out.status="complete"
                out.message="All verified seeds retrieved within the hit cap."
            elif not target:
                out.status="unverified"
                out.message="Hit cap checked; no verified seed IDs available."
        return attempt
    try:
        for i in range(max_rounds):
            nt,nm=min(30+10*i,len(text_rows)),min(10+5*i,len(mesh_rows))
            if (nt,nm)==previous:
                out.message="Ranked vocabulary exhausted."
                break
            previous=(nt,nm)
            if progress:
                progress(i+1,nt,nm)
            mode="semantic + lexical average linkage with stable concept cores" if encoder is not None else "lexical fallback"
            try:
                terms,filtered=_prepare(text_rows[:nt],mesh_rows[:nm],encoder,metadata,vectors)
            except Exception as exc:
                out.status="partial"
                out.message="Semantic clustering failed: "+type(exc).__name__+". Previous verified draft retained, if available."
                break
            if not terms:
                continue
            terms,removed=_deduplicate(terms,probe,pair_cache,question,encoder)
            omitted=[]
            groups=cluster_terms(terms,previous=previous_groups,question=question,encoder=encoder,audit=omitted)
            if not groups:
                continue
            attempt=measure(i,nt,nm,groups,removed,filtered,omitted,mode,"Expand vocabulary" if i else "Initial clustering")
            if out.status in ("complete","unverified"):
                break
            # Too few known-item hits: try fewer concept blocks in the SAME
            # vocabulary round; do not add another obligatory cluster.
            # Keep at least two separate concepts in a multi-concept search.
            # If a candidate is already above the cap, reducing AND blocks
            # is generally counterproductive; continue with ranked expansion.
            while len(groups)>MIN_CLUSTERS and attempt.found!=target and attempt.total<=HIT_CAP:
                omitted=[]
                reduced=cluster_terms(terms,max_clusters=len(groups)-1,previous=groups,
                                      question=question,encoder=encoder,audit=omitted)
                if len(reduced)>=len(groups) or len(reduced)<MIN_CLUSTERS:
                    break
                groups=reduced
                attempt=measure(i,nt,nm,groups,removed,filtered,omitted,mode,"Reduce clusters")
                if out.status in ("complete","unverified"):
                    break
            if out.status in ("complete","unverified"):
                break
            # Preserve the last reduced set of concepts for the next prefix.
            # If that reduction crossed the cap, prefer the latest within-cap
            # partition from this round instead.
            same_round=[a for a in out.attempts if a.iteration==i+1 and a.total<=HIT_CAP and not a.warning]
            previous_groups=(max(same_round,key=lambda a:(len(a.found),-len(a.groups))).groups
                             if same_round else groups)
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
