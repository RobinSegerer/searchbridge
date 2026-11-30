"""Cluster harvested terms first; select AND blocks only after live seed tests."""
from dataclasses import dataclass, field
from auto_query import content_words, CHECKTAGS
from cluster_search import GENERIC_MESH
from comprehensive_search import GENERIC_TEXT, Draft, diagnose
from seed_recall import query_for, SearchError, BudgetReached
from semantic_ranking import _unit, _dot

@dataclass
class Vocabulary:
    label: str
    kind: str
    rank: int
    forms: tuple
    docs: int
    ranks: frozenset
    words: frozenset
    vector: tuple = ()

    def clauses(self):
        return [f'"{f}"[{self.kind}]' for f in self.forms]

@dataclass
class Group:
    items: list
    label: str
    expanded: list = field(default_factory=list)

    def clauses(self):
        return list(dict.fromkeys(c for t in self.items for c in t.clauses()))

@dataclass
class Plan:
    groups: list
    reserve: list
    mode: str
    excluded: list = field(default_factory=list)

@dataclass
class Validation:
    target: frozenset
    groups: list
    query: str = ""
    initial_query: str = ""
    initial_found: frozenset = frozenset()
    initial_verified: bool = False
    found: frozenset = frozenset()
    total: int | None = None
    status: str = "not_tested"
    selection: str = ""
    selected: list = field(default_factory=list)
    block_rows: list = field(default_factory=list)
    term_rows: list = field(default_factory=list)
    message: str = ""
    calls: int = 0
    warnings: list = field(default_factory=list)
    diagnostic_status: str = "not_started"
    verified: bool = False

def vocabulary(rows,kind):
    out=[]
    seen=set()
    for i,r in enumerate(rows,1):
        label=str(r.get("Term","")).strip()
        words=frozenset(content_words(label))
        if not words or '"' in label or int(r.get("Documents",0))<1:
            continue
        if kind=="mh" and label.lower() in CHECKTAGS|GENERIC_MESH:
            continue
        if kind=="tiab" and len(words)==1 and words<=GENERIC_TEXT:
            continue
        forms=tuple(dict.fromkeys(r.get("Patterns") or [label])) if kind=="tiab" else (label,)
        forms=tuple(f for f in forms if f and '"' not in f and "[" not in f and "]" not in f)
        if not forms or (kind,forms) in seen:
            continue
        seen.add((kind,forms))
        ranks=frozenset(int(x) for x in str(r.get("Consensus ranks","")).split(",") if x.strip().isdigit())
        out.append(Vocabulary(label,kind,i,forms,int(r["Documents"]),ranks,words))
    return out

def affinity(a,b):
    if a.words==b.words:
        return 1.
    sim=_dot(a.vector,b.vector) if a.vector and b.vector else 0.
    shared=(a.words&b.words)-GENERIC_TEXT
    overlap=len(a.words&b.words)/max(1,len(a.words|b.words))
    if shared and (a.words<=b.words or b.words<=a.words):
        return max(.78,sim)
    return max(0.,sim,.72*overlap if shared else 0.)

def _mean(a,b):
    return sum(affinity(x,y) for x in a for y in b)/(len(a)*len(b))

def _hierarchical(terms,threshold=.60):
    """Deterministic agglomerative average-linkage clustering, not k-means.
    Cut at a similarity threshold; singleton clusters are legitimate."""
    clusters=[[t] for t in terms]
    while len(clusters)>1:
        score,i,j=max((_mean(clusters[i],clusters[j]),-i,-j)
                       for i in range(len(clusters)) for j in range(i+1,len(clusters)))
        if score<threshold:
            break
        i,j=-i,-j
        clusters[i].extend(clusters[j])
        del clusters[j]
    return [Group(sorted(c,key=lambda t:t.rank),min(c,key=lambda t:t.rank).label) for c in clusters]

def _best_group(term,groups,threshold=.50):
    candidates=[]
    for i,g in enumerate(groups):
        anchors=[t for t in g.items if t.kind=="tiab"] or g.items
        scores=[affinity(term,t) for t in anchors]
        # Strong match to an individual synonym can compensate for broad groups.
        score=.65*max(scores)+.35*sum(scores)/len(scores)
        candidates.append((score,-i))
    score,i=max(candidates,default=(0.,0))
    return -i if score>=threshold else None

def build_plan(text_rows,mesh_rows,encoder=None):
    text=vocabulary(text_rows,"tiab")
    mesh=vocabulary(mesh_rows,"mh")
    primary=text[:40]
    primary_mesh=mesh[:60]
    reserve=text[40:]+mesh[60:]
    all_terms=primary+primary_mesh+reserve[:400]
    mode="average linkage (lexical)"
    if encoder is not None and all_terms:
        try:
            vectors=[_unit(v) for v in encoder.embed([t.label for t in all_terms],batch_size=32)]
            if len(vectors)!=len(all_terms) or len({len(v) for v in vectors})!=1:
                raise ValueError("Invalid embeddings")
            for t,v in zip(all_terms,vectors):
                t.vector=v
            mode="average linkage (semantic + lexical)"
        except Exception:
            pass
    groups=_hierarchical(primary)
    unmatched=[]
    for t in primary_mesh:
        i=_best_group(t,groups)
        if i is None:
            unmatched.append(t)
        else:
            groups[i].items.append(t)
    # Preserve MeSH without sufficiently similar TIAB partners, separately.
    groups+=_hierarchical(unmatched)
    groups.sort(key=lambda g:(min((t.rank for t in g.items if t.kind=="tiab"),default=10000),g.label))
    return Plan(groups,reserve,mode)

def validate_plan(plan,pmids,probe,rank_to_pmid=None):
    """All seed-covering blocks are AND-compatible by set intersection.
    If no block covers all seeds, recover using the OR union, explicitly
    labelled a fallback. Extend the vocabulary only if the entire union misses
    known items. No term removal or PMID insertion."""
    import copy
    groups=copy.deepcopy(plan.groups)
    target=frozenset(str(p) for p in pmids)
    out=Validation(target,groups)
    rank_to_pmid=rank_to_pmid or {}
    coverage={}
    counts={}
    def union():
        return list(dict.fromkeys(c for g in groups for c in g.clauses()))
    def test_block(i):
        q=query_for([groups[i].clauses()])
        coverage[i]=probe.matching(q,target) if target else frozenset()
        counts[i]=probe.count(q)
    def test_final(q):
        found=probe.matching(q,target) if target else frozenset()
        total=probe.count(q)
        out.query,out.found,out.total,out.verified=q,found,total,bool(target)
    def make_rows():
        out.block_rows=[]
        for i,g in enumerate(groups):
            hit=coverage.get(i)
            complete=bool(target) and hit==target
            selected=i in out.selected
            status=("AND-compatible (selected)" if selected and out.selection=="AND" else
                    "OR fallback (selected)" if selected and out.selection=="OR" else
                    "AND-compatible" if complete else
                    "Would exclude seeds" if hit is not None and target else "Not verified")
            out.block_rows.append({"Block":i+1,"Concept":g.label,"Status":status,
                "TIAB terms":sum(t.kind=="tiab" for t in g.items),
                "MeSH terms":sum(t.kind=="mh" for t in g.items),
                "Seeds found":len(hit) if hit is not None and target else None,
                "Verified seeds":len(target),
                "Missing PMIDs":", ".join(sorted(target-hit)) if hit is not None else "",
                "PubMed hits":counts.get(i),"Query":query_for([g.clauses()]),
                "Added during recovery":", ".join(g.expanded)})
    try:
        if not groups:
            raise ValueError("No usable harvested terms.")
        out.initial_query=query_for([g.clauses() for g in groups])
        if target:
            out.initial_found=probe.matching(out.initial_query,target)
            out.initial_verified=True
        for i in range(len(groups)):
            test_block(i)
        if not target:
            out.query=out.initial_query
            out.total=probe.count(out.query)
            out.status="unverified"
            out.message="No verified PubMed seed IDs. No block can be certified as sufficient."
            return out
        complete=[i for i in range(len(groups)) if coverage[i]==target]
        # Before accepting a broad OR fallback, try genuinely related reserve
        # terms in a few near-complete concept blocks. This may recover a
        # usable AND block without mixing unrelated clusters.
        if not complete:
            near=sorted((i for i,hits in coverage.items() if len(hits)>=.50*len(target)),
                        key=lambda i:(-len(coverage[i]),i))[:4]
            for i in near:
                missing=target-coverage[i]
                eligible=[]
                for t in plan.reserve:
                    if _best_group(t,groups)==i and t not in groups[i].items:
                        eligible.append(t)
                eligible.sort(key=lambda t:(-len(missing&{rank_to_pmid.get(r) for r in t.ranks}),t.rank,t.kind))
                for t in eligible[:12]:
                    if not missing:
                        break
                    if not probe.matching(query_for([t.clauses()]),missing):
                        continue
                    groups[i].items.append(t)
                    groups[i].expanded.append(t.label)
                    test_block(i)
                    missing=target-coverage[i]
            complete=[i for i in range(len(groups)) if coverage[i]==target]
        if not complete:
            # Recover missing seeds across the whole vocabulary, not by
            # artificial OR additions to unrelated concept blocks.
            seen=set(union())
            recovered=frozenset().union(*coverage.values())
            missing=target-recovered
            if missing:
                reserve=sorted(plan.reserve,key=lambda t:(-len(missing&{rank_to_pmid.get(r) for r in t.ranks}),t.rank,t.kind))
                for t in reserve[:100]:
                    if not missing:
                        break
                    cs=[c for c in t.clauses() if c not in seen]
                    if not cs:
                        continue
                    hits=probe.matching(query_for([cs]),missing)
                    if not hits:
                        continue
                    i=_best_group(t,groups)
                    if i is None:
                        i=len(groups)
                        groups.append(Group([],t.label))
                    groups[i].items.append(t)
                    groups[i].expanded.append(t.label)
                    seen.update(cs)
                    test_block(i)
                    recovered=frozenset().union(*coverage.values())
                    missing=target-recovered
            complete=[i for i in range(len(groups)) if coverage[i]==target]
        if complete:
            out.selection="AND"
            out.selected=complete
            test_final(query_for([groups[i].clauses() for i in complete]))
            if out.found!=target:
                # Actual query, not inferred coverage, is authoritative.
                raise SearchError("Combined AND query did not reproduce the individual block coverage.")
        else:
            out.selection="OR"
            out.selected=[i for i,g in enumerate(groups) if coverage.get(i)]
            if not out.selected:
                out.selected=list(range(len(groups)))
            test_final(query_for([list(dict.fromkeys(c for i in out.selected for c in groups[i].clauses()))]))
            out.message="No individual concept block covers all seeds. OR fallback shown separately; a full-recall AND strategy is not available."
        out.status="complete" if out.found==target else "incomplete"
        if out.status=="incomplete":
            out.message+=" Some verified seeds remain missing after bounded expansion."
        if out.found:
            # The chosen query is immutable; term necessity is diagnostic.
            if out.selection=="AND":
                blocks=[groups[i].clauses() for i in out.selected]
                labels=[groups[i].label for i in out.selected]
            else:
                blocks=[list(dict.fromkeys(c for i in out.selected for c in groups[i].clauses()))]
                labels=["OR fallback"]
            diag=diagnose(Draft(blocks,labels,[],plan.mode),target,probe)
            out.term_rows=diag.terms
            out.diagnostic_status=diag.status
            if diag.status=="partial":
                out.message+=" Term necessity checks incomplete: "+diag.message
    except (BudgetReached,SearchError) as exc:
        out.status="partial"
        out.message=str(exc)
        # Retain a previously verified initial query rather than report a
        # nonexistent final strategy when validation is interrupted.
        if not out.query and out.initial_verified:
            out.query=out.initial_query
            out.found=out.initial_found
            out.verified=True
            out.selection="unverified draft"
            out.selected=[]
    finally:
        make_rows()
        out.calls=getattr(probe,"calls",0)
        out.warnings=list(getattr(probe,"warnings",[]))
    return out
