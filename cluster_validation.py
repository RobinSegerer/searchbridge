"""Cluster harvested terms first; select AND blocks only after live seed tests."""
from dataclasses import dataclass, field
from auto_query import content_words, CHECKTAGS
from cluster_search import GENERIC_MESH
from comprehensive_search import GENERIC_TEXT, Draft, diagnose
from seed_recall import query_for, SearchError, BudgetReached
from semantic_ranking import _unit
from concept_similarity import (similarity as affinity, strong_link, conflicts,
                                mesh_supported, normalized, role)

from query_redundancy import simplify
from question_facets import parse_facets, assign_facets
from capped_search import HIT_CAP, Candidate as CappedCandidate, select_capped

CLUSTER_ENGINE_VERSION = "3.4 — capped hybrid search"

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
    entry_words: tuple = ()
    trees: tuple = ()
    scope_vector: tuple = ()

    def clauses(self):
        return [f'"{f}"[{self.kind}]' for f in self.forms]

@dataclass
class Group:
    items: list
    label: str
    expanded: list = field(default_factory=list)
    eligible: bool = True
    required: bool = False

    def clauses(self):
        return list(dict.fromkeys(c for t in self.items for c in t.clauses()))

@dataclass
class Plan:
    groups: list
    reserve: list
    mode: str
    excluded: list = field(default_factory=list)
    notes: list = field(default_factory=list)
    facets: list = field(default_factory=list)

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
    redundancy_rows: list = field(default_factory=list)
    redundancy_status: str = "not_started"
    redundancy_message: str = ""
    original_final_query: str = ""
    final_blocks: list = field(default_factory=list)
    cap_status: str = "not_verified"
    cap_message: str = ""
    cap_history: list = field(default_factory=list)
    over_cap_query: str = ""
    over_cap_total: int | None = None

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

def _conflict(a,b):
    return any(conflicts(x,y) for x in a for y in b)

def _mean(a,b):
    if _conflict(a,b):
        return 0.
    return sum(affinity(x,y) for x in a for y in b)/(len(a)*len(b))

def _concept_merge(clusters):
    """Must-link post-pass: merge across a strong bridge, but never across
    incompatible construct/temporal roles. Deterministic and auditable."""
    clusters=[list(c) for c in clusters]
    changed=True
    while changed:
        changed=False
        for i in range(len(clusters)):
            for j in range(i+1,len(clusters)):
                a,b=clusters[i],clusters[j]
                if _conflict(a,b):
                    continue
                if any(strong_link(x,y) for x in a for y in b):
                    a.extend(b)
                    del clusters[j]
                    changed=True
                    break
            if changed:
                break
    return clusters

def _hierarchical(terms,threshold=.60):
    """Constrained average linkage, followed by a concept-merge pass."""
    clusters=_concept_merge([[t] for t in terms])
    while len(clusters)>1:
        score,i,j=max((_mean(clusters[i],clusters[j]),-i,-j)
                       for i in range(len(clusters)) for j in range(i+1,len(clusters)))
        if score<threshold:
            break
        i,j=-i,-j
        clusters[i].extend(clusters[j])
        del clusters[j]
    clusters=_concept_merge(clusters)
    return [Group(sorted(c,key=lambda t:t.rank),min(c,key=lambda t:t.rank).label) for c in clusters]

def _mesh_group_supported(term,anchors):
    # Generic words inside a substantive cluster cannot serve as a backdoor
    # for unrelated MeSH. Require support from the explicit facet if present.
    specific=[t for t in anchors if role(t.label)]
    return any(mesh_supported(term,t) for t in (specific or anchors))


def _best_group(term,groups,threshold=.55):
    candidates=[]
    for i,g in enumerate(groups):
        if not g.eligible or not g.items:
            continue
        anchors=[t for t in g.items if t.kind=="tiab"] or g.items
        if any(conflicts(term,t) for t in g.items):
            continue
        if term.kind=="mh" and not _mesh_group_supported(term,anchors):
            continue
        scores=[affinity(term,t) for t in anchors]
        score=.65*max(scores)+.35*sum(scores)/len(scores)
        if any(strong_link(term,t) for t in anchors):
            score=max(.95,score)
        candidates.append((score,-i))
    if not candidates:
        return None
    candidates.sort(reverse=True)
    score,i=candidates[0]
    # Ambiguous descriptor placement is safer as an optional separate block.
    if term.kind=="mh" and len(candidates)>1 and score<.95 and score-candidates[1][0]<.08:
        return None
    return -i if score>=threshold else None

def build_plan(text_rows,mesh_rows,encoder=None,mesh_metadata=None,question=""):
    text=vocabulary(text_rows,"tiab")
    mesh=vocabulary(mesh_rows,"mh")
    primary=text[:40]
    primary_mesh=mesh[:60]
    reserve=text[40:]+mesh[60:]
    all_terms=primary+primary_mesh+reserve[:400]
    metadata=mesh_metadata or {}
    notes=[]
    # Entry terms are descriptor-side evidence only; they never become
    # unobserved search clauses. Avoid treating scope prose as synonymy.
    for t in mesh:
        m=metadata.get(t.label,{})
        t.entry_words=tuple(dict.fromkeys(w for e in m.get("entries",[]) if (w:=normalized(e))))
        t.trees=tuple(m.get("trees",[]))
    mode="constrained average linkage (lexical + seed co-occurrence + concept links)"
    if encoder is not None and all_terms:
        try:
            scopes=[(t,metadata[t.label]["scope"]) for t in primary_mesh
                    if metadata.get(t.label,{}).get("scope")]
            labels=[t.label for t in all_terms]+[scope for _,scope in scopes]
            vectors=[_unit(v) for v in encoder.embed(labels,batch_size=32)]
            if len(vectors)!=len(labels) or len({len(v) for v in vectors})!=1:
                raise ValueError("Invalid embeddings")
            for t,v in zip(all_terms,vectors):
                t.vector=v
            for (t,_),v in zip(scopes,vectors[len(all_terms):]):
                t.scope_vector=v
            mode="constrained hybrid average linkage + concept merge"
        except Exception:
            notes.append("Embeddings unavailable; grouping uses lexical, co-occurrence and concept links.")
    if not metadata and mesh:
        notes.append("MeSH entry-term metadata unavailable; descriptor assignment uses stricter local evidence.")
    facets=parse_facets(question)
    if facets:
        # Explicit relational concepts take precedence over unconstrained
        # clustering. Allocate observed vocabulary only, preserve all other
        # harvested terms in supplementary clusters for inspection.
        terms=primary+primary_mesh
        assignment=assign_facets(terms,facets,encoder)
        main=[Group([],label,required=True) for label in facets]
        remaining=[]
        for term,index in zip(terms,assignment):
            if index is None:
                remaining.append(term)
            else:
                main[index].items.append(term)
        # Recover lexical/semantic matches from lower-ranked observed terms
        # before validation. Never insert an unobserved term or flatten facets.
        candidates=reserve[:400]
        assignment=assign_facets(candidates,facets,encoder)
        used=set()
        for term,index in zip(candidates,assignment):
            if index is None or len(main[index].items)>=40:
                continue
            main[index].items.append(term)
            main[index].expanded.append(term.label)
            used.add(id(term))
        reserve=[t for t in reserve if id(t) not in used]
        # If a required concept has no observed vocabulary, do not silently
        # construct a one-concept search instead.
        if any(not g.items for g in main):
            missing=", ".join(g.label for g in main if not g.items)
            raise ValueError("No confidently assigned harvested terms for required concept(s): "+missing+". Review the harvest or retrieve more seeds.")
        supplementary=_hierarchical([t for t in remaining if t.kind=="tiab"])
        supplementary+=_hierarchical([t for t in remaining if t.kind=="mh"])
        for g in supplementary:
            g.eligible=False
        notes.append("Explicit relationship question: required concepts are preserved with AND; unassigned or ambiguous terms remain supplementary. No global OR fallback.")
        return Plan(main+supplementary,reserve,mode+" + explicit question facets",notes=notes,facets=facets)
    groups=_hierarchical(primary)
    # Verified MeSH entry terms can bridge two TIAB clusters representing
    # the same concept, provided no incompatible roles are mixed.
    for t in primary_mesh:
        linked=[i for i,g in enumerate(groups) if not any(conflicts(t,x) for x in g.items)
                and any(strong_link(t,x) for x in g.items)]
        if len(linked)>1:
            merged=[x for i in linked for x in groups[i].items]
            if not any(conflicts(x,y) for i,x in enumerate(merged) for y in merged[i+1:]):
                first=linked[0]
                groups[first].items=sorted(merged,key=lambda x:x.rank)
                for i in reversed(linked[1:]):
                    del groups[i]
    unmatched=[]
    for t in primary_mesh:
        i=_best_group(t,groups)
        if i is None:
            unmatched.append(t)
        else:
            groups[i].items.append(t)
    # Unassigned headings are preserved for review, never selected as AND
    # filters solely because they cover the seeds.
    for g in _hierarchical(unmatched):
        g.eligible=False
        groups.append(g)
    groups.sort(key=lambda g:(not g.eligible,min((t.rank for t in g.items if t.kind=="tiab"),default=10000),g.label))
    check_concept_integrity(groups)
    return Plan(groups,reserve,mode,notes=notes)

def check_concept_integrity(groups):
    """Reject an AND strategy that splits explicit must-link concepts."""
    eligible=[g for g in groups if g.eligible]
    for i,a in enumerate(eligible):
        for b in eligible[i+1:]:
            if not _conflict(a.items,b.items) and any(strong_link(x,y) for x in a.items for y in b.items):
                raise ValueError(f"Concept integrity check failed: {a.label!r} and {b.label!r} contain equivalent terms. Regenerate the clusters.")
    for g in eligible:
        if any(conflicts(x,y) for i,x in enumerate(g.items) for y in g.items[i+1:]):
            raise ValueError(f"Concept integrity check failed: {g.label!r} mixes incompatible facets.")
        anchors=[t for t in g.items if t.kind=="tiab"]
        if not anchors:
            raise ValueError(f"Concept integrity check failed: {g.label!r} has no TIAB anchor.")
        for t in g.items:
            if t.kind=="mh" and not _mesh_group_supported(t,anchors):
                raise ValueError(f"Concept integrity check failed: unsupported MeSH {t.label!r} in {g.label!r}.")


def validate_plan(plan,pmids,probe,rank_to_pmid=None):
    """All seed-covering blocks are AND-compatible by set intersection.
    If no block covers all seeds, recover using the OR union, explicitly
    labelled a fallback. Extend the vocabulary only if the entire union misses
    known items. Only proven redundant TIAB phrases may be removed after full validation; no PMID insertion."""
    import copy
    groups=copy.deepcopy(plan.groups)
    target=frozenset(str(p) for p in pmids)
    out=Validation(target,groups)
    rank_to_pmid=rank_to_pmid or {}
    coverage={}
    counts={}
    required=[i for i,g in enumerate(groups) if g.required]
    def eligible_indices():
        return [i for i,g in enumerate(groups) if g.eligible]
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
            status=("Required concept (selected)" if selected and g.required else
                    "Supplementary vocabulary (review)" if not g.eligible else
                    "AND-compatible (selected)" if selected and out.selection=="AND" else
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
                "Added during recovery":", ".join(g.expanded),
                "AND candidate":g.eligible,"Required concept":g.required})
    try:
        if not groups:
            raise ValueError("No usable harvested terms.")
        out.initial_query=query_for([groups[i].clauses() for i in (eligible_indices() or list(range(len(groups))))])
        if target:
            out.initial_found=probe.matching(out.initial_query,target)
            out.initial_verified=True
        for i in range(len(groups)):
            test_block(i)
        if not target:
            out.message="No verified PubMed seed IDs. Only the hit cap, not recall, can be checked."
        complete=[i for i in eligible_indices() if coverage[i]==target]
        # Try to restore incomplete substantive blocks even when one
        # other concept already covers all seeds. Otherwise a broad IQ block
        # would suppress recovery of an independent temporal concept.
        near=sorted((i for i,hits in coverage.items()
                     if not required and groups[i].eligible and hits!=target and len(hits)>=.50*len(target)),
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
        complete=[i for i in eligible_indices() if coverage[i]==target]
        if not required and not complete:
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
                        groups.append(Group([],t.label,eligible=t.kind=="tiab"))
                    groups[i].items.append(t)
                    groups[i].expanded.append(t.label)
                    seen.update(cs)
                    test_block(i)
                    recovered=frozenset().union(*coverage.values())
                    missing=target-recovered
            complete=[i for i in eligible_indices() if coverage[i]==target]
        if not target:
            out.selection="AND"
            out.selected=required or eligible_indices()
            if not out.selected:
                out.status="unverified"
                return out
            test_final(query_for([groups[i].clauses() for i in out.selected]))
        elif required:
            out.selection="AND"
            out.selected=required
            test_final(query_for([groups[i].clauses() for i in required]))
            if out.found!=target:
                out.message="Required concepts retained; some seeds do not match all concepts. Inspect the per-paper/block audit before broadening. No cross-concept OR fallback."
        elif complete:
            check_concept_integrity([groups[i] for i in complete])
            out.selection="AND"
            out.selected=complete
            test_final(query_for([groups[i].clauses() for i in complete]))
            if out.found!=target:
                raise SearchError("Combined AND query did not reproduce the individual block coverage.")
        else:
            # No independently covering block: retain separate concept
            # structure as a draft, never OR together unrelated concepts.
            eligible=eligible_indices()
            if not eligible:
                out.selection="unverified draft"
                out.selected=[]
                out.message="No eligible TIAB concept blocks. Review supplementary MeSH."
                out.status="incomplete"
                return out
            # Rank by observed coverage, then original harvest priority.
            best=sorted(eligible,key=lambda i:(-len(coverage[i]),i))[:2]
            out.selection="AND"
            out.selected=sorted(best)
            test_final(query_for([groups[i].clauses() for i in out.selected]))
            out.message="No independently full-coverage block. Best available concept blocks shown as an incomplete draft; unrelated terms were not OR-linked."
        # A full seed match is not a stopping criterion unless the
        # unrestricted PubMed hit count is also within the hard cap.
        initial=CappedCandidate(tuple(out.selected),
            tuple(tuple(groups[i].clauses()) for i in out.selected),out.total,out.found)
        capped=select_capped(groups,out.selected,target,probe,coverage,initial=initial,required=required)
        out.cap_history=capped.history
        out.cap_message=capped.message
        if capped.best is None:
            out.over_cap_query=out.query
            out.over_cap_total=out.total
            out.query=""
            out.total=None
            out.verified=False
            out.selected=[]
            out.found=frozenset()
            out.selection="no within-cap strategy"
            out.status="incomplete" if target else "unverified"
            out.cap_status="not_met"
            return out
        best=capped.best
        if out.total>HIT_CAP:
            out.over_cap_query=out.query
            out.over_cap_total=out.total
        out.query,out.total,out.found=best.query,best.total,best.found
        out.selected=list(best.indices)
        out.final_blocks=[list(b) for b in best.blocks]
        out.verified=bool(target)
        out.cap_status="verified"
        out.status=("complete" if out.found==target else "incomplete") if target else "unverified"
        if out.status=="incomplete":
            out.message+=" Some verified seeds remain missing within the hit cap."
        if out.total is not None:
            blocks=[list(b) for b in out.final_blocks]
            labels=[groups[i].label for i in out.selected]
            out.original_final_query=out.query
            if out.selection=="AND" and target:
                cleanup=simplify(blocks,target,probe,out.found,out.total)
                out.redundancy_rows=cleanup.rows
                out.redundancy_status=cleanup.status
                out.redundancy_message=cleanup.message
                blocks=cleanup.blocks
                out.query=query_for(blocks)
            out.final_blocks=blocks
            if target:
                diag=diagnose(Draft(blocks,labels,[],plan.mode),target,probe)
                out.term_rows=diag.terms
                out.diagnostic_status=diag.status
                if diag.status=="partial":
                    out.message+=" Term necessity checks incomplete: "+diag.message
    except (BudgetReached,SearchError,ValueError) as exc:
        out.status="partial"
        out.message=str(exc)
        # Retain a previously verified initial query rather than report a
        # nonexistent final strategy when validation is interrupted.
        if out.cap_status!="verified":
            out.over_cap_query=out.query or out.initial_query
            out.over_cap_total=out.total
            out.query=""
            out.total=None
            out.verified=False
            out.selected=[]
            out.selection="unverified draft"
    finally:
        make_rows()
        out.calls=getattr(probe,"calls",0)
        out.warnings=list(getattr(probe,"warnings",[]))
    return out
