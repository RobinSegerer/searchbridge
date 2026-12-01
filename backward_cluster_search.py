"""Backward elimination of whole AND blocks by mean semantic relevance.

Start from seed-derived ranked vocabulary only. Freeze clusters and remove
the least relevant one at a time; never invent terms or regroup them using
seed recall. Each surviving AND query is measured in PubMed.
"""
from dataclasses import dataclass, field
from statistics import mean
from iterative_cluster_search import _prepare, _deduplicate, _natural_clusters, _warned
from semantic_ranking import _unit, _dot
from seed_recall import query_for, BudgetReached, SearchError

ENGINE_VERSION="5.0.2 — backward cluster comparison"
HIT_CAP=7500
MAX_FINAL_CLUSTERS=4
DEFAULT_TIAB=100
DEFAULT_MESH=45

@dataclass
class Block:
    id: int
    group: object
    relevance: float
    @property
    def label(self):
        return self.group.label
    @property
    def items(self):
        return self.group.items
    def clauses(self):
        return self.group.clauses()

@dataclass
class Attempt:
    iteration: int
    groups: list
    query: str
    found: frozenset
    total: int
    removed_block: Block | None = None
    warning: str = ""

@dataclass
class Result:
    target: frozenset
    tiab: int = 0
    mesh: int = 0
    initial_blocks: list = field(default_factory=list)
    term_relevance: dict = field(default_factory=dict)
    attempts: list = field(default_factory=list)
    best: Attempt | None = None
    removed: list = field(default_factory=list)
    filtered: list = field(default_factory=list)
    status: str = "incomplete"
    message: str = ""
    calls: int = 0
    warnings: list = field(default_factory=list)

def candidate_eligible(a):
    return 0<a.total<=HIT_CAP and not a.warning and 2<=len(a.groups)<=MAX_FINAL_CLUSTERS


def ranked_candidates(result,limit=3):
    """Rank distinct AND strategies, never favoring an OR-only diagnostic.
    Compliant strategies precede all drafts. Within a tier maximize known
    seed recall, then prefer fewer screening records. A zero-hit query is
    diagnostic, not a recommended candidate.
    """
    def tier(a):
        if candidate_eligible(a):
            return 3
        if 0<a.total<=HIT_CAP and not a.warning:
            return 2  # too many blocks
        if a.total>0 and not a.warning:
            return 1  # above the hit cap
        return 0
    unique={}
    for a in result.attempts:
        if len(a.groups)<2 or a.total<=0 or a.warning:
            continue
        unique.setdefault(a.query,a)
    return sorted(unique.values(),key=lambda a:(
        -tier(a),-len(a.found),a.total,-len(a.groups),
        -mean(b.relevance for b in a.groups),a.iteration))[:limit]


def display_candidate(result):
    """Return a diagnostic only when no positive AND strategy is available."""
    ranked=ranked_candidates(result)
    if ranked:
        return ranked[0]
    if not result.attempts:
        return None
    # Prefer a measured AND diagnostic even if zero-hit or warned.
    pool=[a for a in result.attempts if len(a.groups)>=2] or result.attempts
    return max(pool,key=lambda a:(not a.warning,a.total>0,len(a.found),-a.total,-a.iteration))


def run_backward(text_rows,mesh_rows,pmids,probe,encoder,metadata=None,
                 question="",progress=None,tiab_limit=DEFAULT_TIAB,mesh_limit=DEFAULT_MESH):
    target=frozenset(str(p) for p in pmids)
    out=Result(target)
    nt,nm=min(tiab_limit,len(text_rows)),min(mesh_limit,len(mesh_rows))
    out.tiab,out.mesh=nt,nm
    try:
        if encoder is None or not question.strip():
            raise ValueError("Semantic clustering requires an embedding model and a research question.")
        terms,out.filtered=_prepare(text_rows[:nt],mesh_rows[:nm],encoder,metadata or {},{})
        if not terms:
            out.message="No usable seed vocabulary."
            return out
        focus=list(encoder.embed([question],batch_size=32))
        if len(focus)!=1:
            raise ValueError("Invalid research question embedding.")
        focus=_unit(focus[0])
        if any(len(t.vector)!=len(focus) for t in terms):
            raise ValueError("Inconsistent embedding dimensions.")
        out.term_relevance={(t.kind,t.label):_dot(t.vector,focus) for t in terms}
        terms,out.removed=_deduplicate(terms,probe,{},question,encoder)
        groups=_natural_clusters(terms)
        if not groups:
            out.message="No concept clusters remain after redundancy checks."
            return out
        blocks=[Block(i+1,g,mean(out.term_relevance[t.kind,t.label] for t in g.items))
                for i,g in enumerate(groups)]
        out.initial_blocks=list(blocks)
        removed=None
        step=0
        while blocks:
            step+=1
            if progress:
                progress(step,len(blocks),len(out.initial_blocks))
            q=query_for([b.clauses() for b in blocks])
            total=probe.count(q)
            found=probe.matching(q,target) if target and total else frozenset()
            ids=" OR ".join(x+"[uid]" for x in sorted(target))
            warning="PubMed query warning" if _warned(probe,q) or (target and _warned(probe,f"({q}) AND ({ids})")) else ""
            attempt=Attempt(step,list(blocks),q,found,total,removed,warning)
            out.attempts.append(attempt)
            # Measure the entire nested elimination path, including the
            # last single block, for the sensitivity/screening-load plot.
            # These extra measurements do not certify over-cap queries.
            if len(blocks)==1:
                break
            # Rank by raw mean cosine to the question, not by cluster size,
            # frequency, number of seed hits or separate TIAB/MeSH ranks.
            removed=min(blocks,key=lambda b:(b.relevance,b.id))
            blocks=[b for b in blocks if b.id!=removed.id]
    except (BudgetReached,SearchError,ValueError,RuntimeError) as exc:
        out.status="partial"
        out.message=str(exc)+" Measured steps retained."
    finally:
        out.calls=getattr(probe,"calls",0)
        out.warnings=list(getattr(probe,"warnings",[]))
        eligible=[a for a in ranked_candidates(out,limit=len(out.attempts)) if candidate_eligible(a)]
        out.best=eligible[0] if eligible else None
        if out.best is not None and target and out.best.found==target:
            out.status="complete"
            out.message="All verified seed papers retrieved within the hit cap using at least two concept blocks."
        elif out.best is not None and not target:
            out.status="unverified"
            out.message="Hit cap checked; no verified seed IDs available."
        elif out.status!="partial":
            out.status="incomplete"
            if out.best:
                out.message="No AND strategy retrieved all verified seeds within the hit cap. Best compliant partial draft shown."
            elif out.attempts:
                out.message="No positive, warning-free AND strategy with two to four blocks and at most 7,500 hits was verified. Diagnostic drafts remain available."
    return out
