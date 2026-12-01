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

ENGINE_VERSION="5.0.1 — backward cluster elimination"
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

def display_candidate(result):
    """Expose a measured draft even when no attempt meets all constraints.

    Do not change the certified result or the elimination algorithm.
    Prefer a positive, warning-free within-cap search, then other positive
    searches, then a zero-hit diagnostic. Within each category favor recall.
    """
    if result.best is not None:
        return result.best
    if not result.attempts:
        return None
    def score(a):
        return (int(0<a.total<=HIT_CAP and not a.warning),
                int(a.total>0), int(not a.warning), len(a.found),
                int(a.total<=HIT_CAP), -max(0,a.total-HIT_CAP),
                -max(0,len(a.groups)-MAX_FINAL_CLUSTERS), -a.iteration)
    return max(result.attempts,key=score)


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
            # Initial clustering can have more than four blocks, but the
            # exported strategy must respect the previous four-block limit.
            if 0<total<=HIT_CAP and not warning and len(blocks)<=MAX_FINAL_CLUSTERS:
                if out.best is None or len(found)>len(out.best.found):
                    out.best=attempt
                if target and found==target:
                    out.best=attempt
                    out.status="complete"
                    out.message="All verified seed papers retrieved within the hit cap."
                    if len(blocks)==1:
                        out.message+=" Only one concept remains; check thematic scope."
                    break
                if not target:
                    out.best=attempt
                    out.status="unverified"
                    out.message="Hit cap checked; no verified seed IDs available."
                    break
            # Removing an AND condition can only broaden a well-formed
            # query. Further eliminations cannot restore the hit cap.
            if total>HIT_CAP and not warning:
                out.message=f"Hit cap exceeded at step {step}; further block removal cannot narrow this query."
                break
            if len(blocks)==1:
                out.message="Last remaining concept reached."
                break
            # Rank by raw mean cosine to the question, not by cluster size,
            # frequency, number of seed hits or separate TIAB/MeSH ranks.
            removed=min(blocks,key=lambda b:(b.relevance,b.id))
            blocks=[b for b in blocks if b.id!=removed.id]
        if out.status=="incomplete":
            out.message+=(" Best within-cap partial draft retained." if out.best else
                          " No eligible within-cap strategy verified.")
    except (BudgetReached,SearchError,ValueError,RuntimeError) as exc:
        out.status="partial"
        out.message=str(exc)+" Best measured draft retained, if available."
    finally:
        out.calls=getattr(probe,"calls",0)
        out.warnings=list(getattr(probe,"warnings",[]))
    return out
