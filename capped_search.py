"""Select a broad, concept-preserving strategy under a hard PubMed hit cap.
Bounded heuristic search, not an exhaustive optimum. Never merge facets.
"""
from dataclasses import dataclass, field
from itertools import combinations
from seed_recall import query_for, BudgetReached, SearchError
from query_redundancy import plausible_subsumption

HIT_CAP=7500

@dataclass
class Candidate:
    indices: tuple
    blocks: tuple
    total: int
    found: frozenset

    @property
    def query(self):
        return query_for(self.blocks)

    def score(self):
        # Recall first; prefer broad OR alternatives, especially in the
        # shortest block. Count is a constraint, not a minimization target.
        # Rank likely distinct alternatives rather than reward multiple
        # nested phrases. Actual removals still require PubMed verification.
        sizes=[sum(not any(plausible_subsumption(other,c) for other in b if other!=c) for c in b) for b in self.blocks]
        return (len(self.found), bool(self.total), sum(sizes),
                min(sizes,default=0), sum(c.endswith("[mh]") for b in self.blocks for c in b),
                -len(sizes),sum(map(len,self.blocks)))

@dataclass
class Selection:
    best: Candidate | None = None
    history: list = field(default_factory=list)
    status: str = "complete"
    message: str = ""

def select_capped(groups,initial_indices,target,probe,coverage,initial=None,
                  cap=HIT_CAP,max_trials=100,required=()):
    """Measure full blocks first, then try shorter ranked cores and
    expand them by whole observed clauses. Keep required facets in every
    candidate. Every accepted strategy has a measured unrestricted count.
    """
    target=frozenset(target)
    out=Selection()
    cache={}
    over=[]
    trials=0
    required=tuple(sorted(required))
    eligible=[i for i,g in enumerate(groups) if g.eligible and g.clauses()]
    if required:
        eligible=list(required)
    def full(indices):
        return tuple(tuple(groups[i].clauses()) for i in indices)
    def key(indices,blocks):
        return tuple(indices),tuple(tuple(b) for b in blocks)
    def remember(c):
        if 0<c.total<=cap:
            if out.best is None or c.score()>out.best.score():
                out.best=c
        elif c.total>cap:
            over.append(c)
    def evaluate(indices,blocks,stage):
        nonlocal trials
        k=key(indices,blocks)
        if k in cache:
            return cache[k]
        if trials>=max_trials:
            return None
        if not indices or any(not b for b in blocks) or not set(required)<=set(indices):
            return None
        trials+=1
        q=query_for(blocks)
        total=probe.count(q)
        # Test actual seed IDs, not an inferred intersection.
        found=probe.matching(q,target) if target and total else frozenset()
        c=Candidate(k[0],k[1],total,found)
        cache[k]=c
        remember(c)
        out.history.append({"Phase":stage,"Blocks":len(indices),"Clauses":sum(map(len,blocks)),
                            "PubMed hits":total,"Seeds found":len(found),"Within cap":0<total<=cap,"Query":q})
        return c
    try:
        if initial is not None:
            cache[key(initial.indices,initial.blocks)]=initial
            remember(initial)
            out.history.append({"Phase":"Initial","Blocks":len(initial.indices),"Clauses":sum(map(len,initial.blocks)),
                                "PubMed hits":initial.total,"Seeds found":len(initial.found),
                                "Within cap":0<initial.total<=cap,"Query":initial.query})
        # Already satisfactory full vocabulary: no unnecessary restrictions.
        if out.best and out.best.found==target and out.best.blocks==full(out.best.indices):
            return out
        if required:
            combos=[required]
        else:
            # Test promising independently coherent blocks and combinations.
            # Preserve the original candidate; other groups may improve
            # coverage under the cap without shortening OR lists.
            ranked=sorted(eligible,key=lambda i:(-len(coverage.get(i,())),i))[:8]
            combos=[tuple(sorted(initial_indices))]
            min_blocks=min(2,len(initial_indices))
            combos += [tuple(sorted(x)) for n in range(max(1,min_blocks),4) for x in combinations(ranked,n)]
            combos=list(dict.fromkeys(x for x in combos if x))
            combos.sort(key=lambda x:(-len(set.intersection(set(target),*(set(coverage.get(i,())) for i in x))),-sum(len(groups[i].clauses()) for i in x),len(x)))
            combos=combos[:24]
        for ix in combos:
            evaluate(ix,full(ix),"Full OR blocks")
        # Full-block candidates that exceed the cap: preserve concept
        # structure, try ranked subsets with a MeSH representative when
        # available, then expand under the remaining count budget.
        over.sort(key=lambda c:(-len(c.found),c.total,-sum(map(len,c.blocks))))
        for candidate in over[:3]:
            ix=candidate.indices
            all_blocks=full(ix)
            def core(block,n):
                tiab=[c for c in block if c.endswith("[tiab]")]
                mesh=[c for c in block if c.endswith("[mh]")]
                return tuple(dict.fromkeys(tiab[:n]+mesh[:max(1,n//3)])) or block[:1]
            # Try removing one likely broad alternative first, retaining
            # long full blocks if a single term accounts for the excess.
            drops=[(j,c) for j,b in enumerate(all_blocks) if len(b)>1 for c in b]
            drops.sort(key=lambda p:(len(p[1].split()),not p[1].endswith("[tiab]"),len(p[1]),p[0]))
            for j,c in drops[:12]:
                blocks=[list(b) for b in all_blocks]
                blocks[j].remove(c)
                evaluate(ix,blocks,"Remove one potentially broad clause")
            for n in (12,8,4,2,1):
                blocks=tuple(core(b,n) for b in all_blocks)
                evaluate(ix,blocks,"Ranked coherent core")
            # A broad MeSH or TIAB may dominate the count. Try alternate
            # individual anchors and omit MeSH only as a last cap tradeoff.
            if not out.best or out.best.found!=target:
                options=[]
                for b in all_blocks:
                    tiab=[c for c in b if c.endswith("[tiab]")]
                    mesh=[c for c in b if c.endswith("[mh]")]
                    options.append(tuple(tiab[:4]+mesh[:2]) or b[:1])
                for j in range(4):
                    blocks=tuple((b[min(j,len(b)-1)],) for b in options)
                    evaluate(ix,blocks,"Alternative anchors")
        # Grow the best cap-feasible query; do not stop at full seed recall.
        # Retain every compatible additional term if recall and cap allow.
        if out.best:
            base=out.best
            ix=base.indices
            current=base
            all_blocks=full(ix)
            remaining=[(j,c) for j,b in enumerate(all_blocks) for c in b if c not in current.blocks[j]]
            # Balanced round-robin across concepts in original harvest order.
            remaining.sort(key=lambda p:(all_blocks[p[0]].index(p[1]),p[0]))
            for j,c in remaining:
                proposal=[list(b) for b in current.blocks]
                proposal[j].append(c)
                # Preserve original ranking order in final output.
                proposal[j].sort(key=lambda x:all_blocks[j].index(x))
                new=evaluate(ix,proposal,"Expand OR block")
                if new and 0<new.total<=cap and new.found>=current.found:
                    current=new
        if trials>=max_trials:
            out.status="bounded"
            out.message="Candidate limit reached; best verified strategy retained."
        if out.best is None:
            out.message=f"No positive-hit strategy at or below {cap:,} hits was verified within the bounded search."
    except (BudgetReached,SearchError) as exc:
        out.status="partial"
        out.message=str(exc)+" Best verified within-cap strategy retained, if available."
    return out
