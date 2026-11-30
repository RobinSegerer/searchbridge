"""Term-driven, known-item-calibrated PubMed strategies.

No mandatory PICO slots. Clusters are hypotheses about synonymous concepts,
not validated synonym sets. PubMed seed intersections and counts drive selection.
"""
from dataclasses import dataclass
import math
from auto_query import content_words, CHECKTAGS
from seed_recall import Result, BudgetReached, SearchError, query_for
from semantic_ranking import EmbeddingError, _unit, _dot

GENERIC_MESH={"research design","surveys and questionnaires","cross-sectional studies",
              "retrospective studies","prospective studies","statistics as topic",
              "risk factors","time factors","reproducibility of results",
              "follow-up studies","questionnaires","case-control studies"}

@dataclass
class Term:
    label: str
    kind: str
    forms: tuple
    ranks: frozenset
    score: float
    vector: tuple = ()

@dataclass
class Cluster:
    label: str
    terms: list

def _ranks(row):
    return frozenset(int(x) for x in str(row.get("Consensus ranks","")).split(",") if x.strip().isdigit())

def build_clusters(text_rows, mesh_rows, question, encoder=None, max_groups=10):
    """Balance coverage, observed information and question relevance. Use the
    question as a soft ranking signal, never split it into required dimensions."""
    terms=[]
    for rows,kind,cap in ((text_rows,"tiab",120),(mesh_rows,"mh",80)):
        usable=[]
        for r in rows:
            label=str(r["Term"]).strip()
            if not content_words(label) or '"' in label or (kind=="mh" and label.lower() in CHECKTAGS|GENERIC_MESH):
                continue
            ranks=_ranks(r)
            if not ranks:
                continue
            forms=tuple(dict.fromkeys(r.get("Patterns",[label])+r.get("Variants",[]))) if kind=="tiab" else (label,)
            forms=tuple(f for f in forms if f and '"' not in f)
            if not forms:
                continue
            raw=(float(r.get("Score",0)) if kind=="tiab" else len(ranks)+.5*float(r.get("Major topic",0)))
            usable.append((raw,label,forms,ranks))
        usable.sort(key=lambda t:(-t[0],-len(t[3]),t[1]))
        best=max((x[0] for x in usable),default=1) or 1
        max_df=max((len(x[3]) for x in usable),default=1)
        for raw,label,forms,ranks in usable[:cap]:
            score=.55*len(ranks)/max_df+.45*raw/best
            terms.append(Term(label,kind,forms,ranks,score))
    mode="lexical"
    if encoder is not None and terms:
        try:
            vectors=[_unit(x) for x in encoder.embed([question]+[t.label for t in terms],batch_size=32)]
            if len(vectors)!=len(terms)+1 or len({len(v) for v in vectors})!=1:
                raise EmbeddingError("Invalid embedding dimensions")
            for t,v in zip(terms,vectors[1:]):
                t.vector=v
                t.score=.65*t.score+.35*max(0,_dot(v,vectors[0]))
            mode="semantic + lexical"
        except Exception:
            mode="lexical (embedding unavailable)"
            for t in terms:
                t.vector=()
    def similar(a,b):
        x,y=content_words(a.label),content_words(b.label)
        cosine=_dot(a.vector,b.vector) if a.vector and b.vector else 0
        if x==y and x:
            return 1.
        # A shared generic word alone is insufficient. Do not chain unrelated
        # concepts through intermediate terms: each member must fit the anchor.
        if x and y and (x<=y or y<=x) and min(len(x),len(y))>=2:
            return max(.72,cosine)
        if cosine>=.72 or (cosine>=.60 and len(x&y)/max(len(x|y),1)>=.5):
            return cosine
        return 0.
    groups=[]
    for t in sorted(terms,key=lambda t:(-t.score,-len(t.ranks),t.label,t.kind)):
        choices=[(similar(t,g.terms[0]),i) for i,g in enumerate(groups)]
        similarity,i=max(choices,default=(0,-1))
        if similarity:
            groups[i].terms.append(t)
        else:
            groups.append(Cluster(t.label,[t]))
    # Prioritize informative groups with evidence across papers. Retain
    # alternative groups, not only the highest-frequency vocabulary.
    groups.sort(key=lambda g:(-(.65*g.terms[0].score+.35*len(set().union(*(t.ranks for t in g.terms)))/max(1,len(set().union(*(t.ranks for t in terms))))),g.label))
    return groups[:max_groups],mode

def clauses(group,limit=16):
    """Interleave observed text and controlled vocabulary; include exact
    forms and non-exploded MeSH as alternatives to broad forms."""
    out=[]
    primary=[]
    secondary=[]
    for t in group.terms:
        first=t.forms[0]
        primary.append((f'"{first}"[{t.kind}]',t))
        if t.kind=="mh":
            secondary.append((f'"{first}"[mh:noexp]',t))
        else:
            secondary.extend((f'"{v}"[tiab]',t) for v in t.forms[1:])
    # Keep at least a few candidates of either type when present.
    a=[x for x in primary if x[1].kind=="tiab"]
    b=[x for x in primary if x[1].kind=="mh"]
    for i in range(max(len(a),len(b))):
        if i<len(a): out.append(a[i])
        if i<len(b): out.append(b[i])
    seen=set()
    result=[]
    for c,t in out[:max(1,limit-4)]+secondary+out[max(1,limit-4):]:
        if c not in seen:
            result.append((c,t))
            seen.add(c)
        if len(result)>=limit:
            break
    return result

def optimize_clusters(groups, pmids, probe, previous=None):
    """Find covering OR blocks, combine covering concepts with AND, and
    minimize live counts. A single block is allowed; no unrelated OR fallback.
    Budget exhaustion retains the best fully measured strategy."""
    target=frozenset(str(x) for x in pmids)
    if not target or not groups:
        raise ValueError("Verified PMIDs and harvested term clusters are required.")
    pools=[clauses(g) for g in groups]
    pools=[p for p in pools if p]
    if not pools:
        raise ValueError("No usable harvested search terms.")
    initial=[[p[0][0]] for p in pools[:min(3,len(pools))]]
    out=Result(query_for(initial),target=target)
    best_blocks=[]
    complete=[]
    def score(found,total,blocks):
        return (-len(found),total,sum(map(len,blocks)),sum(len(c) for b in blocks for c in b))
    def consider(blocks,action,detail,baseline=False):
        nonlocal best_blocks
        q=query_for(blocks)
        found=probe.matching(q,target)
        total=probe.count(q)
        if baseline:
            out.baseline_found,out.baseline_total=found,total
        if out.total is None or score(found,total,blocks)<score(out.found,out.total,best_blocks):
            best_blocks=[list(b) for b in blocks]
            out.query,out.found,out.total=q,found,total
            out.history.append({"Step":len(out.history),"Action":action,"Changed term(s)":detail,
                                "Recovered":len(found),"Reference set":len(target),"PubMed hits":total,"Query":q})
        return found,total
    try:
        consider(initial,"Initial","Highest-ranked concept anchors",baseline=True)
        if previous and previous.target==target and previous.history:
            consider([b[1:-1].split(" OR ") for b in previous.query.split("\nAND\n")],"Resume","Previous verified query")
        # Learn actual seed coverage for each clause, then grow each OR block.
        # Selecting by coverage first prevents frequency-only broadening.
        for i,pool in enumerate(pools):
            hits={c:probe.matching(c,target) for c,_ in pool}
            chosen=[]
            covered=frozenset()
            while covered!=target:
                viable=[c for c,_ in pool if c not in chosen and hits[c]-covered]
                if not viable:
                    break
                gain=max(len(hits[c]-covered) for c in viable)
                top=[c for c in viable if len(hits[c]-covered)==gain][:3]
                # Compare actual unrestricted hit counts for tied coverage.
                trials=[]
                for c in top:
                    found,total=consider([chosen+[c]],"Build OR block",c)
                    trials.append((-len(found),total,len(c),c,found))
                _,_,_,c,found=min(trials)
                if not covered < found:
                    break
                chosen.append(c)
                covered=found
            if covered==target:
                complete.append((i,chosen))
                # Add each independently seed-covering concept using AND.
                # Every combination is checked live, not just inferred.
                combined=[b for _,b in complete]
                consider(combined,"AND covering blocks","Combine independent covering clusters")
        # Improve the best measured strategy in context, not isolated counts.
        # Search over redundant terms and replacement by cluster alternatives.
        if out.found==target:
            out.precision_status="running"
            while True:
                prior=out.query
                snapshot=[list(b) for b in best_blocks]
                for i,b in enumerate(snapshot):
                    owner=next((p for p in pools if any(c in b for c,_ in p)),[])
                    for j,old in enumerate(b):
                        alternatives=[c for c,_ in owner if c not in b][:6]
                        proposals=([b[:j]+b[j+1:]] if len(b)>1 else [])+[b[:j]+[c]+b[j+1:] for c in alternatives]
                        for new in proposals:
                            proposed=[list(x) for x in snapshot]
                            proposed[i]=list(dict.fromkeys(new))
                            q=query_for(proposed)
                            if probe.matching(q,target)==target:
                                consider(proposed,"Refine OR block",old)
                    if len(snapshot)>1:
                        proposed=snapshot[:i]+snapshot[i+1:]
                        if probe.matching(query_for(proposed),target)==target:
                            consider(proposed,"Test redundant AND block"," OR ".join(b))
                if out.query==prior:
                    break
            out.precision_status="finished"
        out.status="complete" if out.found==target else "exhausted"
        if out.status!="complete":
            out.message="No tested concept cluster or combination covered every verified seed. Best measured strategy shown; no unrelated terms were OR-linked."
    except (BudgetReached,SearchError) as exc:
        out.message=str(exc)
        out.status="complete" if out.total is not None and out.found==target else ("budget" if isinstance(exc,BudgetReached) else "error")
        out.precision_status="budget" if isinstance(exc,BudgetReached) else "error"
    finally:
        out.calls=getattr(probe,"calls",0)
        out.warnings=list(getattr(probe,"warnings",[]))
    return out
