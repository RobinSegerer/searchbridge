"""Exploratory research discovery. Sampled networks nominate candidates;
live PubMed counts measure pairs. Models are local, exploratory and not
validated predictions of true research gaps."""
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from itertools import combinations
from math import log, log1p, sqrt
from datetime import date
import random
import re
import numpy as np
from term_harvesting import COMMON_CHECK_TAGS
from semantic_ranking import _unit
from seed_recall import SearchError, BudgetReached

VERSION="1.2 — direct MeSH harvesting"
SYSTEMATIC='(systematic[sb] OR "Systematic Review"[pt] OR (systematic[ti] AND review*[ti]))'
META='("Meta-Analysis"[pt] OR meta-analy*[ti] OR metaanaly*[ti])'
SCOPING='("Scoping Review"[pt] OR (scoping[ti] AND review*[ti]))'
PROTOCOL='(review*[ti] AND protocol[ti])'
SYNTHESIS=f"(({SYSTEMATIC} OR {META} OR {SCOPING}) NOT {PROTOCOL})"
NONPRIMARY=f'({SYNTHESIS} OR "Review"[pt] OR "Editorial"[pt] OR "Letter"[pt] OR "Comment"[pt] OR {PROTOCOL})'
EXCLUDE={x.casefold() for x in COMMON_CHECK_TAGS}|{"research design","models, statistical","meta-analysis as topic","systematic reviews as topic","review literature as topic","statistics as topic","reproducibility of results","methods","surveys and questionnaires"}
AGE={"infant","infant, newborn","child","child, preschool","adolescent","young adult","adult","middle aged","aged","aged, 80 and over"}

def mesh(label):
    if not label or len(label)>300 or any(c in label for c in '"[]\r\n'):
        raise ValueError("Use exact preferred MeSH descriptor names.")
    return f'"{label}"[mh:noexp]'

def scope(start,end):
    if not 1900<=start<=end<=date.today().year:
        raise ValueError("Invalid publication year range.")
    return f'("{start}/01/01"[dp] : "{end}/12/31"[dp]) AND medline[sb]'

def and_query(*parts):
    return " AND ".join(f"({p})" for p in parts if p)

def nonreview(q):
    return f"({q}) NOT ({NONPRIMARY})"

def checked_count(probe,q):
    n=probe.count(q)
    # PhraseNotFound, FieldNotFound and similar errors make a zero unsafe.
    warnings=[w for w in getattr(probe,"warnings",[]) if w.get("Query")==q
              and not (w.get("Warning type","").lower() in ("outputmessage","outputmessages") and "no items found" in w.get("Details","").lower())]
    if warnings:
        raise SearchError("PubMed query warning; count not treated as evidence: "+str(warnings[0].get("Warning type","unknown")))
    return n

@dataclass
class Discovery:
    anchors: list
    start: int
    end: int
    samples: list = field(default_factory=list)
    terms: list = field(default_factory=list)
    edges: list = field(default_factory=list)
    pairs: list = field(default_factory=list)
    bridges: list = field(default_factory=list)
    model: dict = field(default_factory=dict)
    warnings: list = field(default_factory=list)
    error: str = ""
    complete: bool = False
    calls: int = 0

def records_by_id(retrieval):
    return {r.fields["ID"][0]:r for r in retrieval.records
            if r.fields.get("ID") and r.fields.get("MH")}

def sampled_network(records,labels):
    labels=set(labels)
    freq=Counter()
    edges=Counter()
    profiles=defaultdict(Counter)
    for r in records.values():
        raw={x.strip() for x in r.fields.get("MH",[]) if x.strip()}
        selected=sorted(raw&labels)
        tags={x.casefold() for x in raw}
        species=("human" if "humans" in tags and "animals" not in tags else
                 "animal" if "animals" in tags and "humans" not in tags else "mixed/unknown")
        for t in selected:
            freq[t]+=1
            profiles[t][species]+=1
            for age in tags&AGE:
                profiles[t]["age:"+age]+=1
        edges.update(combinations(selected,2))
    return freq,edges,profiles

def _pair(a,b):
    return tuple(sorted((a,b)))

def features(a,b,labels,edges,profiles,vectors):
    # Exclude the target edge itself: neighbor intersection cannot use A-B.
    neighbors_a={c for c in labels if c not in (a,b) and edges[_pair(a,c)]>0}
    neighbors_b={c for c in labels if c not in (a,b) and edges[_pair(b,c)]>0}
    common=neighbors_a&neighbors_b
    ra=sum(1/max(1,sum(edges[_pair(c,z)]>0 for z in labels if z!=c)) for c in common)
    sem=float(np.dot(vectors[a],vectors[b])) if vectors is not None else 0.
    def distribution(t,keys):
        x=np.array([profiles[t][k] for k in keys],float)
        return x/x.sum() if x.sum() else np.zeros(len(keys))
    pa,pb=[distribution(t,["human","animal","mixed/unknown"]) for t in (a,b)]
    species=float(np.minimum(pa,pb).sum()) if pa.sum() and pb.sum() else .5
    incompatible=(profiles[a]["human"]>=5 and profiles[b]["animal"]>=5 and pa[0]>.9 and pb[1]>.9
                  or profiles[b]["human"]>=5 and profiles[a]["animal"]>=5 and pb[0]>.9 and pa[1]>.9)
    ages=["age:"+x for x in sorted(AGE)]
    aa,ab=[distribution(t,ages) for t in (a,b)]
    age=float(np.minimum(aa,ab).sum()) if aa.sum() and ab.sum() else .5
    return [sem,log1p(ra),species,age],len(common),bool(incompatible)

def fit_expected(calibration,features_by_pair,marginals,N):
    """Ridge Poisson log-link with independence offset; training pairs
    exclude anchors. No inferential p-values: sample-derived predictors and
    selected pairs make this an exploratory local benchmark."""
    if len(calibration)<12 or N<=0:
        return None,{"Status":"Insufficient calibration pairs","Calibration pairs":len(calibration)}
    pairs=list(calibration)
    y=np.array([calibration[p] for p in pairs],float)
    if not np.any(y>0):
        return None,{"Status":"No positive calibration counts","Calibration pairs":len(pairs)}
    raw=np.array([features_by_pair[p][0] for p in pairs],float)
    center=raw.mean(axis=0); scale=np.maximum(raw.std(axis=0),.1)
    X=np.column_stack([np.ones(len(pairs)),(raw-center)/scale])
    offset=np.array([log(max(.01,marginals[a]*marginals[b]/N)) for a,b in pairs])
    penalty=np.diag([.1,5.,5.,5.,5.])
    beta=np.zeros(X.shape[1])
    # Damped Newton steps with monotone penalized objective.
    def objective(b):
        eta=np.clip(offset+X@b,-30,30)
        return float(np.exp(eta).sum()-y@eta+.5*b@penalty@b)
    for _ in range(60):
        mu=np.exp(np.clip(offset+X@beta,-30,30))
        delta=np.linalg.solve(X.T@(mu[:,None]*X)+penalty,X.T@(y-mu)-penalty@beta)
        old=objective(beta); factor=1.
        while factor>1e-6 and objective(beta+factor*delta)>old:
            factor*=.5
        beta+=factor*delta
        if np.max(np.abs(factor*delta))<1e-6: break
    mu=np.exp(np.clip(offset+X@beta,-30,30))
    dispersion=max(1.,float(np.sum((y-mu)**2/np.maximum(mu,1e-6))/max(1,len(y)-len(beta))))
    def predict(p):
        x=np.r_[1.,(np.array(features_by_pair[p][0])-center)/scale]
        a,b=p
        e=float(np.exp(np.clip(log(max(.01,marginals[a]*marginals[b]/N))+x@beta,-30,30)))
        return min(e,marginals[a],marginals[b])
    return predict,{"Status":"Exploratory ridge Poisson benchmark","Calibration pairs":len(pairs),
                    "Dispersion":dispersion,"Intercept":float(beta[0]),
                    **{k:float(v) for k,v in zip(["Semantic similarity","Resource allocation","Species overlap","Age overlap"],beta[1:])}}

def latest_review_year(probe,q,start,end):
    # Binary search cumulative date windows, not a relevance-sorted sample.
    if not checked_count(probe,and_query(q,SYNTHESIS)):
        return None
    lo,hi=start,end
    while lo<hi:
        mid=(lo+hi+1)//2
        if checked_count(probe,and_query(q,SYNTHESIS,f'("{mid}/01/01"[dp] : "{end}/12/31"[dp])')):
            lo=mid
        else:
            hi=mid-1
    return lo

def score_review_pairs(rows):
    """Transparent count-based discovery ranking, with optional model bonus.

    Non-review counts and synthesis hits are kept distinct from study counts.
    Unknown counts remain unranked; zero observed reviews are valid.
    """
    valid=[r for r in rows if r.get("Non-review records") is not None and r.get("Evidence syntheses") is not None]
    for r in rows:
        n,v=r.get("Non-review records"),r.get("Evidence syntheses")
        if n is None or v is None:
            r["Review ranking basis"]="Incomplete PubMed counts"
            continue
        peers=[p for p in valid if p is not r and p["Non-review records"]>=10]
        rate=(sum(p["Evidence syntheses"] for p in peers)+.5)/(sum(p["Non-review records"] for p in peers)+50) if len(peers)>=3 else None
        expected=rate*n if rate is not None else None
        deficit=max(0.,(expected-v)/sqrt(max(expected,1.))) if expected is not None else None
        r["Expected syntheses"]=expected
        r["Review deficit"]=deficit
        r["Review burden (%)"]=100*v/(n+v) if n+v else None
        r["Review opportunity score"]=log1p(n)/(1+v)*(1+log1p(max(0.,r.get("Primary residual") or 0.)))*(1+log1p(deficit or 0.))
        r["Review ranking basis"]="Count + contextual model" if r.get("Primary residual") is not None else "Count only"

def harvest_candidates(anchors,start,end,sample_limit,candidate_limit,fetch,progress=None):
    """Fetch indexed anchor records directly, before review filters or models.
    Second-hop expansion is optional: a failed neighbor cannot erase anchors.
    All observed candidate descriptors are retained for diagnostic inspection."""
    base=scope(start,end)
    out=Discovery(list(anchors),start,end)
    records={}
    excluded={a.casefold() for a in anchors}|EXCLUDE
    def harvest(term,kind):
        # Do not require publication-type classification for harvesting.
        q=and_query(base,mesh(term))
        if progress: progress("Harvesting "+term)
        audit={"Concept":term,"Source":kind,"Query":q,"Total search hits":None,
               "Retrieved":0,"MeSH-indexed":0,"Distinct candidate terms":0,"Status":"Pending"}
        out.samples.append(audit)
        try:
            r=fetch(q,sample_limit)
            audit["Total search hits"]=r.candidate_count
            audit["Retrieved"]=len(r.records)
            audit["PubMed translation"]=getattr(r,"translation","")
            got=records_by_id(r)
            records.update(got)
            found=Counter(x.strip() for rec in got.values() for x in set(rec.fields.get("MH",[]))
                          if x.strip() and x.strip().casefold() not in excluded)
            audit["MeSH-indexed"]=len(got)
            audit["Distinct candidate terms"]=len(found)
            audit["Status"]="OK" if found else ("No search hits" if not r.candidate_count else "No eligible MeSH headings in fetched records")
            return found
        except (ValueError,RuntimeError) as exc:
            audit["Status"]="Retrieval failed: "+str(exc)
            out.warnings.append(f"{kind}: {term}: {exc}")
            return Counter()
    seeds=[harvest(a,"Anchor") for a in anchors]
    # Candidate expansion is only attempted after an anchor yielded terms.
    top_neighbors=list(dict.fromkeys(t for c in seeds for t,_ in c.most_common(2)))[:3]
    extra=[harvest(t,"Second-hop neighbor") for t in top_neighbors]
    freq=Counter(x.strip() for rec in records.values() for x in set(rec.fields.get("MH",[])) if x.strip())
    anchor_counts={t:sum(1 for rec in records.values() if t in rec.fields.get("MH",[]) and any(a in rec.fields.get("MH",[]) for a in anchors))
                   for t in freq if t.casefold() not in excluded}
    # Prioritize observed anchor co-occurrences, reserving space for second-hop candidates.
    pool=[]
    direct=sorted(anchor_counts,key=lambda t:(-anchor_counts[t],-freq[t],t))
    direct=[t for t in direct if anchor_counts[t]>0]
    reserve=min(max(1,candidate_limit//4),len([t for t in anchor_counts if anchor_counts[t]==0]))
    pool.extend(direct[:candidate_limit-reserve])
    indirect=sorted((t for t in anchor_counts if not anchor_counts[t]),key=lambda t:(-freq[t],t))
    pool.extend(indirect[:candidate_limit-len(pool)])
    pool.extend(t for t in direct if t not in pool and len(pool)<candidate_limit)
    out.terms=[{"MeSH":t,"Sample documents":freq[t],"Anchor co-occurrences":anchor_counts.get(t,0),
                "Anchor":t in anchors,"Selected candidate":t in pool}
               for t in list(anchors)+sorted(anchor_counts,key=lambda t:(-anchor_counts[t],-freq[t],t))]
    if not pool:
        out.error="No candidate MeSH descriptors harvested. Inspect the retrieval audit: total hits, fetched records, indexed records and headings."
    return out,records,pool


def run_discovery(anchors,start,end,sample_limit,candidate_limit,probe,fetch,encoder,progress=None):
    """Harvest first; then count observed pairs, optionally fit a contextual model."""
    anchors=list(dict.fromkeys(anchors))
    if not 1<=len(anchors)<=2 or not 5<=candidate_limit<=30 or not 50<=sample_limit<=1000:
        raise ValueError("One or two distinct anchors; sample 50–1000, candidates 5–30.")
    base=scope(start,end)
    out,records,pool=harvest_candidates(anchors,start,end,sample_limit,candidate_limit,fetch,progress)
    try:
        if not pool:
            return out
        labels=anchors+pool
        vectors=None
        try:
            if encoder is not None:
                raw=list(encoder.embed(labels,batch_size=32))
                if len(raw)!=len(labels): raise ValueError("Embedding output mismatch.")
                vectors={t:_unit(v) for t,v in zip(labels,raw)}
                if len({len(v) for v in vectors.values()})!=1: raise ValueError("Embedding dimension mismatch.")
        except (ValueError,RuntimeError) as exc:
            out.warnings.append("Semantic model unavailable; observed counts remain available: "+str(exc))
            vectors=None
        freq,edges,profiles=sampled_network(records,labels)
        for r in out.terms:
            t=r["MeSH"]
            r["Human-only sample"]=profiles[t]["human"] if t in labels else None
            r["Animal-only sample"]=profiles[t]["animal"] if t in labels else None
        out.edges=[{"A":a,"B":b,"Sample co-occurrence":n} for (a,b),n in edges.most_common()]
        primary_base=nonreview(base)
        fp={p:features(*p,labels,edges,profiles,vectors) for p in map(lambda x:_pair(*x),combinations(labels,2))}
        failures=[]
        def count(q,label):
            try:
                return checked_count(probe,q)
            except BudgetReached:
                raise
            except SearchError as exc:
                failure={"Stage":label,"Query":q,"Error":str(exc)}
                failures.append(failure)
                out.warnings.append(str(failure))
                return None

        # Always measure actual anchor pairs BEFORE expensive optional
        # expectation-model calibration. One failed query must not hide
        # all the other measured pairs. Unknown counts are never zero.
        targets=list(dict.fromkeys(_pair(a,b) for a in anchors for b in labels if a!=b))
        for a,b in targets:
            if progress: progress("Measuring "+a+" / "+b)
            pair=and_query(base,mesh(a),mesh(b))
            primary_q=nonreview(pair); review_q=and_query(pair,SYNTHESIS)
            x,common,incompatible=fp[(a,b)]
            compatible=not incompatible and (x[0]>=.35 or common>=2) and x[2]>=.15
            r={"A":a,"B":b,"Non-review records":None,"Evidence syntheses":None,
               "All indexed records":None,"Sample co-occurrence":edges[_pair(a,b)],
               "Expected non-review":None,"Primary residual":None,
               "Semantic similarity":x[0],"Shared neighbors":common,"Species overlap":x[2],
               "Age overlap":x[3],"Compatible":bool(compatible),"Species conflict":incompatible,
               "Primary gap score":0.,"Expected syntheses":None,"Review deficit":None,
               "Review opportunity score":None,"Review burden (%)":None,"Review ranking basis":"Counts pending",
               "Primary query":primary_q,"Review query":review_q,"Pair query":pair}
            out.pairs.append(r)
            r["All indexed records"]=count(pair,"Pair total")
            r["Non-review records"]=count(primary_q,"Non-review count")
            r["Evidence syntheses"]=count(review_q,"Synthesis count")
        # A failed model fit or marginal/calibration query should not erase
        # the already measured review evidence. Fit only on valid counts.
        N=count(primary_base,"Corpus size")
        marginals={t:count(and_query(primary_base,mesh(t)),"Marginal: "+t) for t in labels}
        calibration_pairs=list(combinations(sorted(pool),2))
        random.Random(42).shuffle(calibration_pairs)
        calibration={}
        for a,b in calibration_pairs[:min(48,len(calibration_pairs))]:
            if not N or marginals[a] is None or marginals[b] is None:
                continue
            if progress: progress("Calibrating expected co-occurrences")
            val=count(and_query(primary_base,mesh(a),mesh(b)),"Calibration pair")
            if val is not None:calibration[(a,b)]=val
        try:
            if vectors is None:
                predict=None
                out.model={"Status":"Semantic embeddings unavailable; count-only analysis"}
            else:
                predict,out.model=fit_expected(calibration,fp,marginals,N or 0)
        except (ValueError,RuntimeError,np.linalg.LinAlgError) as exc:
            predict=None
            out.model={"Status":"Calibration unavailable","Error":str(exc)}
        dispersion=out.model.get("Dispersion",1.)
        for r in out.pairs:
            a,b=r["A"],r["B"]; obs=r["Non-review records"]
            exp=predict((a,b)) if predict and marginals[a] is not None and marginals[b] is not None else None
            residual=(obs-exp)/sqrt(max(1.,dispersion*exp)) if exp is not None and obs is not None else None
            r["Expected non-review"]=exp
            r["Primary residual"]=residual
            r["Primary gap score"]=max(0.,-residual) if r["Compatible"] and residual is not None and exp>=5 else 0.
        # Review analysis is count-first, not gated by embedding similarity.
        # A well-populated observed pair already provides empirical evidence
        # of co-occurrence. Score = screening-volume proxy with a penalty
        # for existing reviews; positive contextual residual and local review
        # deficit improve the priority, but cannot make an unfit model hide it.
        score_review_pairs(out.pairs)
        # Detailed checks only for high-priority pairs, to bound API calls.
        shortlist=sorted([r for r in out.pairs if r["Non-review records"] is not None and r["Evidence syntheses"] is not None and r["Non-review records"]>0],key=lambda r:(-(r["Review opportunity score"] or 0),-r["Non-review records"]))[:8]
        update_shortlist=sorted([r for r in out.pairs if (r["Evidence syntheses"] or 0)>0 and r["Non-review records"] is not None],key=lambda r:-r["Non-review records"])[:8]
        for r in shortlist:
            q=r["Pair query"]
            r["Systematic review hits"]=count(and_query(q,f"({SYSTEMATIC} NOT {PROTOCOL})"),"Systematic review count")
            r["Meta-analysis hits"]=count(and_query(q,f"({META} NOT {PROTOCOL})"),"Meta-analysis count")
            r["Scoping review hits"]=count(and_query(q,f"({SCOPING} NOT {PROTOCOL})"),"Scoping review count")
            r["Protocol hits"]=count(and_query(q,PROTOCOL),"Protocol count")
            # Wider review check includes literal labels in TIAB, and
            # unindexed records. This is still not a comprehensive search.
            wide=and_query(scope(start,end).split(" AND medline[sb]")[0],
                f'({mesh(r["A"])} OR "{r["A"]}"[tiab])',
                f'({mesh(r["B"])} OR "{r["B"]}"[tiab])',SYNTHESIS)
            r["Broader review query"]=wide
            try: r["Broader review hits"]=checked_count(probe,wide)
            except SearchError as exc:
                if isinstance(exc,BudgetReached): raise
                r["Broader review hits"]=None
                out.warnings.append("Broader literal TIAB review check unavailable for "+r["A"]+" / "+r["B"])
        for r in update_shortlist:
            q=r["Pair query"]
            try:
                y=latest_review_year(probe,q,start,end)
            except BudgetReached:
                raise
            except SearchError as exc:
                out.warnings.append("Latest review year unavailable for "+r["A"]+" / "+r["B"]+": "+str(exc))
                continue
            r["Latest synthesis publication year"]=y
            r["Non-review records after latest review year"]=count(nonreview(and_query(q,f'("{y+1}/01/01"[dp] : "{end}/12/31"[dp])')),"Later records") if y is not None and y<end else (0 if y==end else None)
        if len(anchors)==2:
            # Verify three-way bridges, including candidates with two strong
            # bilateral links but few articles covering all three concepts.
            candidates=[]
            index={_pair(r["A"],r["B"]):r for r in out.pairs}
            for c in pool:
                ra,rb=(index[_pair(a,c)] for a in anchors)
                if ra["Compatible"] and rb["Compatible"] and ra["Non-review records"] is not None and rb["Non-review records"] is not None:
                    candidates.append((min(ra["Non-review records"],rb["Non-review records"]),c,ra,rb))
            for _,c,ra,rb in sorted(candidates,key=lambda x:(-x[0],x[1]))[:8]:
                q=and_query(base,*(mesh(t) for t in anchors+[c]))
                out.bridges.append({"Candidate":c,"A + candidate":ra["Non-review records"],
                    "B + candidate":rb["Non-review records"],"A + B + candidate":count(nonreview(q),"Three-way count"),
                    "Evidence syntheses":count(and_query(q,SYNTHESIS),"Three-way syntheses"),
                    "Primary query":nonreview(q),"Review query":and_query(q,SYNTHESIS)})
        out.complete=all(r["Non-review records"] is not None and r["Evidence syntheses"] is not None for r in out.pairs)
        if not out.complete:
            out.error="Some PubMed pair counts could not be verified. Available counts are retained; missing values are not zeros."
    except (SearchError,ValueError,RuntimeError,np.linalg.LinAlgError) as exc:
        out.error=str(exc) or type(exc).__name__
    finally:
        score_review_pairs(out.pairs)
        out.calls=getattr(probe,"calls",0)
        out.warnings.extend(str(w) for w in getattr(probe,"warnings",[]))
    return out
