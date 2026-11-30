"""Reduce redundant OR alternatives without optimizing for seed overfit.

Only structurally plausible TIAB containment is tested. A clause is removed
only when PubMed reports zero records in its difference from a retained
clause, and the full search retains both its hit count and known seed IDs.
MeSH clauses and concept blocks are never removed here.
"""
import re
from dataclasses import dataclass, field
from seed_recall import query_for, SearchError, BudgetReached

# Keep explicit trend phrases alongside these less informative standalone
# alternatives. Their broader use is a conceptual decision, not cleanup.
WEAK_SINGLE={"secular","generational","flynn","trend","decline","declin",
             "decreas","recent","cognitive","average","assess","abilit",
             "test","score","change","observed"}

def _tokens(clause):
    m=re.fullmatch(r'"([A-Za-z0-9]+(?:\*)?(?: [A-Za-z0-9]+(?:\*)?)*)"\[tiab\]',clause,re.I)
    return tuple(m.group(1).lower().split()) if m else ()

def _covers_token(broad,narrow):
    if broad==narrow:
        return True
    if not broad.endswith("*"):
        return False
    prefix=broad[:-1]
    return len(prefix)>=4 and narrow.rstrip("*").startswith(prefix)

def plausible_subsumption(broad,narrow):
    """Contiguous phrase containment, preserving word order and wildcard
    direction. This is only a proposal, never a proof of PubMed semantics."""
    b,n=_tokens(broad),_tokens(narrow)
    if not b or not n or broad==narrow or len(b)>len(n):
        return False
    if len(b)==1 and b[0].rstrip("*") in WEAK_SINGLE and len(n)>1:
        return False
    if b==n:
        return False
    return any(all(_covers_token(x,y) for x,y in zip(b,n[i:i+len(b)]))
               for i in range(len(n)-len(b)+1))

def _warned(probe,q):
    return any(w.get("Query")==q for w in getattr(probe,"warnings",[]))

@dataclass
class Cleanup:
    blocks: list
    rows: list = field(default_factory=list)
    status: str = "complete"
    message: str = ""

def simplify(blocks,target,probe,baseline_found,baseline_total,max_checks=60):
    """Keep the original query on any unverifiable proposal. Compare each
    candidate to one surviving same-block term using a live NOT query. Then
    verify the full proposed strategy, including exact count and seed IDs.
    No cross-block simplification; no MeSH removal; no new terms."""
    original=[list(b) for b in blocks]
    out=Cleanup([list(b) for b in blocks])
    target=frozenset(target)
    if not target or baseline_total is None or not set(baseline_found)<=target:
        out.status="skipped"
        out.message="Cleanup requires a verified baseline with a known hit count and seed set."
        return out
    baseline=query_for(original)
    if _warned(probe,baseline):
        out.status="skipped"
        out.message="Baseline has PubMed query warnings; redundancy cleanup skipped."
        return out
    checks=0
    rejected=0
    try:
        for i,block in enumerate(original):
            # Shorter forms are considered as covers first; process broad
            # candidates before narrower candidates so witnesses survive.
            order=sorted(block,key=lambda c:(len(_tokens(c)) or 999,len(c),c))
            for narrow in order:
                if narrow not in out.blocks[i]:
                    continue
                covers=[c for c in out.blocks[i] if plausible_subsumption(c,narrow)]
                covers.sort(key=lambda c:(len(_tokens(c)),len(c),c))
                for broad in covers:
                    if checks>=max_checks:
                        out.status="partial"
                        out.message="Redundancy check limit reached; untested clauses retained."
                        break
                    difference=f"({narrow}) NOT ({broad})"
                    checks+=1
                    unique=probe.count(difference)
                    if unique!=0 or _warned(probe,difference):
                        rejected+=1
                        continue
                    # Guard against an invalid/empty phrase yielding a
                    # misleading zero. Do not delete clauses with warnings.
                    if probe.count(narrow)<=0 or _warned(probe,narrow):
                        continue
                    if probe.count(broad)<=0 or _warned(probe,broad):
                        continue
                    proposal=[list(b) for b in out.blocks]
                    proposal[i].remove(narrow)
                    q=query_for(proposal)
                    total=probe.count(q)
                    if total!=baseline_total or _warned(probe,q):
                        continue
                    found=probe.matching(q,target)
                    if found!=baseline_found:
                        continue
                    # The intersection query can have its own parser warning.
                    ids=" OR ".join(x+"[uid]" for x in sorted(target))
                    if _warned(probe,f"({q}) AND ({ids})"):
                        continue
                    out.blocks=proposal
                    out.rows.append({"Block position":i+1,"Removed clause":narrow,
                                     "Covered by":broad,"Unique PubMed records":0,
                                     "Final hits":total,"Seeds retained":len(found)})
                    break
                if out.status=="partial":
                    break
            if out.status=="partial":
                break
    except (BudgetReached,SearchError) as exc:
        out.status="partial"
        out.message=str(exc)+" Unverified clauses retained."
    if not out.message and not out.rows:
        out.message=f"No verified redundant clauses removed ({checks} containment tests; {rejected} yielded unique records or warnings)."
    # Resolve chains in the audit to the final surviving covering term.
    mapping={(r["Block position"],r["Removed clause"]):r["Covered by"] for r in out.rows}
    for row in out.rows:
        key=(row["Block position"],row["Covered by"])
        seen=set()
        while key in mapping and key not in seen:
            seen.add(key)
            row["Covered by"]=mapping[key]
            key=(key[0],row["Covered by"])
    return out
