"""Live known-item calibration, not an independent recall estimate."""
from dataclasses import dataclass, field
import re
import time
import requests

BASE = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"


class SearchError(RuntimeError):
    pass


class BudgetReached(SearchError):
    pass


class PubMedProbe:
    """POST-only ESearch; intersect with known PMIDs before requesting IDs."""
    def __init__(self, email="", api_key="", budget=240, progress=None, session=None):
        self.email, self.api_key, self.budget = email, api_key, budget
        self.progress = progress or (lambda n, max_n: None)
        self.session = session or requests.Session()
        self.calls = 0
        self.cache = {}
        self.warnings = []

    def close(self):
        self.session.close()

    def _search(self, query, retmax):
        key = (query, retmax)
        if key in self.cache:
            return self.cache[key]
        params = {"db":"pubmed","term":query,"retmode":"json","retmax":retmax,"tool":"searchbridge"}
        if self.email:
            params["email"] = self.email
        if self.api_key:
            params["api_key"] = self.api_key
        for attempt in range(3):
            if self.calls >= self.budget:
                raise BudgetReached("ESearch request budget reached.")
            time.sleep(.36)
            self.calls += 1
            self.progress(self.calls, self.budget)
            try:
                response = self.session.post(BASE, data=params, timeout=(10,35))
                if response.status_code in (429,500,502,503,504):
                    if attempt < 2:
                        time.sleep(2**attempt)
                        continue
                response.raise_for_status()
                data = response.json()["esearchresult"]
                if data.get("ERROR") or data.get("error"):
                    raise SearchError("PubMed rejected a query.")
                count = int(data["count"])
                ids = frozenset(str(x) for x in data.get("idlist",[]))
                for kind in ("warninglist","errorlist","WarningList","ErrorList"):
                    for name, values in (data.get(kind) or {}).items():
                        entry = {"Query":query,"Warning type":name,"Details":str(values)}
                        if entry not in self.warnings:
                            self.warnings.append(entry)
                self.cache[key] = (count, ids)
                return count, ids
            except (requests.RequestException, ValueError, KeyError, TypeError) as exc:
                if attempt < 2:
                    time.sleep(2**attempt)
                    continue
                raise SearchError("PubMed ESearch failed: "+type(exc).__name__) from exc
        raise SearchError("PubMed ESearch failed.")

    def matching(self, query, pmids):
        pmids = frozenset(str(x) for x in pmids)
        if not pmids:
            return frozenset()
        if len(pmids)>1000 or any(not re.fullmatch(r"[1-9]\d*",x) for x in pmids):
            raise ValueError("Invalid reference PMID set.")
        ids_query = " OR ".join(x+"[uid]" for x in sorted(pmids))
        count, found = self._search(f"({query}) AND ({ids_query})",len(pmids))
        if count != len(found) or not found <= pmids:
            raise SearchError("Incomplete or inconsistent PMID intersection.")
        return found

    def count(self, query):
        return self._search(query,0)[0]


@dataclass(frozen=True)
class Candidate:
    clause: str
    source_ranks: frozenset = frozenset()


@dataclass
class Result:
    query: str
    baseline_found: frozenset = frozenset()
    found: frozenset = frozenset()
    baseline_total: int | None = None
    total: int | None = None
    target: frozenset = frozenset()
    history: list = field(default_factory=list)
    status: str = "not_tested"
    message: str = ""
    calls: int = 0
    warnings: list = field(default_factory=list)
    block_coverage: list = field(default_factory=list)


def query_for(blocks):
    return "\nAND\n".join("("+ " OR ".join(x)+")" for x in blocks)


def optimize(blocks, candidates, pmids, probe, rank_to_pmid=None, candidate_batch=10):
    """Improve individual AND blocks; choose maximum verified seed gain, then
    minimum full-query hit count, then block hit count. Never insert IDs or
    discard concept blocks. Candidate order is pre-ranked for topical relevance.
    A block can improve even when overall recall does not yet change.
    """
    target = frozenset(str(p) for p in pmids)
    current = [list(dict.fromkeys(b)) for b in blocks]
    if not target or not current or any(not b for b in current):
        raise ValueError("Nonempty reference set and concept blocks required.")
    if len(candidates)!=len(current):
        raise ValueError("Each block must have a candidate list.")
    rank_to_pmid = rank_to_pmid or {}
    out = Result(query_for(current), target=target)
    coverage = []
    tested = [set(b) for b in current]
    candidate_hits = [{} for _ in current]
    try:
        out.baseline_found = out.found = probe.matching(out.query,target)
        out.baseline_total = out.total = probe.count(out.query)
        out.history.append({"Step":0,"Concept block":"","Added term":"","Recovered":len(out.found),
            "Reference set":len(target),"PubMed hits":out.total,"Block gain":0,"Query":out.query})
        if out.found == target:
            out.status = "complete"
            return out
        coverage = [probe.matching(query_for([b]),target) for b in current]
        if frozenset.intersection(*coverage)!=out.found:
            raise SearchError("PubMed block intersections disagree with full query.")
        # Every accepted OR addition must improve its own block by >=1 target.
        # At most len(target)*len(blocks) additions are therefore possible.
        while out.found != target:
            incomplete = [i for i,b in enumerate(coverage) if b!=target]
            if not incomplete:
                raise SearchError("Block coverage disagrees with full query.")
            # Work on the block missing the most known items first.
            changed = False
            for i in sorted(incomplete,key=lambda j:(len(coverage[j]),j)):
                missing = target-coverage[i]
                remaining = [c for c in candidates[i] if c.clause not in tested[i]]
                remaining.sort(key=lambda c:-len(missing & {rank_to_pmid.get(r) for r in c.source_ranks}))
                viable = []
                # Probe only relevant candidates, in small batches; stop scanning
                # this round once at least one useful batch is found.
                for offset in range(0,len(remaining),candidate_batch):
                    for candidate in remaining[offset:offset+candidate_batch]:
                        hits = probe.matching(candidate.clause,missing)
                        if hits:
                            viable.append((candidate,hits))
                        else:
                            # No coverage now means no coverage for any later
                            # (smaller) missing set either.
                            tested[i].add(candidate.clause)
                    if viable:
                        break
                if not viable:
                    continue
                viable.sort(key=lambda pair:-len(pair[1]))
                max_gain = len(viable[0][1])
                best = None
                # Limit the more expensive unrestricted counts to the best
                # three alternatives with the maximum measured block gain.
                for candidate,hits in [v for v in viable if len(v[1])==max_gain][:3]:
                    proposed = [list(b) for b in current]
                    proposed[i].append(candidate.clause)
                    q = query_for(proposed)
                    found = probe.matching(q,target)
                    # Actual PubMed syntax/ATM, not local approximation.
                    new_block = probe.matching(query_for([proposed[i]]),target)
                    if not coverage[i] < new_block:
                        tested[i].add(candidate.clause)
                        continue
                    expected = frozenset.intersection(*(new_block if j==i else b for j,b in enumerate(coverage)))
                    if found!=expected or not out.found<=found:
                        raise SearchError("Non-monotonic or inconsistent live search result.")
                    total = probe.count(q)
                    block_total = probe.count(query_for([proposed[i]]))
                    score = (-len(found), total, block_total, len(candidate.clause))
                    if best is None or score<best[0]:
                        best = (score,candidate,proposed,q,found,total,new_block)
                if best is None:
                    continue
                _,candidate,proposed,q,found,total,new_block = best
                gain=len(new_block-coverage[i])
                coverage[i]=new_block
                tested[i].add(candidate.clause)
                current=proposed
                out.query,out.found,out.total=q,found,total
                out.history.append({"Step":len(out.history),"Concept block":i+1,"Added term":candidate.clause,
                    "Recovered":len(found),"Reference set":len(target),"PubMed hits":total,
                    "Block gain":gain,"Query":q})
                changed=True
                break
            if not changed:
                out.status="exhausted"
                out.message="No remaining topical candidate improved a blocking concept. Review missing papers and concept labels."
                break
        if out.found==target:
            out.status="complete"
    except BudgetReached as exc:
        out.status="budget"
        out.message=str(exc)
    except SearchError as exc:
        out.status="error"
        out.message=str(exc)
    finally:
        out.calls=getattr(probe,"calls",0)
        out.warnings=list(getattr(probe,"warnings",[]))
        out.block_coverage=list(coverage)
    return out
