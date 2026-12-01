"""Ontology-based Research Discovery: no statistical clustering or embeddings.

Sampled MeSH terms nominate candidates. Every displayed PubMed count is a
full count within a declared scope; unknown counts are None, never zero.
"""
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from statistics import median
import json
import re
from mesh_expansion import SPARQL, MeSHError, _session, _json_get, _tree_segment
from research_discovery import mesh, scope, and_query, nonreview, checked_count, SYNTHESIS, SYSTEMATIC, META, PROTOCOL, EXCLUDE
from seed_recall import SearchError, BudgetReached

VERSION="2.0 — MeSH tree discovery"
PREFIX="""PREFIX meshv: <http://id.nlm.nih.gov/mesh/vocab#>
PREFIX mesh: <http://id.nlm.nih.gov/mesh/>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
"""
TREE=re.compile(r"^[A-Z]\d+(?:\.\d+)*$")
REVIEW_FILTER=f"(({SYSTEMATIC} OR {META}) NOT {PROTOCOL})"
# Keep age groups out of the topical candidate list by default.
EXCLUDED=EXCLUDE|{"child, preschool","pregnancy","pregnant women","humans","animals"}

def _bindings(session,query,limit=2000):
    data=_json_get(session,SPARQL,{"query":PREFIX+query,"format":"JSON","limit":limit})
    try: rows=data["results"]["bindings"]
    except (KeyError,TypeError) as exc: raise MeSHError("Malformed MeSH tree response.") from exc
    if not isinstance(rows,list) or len(rows)>=limit:
        raise MeSHError("MeSH tree response exceeded the safety limit or was malformed.")
    return rows

def label_positions(labels,session=None):
    """Map observed preferred descriptors to ALL current official tree numbers."""
    own=session is None
    session=session or _session()
    result=defaultdict(set)
    try:
        names=list(dict.fromkeys(labels))
        for i in range(0,len(names),25):
            values=" ".join(json.dumps(x,ensure_ascii=False)+"@en" for x in names[i:i+25])
            q="""SELECT DISTINCT ?label ?tree
FROM <http://id.nlm.nih.gov/mesh> WHERE {
 VALUES ?label { """+values+""" }
 ?d rdfs:label ?label ; meshv:treeNumber ?tree ; meshv:active 1 .
}"""
            for row in _bindings(session,q):
                result[row["label"]["value"]].add(_tree_segment(row["tree"]["value"]))
    finally:
        if own:session.close()
    return {label:sorted(result.get(label,())) for label in names}

def _tree_values(trees):
    if any(not TREE.fullmatch(t) for t in trees):raise ValueError("Invalid MeSH tree number.")
    return " ".join("mesh:"+t for t in trees)

def branch_labels(trees,session=None):
    own=session is None
    session=session or _session()
    result={}
    try:
        trees=list(dict.fromkeys(trees))
        for i in range(0,len(trees),50):
            values=_tree_values(trees[i:i+50])
            q="""SELECT DISTINCT ?tree ?label
FROM <http://id.nlm.nih.gov/mesh> WHERE {
 VALUES ?tree { """+values+""" }
 ?d meshv:treeNumber ?tree ; rdfs:label ?label ; meshv:active 1 .
 FILTER(lang(?label) = "en")
}"""
            for row in _bindings(session,q):
                result[_tree_segment(row["tree"]["value"])]=row["label"]["value"]
    finally:
        if own:session.close()
    return result

def child_positions(parents,session=None):
    """Direct children of specific tree positions, not all descendants."""
    own=session is None
    session=session or _session()
    result=[]
    try:
        parents=list(dict.fromkeys(parents))
        for i in range(0,len(parents),15):
            values=_tree_values(parents[i:i+15])
            q="""SELECT DISTINCT ?parent ?tree ?label
FROM <http://id.nlm.nih.gov/mesh> WHERE {
 VALUES ?parent { """+values+""" }
 ?tree meshv:parentTreeNumber ?parent .
 ?d meshv:treeNumber ?tree ; rdfs:label ?label ; meshv:active 1 .
 FILTER(lang(?label) = "en")
} ORDER BY ?parent ?tree ?label"""
            for row in _bindings(session,q):
                p=_tree_segment(row["parent"]["value"])
                t=_tree_segment(row["tree"]["value"])
                if t.rsplit(".",1)[0]!=p:continue
                result.append({"MeSH":row["label"]["value"],"Tree":t,"Parent":p})
    finally:
        if own:session.close()
    return result

def cluster_members(positions,depth):
    """Fixed depth of official tree path (A01 = depth 1); polyhierarchy retained."""
    if depth not in (1,2,3,4):raise ValueError("Choose a tree depth from 1 to 4.")
    result=defaultdict(set)
    for label,trees in positions.items():
        for tree in trees:
            if not TREE.fullmatch(tree):raise ValueError("Invalid MeSH tree number.")
            result[".".join(tree.split(".")[:depth])].add(label)
    return {key:sorted(value) for key,value in sorted(result.items())}

def missing_neighbors(cluster,positions,children,exclude=()):
    """Siblings and children of actual observed cluster members only.
    A candidate absent from the observed cluster remains a hypothesis until
    its unrestricted anchor co-occurrence is counted.
    """
    known=set(exclude)|set(positions)
    relevant=defaultdict(set)
    for name,trees in positions.items():
        for t in trees:
            if t!=cluster and not t.startswith(cluster+"."):continue
            relevant[t].add(name)
            if "." in t:
                parent=t.rsplit(".",1)[0]
                if parent==cluster or parent.startswith(cluster+"."):
                    relevant[parent].add(name)
    rows={}
    for child in children:
        label=child["MeSH"]; tree=child["Tree"]; parent=child["Parent"]
        if label in known or label.casefold() in EXCLUDED or parent not in relevant:continue
        if tree!=cluster and not tree.startswith(cluster+"."):continue
        r=rows.setdefault(label,{"MeSH":label,"Tree positions":set(),"Neighbor of":set()})
        r["Tree positions"].add(tree)
        r["Neighbor of"].update(relevant[parent])
    return [{"MeSH":r["MeSH"],"Tree positions":"; ".join(sorted(r["Tree positions"])),
             "Neighbor of":"; ".join(sorted(r["Neighbor of"])),"Related observed terms":len(r["Neighbor of"])}
            for r in sorted(rows.values(),key=lambda r:(-len(r["Neighbor of"]),r["MeSH"]))]

def relevant_parents(cluster,positions):
    result=set()
    for trees in positions.values():
        for t in trees:
            if t!=cluster and not t.startswith(cluster+"."):continue
            result.add(t)
            if "." in t:
                p=t.rsplit(".",1)[0]
                if p==cluster or p.startswith(cluster+"."):result.add(p)
    return sorted(result)

@dataclass
class Landscape:
    anchors:list
    start:int
    end:int
    depth:int
    query:str
    sample:dict=field(default_factory=dict)
    terms:list=field(default_factory=list)
    positions:dict=field(default_factory=dict)
    groups:dict=field(default_factory=dict)
    clusters:list=field(default_factory=list)
    errors:list=field(default_factory=list)
    N:int|None=None
    anchor_count:int|None=None

def _count(probe,q,errors,stage):
    try:return checked_count(probe,q)
    except SearchError as exc:
        errors.append({"Stage":stage,"Query":q,"Error":str(exc)})
        return None

def harvest_landscape(anchors,start,end,sample_size,term_limit,depth,fetch,positions_fn=label_positions,labels_fn=branch_labels):
    anchors=list(dict.fromkeys(anchors))
    if not 1<=len(anchors)<=2:raise ValueError("Enter one or two distinct descriptors.")
    if not 50<=sample_size<=1000 or not 10<=term_limit<=80:raise ValueError("Invalid sample or term limit.")
    q=and_query(scope(start,end),*(mesh(a) for a in anchors))
    out=Landscape(anchors,start,end,depth,q)
    r=fetch(q,sample_size)
    indexed={x.fields["ID"][0]:x for x in r.records if x.fields.get("ID") and x.fields.get("MH")}
    freq=Counter()
    excluded=EXCLUDED|{x.casefold() for x in anchors}
    for rec in indexed.values():
        freq.update({x.strip() for x in rec.fields["MH"] if x.strip() and x.strip().casefold() not in excluded})
    labels=sorted(freq,key=lambda t:(-freq[t],t))
    selected=labels[:term_limit]
    out.sample={"PubMed total":r.candidate_count,"Retrieved":len(r.records),"MeSH-indexed":len(indexed),
                "Distinct candidate descriptors":len(labels),"Selected for exact counts":len(selected),"Query":q,
                "Translation":getattr(r,"translation","")}
    out.terms=[{"MeSH":t,"Sample co-occurrence":freq[t],"Selected":t in selected} for t in labels]
    if not selected:return out
    try:out.positions=positions_fn(selected)
    except (MeSHError,RuntimeError,ValueError) as exc:
        out.errors.append({"Stage":"Official tree lookup","Error":str(exc)})
        out.positions={}
    out.groups=cluster_members(out.positions,depth)
    try: names=labels_fn(list(out.groups))
    except (MeSHError,RuntimeError,ValueError) as exc:
        out.errors.append({"Stage":"Branch labels","Error":str(exc)})
        names={}
    for row in out.terms:
        t=row["MeSH"]; trees=out.positions.get(t,[])
        row["Tree numbers"]="; ".join(trees)
        row["Clusters"]="; ".join(k+" "+names.get(k,k) for k,v in out.groups.items() if t in v)
        if row["Selected"] and not trees:row["Clusters"]="Unmapped / no tree number"
    out.clusters=[{"Tree":k,"Cluster":names.get(k,k),"Descriptors":len(v),
                   "Members":"; ".join(v)} for k,v in out.groups.items()]
    return out

def pair_counts(out,term,probe):
    base=scope(out.start,out.end)
    pair=and_query(out.query,mesh(term))
    prim=nonreview(pair); rev=and_query(pair,REVIEW_FILTER)
    n=_count(probe,nonreview(and_query(base,mesh(term))),out.errors,"Marginal "+term)
    o=_count(probe,prim,out.errors,"Non-review "+term)
    r=_count(probe,rev,out.errors,"Review "+term)
    e=out.anchor_count*n/out.N if out.N and out.anchor_count is not None and n is not None else None
    return {"Global non-review":n,"Non-review co-occurrence":o,"Systematic review / meta-analysis":r,
            "Expected (independence)":e,"Observed / expected":o/e if e and o is not None else None,
            "Review fraction (%)":100*r/(r+o) if o is not None and r is not None and o+r else None,
            "Review lead":bool(o is not None and o>0 and r==0),
            "Non-review query":prim,"Review query":rev}

def measure_landscape(out,probe,progress=None):
    base=scope(out.start,out.end)
    out.N=_count(probe,nonreview(base),out.errors,"Background non-review count")
    out.anchor_count=_count(probe,nonreview(out.query),out.errors,"Anchor non-review count")
    for row in out.terms:
        if not row["Selected"]:continue
        if progress:progress("Counting "+row["MeSH"])
        row.update(pair_counts(out,row["MeSH"],probe))
    for row in out.clusters:
        members=out.groups[row["Tree"]]
        if progress:progress("Counting cluster "+row["Cluster"])
        q=and_query(out.query," OR ".join(mesh(t) for t in members))
        p=nonreview(q); r=and_query(q,REVIEW_FILTER)
        row.update({"Non-review co-occurrence":_count(probe,p,out.errors,"Cluster non-review"),
                    "Systematic review / meta-analysis":_count(probe,r,out.errors,"Cluster review"),
                    "Non-review query":p,"Review query":r})
    return out

def measure_missing(out,cluster,rows,probe,progress=None):
    peers=[r for r in out.terms if r["MeSH"] in out.groups[cluster]
           and r.get("Observed / expected") is not None and r.get("Non-review co-occurrence",0)>0]
    ratios=[r["Observed / expected"] for r in peers]
    baseline=median(ratios) if ratios else None
    result=[]
    for row in rows:
        if progress:progress("Checking "+row["MeSH"])
        r=dict(row);r.update(pair_counts(out,r["MeSH"],probe))
        e=r["Expected (independence)"];o=r["Non-review co-occurrence"]
        local=e*baseline if e is not None and baseline is not None and len(ratios)>=2 else None
        if local is not None and out.anchor_count is not None and r["Global non-review"] is not None:
            local=min(local,out.anchor_count,r["Global non-review"])
        r["Expected (cluster peer baseline)"]=local
        r["Observed / peer expected"]=o/local if local and o is not None else None
        r["Peer comparison terms"]=len(ratios)
        r["Gap status"]=("Count unavailable" if o is None else
                         "Potential gap — zero despite cluster expectation" if o==0 and local is not None and local>=5 else
                         "Zero co-occurrences — weak or unknown expectation" if o==0 else
                         "Below cluster benchmark" if local is not None and local>=5 and o<local else
                         "Existing co-occurrence")
        result.append(r)
    return sorted(result,key=lambda r:(r["Non-review co-occurrence"] is None,
        0 if r["Gap status"].startswith("Potential gap") else 1 if r["Gap status"]=="Below cluster benchmark" else 2,
        r["Observed / peer expected"] if r["Observed / peer expected"] is not None else float("inf"),
        -(r["Expected (cluster peer baseline)"] or 0),r["MeSH"]))
