"""Hybrid concept similarity: embeddings, lexical, seed incidence and MeSH.
MeSH labels, entry terms and scope notes are ranking evidence, not invented
search clauses. Curated abbreviation expansions are local and extensible.
"""
import json
import re
from functools import lru_cache
import requests
from auto_query import content_words
from semantic_ranking import _dot

# High-confidence conventional abbreviations; context is required for
# ambiguous abbreviations outside this small list.
ABBREVIATIONS={"iq":"intelligence quotient","adhd":"attention deficit hyperactivity disorder",
               "ptsd":"posttraumatic stress disorder","bmi":"body mass index",
               "asd":"autism spectrum disorder","ses":"socioeconomic status",
               "mdd":"major depressive disorder","ocd":"obsessive compulsive disorder"}
TREND=re.compile(r"\b(?:flynn|secular|generational|cohort (?:effect|difference|trend)s?|time trend|historical change|birth cohort|per decade|(?:iq|intelligence|test score|score)\s+(?:gain|rise|decline|change|trend|increase|decrease)s?)\b",re.I)
INTELLIGENCE=re.compile(r"\b(?:iqs?|intelligence(?: quotient)?)\b",re.I)
# A temporal modifier changes the search role, even if the construct word
# is shared. A pure IQ measurement term should not absorb a Flynn term.
@lru_cache(maxsize=8192)
def role(label):
    if TREND.search(label):
        return "temporal"
    if INTELLIGENCE.search(label):
        # Do not equate intellectual disability or artificial intelligence.
        if re.search(r"\b(?:artificial|emotional|social|machine|fluid|crystallized|crystallised)\b",label,re.I):
            return ""
        return "intelligence"
    return ""

@lru_cache(maxsize=8192)
def normalized(label):
    text=label.casefold()
    for short,long in ABBREVIATIONS.items():
        text=re.sub(r"\b"+short+r"\b",long,text)
    return frozenset(content_words(text))

def load_mesh_metadata(labels,session=None):
    """Batch current NLM RDF descriptor entry terms, preferred concept scope
    and tree numbers. Exact descriptor labels only. No credentials required."""
    labels=list(dict.fromkeys(str(x) for x in labels if x))[:60]
    result={}
    errors=[]
    own=session is None
    session=session or requests.Session()
    try:
        for start in range(0,len(labels),20):
            batch=labels[start:start+20]
            values=" ".join(json.dumps(x,ensure_ascii=False) for x in batch)
            query="""PREFIX meshv: <http://id.nlm.nih.gov/mesh/vocab#>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
SELECT DISTINCT ?label ?entry ?scope ?tree
FROM <http://id.nlm.nih.gov/mesh>
WHERE {
 VALUES ?label { """+values+""" }
 ?d rdfs:label ?label .
 ?d a meshv:TopicalDescriptor .
 OPTIONAL { ?d meshv:concept ?c . ?c meshv:term ?t . ?t rdfs:label ?entry . }
 OPTIONAL { ?d meshv:preferredConcept ?pc . ?pc meshv:scopeNote ?scope . }
 OPTIONAL { ?d meshv:treeNumber ?tree . }
}"""
            try:
                response=session.get("https://id.nlm.nih.gov/mesh/sparql",
                    params={"query":query,"format":"JSON","limit":10000},timeout=(5,15))
                response.raise_for_status()
                bindings=response.json()["results"]["bindings"]
                if not isinstance(bindings,list):
                    raise ValueError("Malformed SPARQL bindings")
                for row in bindings:
                    label=row.get("label",{}).get("value")
                    if label not in batch:
                        continue
                    item=result.setdefault(label,{"entries":set(),"scope":"","trees":set()})
                    entry=row.get("entry",{}).get("value","")
                    scope=row.get("scope",{}).get("value","")
                    tree=row.get("tree",{}).get("value","").rsplit("/",1)[-1]
                    if entry: item["entries"].add(entry)
                    if scope: item["scope"]=scope
                    if tree: item["trees"].add(tree)
            except (requests.RequestException,ValueError,KeyError,TypeError) as exc:
                errors.append(type(exc).__name__)
                # Avoid repeating timeouts if the endpoint is unavailable.
                break
    finally:
        if own: session.close()
    return {k:{"entries":sorted(v["entries"]),"scope":v["scope"],"trees":sorted(v["trees"])}
            for k,v in result.items()}, errors

def _jaccard(a,b):
    return len(a&b)/max(1,len(a|b))

def _contain(a,b):
    return bool(a and b and (a<=b or b<=a))

def strong_link(a,b):
    """Concept constraints apply to observed terms only."""
    ra,rb=role(a.label),role(b.label)
    if ra and rb and ra!=rb:
        return False
    if ra==rb=="intelligence":
        return True
    if ra==rb=="temporal":
        # Trend terms are alternatives for the temporal facet, not synonyms
        # of the measured construct.
        return True
    x,y=normalized(a.label),normalized(b.label)
    if x and x==y:
        return True
    # A descriptor's entry term is usable as exact equivalence evidence.
    if x and x in getattr(b,"entry_words",()):
        return True
    if y and y in getattr(a,"entry_words",()):
        return True
    # A shared precise entry-term mapping is stronger than a tree relation.
    return bool(set(getattr(a,"concept_ids",()))&set(getattr(b,"concept_ids",())))

def conflicts(a,b):
    ra,rb=role(a.label),role(b.label)
    return bool(ra and rb and ra!=rb)

def components(a,b):
    x,y=normalized(a.label),normalized(b.label)
    sem=max(0.,_dot(a.vector,b.vector)) if a.vector and b.vector else 0.
    lex=_jaccard(x,y)
    generic={"test","score","change","measure","process","effect","factor","risk","group","study","result","outcome","level","experience","behavior","behaviour"}
    if _contain(x,y) and (x&y)-generic:
        lex=max(lex,.82)
    co=_jaccard(a.ranks,b.ranks) if a.ranks and b.ranks else 0.
    controlled=0.
    if x in getattr(b,"entry_words",()) or y in getattr(a,"entry_words",()):
        controlled=1.
    elif set(getattr(a,"concept_ids",()))&set(getattr(b,"concept_ids",())):
        controlled=1.
    else:
        ta,tb=getattr(a,"trees",()),getattr(b,"trees",())
        if any(x==y or x.startswith(y+".") or y.startswith(x+".") for x in ta for y in tb):
            controlled=.55
    return sem,lex,co,controlled

def similarity(a,b):
    if conflicts(a,b):
        return 0.
    if strong_link(a,b):
        return 1.
    sem,lex,co,mesh=components(a,b)
    # Use co-occurrence only as weak evidence: different PICO dimensions
    # often co-occur. Missing controlled evidence is not a negative result.
    available=[(.40,sem)] if a.vector and b.vector else []
    available+=[(.15,lex)]
    if a.ranks and b.ranks: available.append((.15,co))
    if mesh: available.append((.30,mesh))
    score=sum(w*s for w,s in available)/sum(w for w,s in available)
    if lex>=.82:
        score=max(score,.75)
    # Prevent co-occurrence alone from joining unrelated concepts.
    if sem<.48 and lex<.2 and not mesh:
        return 0.
    return score

def mesh_supported(term,anchor):
    """A descriptor needs corroboration beyond a short-label embedding.
    Allow strong scope similarity only alongside label similarity."""
    if conflicts(term,anchor):
        return False
    if strong_link(term,anchor):
        return True
    sem,lex,co,controlled=components(term,anchor)
    scope=getattr(term,"scope_vector",())
    scope_sim=max(0.,_dot(scope,anchor.vector)) if scope and anchor.vector else 0.
    # A known construct or temporal facet requires direct lexical/controlled
    # corroboration; embedding proximity of unrelated indexing terms is not
    # sufficient, even if their scope notes and seed incidence coincide.
    if role(anchor.label) and not role(term.label) and not (controlled>=.55 or lex>=.60):
        return False
    return bool(controlled>=.55 or lex>=.60 or
                (sem>=.73 and lex>=.20) or
                (sem>=.77 and scope_sim>=.55 and co>=.20))
