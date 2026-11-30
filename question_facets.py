"""Preserve explicit relational concepts instead of collapsing them for recall.

This is a small transparent parser, not a general PICO extractor. Only
explicit relationship/between constructions activate required facets.
"""
import re
from auto_query import content_words
from semantic_ranking import _unit, _dot

RELATION=re.compile(r"\b(?:link|association|relationship|correlation|connection|interaction)\s+between\s+(.+?)\s+and\s+(.+?)(?=\s+(?:explained|described|examined|reported|discussed|in the (?:existing )?literature|in studies|among|versus)\b|[,?;.]|$)",re.I)
# Generic words are not concept evidence, especially isolated adjectives.
WEAK=set("adverse experience experiences psychological process processes vulnerability vulnerabilities factor factors violent violence radical youth adolescent childhood child children mental health abuse trauma risk outcome outcomes behavior behaviour group groups population study studies test tests score scores".split())

def _stem(word):
    word=word.lower().rstrip("*")
    # Inflection/orthographic families, not broad semantic substitutions.
    if re.fullmatch(r"radicali[sz](?:ation|ations|ed|ing|e|es|ationprocess)?",word):
        return "radicalization"
    if re.fullmatch(r"extrem(?:ism|isms|ist|ists)",word):
        return "extremism"
    if word in {"adversity","adversities"}:
        return "adverse"
    return word

def tokens(text):
    return {_stem(w) for w in content_words(text)}

def parse_facets(question):
    m=RELATION.search(question or "")
    if not m:
        return []
    labels=[x.strip() for x in m.groups()]
    if any(not tokens(x) for x in labels) or tokens(labels[0])==tokens(labels[1]):
        return []
    return labels

def assign_facets(terms,labels,encoder=None):
    """Return indices or None, based on direct phrase/family evidence
    and unambiguous semantic similarity to the complete facet. Weak
    isolated words never automatically broaden a required OR block."""
    anchors=[tokens(x) for x in labels]
    vectors=[]
    if encoder is not None:
        try:
            vectors=[_unit(v) for v in encoder.embed(labels,batch_size=32)]
            if len(vectors)!=len(labels):
                vectors=[]
        except Exception:
            vectors=[]
    result=[]
    for t in terms:
        w=tokens(t.label)
        if not w or (len(w)==1 and w<=WEAK):
            result.append(None)
            continue
        scores=[]
        for i,a in enumerate(anchors):
            overlap=w&a
            # Exact topic phrases / acronym / distinctive lexical families.
            direct=bool(overlap-WEAK) or len(overlap)>=2
            # Do not confuse an exposure with any childhood experience.
            if {"adverse","childhood"}<=a:
                direct=bool(overlap- WEAK) or ("childhood" in w and bool(w&{"adverse","abuse","trauma","maltreatment","neglect","victimization"}))
                if not direct and w<={"childhood","experience","experiences"}:
                    scores.append((0.,i,False))
                    continue
            # Entry terms can provide lexical corroboration for MeSH.
            for entry in getattr(t,"entry_words",()):
                e={_stem(x) for x in entry}
                if (e&a)-WEAK or len(e&a)>=2:
                    direct=True
            sim=_dot(t.vector,vectors[i]) if vectors and t.vector else 0.
            score=(.82+.16*len(overlap)/max(1,len(w)) if direct else sim)
            # Purely semantic assignment is deliberately demanding.
            if not direct and (sim<.70 or t.kind=="mh"):
                score=0.
            scores.append((score,i,direct))
        # An explicit lexical or thesaurus match outweighs embedding-only
        # proximity to another concept, e.g. a frequent co-mentioned outcome.
        direct_scores=[x for x in scores if x[2]]
        if direct_scores:
            scores=direct_scores
        scores.sort(reverse=True)
        best,i,direct=scores[0]
        if not best or (len(scores)>1 and best-scores[1][0]<.08):
            result.append(None)
        else:
            result.append(i)
    return result
