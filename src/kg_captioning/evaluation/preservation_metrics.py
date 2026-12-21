"""Proposed fidelity metrics. Inputs are reviewed claims, never lexical matches."""
from collections import Counter
from statistics import mean

ERRORS = """OBJECT_OMISSION ATTRIBUTE_OMISSION RELATION_OMISSION OBJECT_ADDITION
ATTRIBUTE_ADDITION RELATION_ADDITION RELATION_DRIFT RELATION_REVERSAL ENTITY_MERGING
ENTITY_SPLITTING NUMBER_DRIFT ATTRIBUTE_DRIFT UNSUPPORTED_INFERENCE AMBIGUOUS_ALIGNMENT""".split()
REFERENCE = {"PRESERVED", "OMITTED", "CONTRADICTED", "AMBIGUOUS"}
NEW = {"SUPPORTED", "UNSUPPORTED", "AMBIGUOUS"}


def ratio(pairs):
    pairs = list(pairs)
    n = sum(a for a, b in pairs)
    d = sum(b for a, b in pairs)
    valid = [a / b for a, b in pairs if b]
    return dict(numerator=n, denominator=d, micro=n / d if d else None,
                macro=mean(valid) if valid else None, macro_captions=len(valid))


def caption_status(rows):
    labels = {r["label"] for r in rows}
    if labels & {"OMITTED", "CONTRADICTED", "UNSUPPORTED"}:
        return "FAIL"
    if "AMBIGUOUS" in labels or not any(r["kind"] != "new" for r in rows):
        return "AMBIGUOUS"
    return "PASS"


def metrics(groups):
    for group in groups:
        for r in group:
            if r["label"] not in (NEW if r["kind"] == "new" else REFERENCE):
                raise ValueError("Incomplete or invalid review")
    result = {}

    def score(name, label, kind=None):
        subsets = [[r for r in group if (r["kind"] == kind if kind else r["kind"] != "new")]
                   for group in groups]
        result[name] = ratio((sum(r["label"] == label for r in subset), len(subset))
                             for subset in subsets)

    for kind in ("object", "attribute", "relation", "number"):
        score(kind + "_preservation", "PRESERVED", kind)
    for name, label in zip(("fact_preservation", "omission", "contradiction", "ambiguity"),
                           ("PRESERVED", "OMITTED", "CONTRADICTED", "AMBIGUOUS")):
        score(name, label)
    score("unsupported", "UNSUPPORTED", "new")
    score("new_ambiguity", "AMBIGUOUS", "new")
    result["caption_preservation"] = ratio((int(caption_status(g) == "PASS"), 1) for g in groups)
    result["caption_counts"] = dict(Counter(map(caption_status, groups)))
    counts = Counter()
    for group in groups:
        counts.update({e for r in group for e in r["errors"]})
    result["error_captions"] = {e: counts[e] for e in ERRORS}
    result["entity_merging"] = ratio((int(any("ENTITY_MERGING" in r["errors"] for r in g)), 1)
                                     for g in groups)
    return result
