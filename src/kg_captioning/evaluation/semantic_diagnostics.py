"""Surface cues only. Never assign semantic review labels."""
import re
from collections import Counter
from .fact_inventory import plural

FORMS = dict(people="person", women="woman", men="man", children="child",
             has="have", had="have", driven="drive", driving="drive",
             riding="ride", wearing="wear", holding="hold", posing="pose",
             supported="support", supporting="support", travels="travel",
             travelling="travel", traveling="travel", sitting="sit", sits="sit",
             stands="stand", standing="stand", watches="watch", watching="watch")
SYNONYMS = dict(large="big", rushing="hurrying", wrinkled="wrinkly", beside="nextto")
STOP = set("a an the is are being be by and which there of with".split())


def tokens(text):
    words = re.findall(r"[a-z0-9]+", (text or "").casefold().replace("next to", "nextto"))
    return [FORMS.get(w, w[:-1] if plural(w, "") and w.endswith("s") else w) for w in words]


def normalize(text):
    return [SYNONYMS.get(w, w) for w in tokens(text)]


def diagnose(facts, k1, k2):
    before, after = normalize(k1), normalize(k2)
    heads = Counter(normalize(f["subject"])[-1] for f in facts if f["kind"] == "object")
    cues = {}
    for f in facts:
        kind = f["kind"]
        subject = normalize(f["subject"])
        target = normalize(f["object"])
        predicate = normalize(f["predicate"]) if kind in ("relation", "attribute") else []
        terms = subject + predicate + target
        flags = []
        if not f["covered"]:
            flags.append("K1_UNCOVERED")
        if not all(f["sources"].values()):
            flags.append("MISSING_PROVENANCE")
        if not all(t in after for t in terms):
            flags.append("LEXICAL_GAP")
        if any(heads[t] > 1 and after.count(t) < heads[t] for t in subject[-1:] + target[-1:]):
            flags.append("ENTITY_AMBIGUITY")
        if kind == "number" and not plural_in_text(f["subject"], k2):
            flags.append("NUMBER_CHANGE")
        if kind == "relation" and all(t in after for t in terms):
            s, p, o = subject[-1], predicate[0], target[-1]
            if after.index(o) < after.index(p) < after.index(s):
                flags.append("POSSIBLE_REVERSAL")
        cues[f["fact_id"]] = flags or ["LEXICAL_MATCH"]
    return dict(source="automatic", review_status="NEEDS_REVIEW", facts=cues,
                possible_additions=sorted(set(after) - set(before) - STOP))


def plural_in_text(label, text):
    head = label.split()[-1].casefold()
    return bool(re.search(rf"\b{re.escape(head)}\b", text, re.I)) and plural(label, text)
