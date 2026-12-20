"""Multi-rule Fragment Generator (K1): Slot Filling & English Grammar Processing."""
import argparse
from collections import Counter
from itertools import islice
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from template_rules import (
    NORMALIZED_ACTION_MAP,
    PREP_SURFACE_FIX,
    match_single_relation_template,
    select_template,
)

SCHEMA_VERSION = 'k1-fragments/2.0'

IRREGULAR_PLURALS = {
    'people', 'men', 'women', 'children', 'feet', 'teeth', 'mice', 'geese',
    'sheep', 'deer', 'cattle', 'police', 'oxen', 'dice', 'fish',
}
PLURAL_ONLY = {
    'glasses', 'sunglasses', 'goggles', 'pants', 'shorts', 'jeans', 'trousers',
    'scissors', 'headphones', 'stairs', 'clothes', 'pliers', 'binoculars',
    'shoes', 'sneakers', 'boots', 'socks', 'gloves', 'skis', 'chopsticks',
    'leaves', 'trees', 'clouds', 'windows', 'flowers', 'wires', 'cables',
}
SINGULAR_S_NOUNS = {
    'bus', 'gas', 'lens', 'canvas', 'tennis', 'cactus', 'octopus', 'walrus',
    'platypus', 'asparagus', 'hummus', 'hibiscus', 'christmas', 'cross', 'glass',
    'grass', 'dress', 'mattress', 'moss', 'chess', 'princess', 'waitress',
    'actress', 'class', 'pass', 'harness', 'compass', 'rhinoceros', 'hippopotamus',
    'circus', 'status', 'series', 'species', 'iris', 'lotus', 'bonus', 'focus',
    'campus', 'virus', 'pelvis', 'abacus', 'thermos', 'hostess',
    'shortsleeve', 'headless', 'trellis', 'chassis', 'debris',
}
MASS_NOUNS = {
    'water', 'snow', 'grass', 'hair', 'wood', 'sand', 'food', 'traffic', 'smoke',
    'steam', 'fog', 'rain', 'dirt', 'mud', 'ice', 'milk', 'coffee', 'tea',
    'juice', 'soup', 'rice', 'bread', 'meat', 'cheese', 'butter', 'sugar', 'salt',
    'furniture', 'luggage', 'equipment', 'foliage', 'liquid', 'clothing', 'air',
    'sunlight', 'shade', 'graffiti', 'broccoli', 'lettuce', 'toast', 'fruit',
    'carpet', 'concrete', 'asphalt', 'pavement', 'soil', 'gravel', 'bark', 'moss',
    'icing', 'frosting', 'pasta', 'cereal', 'sauce', 'money', 'trash', 'garbage',
    'debris', 'sandstone', 'brickwork', 'greenery', 'vegetation', 'waterfront',
    'seafood', 'meatloaf', 'paperwork', 'silverware', 'glassware', 'underwear',
    'frost', 'dew', 'chalk', 'flour', 'dust', 'ash', 'wheat', 'hay', 'straw',
}
UNIQUE_DEFINITE = {'sky', 'ground', 'sun', 'moon', 'horizon'}
DETERMINER_PREFIXES = (
    'a ', 'an ', 'the ', 'one ', 'two ', 'three ', 'four ', 'five ', 'six ',
    'seven ', 'eight ', 'nine ', 'ten ', 'some ', 'several ', 'many ', 'multiple ',
    'both ', 'each ', 'every ', 'this ', 'that ', 'these ', 'those ', 'his ', 'her ',
    'their ', 'its ', 'my ', 'our ', 'your ', 'no ',
)

PLURALIA_TANTUM_SINGULAR_MAP = {
    'short': 'shorts',
    'pant': 'pants',
    'jean': 'jeans',
    'trouser': 'trousers',
    'sunglass': 'sunglasses',
    'scissor': 'scissors',
    'goggle': 'goggles',
    'eyeglass': 'eyeglasses',
    'headphone': 'headphones',
}
SILENT_H_WORDS = {'hour', 'hours', 'honest', 'honor', 'honour', 'heir', 'herb'}
CONSONANT_U_PREFIXES = (
    'uni', 'use', 'usu', 'ukulele', 'utensil', 'utility', 'uranium', 'euro',
    'eulogy', 'euphemism', 'one', 'once',
)


def clean_label_surface(label):
    """Remove conservative trailing copula and punctuation noise observed in VG labels."""
    text = ' '.join(str(label).lower().split())
    text = re.sub(r'[.,;:!?]+$', '', text)
    text = re.sub(r'\s+(?:is|are)$', '', text)
    return text.strip()


def _head_noun(label):
    tokens = label.split()
    for i, tok in enumerate(tokens):
        if tok in ('of', 'with', 'in', 'on', 'for') and i > 0:
            return tokens[i - 1]
    return tokens[-1] if tokens else ''


def noun_number(label):
    """Classify English noun phrase as 'plural', 'mass', 'unique', or 'singular'."""
    lbl = clean_label_surface(label)
    if not lbl:
        return 'singular'
    if lbl.startswith(('two ', 'three ', 'four ', 'five ', 'six ', 'seven ', 'eight ', 'nine ', 'ten ', 'many ', 'several ', 'multiple ', 'both ', 'some ')):
        head = _head_noun(lbl)
        if head in MASS_NOUNS:
            return 'mass'
        return 'plural'
    head = _head_noun(lbl)
    if head in UNIQUE_DEFINITE and lbl == head:
        return 'unique'
    if head in UNIQUE_DEFINITE and len(lbl.split()) <= 2:
        return 'unique'
    if head in MASS_NOUNS:
        return 'mass'
    if head in IRREGULAR_PLURALS or head in PLURAL_ONLY:
        return 'plural'
    if head in SINGULAR_S_NOUNS:
        return 'singular'
    if len(head) > 2 and head.endswith('s') and not head.endswith(('ss', 'us', 'is', 'ous', 'ics')):
        return 'plural'
    return 'singular'


def choose_indefinite_article(phrase):
    """Select 'an' or 'a' using English onset sound rules."""
    first = re.sub(r'^[^a-z0-9]+', '', phrase.lower().split()[0]) if phrase else ''
    if not first:
        return 'a'
    if first in SILENT_H_WORDS or first.startswith(('hour', 'honest', 'honor', 'honour', 'heir')):
        return 'an'
    if first.startswith(CONSONANT_U_PREFIXES):
        return 'a'
    if first[0] in 'aeiou':
        return 'an'
    if first in ('x-ray', 'xray', 'lcd', 'led', 'mri', 'fbi', 'suv', 'mp3'):
        return 'an'
    return 'a'


LEXICAL_SURFACE_FIX = {
    'halfeaten': 'half-eaten',
    'camoflaged': 'camouflaged',
}


def resolve_surface_label(entity, *, grammar_fix=False, lexical_fix=False):
    """Return surface noun label, repairing VG singularized pluralia-tantum when grammar_fix=True."""
    label = clean_label_surface(entity['label'])
    if lexical_fix and label in LEXICAL_SURFACE_FIX:
        label = LEXICAL_SURFACE_FIX[label]
    if not grammar_fix or not label:
        return label
    tokens = label.split()
    head = tokens[-1]
    if head in PLURALIA_TANTUM_SINGULAR_MAP:
        plural_form = PLURALIA_TANTUM_SINGULAR_MAP[head]
        raw_names = {' '.join(str(x).lower().split()) for x in (entity.get('raw_names') or []) if isinstance(x, str)}
        synsets = set(entity.get('synsets') or [])
        if head != 'short' or plural_form in raw_names or 'short.n.01' in synsets or not raw_names or any(x == 'short' for x in raw_names):
            tokens[-1] = plural_form
            return ' '.join(tokens)
    return label


def format_np(entity, capitalize=False, definite=False, *, grammar_fix=False, lexical_fix=False):
    """Build a grammatical English noun phrase (indefinite first mention or definite coreference)."""
    label = resolve_surface_label(entity, grammar_fix=grammar_fix, lexical_fix=lexical_fix)
    num = noun_number(label)

    if definite:
        # Definite back-reference drops repeated modifiers unless label already contains a possessive/determiner.
        poss_prefixes = ('his ', 'her ', 'their ', 'its ', 'my ', 'our ', 'your ', 'this ', 'that ', 'these ', 'those ')
        if any(label.startswith(p) for p in poss_prefixes):
            np_text = label
        else:
            stripped = re.sub(r'^(a|an|the)\s+', '', label)
            np_text = f'the {stripped}'
        if capitalize and np_text:
            np_text = np_text[0].upper() + np_text[1:]
        return np_text, num

    attrs = []
    for attr in entity.get('selected_attributes') or []:
        a_clean = ' '.join(str(attr).lower().split())
        if lexical_fix:
            a_clean = re.sub(r'[.,;:!?]+$', '', a_clean).strip()
            a_clean = LEXICAL_SURFACE_FIX.get(a_clean, a_clean)
        if a_clean and not label.startswith(a_clean + ' ') and a_clean != label and a_clean not in attrs:
            attrs.append(a_clean)

    has_det = any(label.startswith(prefix) for prefix in DETERMINER_PREFIXES) or bool(re.match(r'^\d+\b', label))
    if has_det:
        m = re.match(r'^(a|an|the)\s+(.+)$', label)
        if m and attrs:
            det, rest = m.group(1), m.group(2)
            core = ' '.join([*attrs, rest])
            det = choose_indefinite_article(core) if det in ('a', 'an') else det
            np_text = f'{det} {core}'
        else:
            np_text = label
    else:
        core = ' '.join([*attrs, label]) if attrs else label
        if num == 'unique':
            np_text = f'the {core}'
        elif num in ('plural', 'mass'):
            np_text = core
        else:
            np_text = f'{choose_indefinite_article(core)} {core}'

    if capitalize and np_text:
        np_text = np_text[0].upper() + np_text[1:]
    return np_text, num


def be_verb(num):
    return 'are' if num == 'plural' else 'is'


def has_verb(num):
    return 'have' if num == 'plural' else 'has'


def inflect_finite_s(verb, num):
    if num != 'plural':
        return verb
    if verb.endswith('ies') and len(verb) > 4:
        return verb[:-3] + 'y'
    if verb.endswith(('ches', 'shes', 'sses', 'xes', 'zes', 'oes')) and len(verb) > 4:
        return verb[:-2]
    if verb.endswith('s') and len(verb) > 2:
        return verb[:-1]
    return verb


def clean_predicate_surface(predicate):
    p = re.sub(r'^(?:is|are)\s+', '', predicate.strip().lower())
    return re.sub(r'\s+(?:a|an)$', '', p)


def _render_predicate_phrase(predicate, subj_num):
    p = clean_predicate_surface(predicate)
    if p in NORMALIZED_ACTION_MAP:
        return f'{be_verb(subj_num)} {NORMALIZED_ACTION_MAP[p]}'
    if p == 'has':
        return has_verb(subj_num)
    if p in PREP_SURFACE_FIX:
        return f'{be_verb(subj_num)} {PREP_SURFACE_FIX[p]}'
    tid = match_single_relation_template(p)
    if tid == 'TR_REL_FINITE_S_VERB':
        return inflect_finite_s(p, subj_num)
    return f'{be_verb(subj_num)} {p}'


def format_sentence(text):
    text = ' '.join(text.split())
    if not text:
        return ''
    text = text[0].upper() + text[1:]
    if not text.endswith('.'):
        text += '.'
    return text


def generate_fragments(plan, *, grammar_fix=False, lexical_fix=False):
    """Apply template rules per selected fact group to emit component fragments and rule traces."""
    if plan.get('status') != 'ok':
        return [], []

    entities = plan.get('entities') or {}
    fact_ids_available = {f['fact_id'] for f in plan.get('facts') or []}
    fragments = []
    applied_rules = []

    # Track attribute realization rules per entity with selected attributes.
    for eid_str, ent in entities.items():
        attr_fid = f'F_ATTR_{eid_str}'
        if ent.get('selected_attributes') and attr_fid in fact_ids_available:
            applied_rules.append(dict(
                rule_id='TR_ATTR_PRENOMINAL',
                stage='attribute',
                fact_ids=[attr_fid],
            ))

    plan_type = plan.get('plan_type')
    if plan_type == 'no_edge_existential':
        ordered_ids = [int(k) for k in entities.keys()]
        nps = [format_np(entities[str(eid)], capitalize=False, definite=False, grammar_fix=grammar_fix, lexical_fix=lexical_fix) for eid in ordered_ids]
        rule = select_template(plan)
        tid = rule.template_id if rule else 'TR_EXIST_SINGLE'
        aux = be_verb(nps[0][1])
        if tid == 'TR_EXIST_PAIR' and len(nps) >= 2:
            text = format_sentence(f'There {aux} {nps[0][0]} and {nps[1][0]}.')
            fids = [f'F_ENT_{ordered_ids[0]}', f'F_ENT_{ordered_ids[1]}']
            obj_ids = ordered_ids[:2]
        else:
            tid = 'TR_EXIST_SINGLE'
            text = format_sentence(f'There {aux} {nps[0][0]}.')
            fids = [f'F_ENT_{ordered_ids[0]}']
            obj_ids = ordered_ids[:1]
        fragments.append(dict(
            fragment_id='FRAG_1',
            rule_id=tid,
            fact_ids=[fid for fid in fids if fid in fact_ids_available],
            subject_id=obj_ids[0],
            object_id=obj_ids[1] if len(obj_ids) > 1 else None,
            predicate='existential',
            predicate_clean='existential',
            predicate_category='existential',
            prep_surface=None,
            special_mode='existential',
            subject_np_indef=nps[0][0],
            subject_np_def=format_np(entities[str(obj_ids[0])], capitalize=False, definite=True, grammar_fix=grammar_fix, lexical_fix=lexical_fix)[0],
            subject_number=nps[0][1],
            verb_phrase=f'There {aux}',
            object_np_indef=nps[1][0] if len(nps) > 1 else None,
            object_np_def=format_np(entities[str(obj_ids[1])], capitalize=False, definite=True, grammar_fix=grammar_fix, lexical_fix=lexical_fix)[0] if len(obj_ids) > 1 else None,
            object_number=nps[1][1] if len(nps) > 1 else None,
            text=text,
        ))
        applied_rules.append(dict(rule_id=tid, stage='fragment', fact_ids=fragments[0]['fact_ids']))
        return fragments, applied_rules

    relations = plan.get('selected_relations') or []
    if not relations and plan.get('primary_relation'):
        relations = [plan['primary_relation']]
        if plan.get('secondary_relation'):
            relations.append(plan['secondary_relation'])

    for idx, rel in enumerate(relations, start=1):
        sid = rel['subject_id']
        oid = rel['object_id']
        subj_ent = entities[str(sid)]
        obj_ent = entities[str(oid)]
        p_clean = clean_predicate_surface(rel['predicate'])
        tid = match_single_relation_template(rel['predicate'])

        subj_indef, subj_num = format_np(subj_ent, capitalize=False, definite=False, grammar_fix=grammar_fix, lexical_fix=lexical_fix)
        subj_def, _ = format_np(subj_ent, capitalize=False, definite=True, grammar_fix=grammar_fix, lexical_fix=lexical_fix)
        obj_indef, obj_num = format_np(obj_ent, capitalize=False, definite=False, grammar_fix=grammar_fix, lexical_fix=lexical_fix)
        obj_def, _ = format_np(obj_ent, capitalize=False, definite=True, grammar_fix=grammar_fix, lexical_fix=lexical_fix)

        prep_surface = PREP_SURFACE_FIX.get(p_clean, p_clean)
        special_mode = None
        quoted_text = None

        if tid == 'TR_REL_POSSESSIVE_WITH':
            special_mode = 'with'
            verb_phrase = 'with'
            text = format_sentence(f'There {be_verb(subj_num)} {subj_indef} with {obj_indef}.')
        elif tid == 'TR_REL_PARTITIVE_OF':
            special_mode = 'of'
            verb_phrase = 'of'
            text = format_sentence(f'There {be_verb(subj_num)} {subj_indef} of {obj_indef}.')
        elif tid == 'TR_REL_COORD_AND':
            special_mode = 'and'
            verb_phrase = 'and'
            text = format_sentence(f'{subj_indef} and {obj_indef} are in the scene.')
        elif tid == 'TR_REL_SAYS':
            special_mode = 'says'
            verb_phrase = inflect_finite_s('says', subj_num)
            quoted_text = clean_label_surface(obj_ent['label'])
            text = format_sentence(f'{subj_indef} {verb_phrase} "{quoted_text}".')
        else:
            verb_phrase = _render_predicate_phrase(rel['predicate'], subj_num)
            text = format_sentence(f'{subj_indef} {verb_phrase} {obj_indef}.')

        fids = []
        if rel.get('fact_id'):
            fids.append(rel['fact_id'])
        if f'F_ATTR_{sid}' in fact_ids_available:
            fids.append(f'F_ATTR_{sid}')
        if tid != 'TR_REL_SAYS' and f'F_ATTR_{oid}' in fact_ids_available:
            fids.append(f'F_ATTR_{oid}')

        frag = dict(
            fragment_id=f'FRAG_{idx}',
            rule_id=tid,
            fact_ids=fids,
            subject_id=sid,
            object_id=oid,
            predicate=rel['predicate'],
            predicate_clean=p_clean,
            predicate_category=rel.get('predicate_category', 'other_relation'),
            prep_surface=prep_surface,
            special_mode=special_mode,
            quoted_text=quoted_text,
            subject_np_indef=subj_indef,
            subject_np_def=subj_def,
            subject_number=subj_num,
            verb_phrase=verb_phrase,
            object_np_indef=obj_indef,
            object_np_def=obj_def,
            object_number=obj_num,
            text=text,
        )
        fragments.append(frag)
        applied_rules.append(dict(rule_id=tid, stage='fragment', fact_ids=fids))

    return fragments, applied_rules


def generate_caption(plan, *, grammar_fix=False, lexical_fix=False, coord_with_fix=False):
    """Generate Complete K1 output (Multi-rule Fragments + Content Aggregation)."""
    from content_aggregator import aggregate_content

    fragments, applied_rules = generate_fragments(plan, grammar_fix=grammar_fix, lexical_fix=lexical_fix)
    return aggregate_content(plan, fragments, applied_rules, coord_with_fix=coord_with_fix)


def run(args):
    args.output.mkdir(parents=True, exist_ok=True)
    stats = Counter()
    templates_used = Counter()
    with TemporaryDirectory(dir=args.output) as tmp:
        stage = Path(tmp)
        out_path = stage / 'k1_captions.jsonl'
        with args.input.open('rb') as src, out_path.open('w', encoding='utf-8') as out:
            stream = (json.loads(line) for line in src)
            if args.limit is not None:
                stream = islice(stream, args.limit)
            for plan in stream:
                rec = generate_caption(plan)
                out.write(json.dumps(rec, ensure_ascii=False, separators=(',', ':')) + '\n')
                stats['images'] += 1
                stats[f"status_{rec['generation_status']}"] += 1
                for r in rec.get('applied_rules') or []:
                    templates_used[r['rule_id']] += 1
                if rec.get('error_reason'):
                    stats[f"error_{rec['error_reason']}"] += 1
        summary = dict(
            schema_version=SCHEMA_VERSION,
            counts=dict(stats),
            rule_usage=templates_used.most_common(),
        )
        (stage / 'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
        out_path.replace(args.output / 'k1_captions.jsonl')
        (stage / 'summary.json').replace(args.output / 'summary.json')
    print(json.dumps(summary, indent=2, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--limit', type=int)
    args = parser.parse_args()
    run(args)


if __name__ == '__main__':
    main()
