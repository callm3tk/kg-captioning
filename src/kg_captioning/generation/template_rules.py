"""Declarative Template Rule Library, Pattern Matching, and Template Selection."""
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import re

from kg_captioning.selection.content_selection import classify_predicate

SCHEMA_VERSION = 'template-library/2.0'

NORMALIZED_ACTION_MAP = {
    'wear': 'wearing',
    'hold': 'holding',
    'ride': 'riding',
}

PREP_SURFACE_FIX = {
    'on side of': 'on the side of',
    'on back of': 'on the back of',
    'on front of': 'on the front of',
    'next': 'next to',
}

SPATIAL_PREPS = {
    'on', 'in', 'at', 'by', 'near', 'next to', 'behind', 'above', 'under', 'below',
    'beside', 'around', 'inside', 'inside of', 'outside', 'between', 'against',
    'along', 'alongside', 'across', 'over', 'for', 'from', 'to', 'belonging to',
    'part of', 'underneath', 'beneath', 'beyond', 'through', 'into', 'onto', 'upon',
    'on top of', 'in front of', 'off', 'toward', 'towards', 'past',
}

PASSIVE_PREPS = {
    'attached to', 'mounted on', 'painted on', 'written on', 'printed on',
    'drawn on', 'carved in', 'covered in', 'covered with', 'filled with',
    'made of', 'surrounded by', 'decorated with', 'connected to', 'tied to',
    'chained to', 'placed on', 'set on', 'stacked on', 'piled on', 'reflected in',
}

FINITE_S_VERBS = {
    'says', 'contains', 'shows', 'faces', 'supports', 'surrounds', 'follows',
    'touches', 'covers', 'connects', 'leads', 'separates', 'reflects', 'blocks',
    'includes', 'resembles', 'displays', 'carries', 'holds', 'wears', 'rides',
}


@dataclass(frozen=True)
class TemplateRule:
    template_id: str
    plan_type: str
    priority: int
    required_structure: str
    constraints: str
    template: str
    morphology_rules: str
    excluded_cases: str
    example_input: str
    example_output: str


TEMPLATE_LIBRARY = (
    TemplateRule(
        template_id='TR_ATTR_PRENOMINAL',
        plan_type='attribute',
        priority=130,
        required_structure='entity(O) with selected_attributes',
        constraints='len(selected_attributes) >= 1 and entity not quoted text target',
        template='{det_opt} {ordered_attrs} {head_noun}',
        morphology_rules='Canonical adjective order (state->size->shape->color->material); choose a/an from leading modifier.',
        excluded_cases='Attribute overlaps noun label or active predicate.',
        example_input='(table, [wooden, brown])',
        example_output='a brown wooden table',
    ),
    TemplateRule(
        template_id='TR_AGG_SHARED_PRED_COORD',
        plan_type='aggregation',
        priority=125,
        required_structure='frag1(S, P, O1) + frag2(S, P, O2) with P in {wear, hold, carrying, eating, has, with}',
        constraints='same subject_id, same predicate in safe coordination set, distinct object_ids',
        template='{Subj_NP} {verb_phrase} {Obj1_NP} and {Obj2_NP}.',
        morphology_rules='Elide repeated verb/auxiliary; keep distinct determiners for O1 and O2.',
        excluded_cases='Spatial predicates or distinct subjects.',
        example_input='(woman, wear, white shirt) + (woman, wear, blue jeans)',
        example_output='A woman is wearing a white shirt and blue jeans.',
    ),
    TemplateRule(
        template_id='TR_AGG_MULTI_SENTENCE',
        plan_type='aggregation',
        priority=105,
        required_structure='ordered fragments that cannot merge unambiguously into one clause',
        constraints='multiple independent or non-mergeable fragments',
        template='{Clause_1}. {Clause_2_with_coref}.',
        morphology_rules='First mention of object_id uses indefinite NP with attributes; subsequent mention of same object_id uses definite NP (the + label).',
        excluded_cases='Distinct object_ids sharing the same surface label keep indefinite NPs.',
        example_input='(man, riding, skateboard) + (dog, next to, man)',
        example_output='A man is riding a skateboard. A brown dog is next to the man.',
    ),
    TemplateRule(
        template_id='TR_2REL_SUBJ_MOD_ACTION',
        plan_type='two_relations',
        priority=120,
        required_structure='primary(S, P1, O1) + secondary(S, wear|hold|with|carrying, O2)',
        constraints='secondary.subject_id == primary.subject_id and secondary.predicate in {wear, hold, with, carrying}',
        template='{Subj_NP} {sec_modifier} {aux_be} {prim_verb_prep} {Obj_NP}.',
        morphology_rules='Determine S number for aux_be (is/are); convert secondary wear/hold->wearing/holding; apply a/an/zero article per NP.',
        excluded_cases='Self-loops, duplicate pair edges, or primary predicate in {wear, hold, with}.',
        example_input='(man, standing on, sidewalk) + (man, wear, red shirt)',
        example_output='A man wearing a red shirt is standing on a sidewalk.',
    ),
    TemplateRule(
        template_id='TR_2REL_SUBJ_PRIMARY_LOC',
        plan_type='two_relations',
        priority=115,
        required_structure='primary(S, wear|hold, O1) + secondary(S, spatial, O2)',
        constraints='secondary.subject_id == primary.subject_id and primary.predicate in {wear, hold} and secondary is spatial',
        template='{Subj_NP} {aux_be} {prim_ing} {Obj_NP} {sec_prep} {SecObj_NP}.',
        morphology_rules='Conjugate aux_be from S; fix surface preposition for secondary if needed.',
        excluded_cases='Secondary predicate is possessive or non-spatial verb.',
        example_input='(man, wear, hat) + (man, on, street)',
        example_output='A man is wearing a hat on a street.',
    ),
    TemplateRule(
        template_id='TR_2REL_SUBJ_COORD_ACTIONS',
        plan_type='two_relations',
        priority=113,
        required_structure='primary(S, wear|hold, O1) + secondary(S, wear|hold|carrying, O2)',
        constraints='secondary.subject_id == primary.subject_id and both are progressive/wear/hold/carrying actions',
        template='{Subj_NP} {aux_be} {prim_ing} {Obj_NP} and {sec_ing} {SecObj_NP}.',
        morphology_rules='Conjugate aux_be from S; map both predicates to -ing form.',
        excluded_cases='Duplicate predicate-object pairs.',
        example_input='(woman, wear, white shirt) + (woman, hold, pink doughnut)',
        example_output='A woman is wearing a white shirt and holding a pink doughnut.',
    ),
    TemplateRule(
        template_id='TR_2REL_OBJ_LOC_EXT',
        plan_type='two_relations',
        priority=110,
        required_structure='primary(S, P1, O1) + secondary(O1, spatial|with, O2)',
        constraints='secondary.subject_id == primary.object_id and (secondary is spatial or secondary.predicate == "with")',
        template='{Subj_NP} {prim_clause} {Obj_NP} {sec_prep} {SecObj_NP}.',
        morphology_rules='Conjugate primary clause from S; fix surface preposition for secondary if needed.',
        excluded_cases='Secondary object duplicates subject or secondary predicate is possessive has/of.',
        example_input='(plate, on, table) + (table, in, room)',
        example_output='A white plate is on a wooden table in a room.',
    ),
    TemplateRule(
        template_id='TR_REL_NORMALIZED_ACTION',
        plan_type='single_relation',
        priority=100,
        required_structure='primary(S, wear|hold|ride, O)',
        constraints='predicate in {wear, hold, ride}',
        template='{Subj_NP} {aux_be} {pred_ing} {Obj_NP}.',
        morphology_rules='Map base verb to progressive participle (wearing/holding/riding); aux_be agrees with S number.',
        excluded_cases='Empty endpoint labels or self-loop.',
        example_input='(man, wear, sunglasses)',
        example_output='A man is wearing sunglasses.',
    ),
    TemplateRule(
        template_id='TR_REL_ING_PHRASE',
        plan_type='single_relation',
        priority=95,
        required_structure='primary(S, V-ing [...], O)',
        constraints='first token of predicate ends with -ing (len > 4)',
        template='{Subj_NP} {aux_be} {predicate} {Obj_NP}.',
        morphology_rules='aux_be agrees with S number; NP determiners and attributes formatted per grammar rules.',
        excluded_cases='Empty endpoint labels.',
        example_input='(woman, sitting on, wooden bench)',
        example_output='A woman is sitting on a wooden bench.',
    ),
    TemplateRule(
        template_id='TR_REL_PASSIVE_PARTICIPLE',
        plan_type='single_relation',
        priority=90,
        required_structure='primary(S, V-ed + prep, O)',
        constraints='predicate in PASSIVE_PREPS or first token ends with -ed (len > 4)',
        template='{Subj_NP} {aux_be} {predicate} {Obj_NP}.',
        morphology_rules='aux_be agrees with S number.',
        excluded_cases='Empty endpoint labels.',
        example_input='(sign, mounted on, brick wall)',
        example_output='A sign is mounted on a brick wall.',
    ),
    TemplateRule(
        template_id='TR_REL_POSSESSIVE_HAS',
        plan_type='single_relation',
        priority=85,
        required_structure='primary(S, has, O)',
        constraints='predicate == "has"',
        template='{Subj_NP} {verb_has} {Obj_NP}.',
        morphology_rules='verb_has is "has" for singular/mass S, "have" for plural S.',
        excluded_cases='Empty endpoint labels.',
        example_input='(building, has, windows)',
        example_output='A building has windows.',
    ),
    TemplateRule(
        template_id='TR_REL_POSSESSIVE_WITH',
        plan_type='single_relation',
        priority=84,
        required_structure='primary(S, with, O)',
        constraints='predicate == "with"',
        template='There {aux_be} {subj_np} with {Obj_NP}.',
        morphology_rules='aux_be agrees with S number; lower-case initial determiner on subj_np after "There is/are".',
        excluded_cases='Empty endpoint labels.',
        example_input='(girl, with, black hair)',
        example_output='There is a girl with black hair.',
    ),
    TemplateRule(
        template_id='TR_REL_PREPOSITIONAL_FIX',
        plan_type='single_relation',
        priority=82,
        required_structure='primary(S, on side/back/front of, O)',
        constraints='predicate in PREP_SURFACE_FIX',
        template='{Subj_NP} {aux_be} {fixed_prep} {Obj_NP}.',
        morphology_rules='Insert missing definite article ("on the side of"); aux_be agrees with S.',
        excluded_cases='Empty endpoint labels.',
        example_input='(window, on side of, bus)',
        example_output='A window is on the side of a bus.',
    ),
    TemplateRule(
        template_id='TR_REL_SPATIAL_PREP',
        plan_type='single_relation',
        priority=80,
        required_structure='primary(S, spatial_prep, O)',
        constraints='predicate in SPATIAL_PREPS',
        template='{Subj_NP} {aux_be} {predicate} {Obj_NP}.',
        morphology_rules='aux_be agrees with S number.',
        excluded_cases='Empty endpoint labels.',
        example_input='(cat, under, table)',
        example_output='A cat is under a table.',
    ),
    TemplateRule(
        template_id='TR_REL_PARTITIVE_OF',
        plan_type='single_relation',
        priority=75,
        required_structure='primary(S, of, O)',
        constraints='predicate == "of"',
        template='There {aux_be} {subj_np} of {Obj_NP}.',
        morphology_rules='aux_be agrees with S number.',
        excluded_cases='Empty endpoint labels.',
        example_input='(bag, of, food)',
        example_output='There is a bag of food.',
    ),
    TemplateRule(
        template_id='TR_REL_COORD_AND',
        plan_type='single_relation',
        priority=70,
        required_structure='primary(S, and, O)',
        constraints='predicate == "and"',
        template='{Subj_NP} and {Obj_NP} are in the scene.',
        morphology_rules='Plural copula "are" for coordinated subjects.',
        excluded_cases='Empty endpoint labels.',
        example_input='(fork, and, knife)',
        example_output='A fork and a knife are in the scene.',
    ),
    TemplateRule(
        template_id='TR_REL_SAYS',
        plan_type='single_relation',
        priority=68,
        required_structure='primary(S, says, O)',
        constraints='predicate == "says"',
        template='{Subj_NP} {verb_says} "{obj_raw_text}".',
        morphology_rules='verb_says is "says" for singular S, "say" for plural S; quote text label directly without article.',
        excluded_cases='Empty endpoint labels.',
        example_input='(sign, says, stop)',
        example_output='A sign says "stop".',
    ),
    TemplateRule(
        template_id='TR_REL_FINITE_S_VERB',
        plan_type='single_relation',
        priority=65,
        required_structure='primary(S, 3sg_verb, O)',
        constraints='predicate in FINITE_S_VERBS or single-word -s verb not ending in ss/us/is',
        template='{Subj_NP} {inflected_verb} {Obj_NP}.',
        morphology_rules='Keep -s form for singular/mass S; de-inflect to base form for plural S.',
        excluded_cases='Empty endpoint labels.',
        example_input='(man, takes, pictures)',
        example_output='A man takes pictures.',
    ),
    TemplateRule(
        template_id='TR_REL_FALLBACK',
        plan_type='single_relation',
        priority=10,
        required_structure='primary(S, any_unseen_predicate, O)',
        constraints='Any single relation not matched by higher-priority templates',
        template='{Subj_NP} {aux_be} {predicate} {Obj_NP}.',
        morphology_rules='aux_be agrees with S number; preserves predicate text directly from KG.',
        excluded_cases='Empty predicate or empty endpoint labels.',
        example_input='(person, adjacent to, fence)',
        example_output='A person is adjacent to a fence.',
    ),
    TemplateRule(
        template_id='TR_EXIST_PAIR',
        plan_type='no_edge_existential',
        priority=50,
        required_structure='no_edges + 2 distinct entities',
        constraints='len(entities) >= 2 and primary_relation is None',
        template='There {aux_be} {ent1_np} and {ent2_np}.',
        morphology_rules='aux_be agrees with first noun phrase (English existential agreement).',
        excluded_cases='Fewer than 2 entities.',
        example_input='[red car, tree]',
        example_output='There is a red car and a tree.',
    ),
    TemplateRule(
        template_id='TR_EXIST_SINGLE',
        plan_type='no_edge_existential',
        priority=40,
        required_structure='no_edges + 1 entity',
        constraints='len(entities) == 1 and primary_relation is None',
        template='There {aux_be} {ent1_np}.',
        morphology_rules='aux_be agrees with entity number.',
        excluded_cases='Empty entity list.',
        example_input='[blue sky]',
        example_output='There is the blue sky.',
    ),
)

TEMPLATE_BY_ID = {rule.template_id: rule for rule in TEMPLATE_LIBRARY}


def match_single_relation_template(predicate):
    """Pattern matching for a single predicate string."""
    p = re.sub(r'^(?:is|are)\s+', '', predicate.strip().lower())
    p = re.sub(r'\s+(?:a|an)$', '', p)
    if p in NORMALIZED_ACTION_MAP:
        return 'TR_REL_NORMALIZED_ACTION'
    first = p.split()[0] if p else ''
    if first.endswith('ing') and len(first) > 4:
        return 'TR_REL_ING_PHRASE'
    if p in PASSIVE_PREPS or (first.endswith('ed') and len(first) > 4):
        return 'TR_REL_PASSIVE_PARTICIPLE'
    if p == 'has':
        return 'TR_REL_POSSESSIVE_HAS'
    if p == 'with':
        return 'TR_REL_POSSESSIVE_WITH'
    if p in PREP_SURFACE_FIX:
        return 'TR_REL_PREPOSITIONAL_FIX'
    if p in SPATIAL_PREPS:
        return 'TR_REL_SPATIAL_PREP'
    if p == 'of':
        return 'TR_REL_PARTITIVE_OF'
    if p == 'and':
        return 'TR_REL_COORD_AND'
    if p == 'says':
        return 'TR_REL_SAYS'
    if p in FINITE_S_VERBS or (
        len(p.split()) == 1 and p.endswith('s') and len(p) > 3 and not p.endswith(('ss', 'us', 'is'))
    ):
        return 'TR_REL_FINITE_S_VERB'
    return 'TR_REL_FALLBACK'


def select_template(plan):
    """Select the highest-priority eligible template rule for a Content Plan."""
    plan_type = plan.get('plan_type')
    if plan.get('status') != 'ok' or plan_type == 'empty':
        return None
    if plan_type == 'two_relations':
        prim = plan['primary_relation']
        sec = plan['secondary_relation']
        mode = sec.get('selection_reason')
        if mode in ('subject_modifier_before_primary', 'subject_primary_mod_before_sec_action'):
            return TEMPLATE_BY_ID['TR_2REL_SUBJ_MOD_ACTION']
        if mode == 'subject_primary_with_location' and prim['predicate'] in NORMALIZED_ACTION_MAP:
            return TEMPLATE_BY_ID['TR_2REL_SUBJ_PRIMARY_LOC']
        if mode == 'subject_coord_actions' and prim['predicate'] in NORMALIZED_ACTION_MAP:
            return TEMPLATE_BY_ID['TR_2REL_SUBJ_COORD_ACTIONS']
        if mode == 'object_location_extension':
            _, s_cat = (sec['predicate'], classify_predicate(sec['predicate'])[0])
            if s_cat in ('specific_spatial', 'general_spatial'):
                return TEMPLATE_BY_ID['TR_2REL_OBJ_LOC_EXT']
        # Fallback cleanly to single relation if two-relation merge constraint does not hold.
        return TEMPLATE_BY_ID[match_single_relation_template(prim['predicate'])]

    if plan_type == 'single_relation':
        prim = plan['primary_relation']
        return TEMPLATE_BY_ID[match_single_relation_template(prim['predicate'])]

    if plan_type == 'no_edge_existential':
        n_ent = len(plan.get('entities') or {})
        if n_ent >= 2:
            return TEMPLATE_BY_ID['TR_EXIST_PAIR']
        if n_ent == 1:
            return TEMPLATE_BY_ID['TR_EXIST_SINGLE']
    return None


def export_library(path):
    """Write the declarative Template Rule Library to JSON for documentation & inspection."""
    payload = dict(
        schema_version=SCHEMA_VERSION,
        rule_count=len(TEMPLATE_LIBRARY),
        rules=[asdict(r) for r in TEMPLATE_LIBRARY],
    )
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(payload, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
