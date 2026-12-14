"""Deterministic multi-fact Content Selection and Content Planning from Ranked KG."""
import argparse
from collections import Counter
from itertools import islice
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from kg_ranking import SCENE_STUFF_LABELS, SURFACE_FURNITURE_LABELS

SCHEMA_VERSION = 'selected-facts/2.0'

PLACEHOLDER_LABELS = {'there', 'here', 'it', 'this', 'that', 'something', 'thing', 'things', 'object', 'a', 'an', 'the'}
META_SCENE_LABELS = {'photo', 'picture', 'image', 'scene', 'background', 'foreground', 'view', 'shot', 'frame'}

NOISE_ATTRIBUTES = {
    'here', 'there', 'on', 'in', 'at', 'of', 'to', 'for', 'with', 'by', 'from',
    'part', 'back', 'front', 'side', 'top', 'bottom', 'one', 'two', 'three',
    'pictured', 'shown', 'visible', 'present', 'background', 'foreground',
    'his', 'her', 'their', 'its', 'my', 'our', 'your', 'this', 'that', 'these', 'those',
    'a', 'an', 'the', 'some', 'many', 'several', 'existing', 'same', 'other', 'another', 'such',
}

COLOR_ATTRS = {
    'white', 'black', 'blue', 'green', 'red', 'brown', 'yellow', 'gray', 'grey',
    'silver', 'orange', 'pink', 'tan', 'purple', 'gold', 'beige', 'blonde',
    'light brown', 'light blue', 'dark blue', 'dark green', 'dark brown',
    'cream', 'maroon', 'navy', 'teal', 'turquoise', 'violet', 'golden', 'blond',
    'burgundy', 'crimson', 'lavender', 'peach', 'magenta', 'aqua', 'emerald',
    'khaki', 'ivory', 'charcoal', 'chestnut', 'copper', 'bronze', 'rust', 'off white',
}
SIZE_ATTRS = {'small', 'large', 'tall', 'long', 'big', 'short', 'little', 'tiny', 'huge', 'thick', 'thin', 'wide', 'narrow', 'giant'}
MATERIAL_ATTRS = {'wooden', 'wood', 'metal', 'glass', 'plastic', 'brick', 'stone', 'concrete', 'cement', 'leather', 'paper', 'cloth', 'fabric', 'ceramic', 'steel', 'iron', 'rubber', 'marble', 'wool', 'cotton', 'denim'}
SHAPE_ATTRS = {'round', 'square', 'rectangular', 'circular', 'curved', 'oval', 'flat', 'pointed'}
AGE_STATE_ATTRS = {'young', 'old', 'new', 'ancient', 'modern', 'fresh', 'cooked', 'sliced', 'dry', 'wet', 'dirty', 'clean', 'empty', 'full', 'open', 'closed', 'bright', 'dark', 'clear', 'cloudy', 'calm', 'shiny', 'bare', 'stuffed', 'tiled', 'paved', 'painted', 'framed', 'lit', 'decorative', 'striped', 'plaid', 'colorful', 'leafy', 'grassy'}
PARTICIPLE_STATE_ATTRS = {
    'standing', 'sitting', 'walking', 'parked', 'hanging', 'flying', 'smiling',
    'playing', 'looking', 'eating', 'watching', 'wearing', 'holding', 'riding',
    'lying', 'laying', 'running', 'jumping', 'sleeping', 'leaning', 'carrying',
}

CHILD_AGE_NOUNS = {'boy', 'girl', 'child', 'kid', 'baby', 'toddler', 'infant', 'puppy', 'kitten', 'calf', 'cub'}
HUMAN_NOUNS = CHILD_AGE_NOUNS | {'man', 'woman', 'person', 'people', 'guy', 'lady', 'player', 'rider', 'skier', 'skater', 'batter', 'surfer', 'motorcyclist', 'men', 'women', 'children'}
HUMAN_BODY_PART_ATTR_NOISE = {'hand', 'head', 'arm', 'leg', 'foot', 'feet', 'eye', 'eyes', 'nose', 'ear', 'ears', 'mouth', 'face', 'finger', 'fingers', 'toe', 'toes'}
YOUNG_DIMINUTIVES = {'young', 'little', 'small'}
PREDICATE_STEM_SYNONYMS = {
    'wear': 'wearing',
    'hold': 'holding',
    'ride': 'riding',
}

ATTR_GROUP_ORDER = {'state': 0, 'size': 1, 'shape': 2, 'color': 3, 'material': 4, 'other': 5}

ATTR_CANON = {
    'grey': 'gray',
    'woods': 'wooden',
    'wood': 'wooden',
    'cream colour': 'cream',
    'cream color': 'cream',
    'blond': 'blonde',
    'coloured': 'colored',
}

# Baseline predicate sets (preserved for E0/E1/E3 reproducibility).
ACTION_VERBS = {
    'wear', 'hold', 'ride', 'carrying', 'eating', 'watching', 'playing', 'crossing',
    'looking at', 'walking on', 'sitting on', 'sitting in', 'sitting at',
    'standing on', 'standing in', 'standing by', 'standing near', 'standing next to',
    'laying on', 'lying on', 'driving on', 'flying in', 'flying over',
    'hanging on', 'hanging from', 'leaning on', 'leaning against', 'running on',
    'jumping over', 'parked on', 'parked in', 'parked alongside', 'parked beside',
    'growing on', 'growing in', 'floating on', 'sleeping on', 'talking on',
    'covering', 'reading', 'drinking', 'hitting', 'kicking', 'catching', 'throwing',
    'chasing', 'pulling', 'pushing', 'hugging', 'petting', 'feeding', 'climbing',
    'says',
}

# Salience-tiered predicate groups (used by E2 / E4 / K1_final).
POSTURE_VERBS = {
    'sitting on', 'sitting in', 'sitting at', 'standing on', 'standing in',
    'standing by', 'standing near', 'standing next to', 'laying on', 'lying on',
    'leaning on', 'leaning against', 'parked on', 'parked in', 'parked alongside',
    'parked beside', 'hanging on', 'hanging from', 'sleeping on', 'floating on',
    'growing on', 'growing in', 'resting on',
}
APPAREL_VERBS = {'wear', 'wearing', 'dressed in'}
INTERACTION_ACTION_VERBS = {
    'eating', 'drinking', 'feeding', 'ride', 'riding', 'playing',
    'kicking', 'catching', 'throwing', 'hitting', 'pulling', 'pushing',
    'chasing', 'climbing', 'jumping over', 'crossing', 'cutting', 'cooking',
    'painting', 'writing', 'writing with', 'reading', 'typing', 'talking on',
    'talking to', 'looking at', 'watching', 'photographing', 'petting',
    'hugging', 'kissing', 'walking on', 'walking', 'running on', 'running',
    'swimming', 'flying in', 'flying over', 'driving on', 'steering',
    'surfing', 'skiing', 'skateboarding', 'skating', 'carrying',
    'performing', 'keeping', 'opening', 'closing', 'covering',
}
MANNER_ACTION_VERBS = {'chewing', 'nudging', 'touching', 'licking', 'biting', 'sniffing', 'swinging', 'brushing', 'washing'}
SPECIFIC_SPATIAL = {
    'on top of', 'in front of', 'next to', 'behind', 'above', 'under', 'below',
    'beside', 'near', 'around', 'inside', 'inside of', 'outside', 'between',
    'against', 'along', 'alongside', 'across', 'over', 'attached to', 'mounted on',
    'painted on', 'covered in', 'covered with', 'made of', 'part of',
    'on side of', 'on back of', 'on front of', 'belonging to',
}
GENERAL_SPATIAL = {'on', 'in', 'at', 'by', 'underneath', 'beneath', 'beyond', 'through', 'into', 'onto', 'upon', 'from', 'to'}
POSSESSIVE_REL = {'has', 'with'}
LOW_PRIORITY_REL = {'of', 'for', 'and'}


def classify_predicate(predicate):
    """Baseline predicate classification (E0/E1/E3)."""
    p = re.sub(r'^(?:is|are)\s+', '', predicate.strip().lower())
    p = re.sub(r'\s+(?:a|an)$', '', p)
    if p in ACTION_VERBS:
        return 'action', 5.0
    if p in SPECIFIC_SPATIAL:
        return 'specific_spatial', 4.0
    if p in GENERAL_SPATIAL or p == 'next':
        return 'general_spatial', 3.0
    if p in POSSESSIVE_REL:
        return 'possessive', 1.8
    if p in LOW_PRIORITY_REL:
        return 'low_priority', 0.8
    tokens = p.split()
    first = tokens[0] if tokens else ''
    last = tokens[-1] if tokens else ''
    if first.endswith('ing') and len(first) > 4:
        return 'action_ing', 4.5
    if first.endswith('ed') and len(first) > 4:
        return 'passive_participle', 3.6
    if len(tokens) == 1 and first.endswith('s') and len(first) > 3 and not first.endswith(('ss', 'us', 'is')):
        return 'action_finite', 4.2
    if last in ('on', 'in', 'at', 'to', 'of', 'by', 'for', 'with', 'from', 'over', 'under', 'near', 'into', 'onto', 'against'):
        return 'other_relation', 2.5
    return 'other_relation', -2.0


def classify_predicate_salience(predicate):
    """Semantic-importance predicate tiering (E2/E4): dynamic actions > posture > apparel > spatial."""
    p = re.sub(r'^(?:is|are)\s+', '', predicate.strip().lower())
    p = re.sub(r'\s+(?:a|an)$', '', p)
    if p in INTERACTION_ACTION_VERBS:
        return 'dynamic_action', 6.9
    if p in MANNER_ACTION_VERBS:
        return 'dynamic_action', 6.5
    if p in ('hold', 'holding'):
        return 'dynamic_action', 6.0
    if p in POSTURE_VERBS:
        return 'posture_action', 4.4
    if p in APPAREL_VERBS:
        return 'apparel_state', 3.6
    if p == 'says':
        return 'verbal_says', 4.4
    if p in SPECIFIC_SPATIAL:
        return 'specific_spatial', 3.5
    if p in GENERAL_SPATIAL or p == 'next':
        return 'general_spatial', 2.2
    if p in POSSESSIVE_REL:
        return 'possessive', 1.5
    if p in LOW_PRIORITY_REL:
        return 'low_priority', 0.6
    tokens = p.split()
    first = tokens[0] if tokens else ''
    last = tokens[-1] if tokens else ''
    if first.endswith('ing') and len(first) > 4:
        if any(p.startswith(st) for st in ('sitting', 'standing', 'lying', 'laying', 'leaning', 'hanging', 'parked', 'resting', 'sleeping', 'floating', 'growing', 'wearing')):
            return 'posture_action', 4.4
        return 'dynamic_action', 6.2
    if first.endswith('ed') and len(first) > 4:
        return 'passive_participle', 3.5
    if len(tokens) == 1 and first.endswith('s') and len(first) > 3 and not first.endswith(('ss', 'us', 'is')):
        return 'action_finite', 4.5
    if last in ('on', 'in', 'at', 'to', 'of', 'by', 'for', 'with', 'from', 'over', 'under', 'near', 'into', 'onto', 'against'):
        return 'other_relation', 2.4
    return 'other_relation', -2.0


def _attr_group(attr):
    if attr in SIZE_ATTRS:
        return 'size'
    if attr in SHAPE_ATTRS:
        return 'shape'
    if attr in COLOR_ATTRS:
        return 'color'
    if attr in MATERIAL_ATTRS:
        return 'material'
    if attr in AGE_STATE_ATTRS or attr in PARTICIPLE_STATE_ATTRS:
        return 'state'
    return 'other'


def select_attributes(label, raw_attributes, blocked_words=(), max_attrs=2, age_diminutive_filter=False):
    """Select up to max_attrs clean, non-redundant, non-contradictory modifiers."""
    lbl_lower = label.lower().strip()
    lbl_tokens = set(re.findall(r'[a-z]+', lbl_lower))
    blocked = set()
    for w in blocked_words or ():
        if w:
            wl = w.lower().strip()
            blocked.add(wl)
            if wl in PREDICATE_STEM_SYNONYMS:
                blocked.add(PREDICATE_STEM_SYNONYMS[wl])

    selected = []
    seen_groups = set()
    seen_norms = set()
    dropped = []
    is_child_noun = bool(lbl_tokens & CHILD_AGE_NOUNS)
    is_human_noun = bool(lbl_tokens & HUMAN_NOUNS)

    for raw in raw_attributes or []:
        attr = ' '.join(str(raw).lower().split())
        if not attr:
            continue
        canon = ATTR_CANON.get(attr, attr)
        if attr in NOISE_ATTRIBUTES or canon in NOISE_ATTRIBUTES:
            dropped.append({'attr': raw, 'reason': 'noise_attribute'})
            continue
        if any(ch in attr for ch in ('"', "'", ':', '/', '\\', ';')):
            dropped.append({'attr': raw, 'reason': 'punctuation_or_quote'})
            continue
        if len(attr.split()) > 2:
            dropped.append({'attr': raw, 'reason': 'multiword_phrase'})
            continue
        attr_tokens = set(re.findall(r'[a-z]+', attr))
        if not attr_tokens or attr in lbl_lower or attr_tokens <= lbl_tokens:
            dropped.append({'attr': raw, 'reason': 'overlaps_label'})
            continue
        if attr in blocked or (attr in PARTICIPLE_STATE_ATTRS and any(attr in b for b in blocked)):
            dropped.append({'attr': raw, 'reason': 'overlaps_predicate'})
            continue
        if age_diminutive_filter and is_human_noun and (attr_tokens <= HUMAN_NOUNS or attr_tokens <= HUMAN_BODY_PART_ATTR_NOISE):
            dropped.append({'attr': raw, 'reason': 'semantic_overlap:human_label_or_part'})
            continue
        if canon in seen_norms:
            dropped.append({'attr': raw, 'reason': 'duplicate_canonical'})
            continue
        grp = _attr_group(canon)
        if grp != 'other' and grp in seen_groups:
            dropped.append({'attr': raw, 'reason': f'conflict_or_duplicate_group:{grp}'})
            continue
        if age_diminutive_filter and is_child_noun and canon in YOUNG_DIMINUTIVES:
            if any(a in YOUNG_DIMINUTIVES for _, a in selected):
                dropped.append({'attr': raw, 'reason': 'semantic_overlap:age_diminutive'})
                continue
        seen_norms.add(canon)
        if grp != 'other':
            seen_groups.add(grp)
        selected.append((ATTR_GROUP_ORDER[grp], attr))

    selected.sort(key=lambda item: item[0])
    chosen = [attr for _, attr in selected[:max_attrs]]
    for _, attr in selected[max_attrs:]:
        dropped.append({'attr': attr, 'reason': 'max_attrs_limit'})
    return chosen, dropped


def _clean_usable_label(label):
    if not isinstance(label, str):
        return False
    text = ' '.join(label.lower().split())
    if not text or text in PLACEHOLDER_LABELS:
        return False
    return bool(re.search(r'[a-z0-9]', text))


def _is_background_label(lbl):
    return lbl in META_SCENE_LABELS or lbl in SCENE_STUFF_LABELS


def _edge_score(edge, rank_pos, obj_map, primary_id, selection_mode='baseline'):
    s_id, p, o_id = edge['subject_id'], edge['predicate'], edge['object_id']
    if s_id == o_id:
        return -1e9, 'self_loop', 0.0
    s_lbl = obj_map[s_id]['label'].lower().strip()
    o_lbl = obj_map[o_id]['label'].lower().strip()
    if not (_clean_usable_label(s_lbl) and _clean_usable_label(o_lbl)):
        return -1e9, 'unusable_endpoint_label', 0.0

    if selection_mode == 'salience':
        cat, base_score = classify_predicate_salience(p)
        score = base_score
        if s_id == primary_id:
            score += 1.5
        elif o_id == primary_id:
            score += 0.0 if _is_background_label(o_lbl) else 0.7

        n_objs = max(1, len(rank_pos))
        s_norm = 1.0 - (rank_pos[s_id] / n_objs)
        o_norm = 1.0 - (rank_pos[o_id] / n_objs)
        score += 1.2 * s_norm + 0.8 * o_norm

        if not _is_background_label(s_lbl) and not _is_background_label(o_lbl):
            score += 0.5
        if _is_background_label(o_lbl) and cat == 'general_spatial':
            score -= 1.0
        if s_lbl in META_SCENE_LABELS or o_lbl in META_SCENE_LABELS:
            score -= 4.0
        if s_lbl == o_lbl:
            score -= 1.5
        return score, cat, base_score

    cat, base_score = classify_predicate(p)
    score = base_score
    if s_id == primary_id:
        score += 3.0
    elif o_id == primary_id:
        score += 2.4

    n_objs = max(1, len(rank_pos))
    s_norm = 1.0 - (rank_pos[s_id] / n_objs)
    o_norm = 1.0 - (rank_pos[o_id] / n_objs)
    score += 1.5 * s_norm + 1.0 * o_norm

    if s_lbl in META_SCENE_LABELS or o_lbl in META_SCENE_LABELS:
        score -= 4.0
    if s_lbl == o_lbl:
        score -= 1.5
    return score, cat, base_score


def _is_duplicate_edge(cand, chosen):
    a1, p1, b1 = cand['subject_id'], cand['predicate'], cand['object_id']
    a2, p2, b2 = chosen['subject_id'], chosen['predicate'], chosen['object_id']
    if (a1, p1, b1) == (a2, p2, b2):
        return True, 'exact_duplicate'
    if {a1, b1} == {a2, b2}:
        return True, 'same_entity_pair'
    return False, None


def _can_pair_secondary(primary, secondary):
    p_cat, _ = classify_predicate(primary['predicate'])
    s_cat, _ = classify_predicate(secondary['predicate'])
    p_nodes = (primary['subject_id'], primary['object_id'])
    p_pred = primary['predicate'].strip().lower()
    s_pred = secondary['predicate'].strip().lower()
    if primary['subject_id'] == secondary['subject_id'] and p_cat in ('action', 'action_ing', 'specific_spatial', 'general_spatial'):
        if s_pred in ('wear', 'hold', 'with', 'carrying') and p_pred not in ('wear', 'hold', 'with', 'carrying'):
            return True, 'subject_modifier_before_primary'
        if p_pred in ('wear', 'hold') and s_cat in ('specific_spatial', 'general_spatial'):
            return True, 'subject_primary_with_location'
        if p_pred in ('wear', 'hold', 'with') and s_pred.split()[0].endswith('ing') and s_pred not in ('wearing', 'holding', 'carrying'):
            return True, 'subject_primary_mod_before_sec_action'
        if p_pred in ('wear', 'hold') and s_pred in ('wear', 'hold', 'carrying') and s_pred != p_pred:
            return True, 'subject_coord_actions'
    if primary['object_id'] == secondary['subject_id'] and s_cat in ('specific_spatial', 'general_spatial'):
        prox_group = {'near', 'next to', 'beside', 'by'}
        if s_pred == p_pred or (s_pred in prox_group and p_pred in prox_group):
            return False, None
        if secondary['object_id'] not in p_nodes and s_pred not in ('has', 'of'):
            return True, 'object_location_extension'
    return False, None


def select_content(
    ranked_graph,
    max_relations=3,
    *,
    selection_mode='salience',
    age_diminutive_filter=False,
):
    """Select ranked objects, multiple non-duplicate relations, and clean attributes with fact IDs."""
    image_id = ranked_graph['image_id']
    ranking = ranked_graph.get('ranking') or []
    objects = ranked_graph.get('objects') or []
    relationships = ranked_graph.get('relationships') or []
    base = dict(
        schema_version=SCHEMA_VERSION,
        image_id=image_id,
        ranking_method=ranked_graph.get('method'),
        ranking_config_hash=ranked_graph.get('config_hash'),
        selection_mode=selection_mode,
    )

    if not objects or not ranking:
        return dict(
            base,
            status='no_usable_content',
            error_reason='empty_graph',
            plan_type='empty',
            primary_object_id=None,
            primary_object_reason='empty_graph',
            entities={},
            selected_relations=[],
            primary_relation=None,
            secondary_relation=None,
            facts=[],
            fact_provenance={},
            clause_order=[],
            dropped_duplicates=[],
        )

    obj_map = {o['object_id']: o for o in objects}
    rank_pos = {r['object_id']: idx for idx, r in enumerate(ranking)}
    rank_info = {r['object_id']: r for r in ranking}

    usable_rows = [r for r in ranking if _clean_usable_label(obj_map[r['object_id']]['label'])]
    if not usable_rows:
        return dict(
            base,
            status='no_usable_content',
            error_reason='no_usable_objects',
            plan_type='empty',
            primary_object_id=None,
            primary_object_reason='all_labels_placeholder_or_empty',
            entities={},
            selected_relations=[],
            primary_relation=None,
            secondary_relation=None,
            facts=[],
            fact_provenance={},
            clause_order=[],
            dropped_duplicates=[],
        )

    concrete_rows = [
        r for r in usable_rows
        if obj_map[r['object_id']]['label'].lower().strip() not in META_SCENE_LABELS
    ]
    if selection_mode == 'salience':
        fg_rows = [
            r for r in concrete_rows
            if obj_map[r['object_id']]['label'].lower().strip() not in SCENE_STUFF_LABELS
            and obj_map[r['object_id']]['label'].lower().strip() not in SURFACE_FURNITURE_LABELS
        ]
        # Prefer a connected foreground object; fall back cleanly on landscape-only images.
        connected_fg = [r for r in fg_rows if r['features']['distinct_neighbors'] > 0]
        if connected_fg:
            primary_row = connected_fg[0]
            primary_reason = 'top_ranked_foreground_connected'
        elif fg_rows:
            primary_row = fg_rows[0]
            primary_reason = 'top_ranked_foreground'
        elif concrete_rows:
            primary_row = concrete_rows[0]
            primary_reason = 'top_ranked_scene_landscape_fallback'
        else:
            primary_row = usable_rows[0]
            primary_reason = 'top_ranked_meta_fallback'
    else:
        primary_row = concrete_rows[0] if concrete_rows else usable_rows[0]
        primary_reason = 'top_ranked_concrete' if concrete_rows and primary_row == usable_rows[0] else (
            'top_ranked_skipping_meta_label' if concrete_rows else 'top_ranked_meta_fallback'
        )
    primary_id = primary_row['object_id']

    scored_edges = []
    for edge in relationships:
        sc, cat, base_sc = _edge_score(edge, rank_pos, obj_map, primary_id, selection_mode=selection_mode)
        if sc > -1e8:
            scored_edges.append((sc, cat, base_sc, edge))

    scored_edges.sort(
        key=lambda item: (
            -item[0],
            rank_pos[item[3]['subject_id']],
            rank_pos[item[3]['object_id']],
            item[3]['predicate'],
            item[3]['subject_id'],
            item[3]['object_id'],
        )
    )

    dropped_duplicates = []
    selected_relations = []
    chosen_edges = []
    chosen_entity_ids = []
    says_quoted_targets = set()

    def _surface_sig(edge):
        sid, oid = edge['subject_id'], edge['object_id']
        p_clean = re.sub(r'\s+(?:a|an)$', '', re.sub(r'^(?:is|are)\s+', '', edge['predicate'].strip().lower()))
        s_lbl = obj_map[sid]['label'].lower().strip()
        o_lbl = obj_map[oid]['label'].lower().strip()
        s_attrs, _ = select_attributes(s_lbl, obj_map[sid].get('attributes', []), blocked_words=[edge['predicate']], age_diminutive_filter=age_diminutive_filter)
        o_attrs, _ = select_attributes(o_lbl, obj_map[oid].get('attributes', []), blocked_words=[edge['predicate']], age_diminutive_filter=age_diminutive_filter)
        return (' '.join([*s_attrs, s_lbl]), p_clean, ' '.join([*o_attrs, o_lbl]))

    if scored_edges:
        best_score, best_cat, _, best_edge = scored_edges[0]
        if primary_id not in (best_edge['subject_id'], best_edge['object_id']):
            if selection_mode == 'salience' and not _is_background_label(obj_map[best_edge['subject_id']]['label'].lower().strip()):
                primary_id = best_edge['subject_id']
            else:
                primary_id = (
                    best_edge['subject_id']
                    if rank_pos[best_edge['subject_id']] <= rank_pos[best_edge['object_id']]
                    else best_edge['object_id']
                )
            primary_reason = 'promoted_top_connected_entity'

        rel_reason = (
            'top_ranked_as_subject' if best_edge['subject_id'] == primary_id
            else 'top_ranked_as_object_direction_preserved'
        )
        chosen_edges.append(best_edge)
        selected_relations.append(dict(
            fact_id='F_REL_1',
            role='primary',
            subject_id=best_edge['subject_id'],
            predicate=best_edge['predicate'],
            object_id=best_edge['object_id'],
            predicate_category=best_cat,
            score=round(best_score, 6),
            sources=best_edge.get('sources', []),
            selection_reason=rel_reason,
        ))
        if best_edge['predicate'].strip().lower() == 'says':
            says_quoted_targets.add(best_edge['object_id'])
        for eid in (best_edge['subject_id'], best_edge['object_id']):
            if eid not in chosen_entity_ids:
                chosen_entity_ids.append(eid)

        seen_surface_triples = {_surface_sig(best_edge)}
        remaining = list(scored_edges[1:])

        # Suppress duplicates first cleanly; in salience mode re-rank remaining edges iteratively for diversity.
        valid_pool = []
        for sc, cat, base_sc, cand in remaining:
            is_dup, dup_reason = _is_duplicate_edge(cand, best_edge)
            cand_surface = _surface_sig(cand)
            if not is_dup and cand_surface in seen_surface_triples:
                is_dup = True
                dup_reason = 'duplicate_surface_triple'
            if is_dup:
                dropped_duplicates.append(dict(
                    subject_id=cand['subject_id'],
                    predicate=cand['predicate'],
                    object_id=cand['object_id'],
                    reason=dup_reason,
                ))
                continue
            cand_lbls = (obj_map[cand['subject_id']]['label'].lower().strip(), obj_map[cand['object_id']]['label'].lower().strip())
            if any(lbl in META_SCENE_LABELS for lbl in cand_lbls):
                continue
            if base_sc < 1.5 or cat == 'low_priority':
                continue
            valid_pool.append((sc, cat, base_sc, cand, cand_surface))

        while valid_pool and len(selected_relations) < max_relations:
            if selection_mode == 'salience':
                # Diversity-aware iterative scoring over remaining candidates.
                chosen_bg_targets = {
                    e['object_id'] for e in chosen_edges
                    if _is_background_label(obj_map[e['object_id']]['label'].lower().strip())
                }
                chosen_apparel_count = sum(
                    1 for r in selected_relations if r['predicate_category'] == 'apparel_state'
                )
                chosen_dyn_subjects = {
                    r['subject_id'] for r in selected_relations if r['predicate_category'] == 'dynamic_action'
                }

                def _adj_score(item):
                    sc, cat, _, cand, _ = item
                    adj = sc
                    connected = cand['subject_id'] in chosen_entity_ids or cand['object_id'] in chosen_entity_ids
                    top_ranked = rank_pos[cand['subject_id']] < 5 or rank_pos[cand['object_id']] < 5
                    if not (connected or top_ranked) and cat != 'dynamic_action':
                        adj -= 3.0
                    if cand['object_id'] in chosen_bg_targets:
                        adj -= 1.8
                    if cat == 'apparel_state':
                        ok_mod, mod_mode = _can_pair_secondary(best_edge, cand)
                        if chosen_apparel_count >= 1:
                            adj -= 1.4
                        elif not (ok_mod and mod_mode == 'subject_modifier_before_primary'):
                            adj -= 0.5
                    if cat == 'dynamic_action' and cand['subject_id'] not in chosen_dyn_subjects:
                        adj += 0.9
                    return (
                        -adj,
                        rank_pos[cand['subject_id']],
                        rank_pos[cand['object_id']],
                        cand['predicate'],
                        cand['subject_id'],
                        cand['object_id'],
                    )

                valid_pool.sort(key=_adj_score)
                sc, cat, base_sc, cand, cand_surface = valid_pool.pop(0)
                connected = cand['subject_id'] in chosen_entity_ids or cand['object_id'] in chosen_entity_ids
                top_ranked = rank_pos[cand['subject_id']] < 5 or rank_pos[cand['object_id']] < 5
                if not (connected or top_ranked) and cat != 'dynamic_action':
                    continue
            else:
                sc, cat, base_sc, cand, cand_surface = valid_pool.pop(0)
                connected = cand['subject_id'] in chosen_entity_ids or cand['object_id'] in chosen_entity_ids
                top_ranked = rank_pos[cand['subject_id']] < 5 or rank_pos[cand['object_id']] < 5
                if not (connected or top_ranked):
                    continue

            # Check duplicates against already chosen edges (2nd/3rd).
            dup_later = False
            for existing in chosen_edges:
                is_dup, dup_reason = _is_duplicate_edge(cand, existing)
                if is_dup:
                    dropped_duplicates.append(dict(
                        subject_id=cand['subject_id'],
                        predicate=cand['predicate'],
                        object_id=cand['object_id'],
                        reason=dup_reason,
                    ))
                    dup_later = True
                    break
            if not dup_later and cand_surface in seen_surface_triples:
                dropped_duplicates.append(dict(
                    subject_id=cand['subject_id'],
                    predicate=cand['predicate'],
                    object_id=cand['object_id'],
                    reason='duplicate_surface_triple',
                ))
                dup_later = True
            if dup_later:
                continue

            ok_merge, merge_mode = _can_pair_secondary(best_edge, cand)
            sel_reason = merge_mode if ok_merge else (
                'connected_entity_expansion' if connected else (
                    'salient_dynamic_action' if cat == 'dynamic_action' else 'top_ranked_secondary_event'
                )
            )
            idx = len(selected_relations) + 1
            chosen_edges.append(cand)
            seen_surface_triples.add(cand_surface)
            selected_relations.append(dict(
                fact_id=f'F_REL_{idx}',
                role='secondary' if idx == 2 else f'supplemental_{idx}',
                subject_id=cand['subject_id'],
                predicate=cand['predicate'],
                object_id=cand['object_id'],
                predicate_category=cat,
                score=round(sc, 6),
                sources=cand.get('sources', []),
                selection_reason=sel_reason,
            ))
            if cand['predicate'].strip().lower() == 'says':
                says_quoted_targets.add(cand['object_id'])
            for eid in (cand['subject_id'], cand['object_id']):
                if eid not in chosen_entity_ids:
                    chosen_entity_ids.append(eid)

        # Keep primary_object_id consistent with the top chosen relation's subject if primary_id wasn't used.
        if primary_id not in chosen_entity_ids and selected_relations:
            primary_id = selected_relations[0]['subject_id']
            primary_reason = 'aligned_with_primary_relation_subject'

        plan_type = 'multi_relation' if len(selected_relations) >= 2 else 'single_relation'
        clause_order = [r['fact_id'] for r in selected_relations]
    else:
        chosen_entity_ids = [primary_id]
        pool = concrete_rows if concrete_rows else usable_rows
        primary_lbl = obj_map[primary_id]['label'].lower().strip()
        for row in pool:
            oid = row['object_id']
            if oid == primary_id:
                continue
            if obj_map[oid]['label'].lower().strip() != primary_lbl:
                chosen_entity_ids.append(oid)
                break
        plan_type = 'no_edge_existential'
        clause_order = [f'F_ENT_{eid}' for eid in chosen_entity_ids]

    entities = {}
    facts = []
    fact_provenance = {}

    for rel in selected_relations:
        fid = rel['fact_id']
        s_aliases = obj_map[rel['subject_id']].get('alias_object_ids') or []
        o_aliases = obj_map[rel['object_id']].get('alias_object_ids') or []
        facts.append(dict(
            fact_id=fid,
            fact_type='relation',
            subject_id=rel['subject_id'],
            predicate=rel['predicate'],
            object_id=rel['object_id'],
            predicate_category=rel['predicate_category'],
            role=rel['role'],
            selection_reason=rel['selection_reason'],
        ))
        fact_provenance[fid] = dict(
            fact_type='relation',
            object_ids=[rel['subject_id'], rel['object_id']],
            alias_object_ids=list(dict.fromkeys([*s_aliases, *o_aliases])),
            triple=[rel['subject_id'], rel['predicate'], rel['object_id']],
            sources=rel['sources'],
        )

    for oid in chosen_entity_ids:
        obj = obj_map[oid]
        r_info = rank_info[oid]
        aliases = obj.get('alias_object_ids') or []
        if oid in says_quoted_targets and not any(
            (r['subject_id'] == oid or (r['object_id'] == oid and r['predicate'].strip().lower() != 'says'))
            for r in selected_relations
        ):
            sel_attrs = []
            drop_attrs = [{'attr': a, 'reason': 'quoted_text_target'} for a in obj.get('attributes', [])]
        else:
            blocked_preds = [
                r['predicate'] for r in selected_relations
                if oid in (r['subject_id'], r['object_id'])
            ]
            sel_attrs, drop_attrs = select_attributes(
                obj['label'],
                obj.get('attributes', []),
                blocked_words=blocked_preds,
                age_diminutive_filter=age_diminutive_filter,
            )

        entities[str(oid)] = dict(
            object_id=oid,
            alias_object_ids=aliases,
            label=obj['label'],
            raw_names=obj.get('raw_names'),
            synsets=obj.get('synsets', []),
            rank=r_info['rank'],
            score=r_info['score'],
            selected_attributes=sel_attrs,
            raw_attributes=obj.get('attributes', []),
            dropped_attributes=drop_attrs,
        )
        if plan_type == 'no_edge_existential':
            fid = f'F_ENT_{oid}'
            facts.append(dict(
                fact_id=fid,
                fact_type='entity',
                object_id=oid,
                label=obj['label'],
                attributes=sel_attrs,
                rank=r_info['rank'],
            ))
            fact_provenance[fid] = dict(
                fact_type='entity',
                object_ids=[oid],
                alias_object_ids=aliases,
                label=obj['label'],
                attributes=sel_attrs,
            )
        elif sel_attrs:
            fid = f'F_ATTR_{oid}'
            facts.append(dict(
                fact_id=fid,
                fact_type='attribute',
                object_id=oid,
                label=obj['label'],
                attributes=sel_attrs,
                rank=r_info['rank'],
            ))
            fact_provenance[fid] = dict(
                fact_type='attribute',
                object_ids=[oid],
                alias_object_ids=aliases,
                label=obj['label'],
                attributes=sel_attrs,
                dropped_attributes=drop_attrs,
            )

    primary_relation = selected_relations[0] if selected_relations else None
    secondary_relation = selected_relations[1] if len(selected_relations) >= 2 else None

    return dict(
        base,
        status='ok',
        error_reason=None,
        plan_type=plan_type,
        primary_object_id=primary_id,
        primary_object_reason=primary_reason,
        entities=entities,
        selected_relations=selected_relations,
        primary_relation=primary_relation,
        secondary_relation=secondary_relation,
        facts=facts,
        fact_provenance=fact_provenance,
        clause_order=clause_order,
        dropped_duplicates=dropped_duplicates,
    )


def run(args):
    args.output.mkdir(parents=True, exist_ok=True)
    stats = Counter()
    plan_types = Counter()
    pred_counts = Counter()
    rel_hist = Counter()
    with TemporaryDirectory(dir=args.output) as tmp:
        stage = Path(tmp)
        out_path = stage / 'selected_facts.jsonl'
        with args.input.open('rb') as src, out_path.open('w', encoding='utf-8') as out:
            stream = (json.loads(line) for line in src)
            if args.limit is not None:
                stream = islice(stream, args.limit)
            for ranked in stream:
                plan = select_content(
                    ranked,
                    max_relations=args.max_relations,
                    selection_mode=args.selection_mode,
                    age_diminutive_filter=args.age_diminutive_filter,
                )
                out.write(json.dumps(plan, ensure_ascii=False, separators=(',', ':')) + '\n')
                stats['images'] += 1
                stats[f"status_{plan['status']}"] += 1
                plan_types[plan['plan_type']] += 1
                n_rels = len(plan['selected_relations'])
                rel_hist[str(n_rels)] += 1
                stats['total_selected_relations'] += n_rels
                stats['total_facts'] += len(plan['facts'])
                if plan['error_reason']:
                    stats[f"error_{plan['error_reason']}"] += 1
                if plan['primary_relation']:
                    pred_counts[plan['primary_relation']['predicate']] += 1
                    stats['with_primary_relation'] += 1
                if plan['secondary_relation']:
                    stats['with_secondary_relation'] += 1
                stats['dropped_duplicates'] += len(plan['dropped_duplicates'])
        summary = dict(
            schema_version=SCHEMA_VERSION,
            selection_mode=args.selection_mode,
            age_diminutive_filter=args.age_diminutive_filter,
            max_relations=args.max_relations,
            counts=dict(stats),
            plan_types=dict(plan_types),
            relations_per_image=dict(rel_hist),
            top_primary_predicates=pred_counts.most_common(30),
        )
        (stage / 'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
        out_path.replace(args.output / 'selected_facts.jsonl')
        (stage / 'summary.json').replace(args.output / 'summary.json')
    print(json.dumps(summary, indent=2, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--max-relations', type=int, default=3)
    parser.add_argument('--selection-mode', choices=('baseline', 'salience'), default='salience')
    parser.add_argument('--age-diminutive-filter', action='store_true')
    args = parser.parse_args()
    run(args)


if __name__ == '__main__':
    main()
