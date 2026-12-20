"""Read-only Semantic Redundancy, Content Diversity, and Primary Object Bias Audit on dev_500."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import ijson
from PIL import Image, ImageDraw, ImageFont

from kg_captioning.selection.content_selection import (
    ACTION_VERBS,
    APPAREL_VERBS,
    HUMAN_NOUNS,
    META_SCENE_LABELS,
    PLACEHOLDER_LABELS,
    POSTURE_VERBS,
    _edge_score,
    _is_background_label,
    classify_predicate_salience,
    select_content,
)
from kg_captioning.graph.entity_dedup import box_iou, deduplicate_entities
from kg_captioning.graph.kg_ranking import SCENE_STUFF_LABELS, SURFACE_FURNITURE_LABELS, dimensions, rank_graph
from kg_captioning.graph.normalize_graph import normalize
from kg_captioning.generation.rule_generator import generate_fragments
from kg_captioning.generation.content_aggregator import aggregate_content

from experiments import evaluation_paths
from kg_captioning import ROOT
VARIANTS = ['E0_baseline', 'E1_ranking', 'E2_relationship', 'E3_entity_dedup', 'E4_combined', 'K1_final']

PART_COMPONENT_NOUNS = {
    'burner', 'knob', 'knobs', 'handle', 'wheel', 'wheels', 'tire', 'tires',
    'window', 'windows', 'windshield', 'mirror', 'headlight', 'headlights',
    'taillight', 'bumper', 'door', 'seat', 'seats', 'wing', 'wings', 'tail',
    'beak', 'ear', 'ears', 'eye', 'eyes', 'leg', 'legs', 'arm', 'arms', 'hand',
    'hands', 'foot', 'feet', 'head', 'neck', 'mane', 'horn', 'horns', 'fin',
    'branch', 'branches', 'leaf', 'leaves', 'trunk', 'stem', 'petal', 'petals',
    'roof', 'chimney', 'frame', 'strap', 'straps', 'button', 'buttons',
    'pocket', 'pockets', 'sleeve', 'sleeves', 'collar', 'zipper', 'buckle',
    'lace', 'laces', 'keyboard', 'screen', 'keys', 'key', 'cord', 'lid',
    'spout', 'rim', 'blade', 'spoke', 'spokes', 'pedal', 'pedals', 'chain',
    'letter', 'letters', 'number', 'numbers', 'signage', 'stripe', 'stripes',
    'logo', 'design', 'shadow', 'reflection', 'shelf', 'drawer', 'faucet',
    'drawer', 'cushion', 'cushions', 'pillow', 'pillows',
}
APPAREL_NOUNS = {
    'shirt', 't-shirt', 'tshirt', 'tee', 'top', 'jacket', 'coat', 'sweater',
    'hoodie', 'vest', 'suit', 'dress', 'skirt', 'pants', 'pant', 'jeans',
    'jean', 'shorts', 'short', 'trousers', 'trouser', 'shoes', 'shoe',
    'sneakers', 'sneaker', 'boots', 'boot', 'sandals', 'sandal', 'socks',
    'hat', 'cap', 'baseball cap', 'baseball hat', 'helmet', 'glasses',
    'sunglasses', 'goggles', 'tie', 'scarf', 'gloves', 'belt', 'watch',
    'backpack', 'bag', 'purse', 'clothing', 'clothes', 'outfit', 'uniform',
    'wetsuit', 'swimsuit', 'apron',
}
ANIMAL_NOUNS = {
    'dog', 'cat', 'horse', 'cow', 'sheep', 'bird', 'bird of prey', 'duck',
    'elephant', 'giraffe', 'zebra', 'bear', 'lion', 'tiger', 'monkey',
    'deer', 'goat', 'pig', 'chicken', 'swan', 'eagle', 'hawk', 'owl',
}
VEHICLE_NOUNS = {
    'car', 'truck', 'bus', 'van', 'train', 'airplane', 'plane', 'jet',
    'boat', 'ship', 'motorcycle', 'motorbike', 'bike', 'bicycle', 'skateboard',
    'surfboard', 'snowboard', 'ski', 'carriage', 'cart', 'wagon', 'tractor',
}


def canon_pred(p):
    p = ' '.join(str(p).lower().split())
    p = re.sub(r'^(?:is|are)\s+', '', p)
    p = re.sub(r'\s+(?:a|an|the)$', '', p)
    syn = {'wearing': 'wear', 'holding': 'hold', 'riding': 'ride', 'on top of': 'on top of'}
    return syn.get(p, p)


def canon_label(lbl):
    l = ' '.join(str(lbl).lower().split()).rstrip('.,;:')
    plural_fixes = {
        'shorts': 'short', 'pants': 'pant', 'jeans': 'jean', 'trousers': 'trouser',
        'sunglasses': 'sunglass', 'knobs': 'knob', 'dishes': 'dish', 'trees': 'tree',
        'clouds': 'cloud', 'windows': 'window', 'shoes': 'shoe', 'glasses': 'glass',
        'wheels': 'wheel', 'leaves': 'leaf', 'rocks': 'rock', 'stones': 'stone',
        'mountains': 'mountain', 'hills': 'hill', 'buildings': 'building',
        'flowers': 'flower', 'men': 'man', 'women': 'woman', 'children': 'child',
        'people': 'person', 'boys': 'boy', 'girls': 'girl', 'birds': 'bird',
        'horses': 'horse', 'sheep': 'sheep', 'skis': 'ski', 'socks': 'sock',
        'burners': 'burner', 'magnets': 'magnet', 'spectators': 'person',
    }
    if l in plural_fixes:
        return plural_fixes[l]
    if len(l) > 4 and l.endswith('s') and not l.endswith(('ss', 'us', 'is', 'bus', 'gas', 'glass', 'grass')):
        return l[:-1]
    return l


def rough_category(lbl):
    c = canon_label(lbl)
    if c in HUMAN_NOUNS or c == 'person' or c == 'child':
        return 'person'
    if c in ANIMAL_NOUNS:
        return 'animal'
    if c in VEHICLE_NOUNS:
        return 'vehicle'
    if c in APPAREL_NOUNS:
        return 'apparel'
    if c in PART_COMPONENT_NOUNS:
        return 'part'
    if c in SCENE_STUFF_LABELS or c in META_SCENE_LABELS:
        return 'scene'
    if c in SURFACE_FURNITURE_LABELS:
        return 'furniture'
    return 'object'


def is_part_whole_edge(edge, obj_map):
    p = canon_pred(edge['predicate'])
    o_lbl = canon_label(obj_map[edge['object_id']]['label'])
    if p in ('with', 'has', 'of', 'part of'):
        return True
    if o_lbl in PART_COMPONENT_NOUNS and p in ('with', 'has', 'on', 'in'):
        return True
    return False


def compute_attr_redundancy(entities_dict, caption):
    issues = []
    if re.search(r'\byoung little\b|\blittle young\b|\blarge big\b|\bbig large\b', caption or '', re.I):
        issues.append('lexical_age_size_pair')
    for ent in (entities_dict or {}).values():
        attrs = [a.lower().strip() for a in (ent.get('selected_attributes') or [])]
        lbl_tokens = set(re.findall(r'[a-z]+', str(ent.get('label', '')).lower()))
        norm_attrs = [a.replace('grey', 'gray').replace('woods', 'wooden').replace('wood', 'wooden') for a in attrs]
        if len(norm_attrs) != len(set(norm_attrs)):
            issues.append(f'norm_dup:{ent["label"]}:{attrs}')
        for a, na in zip(attrs, norm_attrs):
            atoks = set(re.findall(r'[a-z]+', na))
            ltoks = {t.replace('grey', 'gray') for t in lbl_tokens}
            if atoks & ltoks:
                issues.append(f'attr_label_overlap:{a}->{ent["label"]}')
    return issues


def compute_sentence_redundancy(caption, selected_relations, obj_map):
    if not caption:
        return []
    sents = [s.strip().lower().rstrip('.') for s in caption.split('.') if s.strip()]
    issues = []
    if len(sents) != len(set(sents)):
        issues.append('exact_duplicate_sentence')
    # Check normalized surface overlap >= 0.75 between sentence pairs
    stop = {'a', 'an', 'the', 'is', 'are', 'there', 'in', 'on', 'at', 'of', 'with', 'to'}
    tok_sets = [set(re.findall(r'[a-z]+', s)) - stop for s in sents]
    for i in range(len(tok_sets)):
        for j in range(i + 1, len(tok_sets)):
            if not tok_sets[i] or not tok_sets[j]:
                continue
            jacc = len(tok_sets[i] & tok_sets[j]) / len(tok_sets[i] | tok_sets[j])
            if jacc >= 0.75:
                issues.append(f'high_sent_jaccard:{round(jacc, 2)}')
    return issues


def audit_variant(runs, folder_name, base_graphs, sizes):
    folder = runs / folder_name
    ranked_rows = {g['image_id']: g for g in map(json.loads, (folder / 'ranked_graphs.jsonl').open('rb'))}
    sel_rows = {g['image_id']: g for g in map(json.loads, (folder / 'selected_facts.jsonl').open('rb'))}
    k1_rows = {g['image_id']: g for g in map(json.loads, (folder / 'k1_captions.jsonl').open('rb'))}

    mode = 'salience' if folder_name in ('E2_relationship', 'E4_combined', 'K1_final') else 'baseline'
    is_k1_final = (folder_name == 'K1_final')

    # Check dynamic vs non-dynamic groups using fixed base_graphs!
    agg = Counter()
    lists = defaultdict(list)
    pattern_counter = Counter()
    per_image = {}
    cf_stats = Counter()
    cf_deltas = []
    bonus_contribs = []
    rank_margins = []
    dropped_important_examples = []

    for vid in sorted(k1_rows.keys()):
        k1 = k1_rows[vid]
        sf = sel_rows[vid]
        rk = ranked_rows[vid]
        base_g = base_graphs[vid]

        if k1.get('generation_status') != 'ok':
            agg['empty_or_error'] += 1
            continue
        agg['ok_images'] += 1

        om = {o['object_id']: o for o in rk['objects']}
        bm = {o['object_id']: o for o in base_g['objects']}
        bbox_map = {o['object_id']: o.get('bbox') for o in rk['objects']}
        rank_map = {r['object_id']: r['rank'] for r in rk['ranking']}
        score_map = {r['object_id']: r['score'] for r in rk['ranking']}
        rank_pos = {r['object_id']: i for i, r in enumerate(rk['ranking'])}
        usable_ranked = [r for r in rk['ranking'] if o_usable(om[r['object_id']]['label'])]

        if len(rk['ranking']) >= 2:
            rank_margins.append(rk['ranking'][0]['score'] - rk['ranking'][1]['score'])

        base_has_dyn = any(
            classify_predicate_salience(e['predicate'])[0] == 'dynamic_action'
            and o_usable(bm[e['subject_id']]['label']) and o_usable(bm[e['object_id']]['label'])
            for e in base_g['relationships']
        )
        grp_tag = 'dynamic' if base_has_dyn else 'non_dynamic'
        agg[f'grp_{grp_tag}'] += 1

        sel_rels = sf.get('selected_relations') or []
        used_oids = k1.get('used_object_ids') or []
        prim_id = sf.get('primary_object_id')
        cap = k1.get('aggregated_caption') or ''

        # --- Redundancy A..F ---
        # A. Exact Relationship Duplication
        exact_sigs = [(r['subject_id'], r['predicate'], r['object_id']) for r in sel_rels]
        exact_undir = [tuple(sorted((r['subject_id'], r['object_id']))) + (canon_pred(r['predicate']),) for r in sel_rels]
        has_exact_dup = int(len(exact_sigs) != len(set(exact_sigs)) or len(exact_undir) != len(set(exact_undir)))
        agg['A_exact_rel_dup'] += has_exact_dup

        # B. Semantic Relationship Duplication
        # (same subj_id + canon_pred + canon_obj_label OR same canon_subj_label + canon_pred + obj_id OR same (canon_subj, canon_pred, canon_obj))
        sem_sigs_s_id = [(r['subject_id'], canon_pred(r['predicate']), canon_label(om[r['object_id']]['label'])) for r in sel_rels]
        sem_sigs_o_id = [(canon_label(om[r['subject_id']]['label']), canon_pred(r['predicate']), r['object_id']) for r in sel_rels]
        sem_sigs_both_lbl = [(canon_label(om[r['subject_id']]['label']), canon_pred(r['predicate']), canon_label(om[r['object_id']]['label'])) for r in sel_rels]

        has_sem_same_subj = len(sem_sigs_s_id) != len(set(sem_sigs_s_id))
        has_sem_same_obj = len(sem_sigs_o_id) != len(set(sem_sigs_o_id))
        has_sem_both_lbl = len(sem_sigs_both_lbl) != len(set(sem_sigs_both_lbl))
        has_sem_dup = int(has_sem_same_subj or has_sem_same_obj or has_sem_both_lbl)
        if has_sem_dup:
            agg['B_semantic_rel_dup'] += 1
            agg[f'B_sem_{grp_tag}'] += 1
            if has_sem_same_subj:
                agg['B_same_subj_same_pred_obj_lbl'] += 1
            if has_sem_same_obj:
                agg['B_same_pred_obj_id_diff_subj_lbl'] += 1
            # Inspect IoU of duplicate endpoints when same_subj_same_pred_obj_lbl
            if has_sem_same_subj:
                sig_groups = defaultdict(list)
                for r in sel_rels:
                    sig_groups[(r['subject_id'], canon_pred(r['predicate']), canon_label(om[r['object_id']]['label']))].append(r['object_id'])
                for _, oids in sig_groups.items():
                    if len(oids) >= 2:
                        b1, b2 = bbox_map.get(oids[0]), bbox_map.get(oids[1])
                        iou_val = box_iou(b1, b2)[0] if (b1 and b2) else 0.0
                        if iou_val >= 0.45:
                            agg['B_dup_high_iou_annot'] += 1
                        else:
                            agg['B_dup_distinct_physical_boxes'] += 1
                        break

        # C. Repeated Relationship Pattern
        pat_sigs = [(rough_category(om[r['subject_id']]['label']), canon_pred(r['predicate']), rough_category(om[r['object_id']]['label'])) for r in sel_rels]
        pat_counts = Counter(pat_sigs)
        has_rep_pattern = int(any(v >= 2 for v in pat_counts.values()))
        if has_rep_pattern:
            agg['C_repeated_pattern'] += 1
            agg[f'C_rep_{grp_tag}'] += 1
        for ps, cnt in pat_counts.items():
            if cnt >= 2:
                pattern_counter[' -> '.join(ps)] += 1

        # D. Attribute Redundancy
        attr_issues = compute_attr_redundancy(sf.get('entities'), cap)
        if attr_issues:
            agg['D_attr_redundancy'] += 1

        # E. Sentence-level Redundancy
        sent_issues = compute_sentence_redundancy(cap, sel_rels, om)
        if sent_issues:
            agg['E_sentence_redundancy'] += 1

        # F. Part-Whole Overdescription (>=2 part-whole rels in caption AND >=1 non-part valid edge ignored)
        pw_rels = [r for r in sel_rels if is_part_whole_edge(r, om)]
        sel_keys = {(r['subject_id'], r['predicate'], r['object_id']) for r in sel_rels}
        unselected_valid = [
            e for e in rk['relationships']
            if (e['subject_id'], e['predicate'], e['object_id']) not in sel_keys
            and o_usable(om[e['subject_id']]['label']) and o_usable(om[e['object_id']]['label'])
            and om[e['subject_id']]['label'].lower().strip() not in META_SCENE_LABELS
            and om[e['object_id']]['label'].lower().strip() not in META_SCENE_LABELS
        ]
        has_pw_rels = len(pw_rels) >= 2
        has_alt_non_pw = any(not is_part_whole_edge(e, om) for e in unselected_valid)
        if has_pw_rels:
            agg['F_part_whole_multi'] += 1
            agg[f'F_pw_{grp_tag}'] += 1
        if has_pw_rels and has_alt_non_pw:
            agg['F_part_whole_overdesc'] += 1

        # --- Diversity Metrics ---
        if sel_rels:
            agg['edged_ok'] += 1
            uniq_ent = len(used_oids)
            uniq_types = len({canon_label(om[eid]['label']) for eid in used_oids if eid in om})
            uniq_preds = len({canon_pred(r['predicate']) for r in sel_rels})
            rel_div = uniq_preds / len(sel_rels)
            prim_rels = sum(1 for r in sel_rels if prim_id in (r['subject_id'], r['object_id']))
            prim_ratio = prim_rels / len(sel_rels)
            non_prim_ratio = 1.0 - prim_ratio
            all_prim = int(prim_rels == len(sel_rels))

            top3_ids = {r['object_id'] for r in usable_ranked[:3]}
            top5_ids = {r['object_id'] for r in usable_ranked[:5]}
            top3_cov = len(top3_ids & set(used_oids)) / max(1, len(top3_ids))
            top5_cov = len(top5_ids & set(used_oids)) / max(1, len(top5_ids))

            rep_obj_lbl = int(uniq_ent > uniq_types)
            sp_pairs = [(r['subject_id'], canon_pred(r['predicate'])) for r in sel_rels]
            rep_sp = int(len(sel_rels) >= 2 and len(sp_pairs) != len(set(sp_pairs)))

            # Check if rank #2 or #3 has valid unselected relation and is completely absent from used_oids
            r23_ids = [r['object_id'] for r in usable_ranked[1:3]]
            missed_r23 = 0
            for rid in r23_ids:
                if rid not in used_oids:
                    has_valid_edge = any(
                        e['subject_id'] == rid or e['object_id'] == rid
                        for e in unselected_valid
                    )
                    if has_valid_edge:
                        missed_r23 = 1
                        break

            # Could improve diversity without losing primary dynamic action?
            has_unselected_distinct_entity_rel = any(
                e['subject_id'] not in used_oids and e['object_id'] not in used_oids and not is_part_whole_edge(e, om)
                for e in unselected_valid
            )
            improvable_div = int((has_sem_dup or rep_sp or (has_pw_rels and has_alt_non_pw)) and (has_alt_non_pw or has_unselected_distinct_entity_rel))

            lists['uniq_ent'].append(uniq_ent)
            lists['uniq_types'].append(uniq_types)
            lists['uniq_preds'].append(uniq_preds)
            lists['rel_div'].append(rel_div)
            lists['prim_ratio'].append(prim_ratio)
            lists['non_prim_ratio'].append(non_prim_ratio)
            lists['top3_cov'].append(top3_cov)
            lists['top5_cov'].append(top5_cov)
            agg['all_primary_only'] += all_prim
            agg[f'all_prim_{grp_tag}'] += all_prim
            agg['missed_rank2_3_with_edge'] += missed_r23
            agg['rep_obj_lbl'] += rep_obj_lbl
            agg['rep_subj_pred'] += rep_sp
            agg[f'rep_sp_{grp_tag}'] += rep_sp
            agg['improvable_diversity'] += improvable_div

            # --- Counterfactual Primary Object Bonus Audit ---
            # Evaluate every valid edge with and without primary bonus!
            valid_scored = []
            for edge in rk['relationships']:
                sc_with, cat, base_sc = _edge_score(edge, rank_pos, om, prim_id, selection_mode=mode)
                if sc_with <= -1e8:
                    continue
                s_id, o_id = edge['subject_id'], edge['object_id']
                s_lbl = om[s_id]['label'].lower().strip()
                o_lbl = om[o_id]['label'].lower().strip()
                if mode == 'salience':
                    bonus = 1.5 if s_id == prim_id else ((0.0 if _is_background_label(o_lbl) else 0.7) if o_id == prim_id else 0.0)
                else:
                    bonus = 3.0 if s_id == prim_id else (2.4 if o_id == prim_id else 0.0)
                sc_no = sc_with - bonus
                valid_scored.append((sc_with, sc_no, bonus, cat, base_sc, edge))
                if sc_with > 0:
                    bonus_contribs.append(bonus / sc_with)

            if valid_scored:
                top_with = sorted(valid_scored, key=lambda x: (-x[0], rank_pos[x[5]['subject_id']], rank_pos[x[5]['object_id']]))
                top_no = sorted(valid_scored, key=lambda x: (-x[1], rank_pos[x[5]['subject_id']], rank_pos[x[5]['object_id']]))
                e1_with = (top_with[0][5]['subject_id'], top_with[0][5]['predicate'], top_with[0][5]['object_id'])
                e1_no = (top_no[0][5]['subject_id'], top_no[0][5]['predicate'], top_no[0][5]['object_id'])
                if e1_with != e1_no:
                    cf_stats['top1_edge_changed'] += 1
                top3_with = {(x[5]['subject_id'], x[5]['predicate'], x[5]['object_id']) for x in top_with[:3]}
                top3_no = {(x[5]['subject_id'], x[5]['predicate'], x[5]['object_id']) for x in top_no[:3]}
                if top3_with != top3_no:
                    cf_stats['top3_edgeset_changed'] += 1
                # Check if an unselected dynamic_action or higher cat edge ranked higher without bonus
                for sc_w, sc_n, b_val, cat, base_sc, edge in top_no[:3]:
                    ek = (edge['subject_id'], edge['predicate'], edge['object_id'])
                    if ek not in sel_keys and b_val == 0.0:
                        cf_stats['non_prim_edge_displaced_from_top3'] += 1
                        break

        else:
            # no_edge_existential
            lists['uniq_ent'].append(len(used_oids))
            lists['uniq_types'].append(len({canon_label(om[eid]['label']) for eid in used_oids if eid in om}))

        if is_k1_final:
            per_image[vid] = dict(
                image_id=vid,
                group=grp_tag,
                caption=cap,
                primary_id=prim_id,
                primary_label=om[prim_id]['label'] if prim_id in om else '',
                n_rels=len(sel_rels),
                sem_dup=has_sem_dup,
                sem_same_subj=has_sem_same_subj,
                rep_pattern=has_rep_pattern,
                pw_overdesc=int(has_pw_rels and has_alt_non_pw),
                pw_multi=int(has_pw_rels),
                attr_issues=attr_issues,
                sent_issues=sent_issues,
                all_prim=int(bool(sel_rels) and sum(1 for r in sel_rels if prim_id in (r['subject_id'], r['object_id'])) == len(sel_rels)),
                missed_r23=missed_r23 if sel_rels else 0,
                uniq_types=len({canon_label(om[eid]['label']) for eid in used_oids if eid in om}),
                uniq_preds=len({canon_pred(r['predicate']) for r in sel_rels}),
                rep_sp=int(len(sel_rels) >= 2 and len([(r['subject_id'], canon_pred(r['predicate'])) for r in sel_rels]) != len(set([(r['subject_id'], canon_pred(r['predicate'])) for r in sel_rels]))),
                improvable_div=improvable_div if sel_rels else 0,
            )

    ok = max(1, agg['ok_images'])
    edged = max(1, agg['edged_ok'])
    summary = dict(
        variant=folder_name,
        ok_images=agg['ok_images'],
        edged_ok=agg['edged_ok'],
        empty_or_error=agg['empty_or_error'],
        groups=dict(dynamic=agg['grp_dynamic'], non_dynamic=agg['grp_non_dynamic']),
        redundancy=dict(
            A_exact_rel_dup=agg['A_exact_rel_dup'],
            A_rate=round(agg['A_exact_rel_dup'] / edged, 4),
            B_semantic_rel_dup=agg['B_semantic_rel_dup'],
            B_rate=round(agg['B_semantic_rel_dup'] / ok, 4),
            B_same_subj_same_pred_obj_lbl=agg['B_same_subj_same_pred_obj_lbl'],
            B_same_pred_obj_id_diff_subj_lbl=agg['B_same_pred_obj_id_diff_subj_lbl'],
            B_dup_high_iou_annot=agg['B_dup_high_iou_annot'],
            B_dup_distinct_physical_boxes=agg['B_dup_distinct_physical_boxes'],
            B_dyn_rate=round(agg['B_sem_dynamic'] / max(1, agg['grp_dynamic']), 4),
            B_nondyn_rate=round(agg['B_sem_non_dynamic'] / max(1, agg['grp_non_dynamic']), 4),
            C_repeated_pattern=agg['C_repeated_pattern'],
            C_rate=round(agg['C_repeated_pattern'] / ok, 4),
            C_dyn_rate=round(agg['C_rep_dynamic'] / max(1, agg['grp_dynamic']), 4),
            C_nondyn_rate=round(agg['C_rep_non_dynamic'] / max(1, agg['grp_non_dynamic']), 4),
            D_attr_redundancy=agg['D_attr_redundancy'],
            D_rate=round(agg['D_attr_redundancy'] / ok, 4),
            E_sentence_redundancy=agg['E_sentence_redundancy'],
            E_rate=round(agg['E_sentence_redundancy'] / ok, 4),
            F_part_whole_multi=agg['F_part_whole_multi'],
            F_part_whole_overdesc=agg['F_part_whole_overdesc'],
            F_overdesc_rate=round(agg['F_part_whole_overdesc'] / ok, 4),
            F_dyn_multi_rate=round(agg['F_pw_dynamic'] / max(1, agg['grp_dynamic']), 4),
            F_nondyn_multi_rate=round(agg['F_pw_non_dynamic'] / max(1, agg['grp_non_dynamic']), 4),
        ),
        diversity=dict(
            mean_unique_entity_count=round(sum(lists['uniq_ent']) / ok, 4),
            mean_unique_entity_type_count=round(sum(lists['uniq_types']) / ok, 4),
            mean_unique_predicate_count=round(sum(lists['uniq_preds']) / edged, 4),
            mean_selected_rel_diversity=round(sum(lists['rel_div']) / edged, 4),
            mean_primary_object_rel_ratio=round(sum(lists['prim_ratio']) / edged, 4),
            mean_non_primary_rel_ratio=round(sum(lists['non_prim_ratio']) / edged, 4),
            mean_top3_object_coverage=round(sum(lists['top3_cov']) / edged, 4),
            mean_top5_object_coverage=round(sum(lists['top5_cov']) / edged, 4),
            all_primary_only_count=agg['all_primary_only'],
            all_primary_only_rate=round(agg['all_primary_only'] / edged, 4),
            all_prim_dyn_rate=round(agg['all_prim_dynamic'] / max(1, agg['grp_dynamic']), 4),
            all_prim_nondyn_rate=round(agg['all_prim_non_dynamic'] / max(1, agg['grp_non_dynamic']), 4),
            missed_rank2_3_with_edge_count=agg['missed_rank2_3_with_edge'],
            missed_rank2_3_rate=round(agg['missed_rank2_3_with_edge'] / edged, 4),
            repeated_object_label_count=agg['rep_obj_lbl'],
            repeated_object_label_rate=round(agg['rep_obj_lbl'] / edged, 4),
            repeated_subj_pred_count=agg['rep_subj_pred'],
            repeated_subj_pred_rate=round(agg['rep_subj_pred'] / edged, 4),
            rep_sp_dyn_rate=round(agg['rep_sp_dynamic'] / max(1, agg['grp_dynamic']), 4),
            rep_sp_nondyn_rate=round(agg['rep_sp_non_dynamic'] / max(1, agg['grp_non_dynamic']), 4),
            improvable_diversity_count=agg['improvable_diversity'],
            improvable_diversity_rate=round(agg['improvable_diversity'] / edged, 4),
        ),
        primary_bias_counterfactual=dict(
            mean_rank1_rank2_margin=round(sum(rank_margins) / max(1, len(rank_margins)), 4),
            mean_primary_bonus_share=round(sum(bonus_contribs) / max(1, len(bonus_contribs)), 4),
            top1_edge_changed_without_bonus=cf_stats['top1_edge_changed'],
            top1_edge_changed_rate=round(cf_stats['top1_edge_changed'] / edged, 4),
            top3_edgeset_changed_without_bonus=cf_stats['top3_edgeset_changed'],
            top3_edgeset_changed_rate=round(cf_stats['top3_edgeset_changed'] / edged, 4),
            non_prim_displaced_from_top3=cf_stats['non_prim_edge_displaced_from_top3'],
        ),
        top_repeated_patterns=pattern_counter.most_common(15),
    )
    return summary, per_image


def o_usable(lbl):
    t = ' '.join(str(lbl).lower().split())
    return bool(t and t not in PLACEHOLDER_LABELS and re.search(r'[a-z0-9]', t))


def dataset_grouping_audit(base_graphs, k1_ranked_graphs):
    """Exact grouping of dev_500 + reconciliation of 213 vs 237 dynamic counts."""
    c = Counter()
    narrow_dyn_set = ACTION_VERBS - APPAREL_VERBS - POSTURE_VERBS - {'says'}
    non_dyn_semantic_action_ids = []
    empty_ids = []

    for vid in sorted(base_graphs.keys()):
        bg = base_graphs[vid]
        krk = k1_ranked_graphs[vid]
        objs = bg['objects']
        rels = bg['relationships']
        bm = {o['object_id']: o for o in objs}
        if not objs:
            c['empty_graph'] += 1
            empty_ids.append(vid)
            continue
        c['valid_graph'] += 1
        if not rels:
            c['no_edge_graph'] += 1
        else:
            c['edged_graph'] += 1

        # Count 237 definition (evaluate_k1_ablation.py)
        has_sal_dyn = any(
            classify_predicate_salience(e['predicate'])[0] == 'dynamic_action'
            and o_usable(bm[e['subject_id']]['label']) and o_usable(bm[e['object_id']]['label'])
            for e in rels
        )
        # Count older 213-style definition (strict ACTION_VERBS minus apparel/posture/says OR explicit action subset)
        has_narrow_dyn = any(
            re.sub(r'^(?:is|are)\s+', '', e['predicate'].strip().lower()) in narrow_dyn_set
            for e in rels
        )
        # Compare what predicate forms explain 237 - matched_narrow
        has_ing_or_inter = any(classify_predicate_salience(e['predicate'])[0] == 'dynamic_action' for e in rels)
        c['salience_dynamic_237_def'] += int(has_sal_dyn)
        c['raw_salience_dynamic_no_placeholder_filter'] += int(has_ing_or_inter)
        c['narrow_action_verbs_subset'] += int(has_narrow_dyn)
        c['non_salience_dynamic'] += int(not has_sal_dyn)

        if not has_sal_dyn and rels:
            # Check if image STILL has semantic action cues (passive participle, finite-s verb like 'rides'/'pulls', posture verbs, or V-ing attribute like 'standing'/'walking'/'flying')
            action_cues = []
            for e in rels:
                cat, _ = classify_predicate_salience(e['predicate'])
                if cat in ('action_finite', 'passive_participle', 'posture_action'):
                    action_cues.append(f'rel:{e["predicate"]}({cat})')
            for o in objs:
                for a in (o.get('attributes') or []):
                    if str(a).lower().strip() in ('standing', 'sitting', 'walking', 'running', 'jumping', 'flying', 'smiling', 'eating', 'playing', 'riding', 'hanging', 'leaning', 'sleeping'):
                        action_cues.append(f'attr:{o["label"]}:{a}')
            if action_cues:
                c['nondyn_with_semantic_posture_or_action_cues'] += 1
                if len(non_dyn_semantic_action_ids) < 10:
                    non_dyn_semantic_action_ids.append((vid, action_cues[:3]))

        lbl_counts = Counter(canon_label(o['label']) for o in objs)
        if any(v >= 2 for v in lbl_counts.values()):
            c['multi_same_type_raw'] += 1
        dedup_lbls = Counter(canon_label(o['label']) for o in krk['objects'])
        if any(v >= 2 for v in dedup_lbls.values()):
            c['multi_same_type_after_dedup'] += 1

        pred_counts = Counter(canon_pred(e['predicate']) for e in rels)
        if any(v >= 2 for v in pred_counts.values()):
            c['multi_same_pred'] += 1

        pw_cnt = sum(1 for e in rels if is_part_whole_edge(e, bm))
        if pw_cnt >= 2:
            c['multi_part_whole_ge2'] += 1
        if pw_cnt >= 4:
            c['multi_part_whole_ge4'] += 1

    return {
        'counts': dict(c),
        'empty_ids': empty_ids,
        'nondyn_with_semantic_cues_samples': non_dyn_semantic_action_ids,
    }


def extract_case_detail(vid, raw_sg, img_size, regions, coco_refs, e0_row, kf_row, kf_rk, kf_sf):
    om = {o['object_id']: o for o in kf_rk['objects']}
    rank_pos = {r['object_id']: i for i, r in enumerate(kf_rk['ranking'])}
    prim_id = kf_sf.get('primary_object_id')
    sel_rels = kf_sf.get('selected_relations') or []
    sel_keys = {(r['subject_id'], r['predicate'], r['object_id']) for r in sel_rels}

    top5 = [
        {
            'rank': r['rank'],
            'object_id': r['object_id'],
            'label': om[r['object_id']]['label'],
            'score': round(r['score'], 4),
            'aliases': om[r['object_id']].get('alias_object_ids') or [],
        }
        for r in kf_rk['ranking'][:5]
    ]

    def _breakdown(edge):
        sc_w, cat, base_sc = _edge_score(edge, rank_pos, om, prim_id, selection_mode='salience')
        s_id, o_id = edge['subject_id'], edge['object_id']
        o_lbl = om[o_id]['label'].lower().strip()
        bonus = 1.5 if s_id == prim_id else ((0.0 if _is_background_label(o_lbl) else 0.7) if o_id == prim_id else 0.0)
        return {
            'subject': f"{s_id} ({om[s_id]['label']}, rk={next(x['rank'] for x in kf_rk['ranking'] if x['object_id']==s_id)})",
            'predicate': edge['predicate'],
            'object': f"{o_id} ({om[o_id]['label']}, rk={next(x['rank'] for x in kf_rk['ranking'] if x['object_id']==o_id)})",
            'category': cat,
            'cat_base': base_sc,
            'primary_bonus': bonus,
            'total_score': round(sc_w, 4),
            'score_no_bonus': round(sc_w - bonus, 4),
        }

    sel_breakdown = [_breakdown(r) for r in sel_rels]
    dropped_candidates = []
    for e in kf_rk['relationships']:
        if (e['subject_id'], e['predicate'], e['object_id']) in sel_keys:
            continue
        sc_w, _, _ = _edge_score(e, rank_pos, om, prim_id, selection_mode='salience')
        if sc_w > -1e8:
            dropped_candidates.append(_breakdown(e))
    dropped_candidates.sort(key=lambda x: -x['total_score'])

    return {
        'image_id': vid,
        'e0_caption': e0_row.get('aggregated_caption'),
        'k1_final_caption': kf_row.get('aggregated_caption'),
        'primary_object': f"{prim_id} ({om[prim_id]['label']})" if prim_id in om else None,
        'top5_ranking': top5,
        'selected_relations': sel_breakdown,
        'notable_dropped_relations': dropped_candidates[:5],
        'dropped_duplicates': kf_sf.get('dropped_duplicates') or [],
        'applied_rules': [r['rule_id'] for r in (kf_row.get('applied_rules') or [])],
        'provenance': kf_row.get('fact_provenance') or {},
        'region_descriptions_sample': [r['phrase'] for r in regions[:8]],
        'coco_references': [c['caption'] for c in coco_refs],
    }


def _load_font(size, bold=False):
    for name in (['segoeuib.ttf', 'arialbd.ttf'] if bold else ['segoeui.ttf', 'arial.ttf']):
        fp = Path(r'C:\Windows\Fonts') / name
        if fp.is_file():
            return ImageFont.truetype(str(fp), size)
    return ImageFont.load_default()


def draw_grouped_bar_chart(path, title, subtitle, categories, series, y_max, y_suffix='%'):
    W, H = 1280, 720
    img = Image.new('RGB', (W, H), '#ffffff')
    d = ImageDraw.Draw(img)
    f_title = _load_font(26, True)
    f_sub = _load_font(16, False)
    f_lbl = _load_font(15, False)
    f_val = _load_font(13, True)

    d.text((60, 24), title, fill='#0f172a', font=f_title)
    d.text((60, 60), subtitle, fill='#475569', font=f_sub)

    left, top, right, bottom = 95, 130, W - 50, H - 115
    chart_w = right - left
    chart_h = bottom - top

    # Gridlines
    for tick in range(0, 6):
        val = y_max * tick / 5.0
        y = int(bottom - (tick / 5.0) * chart_h)
        d.line([(left, y), (right, y)], fill='#e2e8f0', width=1)
        t_str = f'{val:.0f}{y_suffix}' if y_max >= 5 else f'{val:.2f}{y_suffix}'
        d.text((18, y - 9), t_str, fill='#475569', font=f_lbl)
    d.line([(left, bottom), (right, bottom)], fill='#334155', width=2)
    d.line([(left, top), (left, bottom)], fill='#334155', width=2)

    palette = ['#64748b', '#0ea5e9', '#10b981', '#f59e0b', '#8b5cf6', '#ef4444']
    n_cat = len(categories)
    n_ser = len(series)
    grp_w = chart_w / max(1, n_cat)
    bar_w = max(8, int((grp_w * 0.72) / max(1, n_ser)))

    # Legend
    lx = left
    for s_idx, (s_name, _) in enumerate(series):
        col = palette[s_idx % len(palette)]
        d.rectangle([lx, 94, lx + 16, 110], fill=col)
        d.text((lx + 22, 92), s_name, fill='#1e293b', font=f_lbl)
        lx += max(145, len(s_name) * 10 + 42)

    for c_idx, cat in enumerate(categories):
        gx = left + c_idx * grp_w + (grp_w - n_ser * bar_w) / 2
        d.text((int(left + c_idx * grp_w + grp_w * 0.12), bottom + 14), cat, fill='#0f172a', font=f_lbl)
        for s_idx, (_, vals) in enumerate(series):
            v = vals[c_idx]
            bh = min(chart_h, max(1, int((v / max(1e-9, y_max)) * chart_h))) if v > 0 else 0
            x0 = int(gx + s_idx * bar_w)
            x1 = int(x0 + bar_w - 3)
            y0 = bottom - bh
            col = palette[s_idx % len(palette)]
            if bh > 0:
                d.rectangle([x0, y0, x1, bottom], fill=col)
            v_str = f'{v:.1f}' if y_max >= 5 else f'{v:.2f}'
            d.text((x0, max(top - 16, y0 - 17)), v_str, fill='#334155', font=f_val)

    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)


def draw_horizontal_bar_chart(path, title, subtitle, items):
    W, H = 1280, 680
    img = Image.new('RGB', (W, H), '#ffffff')
    d = ImageDraw.Draw(img)
    f_title = _load_font(26, True)
    f_sub = _load_font(16, False)
    f_lbl = _load_font(15, False)
    f_val = _load_font(14, True)

    d.text((50, 22), title, fill='#0f172a', font=f_title)
    d.text((50, 56), subtitle, fill='#475569', font=f_sub)

    left, top, right, bottom = 360, 110, W - 90, H - 55
    max_val = max((v for _, v in items), default=1)
    n = len(items)
    row_h = (bottom - top) / max(1, n)
    bar_h = int(row_h * 0.62)

    for idx, (label, val) in enumerate(items):
        y0 = int(top + idx * row_h + (row_h - bar_h) / 2)
        y1 = y0 + bar_h
        d.text((35, y0 + 2), label[:38], fill='#0f172a', font=f_lbl)
        bw = int((val / max(1, max_val)) * (right - left))
        d.rectangle([left, y0, left + bw, y1], fill='#2563eb')
        d.text((left + bw + 10, y0 + 2), f'{val} imgs', fill='#1e293b', font=f_val)

    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)


def main():
    runs, out_dir = evaluation_paths(__doc__)
    sizes = dimensions(ROOT / 'data/raw/image_data.json')
    base_graphs = {g['image_id']: g for g in map(json.loads, (runs / 'E0_baseline/ranked_graphs.jsonl').open('rb'))}
    kf_ranked = {g['image_id']: g for g in map(json.loads, (runs / 'K1_final/ranked_graphs.jsonl').open('rb'))}
    kf_sel = {g['image_id']: g for g in map(json.loads, (runs / 'K1_final/selected_facts.jsonl').open('rb'))}
    kf_k1 = {g['image_id']: g for g in map(json.loads, (runs / 'K1_final/k1_captions.jsonl').open('rb'))}
    e0_k1 = {g['image_id']: g for g in map(json.loads, (runs / 'E0_baseline/k1_captions.jsonl').open('rb'))}

    grouping = dataset_grouping_audit(base_graphs, kf_ranked)
    variant_summaries = {}
    kf_per_img = {}
    for v in VARIANTS:
        summ, per_img = audit_variant(runs, v, base_graphs, sizes)
        variant_summaries[v] = summ
        if v == 'K1_final':
            kf_per_img = per_img

    # --- Select 42 Case Studies (2 mandatory + 4x10) ---
    mandatory_ids = [2410647, 2410985]
    picked = set(mandatory_ids)

    def _pick_group(sort_key, filter_fn, limit=10):
        cands = [row for row in kf_per_img.values() if row['image_id'] not in picked and filter_fn(row)]
        cands.sort(key=sort_key)
        res = [c['image_id'] for c in cands[:limit]]
        picked.update(res)
        return res

    grp_sem_dup = _pick_group(
        lambda r: (-(r['sem_dup'] + r['pw_overdesc']), -r['rep_sp'], r['image_id']),
        lambda r: r['sem_dup'] == 1 or r['pw_overdesc'] == 1,
        10,
    )
    grp_low_div = _pick_group(
        lambda r: (r['uniq_types'], r['uniq_preds'], -r['all_prim'], r['image_id']),
        lambda r: r['n_rels'] >= 2 and (r['uniq_types'] <= 3 or r['rep_pattern'] == 1 or r['improvable_div'] == 1),
        10,
    )
    grp_prim_bias = _pick_group(
        lambda r: (-r['all_prim'], -r['missed_r23'], r['uniq_types'], r['image_id']),
        lambda r: r['all_prim'] == 1 and r['n_rels'] >= 2,
        10,
    )
    grp_good_ctrl = _pick_group(
        lambda r: (-r['uniq_types'], -r['uniq_preds'], r['all_prim'], r['image_id']),
        lambda r: r['n_rels'] == 3 and r['sem_dup'] == 0 and r['rep_pattern'] == 0 and r['pw_overdesc'] == 0 and not r['attr_issues'] and not r['sent_issues'],
        10,
    )

    all_case_ids = set(mandatory_ids + grp_sem_dup + grp_low_div + grp_prim_bias + grp_good_ctrl)
    # Load raw scene graphs & region descriptions ONLY for selected case IDs
    raw_sgs = {}
    with (ROOT / 'data/raw/scene_graphs.json').open('rb') as f:
        for item in ijson.items(f, 'item'):
            vid = item['image_id']
            if vid in all_case_ids:
                raw_sgs[vid] = item
            if len(raw_sgs) == len(all_case_ids):
                break

    regions_map = {}
    with (ROOT / 'data/raw/region_descriptions.json').open('rb') as f:
        for item in ijson.items(f, 'item'):
            vid = item.get('id') or item.get('image_id')
            if vid in all_case_ids:
                regions_map[vid] = item.get('regions') or []
            if len(regions_map) == len(all_case_ids):
                break

    coco_map = defaultdict(list)
    mc_path = ROOT / 'data/processed/alignment/matched_captions.jsonl'
    if mc_path.is_file():
        with mc_path.open('rb') as f:
            for line in f:
                rec = json.loads(line)
                if rec['vg_image_id'] in all_case_ids:
                    coco_map[rec['vg_image_id']].append(rec)

    def _build_for_external(vid):
        norm = normalize(raw_sgs[vid], Counter(), Counter(), [])
        sz = sizes[vid]
        rk0 = rank_graph(norm, sz, method='OR5', alpha=0.5)
        pl0 = select_content(rk0, max_relations=3, selection_mode='baseline', age_diminutive_filter=False)
        fr0, rl0 = generate_fragments(pl0, grammar_fix=False)
        k0 = aggregate_content(pl0, fr0, rl0, ranked_graph=rk0)
        rkf = deduplicate_entities(rank_graph(norm, sz, method='OR5I'))
        plf = select_content(rkf, max_relations=3, selection_mode='salience', age_diminutive_filter=True)
        frf, rlf = generate_fragments(plf, grammar_fix=True)
        kf = aggregate_content(plf, frf, rlf, ranked_graph=rkf)
        return extract_case_detail(vid, raw_sgs[vid], sz, regions_map.get(vid, []), coco_map.get(vid, []), k0, kf, rkf, plf)

    def _build_from_dev(vid):
        return extract_case_detail(vid, raw_sgs[vid], sizes[vid], regions_map.get(vid, []), coco_map.get(vid, []), e0_k1[vid], kf_k1[vid], kf_ranked[vid], kf_sel[vid])

    # Need select_content imported for _build_for_external:
    cases_payload = {
        'mandatory': [_build_for_external(vid) for vid in mandatory_ids],
        'semantic_redundancy_10': [_build_from_dev(v) for v in grp_sem_dup],
        'low_diversity_10': [_build_from_dev(v) for v in grp_low_div],
        'primary_bias_10': [_build_from_dev(v) for v in grp_prim_bias],
        'good_control_10': [_build_from_dev(v) for v in grp_good_ctrl],
    }

    metrics_payload = {'grouping_dev500': grouping, 'variants': variant_summaries}
    (out_dir / 'semantic_redundancy_metrics.json').write_text(json.dumps(metrics_payload, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    (out_dir / 'semantic_redundancy_cases.json').write_text(json.dumps(cases_payload, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')

    # --- Generate 5 Charts ---
    charts = out_dir / 'charts'
    draw_grouped_bar_chart(
        charts / 'semantic_redundancy_e0_k1.png',
        'Semantic Redundancy Comparison across E0 - K1_final (dev_500)',
        'Lower is better (%) across ok images (n=497)',
        VARIANTS,
        [
            ('Semantic Rel Dup (B)', [variant_summaries[v]['redundancy']['B_rate'] * 100 for v in VARIANTS]),
            ('Repeated Pattern (C)', [variant_summaries[v]['redundancy']['C_rate'] * 100 for v in VARIANTS]),
            ('Part-Whole Overdesc (F)', [variant_summaries[v]['redundancy']['F_overdesc_rate'] * 100 for v in VARIANTS]),
            ('Attr Redundancy (D)', [variant_summaries[v]['redundancy']['D_rate'] * 100 for v in VARIANTS]),
        ],
        y_max=60.0,
    )
    draw_grouped_bar_chart(
        charts / 'content_diversity_e0_k1.png',
        'Content Diversity Comparison across E0 - K1_final (dev_500)',
        'Higher entity/predicate diversity & top-3 coverage across dev_500',
        VARIANTS,
        [
            ('Rel Diversity %', [variant_summaries[v]['diversity']['mean_selected_rel_diversity'] * 100 for v in VARIANTS]),
            ('Top-3 Obj Cov %', [variant_summaries[v]['diversity']['mean_top3_object_coverage'] * 100 for v in VARIANTS]),
            ('Non-Primary Rel %', [variant_summaries[v]['diversity']['mean_non_primary_rel_ratio'] * 100 for v in VARIANTS]),
        ],
        y_max=100.0,
    )
    draw_grouped_bar_chart(
        charts / 'primary_object_concentration.png',
        'Primary Object Concentration & Rank #2/#3 Skip Rate (dev_500)',
        'Fraction of edged images (n=484) dominated by primary entity or skipping top-3 objects',
        VARIANTS,
        [
            ('100%-Primary-Only %', [variant_summaries[v]['diversity']['all_primary_only_rate'] * 100 for v in VARIANTS]),
            ('Primary Rel Share %', [variant_summaries[v]['diversity']['mean_primary_object_rel_ratio'] * 100 for v in VARIANTS]),
            ('Skip Rank #2/#3 %', [variant_summaries[v]['diversity']['missed_rank2_3_rate'] * 100 for v in VARIANTS]),
        ],
        y_max=100.0,
    )
    kf_sum = variant_summaries['K1_final']
    draw_grouped_bar_chart(
        charts / 'dynamic_vs_nondynamic_groups.png',
        'K1_final Redundancy & Concentration: Dynamic (237) vs Non-Dynamic (260)',
        'Comparison between images with and without salience-classified dynamic action in VG',
        ['Sem Rel Dup (B)', 'Rep Pattern (C)', 'Part-Whole >=2 (F)', '100% Primary Only', 'Repeated (S,P)'],
        [
            ('Dynamic Action (n=237)', [
                kf_sum['redundancy']['B_dyn_rate'] * 100,
                kf_sum['redundancy']['C_dyn_rate'] * 100,
                kf_sum['redundancy']['F_dyn_multi_rate'] * 100,
                kf_sum['diversity']['all_prim_dyn_rate'] * 100,
                kf_sum['diversity']['rep_sp_dyn_rate'] * 100,
            ]),
            ('Non-Dynamic (n=260)', [
                kf_sum['redundancy']['B_nondyn_rate'] * 100,
                kf_sum['redundancy']['C_nondyn_rate'] * 100,
                kf_sum['redundancy']['F_nondyn_multi_rate'] * 100,
                kf_sum['diversity']['all_prim_nondyn_rate'] * 100,
                kf_sum['diversity']['rep_sp_nondyn_rate'] * 100,
            ]),
        ],
        y_max=60.0,
    )
    draw_horizontal_bar_chart(
        charts / 'repeated_pattern_distribution.png',
        'Top Repeated Relationship Patterns in K1_final (dev_500)',
        'Most frequent (subject_category -> predicate -> object_category) patterns repeated >=2x per image',
        kf_sum['top_repeated_patterns'][:10],
    )

    print('Audit complete:', out_dir)
    print('Grouping:', json.dumps(grouping, indent=2, ensure_ascii=False))
    for v in VARIANTS:
        s = variant_summaries[v]
        print(f"  {v:16s} | B_sem={s['redundancy']['B_semantic_rel_dup']:3d} ({s['redundancy']['B_rate']*100:5.1f}%) | C_pat={s['redundancy']['C_repeated_pattern']:3d} | F_pw_ov={s['redundancy']['F_part_whole_overdesc']:3d} | all_prim={s['diversity']['all_primary_only_count']:3d} | imp_div={s['diversity']['improvable_diversity_count']:3d}")


if __name__ == '__main__':
    main()
