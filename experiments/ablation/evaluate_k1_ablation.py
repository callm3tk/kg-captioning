"""Diagnostic evaluation of E0-E4 and K1_final ablations (no COCO captions used)."""
import argparse
from kg_captioning import ROOT
from collections import Counter
import json
from pathlib import Path
import re

from kg_captioning.selection.content_selection import (
    META_SCENE_LABELS,
    PLACEHOLDER_LABELS,
    classify_predicate_salience,
)
from kg_captioning.graph.kg_ranking import SCENE_STUFF_LABELS, SURFACE_FURNITURE_LABELS

PLURALIA_TANTUM_SINGULARS = {'short', 'pant', 'jean', 'trouser', 'sunglass', 'scissor', 'goggle', 'eyeglass', 'headphone'}


def _is_bg_label(lbl):
    l = lbl.lower().strip()
    return l in META_SCENE_LABELS or l in SCENE_STUFF_LABELS or l in SURFACE_FURNITURE_LABELS


def _is_dynamic_action(pred):
    cat, _ = classify_predicate_salience(pred)
    return cat == 'dynamic_action'


def evaluate_folder(folder, base_graphs):
    folder = Path(folder)
    ranked_rows = {g['image_id']: g for g in map(json.loads, (folder / 'ranked_graphs.jsonl').open('rb'))}
    sel_rows = {g['image_id']: g for g in map(json.loads, (folder / 'selected_facts.jsonl').open('rb'))}
    k1_rows = [json.loads(l) for l in (folder / 'k1_captions.jsonl').open('rb')]

    m = Counter()
    times = []
    words = []
    merge_clusters = 0
    merge_unsafe = 0
    examples_fail_dyn = []

    for r in k1_rows:
        vid = r['image_id']
        m['total_images'] += 1
        status = r.get('generation_status', r.get('status'))
        if status != 'ok':
            m['errors'] += 1
            continue
        m['ok'] += 1
        cap = r.get('aggregated_caption') or r.get('caption') or ''
        words.append(len(cap.split()))
        if r.get('processing_time') is not None:
            times.append(r['processing_time'])

        base_g = base_graphs[vid]
        rk_g = ranked_rows[vid]
        sf = sel_rows[vid]

        base_obj_map = {o['object_id']: o for o in base_g['objects']}
        base_rel_set = {(x['subject_id'], x['predicate'], x['object_id']) for x in base_g['relationships']}

        rk_obj_map = {o['object_id']: o for o in rk_g['objects']}

        # 1. Background Primary Rate
        prim_id = sf.get('primary_object_id')
        if prim_id is not None and prim_id in rk_obj_map:
            if _is_bg_label(rk_obj_map[prim_id]['label']):
                m['bg_primary'] += 1

        # 2. Primary Entity Consistency (appears in F_REL_1 or existential entity 1)
        if sf.get('plan_type') == 'no_edge_existential':
            m['primary_consistent'] += 1
        elif sf.get('primary_relation'):
            pr = sf['primary_relation']
            if prim_id in (pr['subject_id'], pr['object_id']):
                m['primary_consistent'] += 1

        # 3. Dynamic Action Selection & Realization Rates (using valid non-placeholder base_g dynamic actions as fixed denominator!)
        base_dyn_edges = [
            e for e in base_g['relationships']
            if _is_dynamic_action(e['predicate'])
            and base_obj_map[e['subject_id']]['label'].lower().strip() not in PLACEHOLDER_LABELS
            and base_obj_map[e['object_id']]['label'].lower().strip() not in PLACEHOLDER_LABELS
        ]
        if base_dyn_edges:
            m['imgs_with_dyn'] += 1
            used_rels = r.get('used_relationships') or []
            if any(_is_dynamic_action(ur['predicate']) for ur in used_rels):
                m['imgs_selected_dyn'] += 1
                # Realization check: predicate surface appears in caption text
                if any(ur['predicate'].strip().lower().split()[0][:4] in cap.lower() for ur in used_rels if _is_dynamic_action(ur['predicate'])):
                    m['imgs_realized_dyn'] += 1
            else:
                if len(examples_fail_dyn) < 5:
                    examples_fail_dyn.append((vid, cap))

        # 4. Provenance, Unsupported Facts, and Direction Errors against base_g!
        for eid in r.get('used_object_ids') or []:
            ent_obj = rk_obj_map.get(eid)
            if not ent_obj:
                m['unsupported'] += 1
                continue
            alias_ids = [eid, *(ent_obj.get('alias_object_ids') or [])]
            if not all(aid in base_obj_map for aid in alias_ids):
                m['unsupported'] += 1
            allowed_attrs = {a for aid in alias_ids for a in (base_obj_map[aid].get('attributes') or [])}
            for attr in (r.get('used_attributes') or {}).get(str(eid), []):
                m['checked_facts'] += 1
                if attr not in allowed_attrs:
                    m['unsupported'] += 1

        for rel in r.get('used_relationships') or []:
            m['checked_facts'] += 1
            # Every source relationship_id must trace back to an exact base_g edge in the same canonical direction.
            s_aliases = {rel['subject_id'], *(rk_obj_map[rel['subject_id']].get('alias_object_ids') or [])}
            o_aliases = {rel['object_id'], *(rk_obj_map[rel['object_id']].get('alias_object_ids') or [])}
            if not any((sa, rel['predicate'], oa) in base_rel_set for sa in s_aliases for oa in o_aliases):
                m['dir_errors'] += 1

        # 5. Selected Fact Coverage
        s_facts = sf.get('facts') or []
        m['sel_facts'] += len(s_facts)
        m['cov_facts'] += len(r.get('covered_fact_ids') or [])

        # 6. Dedup precision proxy
        ds = rk_g.get('dedup_summary') or {}
        for cl in ds.get('clusters') or []:
            merge_clusters += 1
            all_ids = [cl['canonical_id'], *cl['alias_object_ids']]
            # Unsafe if any direct edge existed between cluster members in base_g
            if any((a, p, b) in base_rel_set for a in all_ids for b in all_ids for p in [rel['predicate'] for rel in base_g['relationships']]):
                merge_unsafe += 1

        # 7. Redundancy & Grammar Error Rate
        sents = [s.strip().lower() for s in cap.split('.') if s.strip()]
        if len(sents) != len(set(sents)) or re.search(r'\byoung little\b', cap, re.I):
            m['redundancy'] += 1

        has_garment_sing = any(
            re.search(rf'\b(a|an)\s+(?:[a-z]+\s+){{0,2}}{gs}(?:\.|,|\s+(?:is|has|was|wearing|holding|in|on|at|near|by|with|and|under|over|behind|next)\b)', cap, re.I)
            for gs in PLURALIA_TANTUM_SINGULARS
        )
        if (re.search(r'\b(a|an)\s+(a|an|the|his|her|their|its|my|our|your)\b', cap, re.I)
                or re.search(r'\b(is|are)\s+(is|are)\b', cap, re.I)
                or '  ' in cap
                or '..' in cap
                or has_garment_sing):
            m['grammar_errors'] += 1

    ok = max(1, m['ok'])
    dyn_denom = max(1, m['imgs_with_dyn'])
    return {
        'folder': folder.name,
        'total_images': m['total_images'],
        'ok_images': m['ok'],
        'background_primary_rate': round(m['bg_primary'] / ok, 4),
        'bg_primary_count': f"{m['bg_primary']}/{m['ok']}",
        'dynamic_action_selection_rate': round(m['imgs_selected_dyn'] / dyn_denom, 4),
        'dynamic_action_realization_rate': round(m['imgs_realized_dyn'] / dyn_denom, 4),
        'dynamic_action_counts': f"{m['imgs_selected_dyn']}/{m['imgs_with_dyn']}",
        'primary_entity_consistency': round(m['primary_consistent'] / ok, 4),
        'selected_fact_coverage': round(m['cov_facts'] / max(1, m['sel_facts']), 4),
        'unsupported_fact_rate': round(m['unsupported'] / max(1, m['checked_facts']), 6),
        'relationship_direction_errors': m['dir_errors'],
        'dedup_clusters': merge_clusters,
        'dedup_unsafe_merges': merge_unsafe,
        'redundancy_rate': round(m['redundancy'] / ok, 4),
        'redundancy_count': m['redundancy'],
        'grammar_error_rate': round(m['grammar_errors'] / ok, 4),
        'grammar_error_count': m['grammar_errors'],
        'avg_words': round(sum(words) / len(words), 2),
        'avg_time_ms': round(1000 * sum(times) / len(times), 3) if times else None,
        'missed_dyn_samples': examples_fail_dyn,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-graphs', type=Path, default=ROOT / 'data/processed/k1/E0_baseline/ranked_graphs.jsonl')
    parser.add_argument('folders', nargs='+', type=Path)
    args = parser.parse_args()
    base = {g['image_id']: g for g in map(json.loads, args.base_graphs.open('rb'))}
    results = [evaluate_folder(f, base) for f in args.folders]
    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
