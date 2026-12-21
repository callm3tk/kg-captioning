"""Comprehensive evaluation, regression analysis, independent validation, and charting for S0-S5."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import re

import ijson
from PIL import Image, ImageDraw, ImageFont

from kg_captioning.selection.content_selection import (
    META_SCENE_LABELS,
    PLACEHOLDER_LABELS,
    classify_predicate_salience,
    _canon_label_core,
    _canon_pred_core,
    _relation_semantic_kind,
)
from kg_captioning.graph.entity_dedup import deduplicate_entities
from kg_captioning.graph.kg_ranking import SCENE_STUFF_LABELS, SURFACE_FURNITURE_LABELS, dimensions, rank_graph
from kg_captioning.selection.content_selection import select_content
from kg_captioning.generation.rule_generator import generate_fragments
from kg_captioning.generation.content_aggregator import aggregate_content

from experiments import evaluation_paths
from kg_captioning import ROOT
CONFIGS = ['S0', 'S1', 'S2', 'S3', 'S4', 'S5_agg_only', 'S5']
ABLATION_SIX = ['S0', 'S1', 'S2', 'S3', 'S4', 'S5']
PLURALIA_TANTUM_SINGULARS = {'short', 'pant', 'jean', 'trouser', 'sunglass', 'scissor', 'goggle', 'eyeglass', 'headphone'}
MORPH_STEMS = {
    'ride': ('ride', 'riding', 'rides'),
    'eat': ('eat', 'eating', 'eats'),
    'eating': ('eat', 'eating'),
    'wearing': ('wear', 'wearing'),
    'wear': ('wear', 'wearing', 'wears'),
    'hold': ('hold', 'holding', 'holds'),
    'holding': ('hold', 'holding'),
    'carrying': ('carry', 'carrying'),
    'walking': ('walk', 'walking'),
    'running': ('run', 'running'),
    'playing': ('play', 'playing'),
    'watching': ('watch', 'watching'),
    'hitting': ('hit', 'hitting'),
    'writing': ('write', 'writing'),
    'sitting': ('sit', 'sitting'),
    'standing': ('stand', 'standing'),
    'lying': ('lie', 'lying'),
    'laying': ('lay', 'laying'),
    'flying': ('fly', 'flying'),
    'driving': ('drive', 'driving'),
    'swimming': ('swim', 'swimming'),
    'skating': ('skate', 'skating'),
    'skateboarding': ('skateboard', 'skateboarding'),
    'skiing': ('ski', 'skiing'),
    'surfing': ('surf', 'surfing'),
}


def _o_usable(lbl):
    t = ' '.join(str(lbl).lower().split())
    return bool(t and t not in PLACEHOLDER_LABELS and re.search(r'[a-z0-9]', t))


def _is_dyn(pred):
    return classify_predicate_salience(pred)[0] == 'dynamic_action'


def _dyn_realized_morph(pred, caption):
    first = pred.strip().lower().split()[0] if pred.strip() else ''
    cap_l = (caption or '').lower()
    if not first:
        return False
    forms = MORPH_STEMS.get(first)
    if forms:
        return any(re.search(rf'\b{re.escape(f)}', cap_l) for f in forms)
    stem = first[:-1] if first.endswith('e') and len(first) > 3 else first[:4]
    return stem in cap_l


def _is_bg_primary_lbl(lbl):
    l = lbl.lower().strip()
    return l in META_SCENE_LABELS or l in SCENE_STUFF_LABELS or l in SURFACE_FURNITURE_LABELS


def _schema_errors(k1_row):
    req = {
        'image_id', 'ranking_method', 'ranked_objects', 'selected_facts',
        'applied_rules', 'generated_fragments', 'aggregated_caption',
        'covered_fact_ids', 'uncovered_fact_ids', 'fact_provenance',
        'generation_status', 'processing_time',
    }
    return 0 if req <= set(k1_row.keys()) else 1


def _compute_attr_red(entities_dict, caption):
    issues = []
    if re.search(r'\byoung little\b|\blittle young\b|\blarge big\b|\bbig large\b', caption or '', re.I):
        issues.append('lexical_age_size_pair')
    for ent in (entities_dict or {}).values():
        attrs = [a.lower().strip() for a in (ent.get('selected_attributes') or [])]
        lbl_tokens = set(re.findall(r'[a-z]+', str(ent.get('label', '')).lower()))
        norm_attrs = [a.replace('grey', 'gray').replace('woods', 'wooden').replace('wood', 'wooden') for a in attrs]
        if len(norm_attrs) != len(set(norm_attrs)):
            issues.append('norm_dup')
        for a, na in zip(attrs, norm_attrs):
            atoks = set(re.findall(r'[a-z]+', na))
            ltoks = {t.replace('grey', 'gray') for t in lbl_tokens}
            if atoks & ltoks:
                issues.append('attr_label_overlap')
    return issues


def _compute_sent_red(caption):
    if not caption:
        return []
    sents = [s.strip().lower().rstrip('.') for s in caption.split('.') if s.strip()]
    issues = []
    if len(sents) != len(set(sents)):
        issues.append('exact_dup_sent')
    stop = {'a', 'an', 'the', 'is', 'are', 'there', 'in', 'on', 'at', 'of', 'with', 'to'}
    tok_sets = [set(re.findall(r'[a-z]+', s)) - stop for s in sents]
    for i in range(len(tok_sets)):
        for j in range(i + 1, len(tok_sets)):
            if not tok_sets[i] or not tok_sets[j]:
                continue
            jacc = len(tok_sets[i] & tok_sets[j]) / len(tok_sets[i] | tok_sets[j])
            if jacc >= 0.75:
                issues.append(f'high_jaccard:{round(jacc, 2)}')
    return issues


def _compute_grammar_errors(caption):
    if not caption:
        return []
    errs = []
    for gs in PLURALIA_TANTUM_SINGULARS:
        if re.search(rf'\b(a|an)\s+(?:[a-z]+\s+){{0,2}}{gs}(?:\.|,|\s+(?:is|has|was|wearing|holding|in|on|at|near|by|with|and|under|over|behind|next)\b)', caption, re.I):
            errs.append(f'pluralia_sing:{gs}')
    if re.search(r'\b(a|an)\s+(a|an|the|his|her|their|its|my|our|your)\b', caption, re.I):
        errs.append('double_article')
    if re.search(r'\b(is|are)\s+(is|are)\b', caption, re.I):
        errs.append('double_copula')
    if '  ' in caption:
        errs.append('double_space')
    if '..' in caption:
        errs.append('double_dot')
    if re.search(r'\.[a-z ]', caption) and re.search(r'[a-z]+\.\s+[a-z]', caption):
        # e.g. trailing dot inside attribute like "white. lettering."
        if re.search(r'\b[a-z]+\.\s+[a-z]', caption):
            errs.append('mid_sentence_period_in_np')
    if re.search(r'\byoung little\b|\blittle young\b', caption, re.I):
        errs.append('young_little')
    return errs


def _unnatural_with_count(caption):
    if not caption:
        return []
    sents = [s.strip() for s in caption.split('.') if s.strip()]
    hits = []
    for s in sents:
        sl = s.lower()
        if re.search(r'\b(?:is|are)\s+with\b', sl):
            hits.append(('copula_is_with', s))
    return hits


def _repeated_subject_in_caption(caption):
    if not caption:
        return 0
    sents = [s.strip() for s in caption.split('.') if s.strip()]
    if len(sents) < 2:
        return 0
    heads = []
    for s in sents:
        m = re.match(r'^((?:a|an|the)\s+[a-z0-9\-]+|[a-z]+s)\s+(?:is|are|has|have|holding|wearing|[a-z]+s\b)', s.lower())
        if m:
            h = re.sub(r'^(a|an|the)\s+', '', m.group(1))
            heads.append(h)
    return int(len(heads) >= 2 and len(heads) != len(set(heads)))


def _is_strict_pw(rel, obj_map):
    s_lbl = obj_map[rel['subject_id']]['label'].lower().strip()
    o_lbl = obj_map[rel['object_id']]['label'].lower().strip()
    cat, _ = classify_predicate_salience(rel['predicate'])
    return _relation_semantic_kind(rel['predicate'], s_lbl, o_lbl, cat) == 'part_whole'


def evaluate_run(folder, base_graphs):
    folder = Path(folder)
    ranked_rows = {g['image_id']: g for g in map(json.loads, (folder / 'ranked_graphs.jsonl').open('rb'))}
    sel_rows = {g['image_id']: g for g in map(json.loads, (folder / 'selected_facts.jsonl').open('rb'))}
    k1_rows = {g['image_id']: g for g in map(json.loads, (folder / 'k1_captions.jsonl').open('rb'))}

    c = Counter()
    lists = defaultdict(list)
    per_image = {}
    dyn_missed_ids = []
    dyn_unreal_4c_ids = []
    dyn_unreal_morph_ids = []
    sem_dup_ids = []
    pw_overdesc_ids = []
    grammar_err_ids = []
    is_with_ids = []

    for vid in sorted(k1_rows.keys()):
        r = k1_rows[vid]
        sf = sel_rows[vid]
        rk = ranked_rows[vid]
        bg = base_graphs[vid]

        c['total_images'] += 1
        c['schema_errors'] += _schema_errors(r)
        status = r.get('generation_status')
        if status != 'ok':
            c['empty_or_error'] += 1
            if sf.get('error_reason') == 'empty_graph':
                c['empty_graphs'] += 1
            per_image[vid] = dict(image_id=vid, status='error', error_reason=sf.get('error_reason'), caption=None)
            continue
        c['ok_images'] += 1

        cap = r.get('aggregated_caption') or ''
        words = len(cap.split())
        lists['words'].append(words)
        if r.get('processing_time') is not None:
            lists['times_ms'].append(r['processing_time'] * 1000.0)

        om = {o['object_id']: o for o in rk['objects']}
        bm = {o['object_id']: o for o in bg['objects']}
        bbox_map = {o['object_id']: o.get('bbox') for o in rk['objects']}
        base_rel_set = {(x['subject_id'], x['predicate'], x['object_id']) for x in bg['relationships']}
        usable_ranked = [row for row in rk['ranking'] if _o_usable(om[row['object_id']]['label'])]

        sel_rels = sf.get('selected_relations') or []
        used_rels = r.get('used_relationships') or []
        used_oids = r.get('used_object_ids') or []
        prim_id = sf.get('primary_object_id')
        frags = r.get('generated_fragments') or []
        sents = [s.strip() for s in cap.split('.') if s.strip()]

        lists['sel_rels'].append(len(sel_rels))
        lists['frag_count'].append(len(frags))
        lists['sent_count'].append(len(sents))

        # Background primary
        if prim_id in om and _is_bg_primary_lbl(om[prim_id]['label']):
            c['bg_primary'] += 1

        # Fact coverage, provenance, unsupported, direction
        s_facts = sf.get('facts') or []
        cov_fids = r.get('covered_fact_ids') or []
        c['sel_facts'] += len(s_facts)
        c['cov_facts'] += len(cov_fids)
        prov = r.get('fact_provenance') or {}
        c['prov_expected'] += len(s_facts)
        c['prov_present'] += sum(1 for f in s_facts if f['fact_id'] in prov)

        for eid in used_oids:
            ent = om.get(eid)
            if not ent:
                c['unsupported'] += 1
                continue
            aliases = [eid, *(ent.get('alias_object_ids') or [])]
            if not all(a in bm for a in aliases):
                c['unsupported'] += 1
            allowed = {a for aid in aliases for a in (bm[aid].get('attributes') or [])}
            for attr in (r.get('used_attributes') or {}).get(str(eid), []):
                c['checked_facts'] += 1
                if attr not in allowed:
                    c['unsupported'] += 1

        for ur in used_rels:
            c['checked_facts'] += 1
            sa_set = {ur['subject_id'], *(om[ur['subject_id']].get('alias_object_ids') or [])}
            oa_set = {ur['object_id'], *(om[ur['object_id']].get('alias_object_ids') or [])}
            if not any((sa, ur['predicate'], oa) in base_rel_set for sa in sa_set for oa in oa_set):
                c['dir_errors'] += 1

        # Dynamic action selection & realization (baseline valid base_g dynamic actions)
        base_dyn = [
            e for e in bg['relationships']
            if _is_dyn(e['predicate']) and _o_usable(bm[e['subject_id']]['label']) and _o_usable(bm[e['object_id']]['label'])
        ]
        img_has_dyn = bool(base_dyn)
        img_sel_dyn = False
        img_real_4c = False
        img_real_morph = False
        if img_has_dyn:
            c['imgs_with_dyn'] += 1
            dyn_sel = [ur for ur in used_rels if _is_dyn(ur['predicate'])]
            if dyn_sel:
                img_sel_dyn = True
                c['imgs_selected_dyn'] += 1
                if any(ur['predicate'].strip().lower().split()[0][:4] in cap.lower() for ur in dyn_sel):
                    img_real_4c = True
                    c['imgs_realized_dyn_4c'] += 1
                else:
                    dyn_unreal_4c_ids.append((vid, cap))
                if any(_dyn_realized_morph(ur['predicate'], cap) for ur in dyn_sel):
                    img_real_morph = True
                    c['imgs_realized_dyn_morph'] += 1
                else:
                    dyn_unreal_morph_ids.append((vid, cap))
            else:
                dyn_missed_ids.append(vid)

        # Redundancy A..F
        has_sem_dup = 0
        has_sem_same_subj = 0
        has_rep_pattern = 0
        has_pw_overdesc = 0
        attr_issues = _compute_attr_red(sf.get('entities'), cap)
        sent_issues = _compute_sent_red(cap)
        gram_issues = _compute_grammar_errors(cap)
        is_with_hits = _unnatural_with_count(cap)
        rep_subj = _repeated_subject_in_caption(cap)

        if attr_issues:
            c['D_attr_redundancy'] += 1
        if sent_issues:
            c['E_sentence_redundancy'] += 1
        if gram_issues:
            c['grammar_errors'] += 1
            grammar_err_ids.append((vid, gram_issues, cap))
        if is_with_hits:
            c['unnatural_with'] += 1
            is_with_ids.append((vid, cap))
        c['repeated_subject'] += rep_subj

        if sel_rels:
            c['edged_ok'] += 1
            if sf.get('plan_type') == 'multi_relation':
                c['multi_rel_imgs'] += 1
                if len(sents) < len(frags):
                    c['multi_rel_aggregated'] += 1

            exact_sigs = [(x['subject_id'], x['predicate'], x['object_id']) for x in sel_rels]
            exact_undir = [tuple(sorted((x['subject_id'], x['object_id']))) + (_canon_pred_core(x['predicate']),) for x in sel_rels]
            c['A_exact_rel_dup'] += int(len(exact_sigs) != len(set(exact_sigs)) or len(exact_undir) != len(set(exact_undir)))

            sem_s = [(x['subject_id'], _canon_pred_core(x['predicate']), _canon_label_core(om[x['object_id']]['label'])) for x in sel_rels]
            sem_o = [(_canon_label_core(om[x['subject_id']]['label']), _canon_pred_core(x['predicate']), x['object_id']) for x in sel_rels]
            sem_b = [(_canon_label_core(om[x['subject_id']]['label']), _canon_pred_core(x['predicate']), _canon_label_core(om[x['object_id']]['label'])) for x in sel_rels]
            has_sem_same_subj = int(len(sem_s) != len(set(sem_s)))
            has_sem_dup = int(has_sem_same_subj or len(sem_o) != len(set(sem_o)) or len(sem_b) != len(set(sem_b)))
            c['B_semantic_rel_dup'] += has_sem_dup
            c['B_same_subj_same_pred_obj_lbl'] += has_sem_same_subj
            if has_sem_dup:
                sem_dup_ids.append(vid)

            # C. repeated pattern (coarse)
            pat_sigs = [(_relation_semantic_kind(x['predicate'], om[x['subject_id']]['label'], om[x['object_id']]['label'], x['predicate_category']), _canon_pred_core(x['predicate']), _canon_label_core(om[x['object_id']]['label'])) for x in sel_rels]
            # Wait: also keep audit-compatible coarse pattern signature on predicates
            coarse_cats = []
            for x in sel_rels:
                s_c = _canon_label_core(om[x['subject_id']]['label'])
                o_c = _canon_label_core(om[x['object_id']]['label'])
                coarse_cats.append((x['predicate_category'], _canon_pred_core(x['predicate']), o_c))
            pat2 = [(x['predicate_category'], _canon_pred_core(x['predicate'])) for x in sel_rels]
            has_rep_pattern = int(any(v >= 2 for v in Counter(pat2).values()))
            c['C_repeated_pattern'] += has_rep_pattern

            # F. Strict Part-Whole Overdescription (>=2 part_whole edges AND valid non-part edge unselected)
            pw_rels = [x for x in sel_rels if _is_strict_pw(x, om)]
            sel_keys = {(x['subject_id'], x['predicate'], x['object_id']) for x in sel_rels}
            unselected_valid = [
                e for e in rk['relationships']
                if (e['subject_id'], e['predicate'], e['object_id']) not in sel_keys
                and _o_usable(om[e['subject_id']]['label']) and _o_usable(om[e['object_id']]['label'])
                and om[e['subject_id']]['label'].lower().strip() not in META_SCENE_LABELS
                and om[e['object_id']]['label'].lower().strip() not in META_SCENE_LABELS
            ]
            has_alt_non_pw = any(not _is_strict_pw(e, om) for e in unselected_valid)
            if len(pw_rels) >= 2:
                c['F_part_whole_multi'] += 1
                if has_alt_non_pw:
                    has_pw_overdesc = 1
                    c['F_part_whole_overdesc'] += 1
                    pw_overdesc_ids.append(vid)

            # Diversity (exclusively over edged_ok!)
            uniq_ent = len(used_oids)
            uniq_types = len({_canon_label_core(om[eid]['label']) for eid in used_oids if eid in om})
            uniq_preds = len({_canon_pred_core(x['predicate']) for x in sel_rels})
            prim_rels = sum(1 for x in sel_rels if prim_id in (x['subject_id'], x['object_id']))
            prim_ratio = prim_rels / len(sel_rels)
            top3_ids = {row['object_id'] for row in usable_ranked[:3]}
            top5_ids = {row['object_id'] for row in usable_ranked[:5]}

            rep_sp = int(len(sel_rels) >= 2 and len([(x['subject_id'], _canon_pred_core(x['predicate'])) for x in sel_rels]) != len(set([(x['subject_id'], _canon_pred_core(x['predicate'])) for x in sel_rels])))
            has_unsel_distinct = any(
                e['subject_id'] not in used_oids and e['object_id'] not in used_oids and not _is_strict_pw(e, om)
                for e in unselected_valid
            )
            imp_div = int((has_sem_dup or rep_sp or has_pw_overdesc) and (has_alt_non_pw or has_unsel_distinct))

            lists['uniq_ent'].append(uniq_ent)
            lists['uniq_types'].append(uniq_types)
            lists['uniq_preds'].append(uniq_preds)
            lists['prim_ratio'].append(prim_ratio)
            lists['non_prim_ratio'].append(1.0 - prim_ratio)
            lists['top3_cov'].append(len(top3_ids & set(used_oids)) / max(1, len(top3_ids)))
            lists['top5_cov'].append(len(top5_ids & set(used_oids)) / max(1, len(top5_ids)))
            c['all_primary_only'] += int(prim_rels == len(sel_rels))
            c['rep_obj_lbl'] += int(uniq_ent > uniq_types)
            c['improvable_diversity'] += imp_div
        else:
            c['no_edge_ok'] += 1

        per_image[vid] = dict(
            image_id=vid,
            status='ok',
            caption=cap,
            primary_object_id=prim_id,
            primary_label=om[prim_id]['label'] if prim_id in om else '',
            rel_triples=[(x['subject_id'], x['predicate'], x['object_id']) for x in sel_rels],
            has_base_dyn=img_has_dyn,
            sel_dyn=img_sel_dyn,
            real_dyn_4c=img_real_4c,
            real_dyn_morph=img_real_morph,
            sem_dup=has_sem_dup,
            sem_same_subj=has_sem_same_subj,
            rep_pattern=has_rep_pattern,
            pw_overdesc=has_pw_overdesc,
            attr_red=int(bool(attr_issues)),
            sent_red=int(bool(sent_issues)),
            grammar_err=int(bool(gram_issues)),
            unnatural_with=int(bool(is_with_hits)),
            rep_subj=rep_subj,
            n_rels=len(sel_rels),
            cov_facts=len(cov_fids),
            sel_facts=len(s_facts),
            uniq_types=len({_canon_label_core(om[eid]['label']) for eid in used_oids if eid in om}),
        )

    ok = max(1, c['ok_images'])
    edged = max(1, c['edged_ok'])
    dyn_d = max(1, c['imgs_with_dyn'])
    multi_d = max(1, c['multi_rel_imgs'])
    metrics = dict(
        config=folder.name,
        reliability=dict(
            total_images=c['total_images'],
            successful_captions=c['ok_images'],
            empty_graphs=c['empty_graphs'],
            schema_errors=c['schema_errors'],
            avg_time_ms=round(sum(lists['times_ms']) / max(1, len(lists['times_ms'])), 3),
            avg_caption_words=round(sum(lists['words']) / ok, 3),
            avg_selected_relationships=round(sum(lists['sel_rels']) / ok, 4),
        ),
        redundancy=dict(
            A_exact_rel_dup=c['A_exact_rel_dup'],
            B_semantic_rel_dup=c['B_semantic_rel_dup'],
            B_rate_ok=round(c['B_semantic_rel_dup'] / ok, 4),
            B_same_subj_same_pred_obj_lbl=c['B_same_subj_same_pred_obj_lbl'],
            C_repeated_pattern=c['C_repeated_pattern'],
            C_rate_ok=round(c['C_repeated_pattern'] / ok, 4),
            D_attr_redundancy=c['D_attr_redundancy'],
            E_sentence_redundancy=c['E_sentence_redundancy'],
            E_rate_ok=round(c['E_sentence_redundancy'] / ok, 4),
            F_part_whole_multi=c['F_part_whole_multi'],
            F_part_whole_overdesc=c['F_part_whole_overdesc'],
            F_overdesc_rate_ok=round(c['F_part_whole_overdesc'] / ok, 4),
        ),
        diversity=dict(
            edged_denom=c['edged_ok'],
            mean_unique_entity_count=round(sum(lists['uniq_ent']) / edged, 4),
            mean_unique_entity_type_count=round(sum(lists['uniq_types']) / edged, 4),
            mean_unique_predicate_count=round(sum(lists['uniq_preds']) / edged, 4),
            mean_primary_object_rel_ratio=round(sum(lists['prim_ratio']) / edged, 4),
            primary_only_count=c['all_primary_only'],
            primary_only_rate=round(c['all_primary_only'] / edged, 4),
            mean_top3_object_coverage=round(sum(lists['top3_cov']) / edged, 4),
            mean_top5_object_coverage=round(sum(lists['top5_cov']) / edged, 4),
            mean_non_primary_rel_ratio=round(sum(lists['non_prim_ratio']) / edged, 4),
            repeated_object_label_rate=round(c['rep_obj_lbl'] / edged, 4),
            improvable_diversity_count=c['improvable_diversity'],
            improvable_diversity_rate=round(c['improvable_diversity'] / edged, 4),
        ),
        preservation=dict(
            dyn_denom=c['imgs_with_dyn'],
            dynamic_action_selected=c['imgs_selected_dyn'],
            dynamic_action_selection_rate=round(c['imgs_selected_dyn'] / dyn_d, 4),
            dynamic_action_realized_4char=c['imgs_realized_dyn_4c'],
            dynamic_action_realization_4char_rate=round(c['imgs_realized_dyn_4c'] / dyn_d, 4),
            dynamic_action_realized_morph=c['imgs_realized_dyn_morph'],
            dynamic_action_realization_morph_rate=round(c['imgs_realized_dyn_morph'] / dyn_d, 4),
            background_primary_count=c['bg_primary'],
            background_primary_rate=round(c['bg_primary'] / ok, 4),
            selected_fact_coverage=round(c['cov_facts'] / max(1, c['sel_facts']), 6),
            unsupported_facts=c['unsupported'],
            relationship_direction_errors=c['dir_errors'],
            provenance_coverage=round(c['prov_present'] / max(1, c['prov_expected']), 6),
            dyn_missed_ids=dyn_missed_ids,
        ),
        language=dict(
            repeated_subject_count=c['repeated_subject'],
            repeated_subject_rate=round(c['repeated_subject'] / ok, 4),
            repeated_sentence_count=c['E_sentence_redundancy'],
            grammar_errors=c['grammar_errors'],
            grammar_error_rate=round(c['grammar_errors'] / ok, 4),
            unnatural_with_count=c['unnatural_with'],
            unnatural_with_rate=round(c['unnatural_with'] / ok, 4),
            aggregation_success_count=c['multi_rel_aggregated'],
            multi_rel_count=c['multi_rel_imgs'],
            aggregation_success_rate=round(c['multi_rel_aggregated'] / multi_d, 4),
            mean_fragment_count=round(sum(lists['frag_count']) / ok, 3),
            mean_sentence_count=round(sum(lists['sent_count']) / ok, 3),
            is_with_samples=is_with_ids[:10],
            grammar_err_samples=grammar_err_ids[:10],
        ),
    )
    return metrics, per_image


def analyze_regression(s0_imgs, sx_imgs):
    c = Counter()
    outcomes = Counter()
    dyn_lost_ids, dyn_gained_ids = [], []
    degraded_ids, inspect_ids = [], []

    for vid in sorted(s0_imgs.keys()):
        a = s0_imgs[vid]
        b = sx_imgs[vid]
        if a['status'] != 'ok' or b['status'] != 'ok':
            outcomes['unchanged'] += 1
            continue
        cap_chg = int(a['caption'] != b['caption'])
        prim_chg = int(a['primary_object_id'] != b['primary_object_id'])
        rel_chg = int(a['rel_triples'] != b['rel_triples'])
        c['caption_changed'] += cap_chg
        c['primary_changed'] += prim_chg
        c['selected_facts_changed'] += rel_chg

        red_a = a['sem_dup'] + a['pw_overdesc'] + a['sent_red'] + a['attr_red']
        red_b = b['sem_dup'] + b['pw_overdesc'] + b['sent_red'] + b['attr_red']
        if red_b < red_a:
            c['redundancy_decreased'] += 1
        elif red_b > red_a:
            c['redundancy_increased'] += 1

        if a['sel_dyn'] and not b['sel_dyn']:
            c['dynamic_action_lost'] += 1
            dyn_lost_ids.append(vid)
        elif not a['sel_dyn'] and b['sel_dyn']:
            c['dynamic_action_gained'] += 1
            dyn_gained_ids.append(vid)

        if b['grammar_err'] < a['grammar_err'] or b['unnatural_with'] < a['unnatural_with']:
            c['language_improved'] += 1
        if b['cov_facts'] < a['sel_facts'] or b['n_rels'] < a['n_rels']:
            if b['n_rels'] < a['n_rels'] and red_b >= red_a and b['pw_overdesc'] >= a['pw_overdesc']:
                c['coverage_or_rels_decreased_without_red_drop'] += 1

        # Conservative outcome bucket (strictly flagged as automated heuristic proxy)
        if not cap_chg:
            outcomes['unchanged'] += 1
        elif a['sel_dyn'] and not b['sel_dyn'] or b['grammar_err'] > a['grammar_err']:
            outcomes['potentially_degraded_proxy'] += 1
            degraded_ids.append(vid)
        elif red_b > red_a:
            outcomes['potentially_degraded_proxy'] += 1
            degraded_ids.append(vid)
        elif red_b < red_a or b['unnatural_with'] < a['unnatural_with'] or b['grammar_err'] < a['grammar_err'] or b['sel_dyn'] > a['sel_dyn']:
            if b['n_rels'] < a['n_rels'] and b['uniq_types'] < a['uniq_types']:
                outcomes['mixed_proxy'] += 1
                inspect_ids.append(vid)
            else:
                outcomes['improved_proxy'] += 1
        elif b['n_rels'] == a['n_rels'] and b['uniq_types'] >= a['uniq_types']:
            outcomes['requires_inspection'] += 1
            inspect_ids.append(vid)
        else:
            outcomes['mixed_proxy'] += 1
            inspect_ids.append(vid)

    return dict(
        counts=dict(c),
        outcomes_proxy=dict(outcomes),
        dyn_lost_ids=dyn_lost_ids,
        dyn_gained_ids=dyn_gained_ids,
        degraded_ids=degraded_ids[:20],
        inspect_ids=inspect_ids[:20],
    )


def _load_font(size, bold=False):
    for name in (['segoeuib.ttf', 'arialbd.ttf'] if bold else ['segoeui.ttf', 'arial.ttf']):
        fp = Path(r'C:\Windows\Fonts') / name
        if fp.is_file():
            return ImageFont.truetype(str(fp), size)
    return ImageFont.load_default()


def draw_grouped_bar(path, title, subtitle, x_labels, series, y_max, y_suffix='%'):
    W, H = 1280, 720
    img = Image.new('RGB', (W, H), '#ffffff')
    d = ImageDraw.Draw(img)
    f_title, f_sub, f_lbl, f_val = _load_font(25, True), _load_font(15), _load_font(15), _load_font(13, True)
    d.text((60, 22), title, fill='#0f172a', font=f_title)
    d.text((60, 56), subtitle, fill='#475569', font=f_sub)
    left, top, right, bottom = 95, 130, W - 50, H - 110
    ch, cw = bottom - top, right - left
    for tick in range(6):
        val = y_max * tick / 5.0
        y = int(bottom - (tick / 5.0) * ch)
        d.line([(left, y), (right, y)], fill='#e2e8f0', width=1)
        t_str = f'{val:.0f}{y_suffix}' if y_max >= 5 else f'{val:.2f}{y_suffix}'
        d.text((16, y - 9), t_str, fill='#475569', font=f_lbl)
    d.line([(left, bottom), (right, bottom)], fill='#334155', width=2)
    d.line([(left, top), (left, bottom)], fill='#334155', width=2)
    palette = ['#64748b', '#0ea5e9', '#10b981', '#f59e0b', '#8b5cf6', '#ef4444']
    n_cat, n_ser = len(x_labels), len(series)
    grp_w = cw / max(1, n_cat)
    bar_w = max(10, int((grp_w * 0.72) / max(1, n_ser)))
    lx = left
    for s_idx, (s_name, _) in enumerate(series):
        col = palette[s_idx % len(palette)]
        d.rectangle([lx, 92, lx + 16, 108], fill=col)
        d.text((lx + 22, 90), s_name, fill='#1e293b', font=f_lbl)
        lx += max(150, len(s_name) * 10 + 44)
    for c_idx, cat in enumerate(x_labels):
        gx = left + c_idx * grp_w + (grp_w - n_ser * bar_w) / 2
        d.text((int(left + c_idx * grp_w + grp_w * 0.14), bottom + 14), cat, fill='#0f172a', font=f_lbl)
        for s_idx, (_, vals) in enumerate(series):
            v = vals[c_idx]
            bh = min(ch, max(1, int((v / max(1e-9, y_max)) * ch))) if v > 0 else 0
            x0, x1, y0 = int(gx + s_idx * bar_w), int(gx + s_idx * bar_w + bar_w - 3), bottom - bh
            if bh > 0:
                d.rectangle([x0, y0, x1, bottom], fill=palette[s_idx % len(palette)])
            v_str = f'{v:.1f}' if y_max >= 5 else f'{v:.2f}'
            d.text((x0, max(top - 16, y0 - 17)), v_str, fill='#334155', font=f_val)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)


def extract_case(vid, s0_row, s5_row, s5_sf, s5_rk, regions, coco_refs):
    om = {o['object_id']: o for o in s5_rk['objects']}
    prim = s5_sf.get('primary_object_id')
    return {
        'image_id': vid,
        's0_caption': s0_row.get('aggregated_caption'),
        's5_caption': s5_row.get('aggregated_caption'),
        'primary_object': f"{prim} ({om[prim]['label']})" if prim in om else None,
        's0_relations': [f"{r['subject_id']} --{r['predicate']}--> {r['object_id']}" for r in (s0_row.get('used_relationships') or [])],
        's5_relations': [f"{r['subject_id']} --{r['predicate']}--> {r['object_id']}" for r in (s5_row.get('used_relationships') or [])],
        's5_selected_score_breakdowns': [r.get('score_breakdown') for r in (s5_sf.get('selected_relations') or [])],
        's5_candidate_trace': s5_sf.get('candidate_trace') or [],
        's5_applied_rules': [r['rule_id'] for r in (s5_row.get('applied_rules') or [])],
        's5_provenance': s5_row.get('fact_provenance') or {},
        'region_descriptions_sample': [x['phrase'] for x in regions[:6]],
        'coco_references': [c['caption'] for c in coco_refs],
    }


def main():
    runs, out_dir = evaluation_paths(__doc__)
    selection = runs / 'selection_ablation'
    dev_base = {g['image_id']: g for g in map(json.loads, (runs / 'E0_baseline/ranked_graphs.jsonl').open('rb'))}
    val_ids = set(json.loads((ROOT / 'data/manifests/val_vg_ids.json').read_text(encoding='utf-8'))['vg_image_ids'])
    mandatory_list = [2410647, 2410985, 2349545, 2361074, 2340944, 2353356, 2323372, 2414669, 2385306, 2357082, 2392372]
    needed_full_ids = val_ids | set(mandatory_list) | {2381242, 2369442, 2378083}
    val_base = {}
    norms = {}
    with (ROOT / 'data/processed/normalized/full/graphs.jsonl').open('rb') as f:
        for l in f:
            g = json.loads(l)
            vid = g['image_id']
            if vid in val_ids:
                val_base[vid] = g
            if vid in needed_full_ids:
                norms[vid] = g
            if len(val_base) == len(val_ids) and len(norms) >= len(needed_full_ids):
                break

    dev_metrics = {}
    dev_per_img = {}
    for cfg in CONFIGS:
        m, pi = evaluate_run(selection / cfg, dev_base)
        dev_metrics[cfg] = m
        dev_per_img[cfg] = pi

    regressions = {}
    for cfg in CONFIGS[1:]:
        regressions[cfg] = analyze_regression(dev_per_img['S0'], dev_per_img[cfg])

    val_metrics = {}
    val_per_img = {}
    for vcfg in ('val_S0', 'val_S5'):
        m, pi = evaluate_run(selection / vcfg, val_base)
        val_metrics[vcfg] = m
        val_per_img[vcfg] = pi
    val_reg = analyze_regression(val_per_img['val_S0'], val_per_img['val_S5'])

    # Save metrics summary
    metrics_payload = {
        'dev_500': dev_metrics,
        'dev_regressions_vs_S0': regressions,
        'val_500': val_metrics,
        'val_regression_S0_vs_S5': val_reg,
    }
    (out_dir / 'selection_ablation_metrics.json').write_text(json.dumps(metrics_payload, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')

    # Case studies: 11 mandatory + newly improved/regressed/inspect cases
    extra_ids = set(regressions['S5']['dyn_lost_ids'] + regressions['S5']['degraded_ids'][:8] + regressions['S5']['inspect_ids'][:8] + [2381242, 2369442, 2378083])
    all_case_ids = set(mandatory_list) | extra_ids
    missing_norms = [v for v in all_case_ids if v not in norms]
    if missing_norms:
        mset = set(missing_norms)
        with (ROOT / 'data/processed/normalized/full/graphs.jsonl').open('rb') as f:
            for l in f:
                g = json.loads(l)
                if g['image_id'] in mset:
                    norms[g['image_id']] = g
                    if len(norms) >= len(needed_full_ids) + len(missing_norms):
                        break

    sizes = dimensions()
    regions_map = {}
    with (ROOT / 'data/raw/region_descriptions.json').open('rb') as f:
        for item in ijson.items(f, 'item'):
            vid = item.get('id') or item.get('image_id')
            if vid in all_case_ids:
                regions_map[vid] = item.get('regions') or []
                if len(regions_map) == len(all_case_ids):
                    break
    coco_map = defaultdict(list)
    mc = ROOT / 'data/processed/alignment/matched_captions.jsonl'
    if mc.is_file():
        for line in mc.open('rb'):
            rec = json.loads(line)
            if rec['vg_image_id'] in all_case_ids:
                coco_map[rec['vg_image_id']].append(rec)

    s0_k1 = {r['image_id']: r for r in map(json.loads, (selection / 'S0/k1_captions.jsonl').open('rb'))}
    s5_k1 = {r['image_id']: r for r in map(json.loads, (selection / 'S5/k1_captions.jsonl').open('rb'))}
    s5_sf = {r['image_id']: r for r in map(json.loads, (selection / 'S5/selected_facts.jsonl').open('rb'))}
    s5_rk = {r['image_id']: r for r in map(json.loads, (selection / 'S5/ranked_graphs.jsonl').open('rb'))}

    def _build_case(vid):
        if vid in s0_k1:
            return extract_case(vid, s0_k1[vid], s5_k1[vid], s5_sf[vid], s5_rk[vid], regions_map.get(vid, []), coco_map.get(vid, []))
        rk = deduplicate_entities(rank_graph(norms[vid], sizes[vid], method='OR5I'))
        p0 = select_content(rk, selection_mode='salience', age_diminutive_filter=True)
        f0, r0 = generate_fragments(p0, grammar_fix=True)
        k0 = aggregate_content(p0, f0, r0, ranked_graph=rk)
        p5 = select_content(rk, selection_mode='salience', age_diminutive_filter=True,
                            semantic_redundancy_penalty=True, part_whole_penalty=True,
                            adaptive_primary_bonus=True, diversity_gain=True, lexical_fix=True)
        f5, r5 = generate_fragments(p5, grammar_fix=True, lexical_fix=True)
        k5 = aggregate_content(p5, f5, r5, ranked_graph=rk, coord_with_fix=True)
        return extract_case(vid, k0, k5, p5, rk, regions_map.get(vid, []), coco_map.get(vid, []))

    cases_out = {
        'mandatory_11': [_build_case(v) for v in mandatory_list],
        'aggregation_with_fixes': [_build_case(v) for v in (2381242, 2369442, 2378083)],
        'regression_or_inspect_samples': [_build_case(v) for v in sorted((extra_ids - {2381242, 2369442, 2378083}))[:12]],
    }
    (out_dir / 'selection_regression_cases.json').write_text(json.dumps(cases_out, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')

    # --- Generate 9 Thesis Charts ---
    ch = out_dir / 'charts'
    draw_grouped_bar(
        ch / 's0_s5_semantic_redundancy.png',
        '1. Semantic Redundancy across S0 - S5 (dev_500)',
        'Lower is better (%) across ok images (n=497)',
        ABLATION_SIX,
        [
            ('Semantic Rel Dup (%)', [dev_metrics[k]['redundancy']['B_rate_ok'] * 100 for k in ABLATION_SIX]),
            ('Same Subj+Pred+ObjLbl (count/5)', [dev_metrics[k]['redundancy']['B_same_subj_same_pred_obj_lbl'] / 5.0 for k in ABLATION_SIX]),
            ('Sentence Redundancy (%)', [dev_metrics[k]['redundancy']['E_rate_ok'] * 100 for k in ABLATION_SIX]),
        ],
        8.0, '%',
    )
    draw_grouped_bar(
        ch / 's0_s5_part_whole_overdesc.png',
        '2. Part-Whole Multi & Overdescription across S0 - S5 (dev_500)',
        'Lower is better (image count out of 497 valid graphs)',
        ABLATION_SIX,
        [
            ('Part-Whole >=2 (imgs)', [float(dev_metrics[k]['redundancy']['F_part_whole_multi']) for k in ABLATION_SIX]),
            ('Part-Whole Overdescription (imgs)', [float(dev_metrics[k]['redundancy']['F_part_whole_overdesc']) for k in ABLATION_SIX]),
        ],
        30.0, '',
    )
    draw_grouped_bar(
        ch / 's0_s5_content_diversity.png',
        '3. Content Diversity across S0 - S5 (dev_500, edged n=484)',
        'Mean Unique Entity Types & Mean Unique Predicates per edged graph',
        ABLATION_SIX,
        [
            ('Unique Entity Types', [dev_metrics[k]['diversity']['mean_unique_entity_type_count'] for k in ABLATION_SIX]),
            ('Unique Predicates', [dev_metrics[k]['diversity']['mean_unique_predicate_count'] for k in ABLATION_SIX]),
            ('Top-3 Coverage (x5)', [dev_metrics[k]['diversity']['mean_top3_object_coverage'] * 5.0 for k in ABLATION_SIX]),
        ],
        5.5, '',
    )
    draw_grouped_bar(
        ch / 's0_s5_dynamic_action_preservation.png',
        '4. Dynamic Action Selection & Morphological Realization (S0 - S5)',
        'Higher is better (%) over base KG dynamic-action subset (n=237)',
        ABLATION_SIX,
        [
            ('Dynamic Action Selection (%)', [dev_metrics[k]['preservation']['dynamic_action_selection_rate'] * 100 for k in ABLATION_SIX]),
            ('Morphological Realization (%)', [dev_metrics[k]['preservation']['dynamic_action_realization_morph_rate'] * 100 for k in ABLATION_SIX]),
        ],
        105.0, '%',
    )
    draw_grouped_bar(
        ch / 's0_s5_primary_concentration.png',
        '5. Primary Object Concentration across S0 - S5 (dev_500, edged n=484)',
        'Lower indicates more balanced distribution beyond Primary Object (%)',
        ABLATION_SIX,
        [
            ('Primary Rel Ratio (%)', [dev_metrics[k]['diversity']['mean_primary_object_rel_ratio'] * 100 for k in ABLATION_SIX]),
            ('100% Primary-Only Images (%)', [dev_metrics[k]['diversity']['primary_only_rate'] * 100 for k in ABLATION_SIX]),
        ],
        80.0, '%',
    )
    draw_grouped_bar(
        ch / 's0_s5_sentence_redundancy_and_with.png',
        '6. Sentence Redundancy, Grammar Errors & Unnatural With-Clauses',
        'Count of affected images across dev_500 (n=497, lower is better)',
        ABLATION_SIX,
        [
            ('Sentence Redundancy', [float(dev_metrics[k]['language']['repeated_sentence_count']) for k in ABLATION_SIX]),
            ('Unnatural "is/are with"', [float(dev_metrics[k]['language']['unnatural_with_count']) for k in ABLATION_SIX]),
            ('Grammar Heuristic Errs', [float(dev_metrics[k]['language']['grammar_errors']) for k in ABLATION_SIX]),
        ],
        16.0, '',
    )
    draw_grouped_bar(
        ch / 's0_s5_regression_analysis.png',
        '7. Image-level Regression Comparison vs S0 (dev_500)',
        'Proxy outcomes relative to S0 across S1 - S5',
        ABLATION_SIX[1:],
        [
            ('Caption Changed', [float(regressions[k]['counts'].get('caption_changed', 0)) for k in ABLATION_SIX[1:]]),
            ('Improved (Proxy)', [float(regressions[k]['outcomes_proxy'].get('improved_proxy', 0)) for k in ABLATION_SIX[1:]]),
            ('Degraded (Proxy)', [float(regressions[k]['outcomes_proxy'].get('potentially_degraded_proxy', 0)) for k in ABLATION_SIX[1:]]),
        ],
        300.0, '',
    )
    draw_grouped_bar(
        ch / 's0_s5_processing_time.png',
        '8. Average Processing Time per Image (ms) across S0 - S5',
        'Pipeline runtime per image (dev_500)',
        ABLATION_SIX,
        [('Avg ms/img', [dev_metrics[k]['reliability']['avg_time_ms'] for k in ABLATION_SIX])],
        15.0, 'ms',
    )
    draw_grouped_bar(
        ch / 'dev_vs_val_comparison.png',
        '9. Development (dev_500) vs Independent Validation (val_500)',
        'S0 vs S5 generalization on unseen VG-COCO images',
        ['dev_S0', 'dev_S5', 'val_S0', 'val_S5'],
        [
            ('Sem Rel Dup (%)', [dev_metrics['S0']['redundancy']['B_rate_ok'] * 100, dev_metrics['S5']['redundancy']['B_rate_ok'] * 100, val_metrics['val_S0']['redundancy']['B_rate_ok'] * 100, val_metrics['val_S5']['redundancy']['B_rate_ok'] * 100]),
            ('Primary-Only (%)', [dev_metrics['S0']['diversity']['primary_only_rate'] * 100, dev_metrics['S5']['diversity']['primary_only_rate'] * 100, val_metrics['val_S0']['diversity']['primary_only_rate'] * 100, val_metrics['val_S5']['diversity']['primary_only_rate'] * 100]),
            ('Dyn Action Sel (/10 %)', [dev_metrics['S0']['preservation']['dynamic_action_selection_rate'] * 10, dev_metrics['S5']['preservation']['dynamic_action_selection_rate'] * 10, val_metrics['val_S0']['preservation']['dynamic_action_selection_rate'] * 10, val_metrics['val_S5']['preservation']['dynamic_action_selection_rate'] * 10]),
        ],
        45.0, '%',
    )

    print(json.dumps({
        k: {
            'B_sem_dup': f"{dev_metrics[k]['redundancy']['B_semantic_rel_dup']} ({dev_metrics[k]['redundancy']['B_same_subj_same_pred_obj_lbl']} same_subj)",
            'F_pw_overdesc': dev_metrics[k]['redundancy']['F_part_whole_overdesc'],
            'E_sent_red': dev_metrics[k]['language']['repeated_sentence_count'],
            'unnatural_with': dev_metrics[k]['language']['unnatural_with_count'],
            'gram_err': dev_metrics[k]['language']['grammar_errors'],
            'prim_only': f"{dev_metrics[k]['diversity']['primary_only_count']}/{dev_metrics[k]['diversity']['edged_denom']} ({dev_metrics[k]['diversity']['primary_only_rate']*100:.1f}%)",
            'uniq_types': dev_metrics[k]['diversity']['mean_unique_entity_type_count'],
            'dyn_sel': f"{dev_metrics[k]['preservation']['dynamic_action_selected']}/{dev_metrics[k]['preservation']['dyn_denom']}",
            'bg_prim': dev_metrics[k]['preservation']['background_primary_count'],
            'unsup_dir': f"{dev_metrics[k]['preservation']['unsupported_facts']}/{dev_metrics[k]['preservation']['relationship_direction_errors']}",
            'cov': dev_metrics[k]['preservation']['selected_fact_coverage'],
            'prov': dev_metrics[k]['preservation']['provenance_coverage'],
            'avg_words': dev_metrics[k]['reliability']['avg_caption_words'],
            'ms': dev_metrics[k]['reliability']['avg_time_ms'],
        }
        for k in CONFIGS
    }, indent=2))
    print('REGRESSION S5 vs S0:', json.dumps(regressions['S5'], indent=2))
    print('VALIDATION S0 vs S5:', json.dumps({'val_S0': val_metrics['val_S0'], 'val_S5': val_metrics['val_S5']}, indent=2))


if __name__ == '__main__':
    main()
