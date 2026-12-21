"""Rule-based Content Aggregation Engine for Complete K1 Captions (no LLM)."""
from kg_captioning.generation.template_rules import NORMALIZED_ACTION_MAP

SCHEMA_VERSION = 'k1-complete/2.0'
SAFE_SHARED_PRED_COORD = {'wear', 'hold', 'carrying', 'eating', 'has', 'with'}
PROX_GROUP = {'near', 'next to', 'beside', 'by'}


def be_verb(num):
    return 'are' if num == 'plural' else 'is'


def format_sentence(text):
    text = ' '.join(text.split())
    if not text:
        return ''
    text = text[0].upper() + text[1:]
    if not text.endswith('.'):
        text += '.'
    return text


def _np_for(entity_id, indef_np, def_np, mentioned_entities, capitalize=False):
    if entity_id in mentioned_entities:
        text = def_np
    else:
        mentioned_entities.add(entity_id)
        text = indef_np
    if capitalize and text:
        text = text[0].upper() + text[1:]
    return text


def _mod_ing(frag):
    p = frag['predicate_clean']
    return NORMALIZED_ACTION_MAP.get(p, p)


def _try_merge_pair(f1, f2, mentioned_entities, *, coord_with_fix=False):
    """Attempt a semantically safe rule-based merge of two fragments."""
    allowed_modes = (None, 'with') if coord_with_fix else (None,)
    if f1['special_mode'] not in allowed_modes or f2['special_mode'] not in allowed_modes:
        return None

    p1 = f1['predicate_clean']
    p2 = f2['predicate_clean']

    # 0. Coordinated 'with' clauses sharing subject_id (e.g. bear with X and Y).
    if coord_with_fix and f1['special_mode'] == 'with' and f2['special_mode'] == 'with':
        if f1['subject_id'] == f2['subject_id'] and f1['object_id'] != f2['object_id']:
            if f1['subject_id'] in mentioned_entities:
                subj = _np_for(f1['subject_id'], f1['subject_np_indef'], f1['subject_np_def'], mentioned_entities, capitalize=True)
                obj1 = _np_for(f1['object_id'], f1['object_np_indef'], f1['object_np_def'], mentioned_entities)
                obj2 = _np_for(f2['object_id'], f2['object_np_indef'], f2['object_np_def'], mentioned_entities)
                sentence = format_sentence(f"{subj} {be_verb(f1['subject_number'])} with {obj1} and {obj2}.")
            else:
                subj = _np_for(f1['subject_id'], f1['subject_np_indef'], f1['subject_np_def'], mentioned_entities)
                obj1 = _np_for(f1['object_id'], f1['object_np_indef'], f1['object_np_def'], mentioned_entities)
                obj2 = _np_for(f2['object_id'], f2['object_np_indef'], f2['object_np_def'], mentioned_entities)
                sentence = format_sentence(f"There {be_verb(f1['subject_number'])} {subj} with {obj1} and {obj2}.")
            return sentence, 'TR_AGG_SHARED_PRED_COORD'
        return None

    # 1. Shared subject & same safe predicate -> object NP coordination.
    if f1['subject_id'] == f2['subject_id'] and p1 == p2 and p1 in SAFE_SHARED_PRED_COORD and f1['object_id'] != f2['object_id']:
        subj = _np_for(f1['subject_id'], f1['subject_np_indef'], f1['subject_np_def'], mentioned_entities, capitalize=True)
        obj1 = _np_for(f1['object_id'], f1['object_np_indef'], f1['object_np_def'], mentioned_entities)
        obj2 = _np_for(f2['object_id'], f2['object_np_indef'], f2['object_np_def'], mentioned_entities)
        sentence = format_sentence(f"{subj} {f1['verb_phrase']} {obj1} and {obj2}.")
        return sentence, 'TR_AGG_SHARED_PRED_COORD'

    # 2. Subject participial/prepositional modifier + action/spatial clause.
    if f1['subject_id'] == f2['subject_id']:
        if (p2 in {'wear', 'hold', 'with', 'carrying'} and p1 not in {'wear', 'hold', 'with', 'carrying', 'has', 'of', 'and', 'says'}) or (
            coord_with_fix and p2 == 'with' and p1 not in {'with', 'has', 'of', 'and', 'says'}
        ):
            subj = _np_for(f1['subject_id'], f1['subject_np_indef'], f1['subject_np_def'], mentioned_entities, capitalize=True)
            obj2 = _np_for(f2['object_id'], f2['object_np_indef'], f2['object_np_def'], mentioned_entities)
            obj1 = _np_for(f1['object_id'], f1['object_np_indef'], f1['object_np_def'], mentioned_entities)
            sentence = format_sentence(f"{subj} {_mod_ing(f2)} {obj2} {f1['verb_phrase']} {obj1}.")
            return sentence, 'TR_2REL_SUBJ_MOD_ACTION'

        if p1 in {'wear', 'hold', 'with'} and (
            (p2.split()[0].endswith('ing') and p2 not in {'wearing', 'holding', 'carrying'})
            or (coord_with_fix and p1 == 'with' and p2 not in {'with', 'has', 'of', 'and', 'says'})
        ):
            subj = _np_for(f1['subject_id'], f1['subject_np_indef'], f1['subject_np_def'], mentioned_entities, capitalize=True)
            obj1 = _np_for(f1['object_id'], f1['object_np_indef'], f1['object_np_def'], mentioned_entities)
            obj2 = _np_for(f2['object_id'], f2['object_np_indef'], f2['object_np_def'], mentioned_entities)
            sentence = format_sentence(f"{subj} {_mod_ing(f1)} {obj1} {f2['verb_phrase']} {obj2}.")
            return sentence, 'TR_2REL_SUBJ_MOD_ACTION'

        if p1 in {'wear', 'hold'} and f2['predicate_category'] in {'specific_spatial', 'general_spatial'}:
            subj = _np_for(f1['subject_id'], f1['subject_np_indef'], f1['subject_np_def'], mentioned_entities, capitalize=True)
            obj1 = _np_for(f1['object_id'], f1['object_np_indef'], f1['object_np_def'], mentioned_entities)
            obj2 = _np_for(f2['object_id'], f2['object_np_indef'], f2['object_np_def'], mentioned_entities)
            sentence = format_sentence(f"{subj} {f1['verb_phrase']} {obj1} {f2['prep_surface']} {obj2}.")
            return sentence, 'TR_2REL_SUBJ_PRIMARY_LOC'

        if p1 in {'wear', 'hold'} and p2 in {'wear', 'hold', 'carrying'} and p1 != p2:
            subj = _np_for(f1['subject_id'], f1['subject_np_indef'], f1['subject_np_def'], mentioned_entities, capitalize=True)
            obj1 = _np_for(f1['object_id'], f1['object_np_indef'], f1['object_np_def'], mentioned_entities)
            obj2 = _np_for(f2['object_id'], f2['object_np_indef'], f2['object_np_def'], mentioned_entities)
            sentence = format_sentence(f"{subj} {f1['verb_phrase']} {obj1} and {_mod_ing(f2)} {obj2}.")
            return sentence, 'TR_2REL_SUBJ_COORD_ACTIONS'

    # 3. Object location/with extension: (S, V1, O1) + (O1, spatial|with, O2).
    if f1['special_mode'] is None and f1['object_id'] == f2['subject_id'] and (
        f2['predicate_category'] in {'specific_spatial', 'general_spatial'}
        or (coord_with_fix and p2 == 'with')
    ):
        if f2['object_id'] not in {f1['subject_id'], f1['object_id']}:
            if p1 != p2 and not (p1 in PROX_GROUP and p2 in PROX_GROUP):
                subj = _np_for(f1['subject_id'], f1['subject_np_indef'], f1['subject_np_def'], mentioned_entities, capitalize=True)
                obj1 = _np_for(f1['object_id'], f1['object_np_indef'], f1['object_np_def'], mentioned_entities)
                obj2 = _np_for(f2['object_id'], f2['object_np_indef'], f2['object_np_def'], mentioned_entities)
                prep = 'with' if p2 == 'with' else f2['prep_surface']
                sentence = format_sentence(f"{subj} {f1['verb_phrase']} {obj1} {prep} {obj2}.")
                return sentence, 'TR_2REL_OBJ_LOC_EXT'

    return None


def _render_single_fragment(frag, mentioned_entities):
    mode = frag['special_mode']
    sid = frag['subject_id']
    oid = frag['object_id']

    if mode == 'with':
        if sid in mentioned_entities:
            subj = _np_for(sid, frag['subject_np_indef'], frag['subject_np_def'], mentioned_entities, capitalize=True)
            obj = _np_for(oid, frag['object_np_indef'], frag['object_np_def'], mentioned_entities)
            return format_sentence(f'{subj} {be_verb(frag["subject_number"])} with {obj}.')
        subj = _np_for(sid, frag['subject_np_indef'], frag['subject_np_def'], mentioned_entities)
        obj = _np_for(oid, frag['object_np_indef'], frag['object_np_def'], mentioned_entities)
        return format_sentence(f'There {be_verb(frag["subject_number"])} {subj} with {obj}.')

    if mode == 'of':
        if sid in mentioned_entities:
            subj = _np_for(sid, frag['subject_np_indef'], frag['subject_np_def'], mentioned_entities, capitalize=True)
            obj = _np_for(oid, frag['object_np_indef'], frag['object_np_def'], mentioned_entities)
            return format_sentence(f'{subj} {be_verb(frag["subject_number"])} of {obj}.')
        subj = _np_for(sid, frag['subject_np_indef'], frag['subject_np_def'], mentioned_entities)
        obj = _np_for(oid, frag['object_np_indef'], frag['object_np_def'], mentioned_entities)
        return format_sentence(f'There {be_verb(frag["subject_number"])} {subj} of {obj}.')

    if mode == 'and':
        subj = _np_for(sid, frag['subject_np_indef'], frag['subject_np_def'], mentioned_entities, capitalize=True)
        obj = _np_for(oid, frag['object_np_indef'], frag['object_np_def'], mentioned_entities)
        return format_sentence(f'{subj} and {obj} are in the scene.')

    if mode == 'says':
        subj = _np_for(sid, frag['subject_np_indef'], frag['subject_np_def'], mentioned_entities, capitalize=True)
        mentioned_entities.add(oid)
        return format_sentence(f"{subj} {frag['verb_phrase']} \"{frag['quoted_text']}\".")

    subj = _np_for(sid, frag['subject_np_indef'], frag['subject_np_def'], mentioned_entities, capitalize=True)
    obj = _np_for(oid, frag['object_np_indef'], frag['object_np_def'], mentioned_entities)
    return format_sentence(f"{subj} {frag['verb_phrase']} {obj}.")


def aggregate_content(plan, fragments, applied_rules, ranked_graph=None, processing_time=None, *,
                      coord_with_fix=False, reorder_fragments=True):
    """Aggregate rule-generated fragments into a coherent, non-redundant Complete K1 caption."""
    image_id = plan['image_id']
    ranked_objects = [
        dict(
            object_id=r['object_id'],
            label=next((o['label'] for o in ranked_graph['objects'] if o['object_id'] == r['object_id']), ''),
            rank=r['rank'],
            score=r['score'],
            flags=r['flags'],
        )
        for r in (ranked_graph.get('ranking') or [])
    ] if ranked_graph else [
        dict(object_id=ent['object_id'], label=ent['label'], rank=ent['rank'], score=ent['score'], flags=[])
        for ent in sorted((plan.get('entities') or {}).values(), key=lambda e: (e['rank'], e['object_id']))
    ]

    base = dict(
        schema_version=SCHEMA_VERSION,
        image_id=image_id,
        ranking_method=plan.get('ranking_method'),
        ranking_config_hash=plan.get('ranking_config_hash'),
        plan_type=plan.get('plan_type'),
        ranked_objects=ranked_objects,
        selected_facts=plan,
    )

    if plan.get('status') != 'ok' or not fragments:
        err = plan.get('error_reason') or 'no_generated_fragments'
        return dict(
            base,
            applied_rules=[],
            generated_fragments=[],
            aggregated_caption=None,
            caption=None,
            template_id=None,
            covered_fact_ids=[],
            uncovered_fact_ids=[f['fact_id'] for f in plan.get('facts') or []],
            fact_provenance=plan.get('fact_provenance') or {},
            generation_status='error',
            status='error',
            error_reason=err,
            used_object_ids=[],
            used_attributes={},
            used_relationships=[],
            processing_time=processing_time,
        )

    agg_rules = list(applied_rules)
    covered_fids = []
    covered_set = set()

    def _mark_covered(fids):
        for fid in fids:
            if fid not in covered_set:
                covered_set.add(fid)
                covered_fids.append(fid)

    if plan.get('plan_type') == 'no_edge_existential':
        frag = fragments[0]
        aggregated_caption = frag['text']
        _mark_covered(frag['fact_ids'])
        primary_tid = frag['rule_id']
        used_ids = [frag['subject_id']] + ([frag['object_id']] if frag['object_id'] is not None else [])
    else:
        mentioned_entities = set()
        sentences = []
        primary_tid = None
        # Reorder fragments safely so mergeable pairs sharing primary/anchor subject sit adjacent.
        ordered = list(fragments)
        if reorder_fragments and coord_with_fix and len(ordered) >= 3 and ordered[2]['special_mode'] == 'with':
            # Prevent stranding a trailing 'with' fragment when it can merge with fragment 0 before fragment 1.
            if _try_merge_pair(ordered[0], ordered[2], set(), coord_with_fix=True) is not None:
                ordered[1], ordered[2] = ordered[2], ordered[1]

        idx_scan = 0
        while reorder_fragments and idx_scan < len(ordered):
            if idx_scan + 2 < len(ordered):
                f_cur = ordered[idx_scan]
                # If f_cur cannot merge with idx_scan+1, check if a later fragment shares (subject_id, safe_pred) or modifier role.
                if _try_merge_pair(f_cur, ordered[idx_scan + 1], set(), coord_with_fix=coord_with_fix) is None:
                    for j in range(idx_scan + 2, len(ordered)):
                        if _try_merge_pair(f_cur, ordered[j], set(), coord_with_fix=coord_with_fix) is not None:
                            ordered.insert(idx_scan + 1, ordered.pop(j))
                            break
            idx_scan += 1

        i = 0
        while i < len(ordered):
            f1 = ordered[i]
            merged = _try_merge_pair(f1, ordered[i + 1], mentioned_entities, coord_with_fix=coord_with_fix) if i + 1 < len(ordered) else None
            if merged is not None:
                sentence, agg_tid = merged
                fids = list(dict.fromkeys([*f1['fact_ids'], *ordered[i + 1]['fact_ids']]))
                sentences.append(sentence)
                _mark_covered(fids)
                agg_rules.append(dict(rule_id=agg_tid, stage='aggregation', fact_ids=fids))
                if primary_tid is None:
                    primary_tid = agg_tid
                i += 2
            else:
                sentence = _render_single_fragment(f1, mentioned_entities)
                sentences.append(sentence)
                _mark_covered(f1['fact_ids'])
                if primary_tid is None:
                    primary_tid = f1['rule_id']
                i += 1

        if len(sentences) > 1:
            agg_rules.append(dict(
                rule_id='TR_AGG_MULTI_SENTENCE',
                stage='aggregation',
                fact_ids=list(covered_fids),
            ))
        aggregated_caption = ' '.join(sentences)
        used_ids = []
        for rel in plan.get('selected_relations') or []:
            for eid in (rel['subject_id'], rel['object_id']):
                if eid not in used_ids:
                    used_ids.append(eid)

    all_fact_ids = [f['fact_id'] for f in plan.get('facts') or []]
    uncovered_fids = [fid for fid in all_fact_ids if fid not in covered_set]
    entities = plan.get('entities') or {}
    used_attrs = {str(eid): entities[str(eid)]['selected_attributes'] for eid in used_ids if str(eid) in entities}
    used_rels = [
        dict(
            role=rel['role'],
            subject_id=rel['subject_id'],
            predicate=rel['predicate'],
            object_id=rel['object_id'],
            sources=rel.get('sources', []),
        )
        for rel in (plan.get('selected_relations') or [])
    ]

    return dict(
        base,
        applied_rules=agg_rules,
        generated_fragments=fragments,
        aggregated_caption=aggregated_caption,
        caption=aggregated_caption,
        template_id=primary_tid,
        covered_fact_ids=covered_fids,
        uncovered_fact_ids=uncovered_fids,
        fact_provenance=plan.get('fact_provenance') or {},
        generation_status='ok',
        status='ok',
        error_reason=None,
        used_object_ids=used_ids,
        used_attributes=used_attrs,
        used_relationships=used_rels,
        processing_time=processing_time,
    )
