"""Service layer for the KG Captioning Research Demo (reuses official pipeline modules verbatim)."""
from collections import Counter
import io
import json
import time
import urllib.request

import ijson
from PIL import Image, ImageDraw

from kg_captioning.generation.content_aggregator import aggregate_content
from kg_captioning.selection.content_selection import select_content
from kg_captioning.graph.entity_dedup import deduplicate_entities
from kg_captioning.graph.kg_ranking import OR5I_DEFAULT_WEIGHTS, rank_graph
from kg_captioning.graph.normalize_graph import normalize
from kg_captioning.generation.rule_generator import generate_fragments

from kg_captioning import ROOT
META_PATH = ROOT / 'data/raw/image_data.json'
RAW_GRAPHS_PATH = ROOT / 'data/raw/scene_graphs.json'
NORM_GRAPHS_PATH = ROOT / 'data/processed/normalized/full/graphs.jsonl'
DEMO_EXAMPLES_PATH = ROOT / 'reports/k1/gvhd_demo_examples.json'
DEMO_RAW_PATH = ROOT / 'data/processed/k1/demo_raw_graphs.jsonl'
IMAGE_CACHE_DIR = ROOT / 'data/images/demo_cache'
MATCHED_CAPTIONS_PATH = ROOT / 'data/processed/alignment/matched_captions.jsonl'

OFFICIAL_METHOD = 'OR5I'
OFFICIAL_ALPHA = 0.5
OFFICIAL_WEIGHTS = dict(OR5I_DEFAULT_WEIGHTS)
OFFICIAL_MAX_RELATIONS = 3
OFFICIAL_DEDUP = True
OFFICIAL_SELECTION_MODE = 'salience'
OFFICIAL_GRAMMAR_FIX = True
OFFICIAL_REFINEMENT_PRESET = 'S5'

REFINEMENT_PRESETS = {
    'S0': dict(
        label='K1 S0 — Original checkpoint (v0.1.0-k1)',
        semantic_redundancy_penalty=False,
        part_whole_penalty=False,
        adaptive_primary_bonus=False,
        diversity_gain=False,
        coord_with_fix=False,
        lexical_fix=False,
    ),
    'S1': dict(
        label='S1 — + Semantic Redundancy Penalty',
        semantic_redundancy_penalty=True,
        part_whole_penalty=False,
        adaptive_primary_bonus=False,
        diversity_gain=False,
        coord_with_fix=False,
        lexical_fix=False,
    ),
    'S2': dict(
        label='S2 — + Part-Whole Repetition Penalty',
        semantic_redundancy_penalty=True,
        part_whole_penalty=True,
        adaptive_primary_bonus=False,
        diversity_gain=False,
        coord_with_fix=False,
        lexical_fix=False,
    ),
    'S3': dict(
        label='S3 — + Adaptive Primary Object Bonus',
        semantic_redundancy_penalty=True,
        part_whole_penalty=True,
        adaptive_primary_bonus=True,
        diversity_gain=False,
        coord_with_fix=False,
        lexical_fix=False,
    ),
    'S4': dict(
        label='S4 — + Entity Diversity & Information Gain',
        semantic_redundancy_penalty=True,
        part_whole_penalty=True,
        adaptive_primary_bonus=True,
        diversity_gain=True,
        coord_with_fix=False,
        lexical_fix=False,
    ),
    'S5': dict(
        label='K1 — Recommended configuration (S5)',
        semantic_redundancy_penalty=True,
        part_whole_penalty=True,
        adaptive_primary_bonus=True,
        diversity_gain=True,
        coord_with_fix=True,
        lexical_fix=True,
    ),
}

DEMO_CASE_LABELS = {
    2410985: 'Case Study S0→S5 — Cảnh bếp tĩnh (khử lặp burner, tăng đa dạng sink/plant/refrigerator)',
    2410878: 'Thành công — Đồ ăn/Bữa ăn (hand holding napkin, man wearing sweater)',
    2404638: 'Thành công — Phối hợp cùng vị từ + Đồng sở chỉ (The bird of prey)',
    61512: 'Thành công — Đa câu không gian + Hành động (horse nudging horse)',
    150324: 'Thành công — Hành động ăn + Quan hệ không gian (woman eating pastry)',
    2398166: 'Thành công (kèm nhiễu VG "purple") — Ngựa kéo xe (horse pulling carriage)',
    2411500: 'Thành công — Phối hợp 2 hành động khác nhau (TR_2REL_SUBJ_COORD_ACTIONS)',
    2386955: 'Thành công — Trích dẫn biển báo + Mở rộng vị trí (TR_REL_SAYS + TR_2REL_OBJ_LOC_EXT)',
    498008: 'Thành công — Đồ thị không có cạnh (TR_EXIST_PAIR)',
    2380211: 'Hạn chế (nhiễu VG) — Nhãn tính từ đơn ("black")',
    2396789: 'Cải thiện — Loại bỏ nhãn nhiễu "they" nhờ OR5I + Salience',
    2399515: 'Hạn chế (biên dữ liệu) — Đồ thị rỗng (empty_graph)',
}


def load_demo_presets():
    """Load the 11 curated GVHD demo cases."""
    if not DEMO_EXAMPLES_PATH.is_file():
        return []
    return json.loads(DEMO_EXAMPLES_PATH.read_bytes())


def load_vg_metadata_map():
    """Load full VG image_data.json keyed by image_id."""
    return {r['image_id']: r for r in json.loads(META_PATH.read_bytes())}


def load_demo_raw_map():
    """Load pre-cached raw VG graphs for the 11 default demo images."""
    if not DEMO_RAW_PATH.is_file():
        return {}
    out = {}
    with DEMO_RAW_PATH.open('rb') as f:
        for line in f:
            g = json.loads(line)
            out[g['image_id']] = g
    return out


def find_normalized_graph(image_id):
    """Fast line-scan lookup in normalized/full/graphs.jsonl by VG image_id."""
    needle = f'"image_id":{int(image_id)},'.encode('utf-8')
    with NORM_GRAPHS_PATH.open('rb') as f:
        for line in f:
            if needle in line:
                g = json.loads(line)
                if g.get('image_id') == int(image_id):
                    return g
    return None


def find_raw_graph(image_id, demo_raw_map=None):
    """Fetch raw VG graph from fast demo cache or stream scene_graphs.json."""
    vid = int(image_id)
    if demo_raw_map and vid in demo_raw_map:
        return demo_raw_map[vid], 'demo_raw_cache'
    if not RAW_GRAPHS_PATH.is_file():
        return None, 'missing_raw_file'
    with RAW_GRAPHS_PATH.open('rb') as f:
        for g in ijson.items(f, 'item', use_float=True):
            if g.get('image_id') == vid:
                return g, 'scene_graphs.json'
    return None, 'not_found'


def reconstruct_raw_preview(norm_graph):
    """Build lightweight raw-equivalent view from normalized provenance fields without scanning 739MB JSON."""
    raw_objects = []
    for o in norm_graph.get('objects') or []:
        bbox = o.get('bbox') or {}
        raw_objects.append({
            'object_id': o['object_id'],
            'names': o.get('raw_names') or o.get('names') or [o['label']],
            'attributes': o.get('raw_attributes') or o.get('attributes') or [],
            'synsets': o.get('synsets') or [],
            'x': bbox.get('x'),
            'y': bbox.get('y'),
            'w': bbox.get('w'),
            'h': bbox.get('h'),
        })
    raw_relationships = []
    for r in norm_graph.get('relationships') or []:
        for s in r.get('sources') or []:
            raw_relationships.append({
                'relationship_id': s.get('relationship_id'),
                'subject_id': r['subject_id'],
                'predicate': s.get('raw_predicate', r['predicate']),
                'object_id': r['object_id'],
                'synsets': s.get('synsets') or [],
            })
    return {
        'image_id': norm_graph['image_id'],
        'source_mode': 'reconstructed_from_normalized_provenance',
        'objects': raw_objects,
        'relationships': raw_relationships,
    }


def _make_placeholder_image(width, height, message):
    w = max(320, min(1200, int(width or 640)))
    h = max(240, min(900, int(height or 480)))
    img = Image.new('RGB', (w, h), color=(24, 30, 41))
    draw = ImageDraw.Draw(img)
    draw.rectangle([8, 8, w - 9, h - 9], outline=(71, 85, 105), width=2)
    draw.text((20, 20), message, fill=(203, 213, 225))
    buf = io.BytesIO()
    img.save(buf, format='JPEG', quality=88)
    return buf.getvalue(), (w, h)


def load_vg_image_bytes(image_id, vg_meta, allow_download=True):
    """Load VG image from local cache or URL, with clean placeholder fallback when unavailable."""
    vid = int(image_id)
    IMAGE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cached = IMAGE_CACHE_DIR / f'{vid}.jpg'
    if cached.is_file() and cached.stat().st_size > 0:
        data = cached.read_bytes()
        with Image.open(io.BytesIO(data)) as im:
            return data, im.size, 'local_cache'

    url = (vg_meta or {}).get('url')
    if allow_download and url:
        try:
            req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
            with urllib.request.urlopen(req, timeout=8) as resp:
                data = resp.read()
            if data:
                cached.write_bytes(data)
                with Image.open(io.BytesIO(data)) as im:
                    return data, im.size, 'vg_url_cached'
        except Exception:
            pass

    w = (vg_meta or {}).get('width') or 640
    h = (vg_meta or {}).get('height') or 480
    data, size = _make_placeholder_image(
        w,
        h,
        f'VG Image {vid} unavailable offline — bounding boxes rendered on {w}x{h} canvas',
    )
    return data, size, 'missing_image_placeholder'


def run_k1_pipeline_for_graph(
    *,
    raw_graph=None,
    norm_graph=None,
    size,
    method=OFFICIAL_METHOD,
    alpha=OFFICIAL_ALPHA,
    custom_weights=None,
    max_relations=OFFICIAL_MAX_RELATIONS,
    dedup=OFFICIAL_DEDUP,
    selection_mode=OFFICIAL_SELECTION_MODE,
    grammar_fix=OFFICIAL_GRAMMAR_FIX,
    refinement_preset=OFFICIAL_REFINEMENT_PRESET,
    semantic_redundancy_penalty=None,
    part_whole_penalty=None,
    adaptive_primary_bonus=None,
    diversity_gain=None,
    coord_with_fix=None,
    lexical_fix=None,
):
    """Execute the K1 pipeline end-to-end reusing existing repository modules only."""
    p_cfg = REFINEMENT_PRESETS.get(refinement_preset, REFINEMENT_PRESETS[OFFICIAL_REFINEMENT_PRESET])
    sem_pen = p_cfg['semantic_redundancy_penalty'] if semantic_redundancy_penalty is None else bool(semantic_redundancy_penalty)
    pw_pen = p_cfg['part_whole_penalty'] if part_whole_penalty is None else bool(part_whole_penalty)
    adap_bon = p_cfg['adaptive_primary_bonus'] if adaptive_primary_bonus is None else bool(adaptive_primary_bonus)
    div_gain = p_cfg['diversity_gain'] if diversity_gain is None else bool(diversity_gain)
    cw_fix = p_cfg['coord_with_fix'] if coord_with_fix is None else bool(coord_with_fix)
    lex_fix = p_cfg['lexical_fix'] if lexical_fix is None else bool(lexical_fix)

    stage_status = {}
    timings_ms = {}
    norm_issues = []
    norm_stats = Counter()

    if raw_graph is not None:
        t0 = time.perf_counter()
        norm_graph = normalize(raw_graph, norm_stats, Counter(), norm_issues)
        timings_ms['normalization'] = round((time.perf_counter() - t0) * 1000.0, 3)
        stage_status['KG Normalization'] = f"ok ({len(norm_graph['objects'])} obj, {len(norm_graph['relationships'])} rel)"
    elif norm_graph is not None:
        timings_ms['normalization'] = 0.0
        stage_status['KG Normalization'] = f"loaded ({len(norm_graph['objects'])} obj, {len(norm_graph['relationships'])} rel)"
    else:
        raise ValueError('Either raw_graph or norm_graph must be provided')

    t1 = time.perf_counter()
    ranked = rank_graph(
        norm_graph,
        size,
        method=method,
        alpha=alpha,
        custom_weights=custom_weights,
    )
    if dedup:
        ranked = deduplicate_entities(ranked)
    timings_ms['object_ranking'] = round((time.perf_counter() - t1) * 1000.0, 3)
    if not ranked['ranking']:
        stage_status['Object Ranking'] = 'empty_graph'
    elif any('fallback' in r['flags'] for r in ranked['ranking']):
        stage_status['Object Ranking'] = 'fallback_present'
    else:
        ds = ranked.get('dedup_summary') or {}
        dedup_note = f", -{ds.get('aliases_removed', 0)} alias" if dedup and ds.get('aliases_removed') else ''
        stage_status['Object Ranking'] = f"ok ({method}{dedup_note})"

    t2 = time.perf_counter()
    plan = select_content(
        ranked,
        max_relations=max_relations,
        selection_mode=selection_mode,
        age_diminutive_filter=grammar_fix,
        semantic_redundancy_penalty=sem_pen,
        part_whole_penalty=pw_pen,
        adaptive_primary_bonus=adap_bon,
        diversity_gain=div_gain,
        lexical_fix=lex_fix,
    )
    timings_ms['content_selection'] = round((time.perf_counter() - t2) * 1000.0, 3)
    stage_status['Content Selection'] = plan['plan_type'] if plan['status'] == 'ok' else (plan['error_reason'] or 'error')

    t3 = time.perf_counter()
    fragments, applied_rules = generate_fragments(plan, grammar_fix=grammar_fix, lexical_fix=lex_fix)
    timings_ms['fragment_generation'] = round((time.perf_counter() - t3) * 1000.0, 3)
    used_fallback_rule = any(r['rule_id'] == 'TR_REL_FALLBACK' for r in applied_rules)
    if not fragments:
        stage_status['Fragment Generation'] = 'none (empty/error)'
    elif used_fallback_rule:
        stage_status['Fragment Generation'] = f'{len(fragments)} frags (TR_REL_FALLBACK)'
    else:
        stage_status['Fragment Generation'] = f'{len(fragments)} frags'

    t4 = time.perf_counter()
    total_sec = round(
        (timings_ms['object_ranking'] + timings_ms['content_selection'] + timings_ms['fragment_generation']) / 1000.0,
        6,
    )
    k1_result = aggregate_content(
        plan,
        fragments,
        applied_rules,
        ranked_graph=ranked,
        processing_time=total_sec,
        coord_with_fix=cw_fix,
    )
    timings_ms['content_aggregation'] = round((time.perf_counter() - t4) * 1000.0, 3)
    timings_ms['total'] = round(sum(timings_ms.values()), 3)
    stage_status['Content Aggregation'] = k1_result['generation_status']
    if k1_result['error_reason']:
        stage_status['K1 Caption'] = f"error ({k1_result['error_reason']})"
    else:
        stage_status['K1 Caption'] = f"ok ({len(k1_result['covered_fact_ids'])}/{len(plan['facts'])} facts)"

    return {
        'raw_graph': raw_graph if raw_graph is not None else reconstruct_raw_preview(norm_graph),
        'norm_issues': norm_issues,
        'norm_stats': dict(norm_stats),
        'normalized_graph': norm_graph,
        'ranked_graph': ranked,
        'selected_facts': plan,
        'fragments': fragments,
        'applied_rules': applied_rules,
        'k1_result': k1_result,
        'timings_ms': timings_ms,
        'stage_status': stage_status,
        'refinement_flags': {
            'preset': refinement_preset,
            'semantic_redundancy_penalty': sem_pen,
            'part_whole_penalty': pw_pen,
            'adaptive_primary_bonus': adap_bon,
            'diversity_gain': div_gain,
            'coord_with_fix': cw_fix,
            'lexical_fix': lex_fix,
        },
        'is_experimental': not (
            method == OFFICIAL_METHOD
            and custom_weights is None
            and dedup == OFFICIAL_DEDUP
            and selection_mode == OFFICIAL_SELECTION_MODE
            and grammar_fix == OFFICIAL_GRAMMAR_FIX
            and max_relations == OFFICIAL_MAX_RELATIONS
            and sem_pen == REFINEMENT_PRESETS[OFFICIAL_REFINEMENT_PRESET]['semantic_redundancy_penalty']
            and pw_pen == REFINEMENT_PRESETS[OFFICIAL_REFINEMENT_PRESET]['part_whole_penalty']
            and adap_bon == REFINEMENT_PRESETS[OFFICIAL_REFINEMENT_PRESET]['adaptive_primary_bonus']
            and div_gain == REFINEMENT_PRESETS[OFFICIAL_REFINEMENT_PRESET]['diversity_gain']
            and cw_fix == REFINEMENT_PRESETS[OFFICIAL_REFINEMENT_PRESET]['coord_with_fix']
            and lex_fix == REFINEMENT_PRESETS[OFFICIAL_REFINEMENT_PRESET]['lexical_fix']
        ),
    }


def load_evaluation_references(vg_image_id):
    """Strictly isolated Evaluation lookup: reads MS COCO reference captions ONLY for display after K1."""
    if not MATCHED_CAPTIONS_PATH.is_file():
        return {'available': False, 'reason': 'missing_matched_captions', 'captions': []}
    needle = f'"vg_image_id":{int(vg_image_id)},'.encode('utf-8')
    rows = []
    with MATCHED_CAPTIONS_PATH.open('rb') as f:
        for line in f:
            if needle in line:
                rec = json.loads(line)
                if rec.get('vg_image_id') == int(vg_image_id):
                    rows.append(rec)
    if not rows:
        return {
            'available': False,
            'reason': 'no_unique_vg_coco_match',
            'captions': [],
        }
    return {
        'available': True,
        'coco_id': rows[0]['coco_id'],
        'coco_split': rows[0]['coco_split'],
        'captions': rows,
    }


def build_export_payload(bundle, vg_meta):
    """Build clean JSON-serializable export payload for the inspected image."""
    k1 = bundle['k1_result']
    return {
        'image_id': k1['image_id'],
        'vg_metadata': vg_meta,
        'configuration': {
            'ranking_method': bundle['ranked_graph']['method'],
            'weights': bundle['ranked_graph']['weights'],
            'refinement_flags': bundle['refinement_flags'],
            'is_experimental_config': bundle['is_experimental'],
            'official_config': {
                'method': OFFICIAL_METHOD,
                'alpha': OFFICIAL_ALPHA,
                'weights': OFFICIAL_WEIGHTS,
                'refinement_preset': OFFICIAL_REFINEMENT_PRESET,
            },
        },
        'timings_ms': bundle['timings_ms'],
        'stage_status': bundle['stage_status'],
        'k1_output': k1,
    }
