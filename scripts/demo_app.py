"""Streamlit Research Demo for KG Captioning Pipeline (KG Template -> K1 Caption)."""
import json
from pathlib import Path
import sys

import pandas as pd
import streamlit as st

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from demo_service import (  # noqa: E402
    DEMO_CASE_LABELS,
    OFFICIAL_ALPHA,
    OFFICIAL_DEDUP,
    OFFICIAL_GRAMMAR_FIX,
    OFFICIAL_MAX_RELATIONS,
    OFFICIAL_METHOD,
    OFFICIAL_REFINEMENT_PRESET,
    OFFICIAL_SELECTION_MODE,
    REFINEMENT_PRESETS,
    build_export_payload,
    find_normalized_graph,
    find_raw_graph,
    load_demo_presets,
    load_demo_raw_map,
    load_evaluation_references,
    load_vg_image_bytes,
    load_vg_metadata_map,
    run_k1_pipeline_for_graph,
)
from demo_visualizer import build_interactive_studio_html  # noqa: E402
from kg_ranking import METHODS, OR5I_DEFAULT_WEIGHTS  # noqa: E402
from template_rules import TEMPLATE_LIBRARY  # noqa: E402

st.set_page_config(
    page_title='KG Captioning Research Studio (K1)',
    page_icon='🔬',
    layout='wide',
    initial_sidebar_state='expanded',
)

st.markdown(
    """
<style>
  .block-container { padding-top: 1.1rem; padding-bottom: 2rem; max-width: 1500px; }
  .hero-header {
    background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
    border: 1px solid #334155;
    border-radius: 12px;
    padding: 14px 20px;
    color: #f8fafc;
    margin-bottom: 12px;
  }
  .hero-title { font-size: 1.25rem; font-weight: 700; margin: 0 0 4px 0; }
  .hero-sub { font-size: 0.85rem; color: #94a3b8; margin: 0; }
  .pipeline-strip {
    display: flex; flex-wrap: wrap; gap: 6px; margin: 8px 0 14px 0;
  }
  .stage-pill {
    background: #0f172a; border: 1px solid #334155; border-radius: 8px;
    padding: 6px 10px; font-size: 0.78rem; color: #cbd5e1;
  }
  .stage-pill b { color: #38bdf8; display: block; font-size: 0.76rem; }
  .k1-box {
    background: linear-gradient(135deg, #062c2b 0%, #0f172a 100%);
    border: 1px solid #10b981;
    border-radius: 12px;
    padding: 14px 18px;
    color: #ecfdf5;
    margin-bottom: 12px;
  }
  .k1-box-err {
    background: linear-gradient(135deg, #3b0d14 0%, #0f172a 100%);
    border: 1px solid #f43f5e;
    border-radius: 12px;
    padding: 14px 18px;
    color: #ffe4e6;
    margin-bottom: 12px;
  }
  .k1-caption-text { font-size: 1.22rem; font-weight: 600; line-height: 1.45; margin: 6px 0; }
  .exp-banner {
    background: rgba(245, 158, 11, 0.14);
    border: 1px solid #f59e0b;
    border-radius: 8px;
    padding: 8px 12px;
    color: #fde68a;
    font-size: 0.85rem;
    margin-bottom: 10px;
  }
  .frag-card {
    background: #0f172a; border: 1px solid #334155; border-radius: 8px;
    padding: 10px 12px; margin-bottom: 8px; color: #e2e8f0;
  }
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner='Đang nạp metadata Visual Genome...')
def _cached_vg_meta():
    return load_vg_metadata_map()


@st.cache_resource
def _cached_presets():
    return load_demo_presets()


@st.cache_resource
def _cached_demo_raw():
    return load_demo_raw_map()


@st.cache_data(show_spinner='Đang truy vấn KG chuẩn hóa...')
def _cached_find_norm(image_id: int):
    return find_normalized_graph(image_id)


@st.cache_data(show_spinner='Đang tải Raw KG từ scene_graphs.json...')
def _cached_find_raw(image_id: int):
    raw_map = _cached_demo_raw()
    return find_raw_graph(image_id, demo_raw_map=raw_map)


@st.cache_data(show_spinner='Đang đọc caption tham chiếu Evaluation (cô lập)...')
def _cached_eval_refs(image_id: int):
    return load_evaluation_references(image_id)


def _reset_official_controls():
    st.session_state['method'] = OFFICIAL_METHOD
    st.session_state['or5i_mode'] = 'default'
    st.session_state['w_area_sal'] = OR5I_DEFAULT_WEIGHTS['area_salience']
    st.session_state['w_center_sal'] = OR5I_DEFAULT_WEIGHTS['center']
    st.session_state['w_rel_deg'] = OR5I_DEFAULT_WEIGHTS['relative_degree']
    st.session_state['w_fg_prior'] = OR5I_DEFAULT_WEIGHTS['fg_prior']
    st.session_state['or5_mode'] = 'alpha'
    st.session_state['alpha'] = OFFICIAL_ALPHA
    st.session_state['w_area'] = 0.25
    st.session_state['w_center'] = 0.25
    st.session_state['w_graph'] = 0.50
    st.session_state['dedup'] = OFFICIAL_DEDUP
    st.session_state['selection_mode'] = OFFICIAL_SELECTION_MODE
    st.session_state['grammar_fix'] = OFFICIAL_GRAMMAR_FIX
    st.session_state['max_relations'] = OFFICIAL_MAX_RELATIONS
    st.session_state['refinement_preset'] = OFFICIAL_REFINEMENT_PRESET
    _apply_refinement_preset(OFFICIAL_REFINEMENT_PRESET)


def _apply_refinement_preset(preset_key):
    cfg = REFINEMENT_PRESETS[preset_key]
    st.session_state['sem_red_pen'] = cfg['semantic_redundancy_penalty']
    st.session_state['pw_pen'] = cfg['part_whole_penalty']
    st.session_state['adaptive_bon'] = cfg['adaptive_primary_bonus']
    st.session_state['div_gain'] = cfg['diversity_gain']
    st.session_state['coord_with_fix'] = cfg['coord_with_fix']
    st.session_state['lexical_fix'] = cfg['lexical_fix']


def main():
    vg_meta_map = _cached_vg_meta()
    presets = _cached_presets()
    demo_raw_map = _cached_demo_raw()

    if 'active_image_id' not in st.session_state:
        st.session_state['active_image_id'] = presets[0]['image_id'] if presets else 2410878
    if 'method' not in st.session_state:
        _reset_official_controls()
    if 'trace_oid' not in st.session_state:
        st.session_state['trace_oid'] = None

    # --- SIDEBAR ---
    with st.sidebar:
        st.markdown('### 🎛️ Điều khiển Nghiên cứu')
        ui_mode = st.radio(
            'Chế độ hiển thị',
            ['Presentation (Trình bày GVHD)', 'Technical Inspection (Kiểm tra kỹ thuật)'],
            index=0,
        )
        is_tech = ui_mode.startswith('Technical')

        st.divider()
        st.markdown('**1. Chọn ảnh trình diễn (11 mẫu GVHD)**')
        preset_ids = [p['image_id'] for p in presets]
        default_idx = preset_ids.index(st.session_state['active_image_id']) if st.session_state['active_image_id'] in preset_ids else 0
        chosen_preset = st.selectbox(
            'Ví dụ thực tế từ dev_500',
            options=preset_ids,
            index=default_idx,
            format_func=lambda vid: f"{vid} — {DEMO_CASE_LABELS.get(vid, '')}",
        )
        if st.button('Nạp ví dụ đã chọn', width='stretch'):
            st.session_state['active_image_id'] = chosen_preset
            st.session_state['trace_oid'] = None
        if st.button('Nạp VG 2410985 (Case Study S0 vs S5)', width='stretch'):
            st.session_state['active_image_id'] = 2410985
            st.session_state['trace_oid'] = None

        st.markdown('**2. Tìm theo VG Image ID (108.077 ảnh)**')
        search_col1, search_col2 = st.columns([2, 1])
        with search_col1:
            search_id_str = st.text_input('VG Image ID', value=str(st.session_state['active_image_id']), label_visibility='collapsed')
        with search_col2:
            if st.button('Tìm', width='stretch'):
                try:
                    parsed = int(search_id_str.strip())
                    st.session_state['active_image_id'] = parsed
                    st.session_state['trace_oid'] = None
                except ValueError:
                    st.error('Vui lòng nhập số nguyên hợp lệ.')

        st.divider()
        st.markdown('**3. Cấu hình K1 Content Selection (S0–S5)**')
        preset_options = ['S5', 'S0'] if not is_tech else ['S5', 'S0', 'S1', 'S2', 'S3', 'S4']
        cur_p = st.session_state.get('refinement_preset', OFFICIAL_REFINEMENT_PRESET)
        if cur_p not in preset_options:
            cur_p = 'S5'
        chosen_p = st.selectbox(
            'Chế độ K1',
            options=preset_options,
            index=preset_options.index(cur_p),
            format_func=lambda k: REFINEMENT_PRESETS[k]['label'],
        )
        if chosen_p != st.session_state.get('refinement_preset'):
            st.session_state['refinement_preset'] = chosen_p
            _apply_refinement_preset(chosen_p)

        if is_tech:
            sem_red_pen = st.checkbox('S1: Semantic Redundancy Penalty', key='sem_red_pen')
            pw_pen = st.checkbox('S2: Part-Whole Repetition Penalty', key='pw_pen')
            adaptive_bon = st.checkbox('S3: Adaptive Primary Bonus', key='adaptive_bon')
            div_gain = st.checkbox('S4: Entity Diversity & Information Gain', key='div_gain')
            coord_with_fix = st.checkbox('S5: Coordinated with Aggregation', key='coord_with_fix')
            lexical_fix = st.checkbox('S5: Grounded Surface Lexical Fix', key='lexical_fix')
        else:
            sem_red_pen = st.session_state['sem_red_pen']
            pw_pen = st.session_state['pw_pen']
            adaptive_bon = st.session_state['adaptive_bon']
            div_gain = st.session_state['div_gain']
            coord_with_fix = st.session_state['coord_with_fix']
            lexical_fix = st.session_state['lexical_fix']

        st.divider()
        st.markdown('**4. Object Ranking & Selection (Thử nghiệm In-memory)**')
        default_method_idx = METHODS.index(st.session_state.get('method', OFFICIAL_METHOD)) if st.session_state.get('method', OFFICIAL_METHOD) in METHODS else len(METHODS) - 1
        method = st.selectbox('Phương pháp Ranking', METHODS, index=default_method_idx, key='method')
        custom_weights = None
        alpha = OFFICIAL_ALPHA
        if method == 'OR5I':
            or5i_mode = st.radio(
                'Cách chỉnh trọng số OR5I',
                ['default', 'custom'],
                format_func=lambda x: 'Mặc định nghiên cứu (0.15, 0.15, 0.40, 0.30)' if x == 'default' else 'Tùy chỉnh OR5I (4 thành phần)',
                key='or5i_mode',
            )
            if or5i_mode == 'custom':
                was = st.slider('w_area_salience', 0.0, 1.0, step=0.05, key='w_area_sal')
                wcs = st.slider('w_center', 0.0, 1.0, step=0.05, key='w_center_sal')
                wrd = st.slider('w_relative_degree', 0.0, 1.0, step=0.05, key='w_rel_deg')
                wfp = st.slider('w_fg_prior', 0.0, 1.0, step=0.05, key='w_fg_prior')
                if was + wcs + wrd + wfp <= 0:
                    st.warning('Tổng trọng số phải > 0; tạm dùng cấu hình OR5I mặc định.')
                    custom_weights = dict(OR5I_DEFAULT_WEIGHTS)
                else:
                    custom_weights = {
                        'area_salience': was,
                        'center': wcs,
                        'relative_degree': wrd,
                        'fg_prior': wfp,
                    }
        elif method == 'OR5':
            or5_mode = st.radio(
                'Cách chỉnh trọng số OR5',
                ['alpha', 'custom'],
                format_func=lambda x: 'Tham số α (chuẩn OR5)' if x == 'alpha' else 'Tùy chỉnh (w_area, w_center, w_graph)',
                key='or5_mode',
            )
            if or5_mode == 'alpha':
                alpha = st.slider('α (0 = chỉ Graph, 1 = chỉ Spatial)', 0.0, 1.0, step=0.05, key='alpha')
            else:
                wa = st.slider('w_area', 0.0, 1.0, step=0.05, key='w_area')
                wc = st.slider('w_center', 0.0, 1.0, step=0.05, key='w_center')
                wg = st.slider('w_graph', 0.0, 1.0, step=0.05, key='w_graph')
                if wa + wc + wg <= 0:
                    st.warning('Tổng trọng số phải > 0; tạm dùng (0.25, 0.25, 0.50).')
                    custom_weights = {'area': 0.25, 'center': 0.25, 'graph_score': 0.50}
                else:
                    custom_weights = {'area': wa, 'center': wc, 'graph_score': wg}

        dedup = st.checkbox('Entity Deduplication (gộp box đồng sở chỉ)', key='dedup')
        selection_mode = st.selectbox('Relationship Selection', ['salience', 'baseline'], key='selection_mode')
        grammar_fix = st.checkbox('Grammar & Attribute Redundancy Fix', key='grammar_fix')
        max_relations = st.slider('Số quan hệ tối đa (Content Selection)', 1, 3, key='max_relations')
        st.button('Khôi phục cấu hình chính thức (K1 Recommended S5)', on_click=_reset_official_controls, width='stretch')

        st.divider()
        load_full_raw = st.checkbox('Nạp Raw KG trực tiếp từ scene_graphs.json (khi tìm ID ngoài 11 mẫu)', value=False)

    # --- LOAD IMAGE & GRAPH ---
    active_vid = int(st.session_state['active_image_id'])
    vg_meta = vg_meta_map.get(active_vid)
    if vg_meta is None:
        st.error(f'Không tìm thấy VG Image ID `{active_vid}` trong `data/raw/image_data.json`.')
        st.stop()

    raw_graph = None
    norm_graph = None
    if active_vid in demo_raw_map:
        raw_graph = demo_raw_map[active_vid]
    elif load_full_raw:
        raw_graph, _ = _cached_find_raw(active_vid)

    if raw_graph is None:
        norm_graph = _cached_find_norm(active_vid)
        if norm_graph is None:
            st.error(f'Không tìm thấy đồ thị của VG Image ID `{active_vid}` trong `graphs.jsonl`.')
            st.stop()

    bundle = run_k1_pipeline_for_graph(
        raw_graph=raw_graph,
        norm_graph=norm_graph,
        size=(vg_meta['width'], vg_meta['height']),
        method=method,
        alpha=alpha,
        custom_weights=custom_weights,
        max_relations=max_relations,
        dedup=dedup,
        selection_mode=selection_mode,
        grammar_fix=grammar_fix,
        refinement_preset=st.session_state.get('refinement_preset', OFFICIAL_REFINEMENT_PRESET),
        semantic_redundancy_penalty=sem_red_pen,
        part_whole_penalty=pw_pen,
        adaptive_primary_bonus=adaptive_bon,
        diversity_gain=div_gain,
        coord_with_fix=coord_with_fix,
        lexical_fix=lexical_fix,
    )
    k1 = bundle['k1_result']
    plan = bundle['selected_facts']
    ranked = bundle['ranked_graph']

    # --- HEADER & OFFICIAL PIPELINE STRIP ---
    st.markdown(
        f"""
<div class="hero-header">
  <div class="hero-title">🔬 KG Captioning Research Demo — Official K1 Pipeline</div>
  <div class="hero-sub">
    Image ID: <b>{active_vid}</b> ({vg_meta['width']}×{vg_meta['height']}) ·
    {DEMO_CASE_LABELS.get(active_vid, 'Ảnh tra cứu từ Visual Genome')} ·
    Chế độ: <b>{'Technical Inspection' if is_tech else 'Presentation'}</b>
  </div>
</div>
""",
        unsafe_allow_html=True,
    )

    pills_html = '<div class="pipeline-strip">'
    stage_timings = [
        ('1. KG Template', f"{len(bundle['raw_graph']['objects'])} obj / {len(bundle['raw_graph']['relationships'])} rel", None),
        ('2. KG Normalization', bundle['stage_status']['KG Normalization'], bundle['timings_ms']['normalization']),
        ('3. Object Ranking', bundle['stage_status']['Object Ranking'], bundle['timings_ms']['object_ranking']),
        ('4. Content Selection', bundle['stage_status']['Content Selection'], bundle['timings_ms']['content_selection']),
        ('5. Template Rule', f'{len(TEMPLATE_LIBRARY)} rules', None),
        ('6. Fragment Gen', bundle['stage_status']['Fragment Generation'], bundle['timings_ms']['fragment_generation']),
        ('7. Content Aggregation', bundle['stage_status']['Content Aggregation'], bundle['timings_ms']['content_aggregation']),
        ('8. K1 Caption', bundle['stage_status']['K1 Caption'], bundle['timings_ms']['total']),
    ]
    for title, status, ms in stage_timings:
        time_str = f' · {ms} ms' if ms is not None else ''
        pills_html += f'<div class="stage-pill"><b>{title}</b>{status}{time_str}</div>'
    pills_html += '</div>'
    st.markdown(pills_html, unsafe_allow_html=True)

    if bundle['is_experimental']:
        w_str = ', '.join(f'{k}={v:.2f}' for k, v in ranked['weights'].items())
        st.markdown(
            f"<div class='exp-banner'>⚠️ <b>Đang chạy cấu hình thử nghiệm in-memory</b> "
            f"(<code>{ranked['method']}</code>, weights: {w_str}, dedup={dedup}, mode={selection_mode}, "
            f"grammar_fix={grammar_fix}, max_relations={max_relations}). Cấu hình chính thức (K1 Final: OR5I + Dedup + Salience + Grammar Fix) không bị ghi đè.</div>",
            unsafe_allow_html=True,
        )

    # --- K1 CAPTION BANNER + EXPORT ---
    k1_col, export_col = st.columns([5, 1])
    with k1_col:
        if k1['generation_status'] == 'ok':
            applied_rule_ids = list(dict.fromkeys(r['rule_id'] for r in k1['applied_rules']))
            st.markdown(
                f"""
<div class="k1-box">
  <div style="font-size:0.8rem; color:#6ee7b7; text-transform:uppercase; letter-spacing:.04em;">
    Complete K1 Caption · Status: <b>{k1['generation_status']}</b> ·
    Facts Covered: <b>{len(k1['covered_fact_ids'])}/{len(plan['facts'])}</b> ·
    Total Time: <b>{bundle['timings_ms']['total']} ms</b>
  </div>
  <div class="k1-caption-text">“{k1['aggregated_caption']}”</div>
  <div style="font-size:0.8rem; color:#a7f3d0;">
    Applied Rules: <code>{', '.join(applied_rule_ids)}</code>
  </div>
</div>
""",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"""
<div class="k1-box-err">
  <div style="font-size:0.8rem; color:#fda4af; text-transform:uppercase;">
    K1 Status: <b>{k1['generation_status']}</b> · Reason: <code>{k1['error_reason']}</code>
  </div>
  <div class="k1-caption-text">Không thể sinh caption (đồ thị thiếu dữ kiện hợp lệ, không thêm thông tin ngoài KG).</div>
</div>
""",
                unsafe_allow_html=True,
            )
    with export_col:
        export_payload = build_export_payload(bundle, vg_meta)
        st.download_button(
            '⬇️ Xuất JSON',
            data=json.dumps(export_payload, indent=2, ensure_ascii=False),
            file_name=f'k1_demo_{active_vid}_{ranked["method"]}.json',
            mime='application/json',
            width='stretch',
        )
        st.caption(f"VG: `{vg_meta['width']}×{vg_meta['height']}`")
        if vg_meta.get('coco_id'):
            st.caption(f"COCO ID: `{vg_meta['coco_id']}`")

    # --- INTERACTIVE DUAL-PANE VISUALIZER (IMAGE + BBOX <-> KNOWLEDGE GRAPH) ---
    img_bytes, img_size, img_source = load_vg_image_bytes(active_vid, vg_meta)
    if img_source == 'missing_image_placeholder':
        st.info('Ảnh gốc không sẵn sàng offline — hiển thị khung kích thước VG chuẩn để đối chiếu bounding box.')

    # Quick Fact-to-KG Tracer Strip
    if plan.get('facts'):
        trace_cols = st.columns([2.2, 5.8])
        with trace_cols[0]:
            st.markdown('**🔎 Truy vết Fact trong K1 về KG:**')
        with trace_cols[1]:
            btn_cols = st.columns(min(6, len(plan['facts']) + 1))
            with btn_cols[0]:
                if st.button('Primary', key=f'tr_reset_{active_vid}', width='stretch'):
                    st.session_state['trace_oid'] = plan.get('primary_object_id')
            for i, fact in enumerate(plan['facts'][:5]):
                fid = fact['fact_id']
                target_oid = fact.get('subject_id') if fact['fact_type'] == 'relation' else fact.get('object_id')
                with btn_cols[i + 1]:
                    if st.button(fid, key=f'tr_{active_vid}_{fid}', width='stretch'):
                        st.session_state['trace_oid'] = target_oid

    studio_html = build_interactive_studio_html(
        image_bytes=img_bytes,
        img_size=img_size,
        vg_size=(vg_meta['width'], vg_meta['height']),
        ranked_graph=ranked,
        selected_facts=plan,
        preselected_oid=st.session_state.get('trace_oid'),
    )
    st.iframe(studio_html, width='stretch', height=685)

    # --- PIPELINE STAGES TABS ---
    tabs = st.tabs([
        '1. KG Gốc & Chuẩn hóa',
        '2. Object Ranking',
        '3. Content Selection',
        '4. Template Rules (21) & Fragments',
        '5. Content Aggregation & Provenance',
        '6. Evaluation (MS COCO Cô lập)',
    ])

    with tabs[0]:
        c1, c2 = st.columns(2)
        raw_g = bundle['raw_graph']
        norm_g = bundle['normalized_graph']
        with c1:
            st.markdown(f"**KG Gốc (VG Template)** — `{len(raw_g.get('objects', []))} objects`, `{len(raw_g.get('relationships', []))} relationships`")
            if raw_g.get('relationships'):
                raw_rel_df = pd.DataFrame([
                    {
                        'rel_id': r.get('relationship_id'),
                        'subject_id': r.get('subject_id'),
                        'raw_predicate': r.get('predicate'),
                        'object_id': r.get('object_id'),
                    }
                    for r in raw_g['relationships'][:25]
                ])
                st.dataframe(raw_rel_df, width='stretch', hide_index=True)
            if is_tech:
                with st.expander('JSON KG Gốc (20 objects đầu)'):
                    st.json({'image_id': raw_g['image_id'], 'objects': raw_g.get('objects', [])[:20], 'relationships': raw_g.get('relationships', [])[:20]})
        with c2:
            st.markdown(f"**KG Chuẩn hóa** — `{len(norm_g['objects'])} objects`, `{len(norm_g['relationships'])} unique relationships`")
            if norm_g['relationships']:
                obj_lbl = {o['object_id']: o['label'] for o in norm_g['objects']}
                norm_rel_df = pd.DataFrame([
                    {
                        'subject': f"{obj_lbl.get(r['subject_id'], r['subject_id'])} ({r['subject_id']})",
                        'predicate': r['predicate'],
                        'object': f"{obj_lbl.get(r['object_id'], r['object_id'])} ({r['object_id']})",
                        'merged_sources': len(r.get('sources') or []),
                        'raw_preds': ', '.join(s['raw_predicate'] for s in (r.get('sources') or [])),
                    }
                    for r in norm_g['relationships'][:25]
                ])
                st.dataframe(norm_rel_df, width='stretch', hide_index=True)
            if bundle['norm_issues']:
                st.warning(f"Issues khi chuẩn hóa: {len(bundle['norm_issues'])}")
                if is_tech:
                    st.json(bundle['norm_issues'])

    with tabs[1]:
        dedup_sum = ranked.get('dedup_summary') or {}
        dedup_txt = (
            f" · **Entity Dedup:** merged `{dedup_sum.get('merged_clusters', 0)}` cụm (`-{dedup_sum.get('aliases_removed', 0)}` alias)"
            if dedup_sum else ''
        )
        st.markdown(f"**Bảng xếp hạng đối tượng (`{ranked['method']}`)** — Weights: `{ranked['weights']}`{dedup_txt}")
        if ranked['ranking']:
            obj_lbl = {o['object_id']: o['label'] for o in ranked['objects']}
            obj_attrs = {o['object_id']: ', '.join(o.get('attributes') or []) for o in ranked['objects']}
            obj_aliases = {o['object_id']: ', '.join(str(a) for a in (o.get('alias_object_ids') or [])) for o in ranked['objects']}
            rk_df = pd.DataFrame([
                {
                    'Rank': r['rank'],
                    'Object ID': r['object_id'],
                    'Label': obj_lbl.get(r['object_id'], ''),
                    'Score': round(r['score'], 4),
                    'Area': round(r['features']['area'], 4) if r['features']['area'] is not None else None,
                    'AreaSal': round(r['features'].get('area_salience'), 4) if r['features'].get('area_salience') is not None else None,
                    'Center': round(r['features']['center'], 4) if r['features']['center'] is not None else None,
                    'RelDeg': round(r['features'].get('relative_degree', 0.0), 4),
                    'FG Prior': round(r['features'].get('fg_prior', 1.0), 2),
                    'In/Out': f"{r['features']['in_degree']}/{r['features']['out_degree']}",
                    'Attributes': obj_attrs.get(r['object_id'], ''),
                    'Aliases': obj_aliases.get(r['object_id'], ''),
                    'Flags': ', '.join(r['flags']),
                }
                for r in ranked['ranking']
            ])
            st.dataframe(rk_df, width='stretch', hide_index=True)
            if is_tech:
                with st.expander('Chi tiết Contributions theo từng Object'):
                    st.json(ranked['ranking'][:15])
        else:
            st.info('Đồ thị rỗng: `ranking = []`.')

    with tabs[2]:
        st.markdown(f"**Plan Type:** `{plan['plan_type']}` · **Primary Object:** `{plan['primary_object_id']}` (`{plan['primary_object_reason']}`)")
        if plan['facts']:
            st.markdown('**Dữ kiện được chọn (`Selected Facts`):**')
            st.dataframe(pd.DataFrame(plan['facts']), width='stretch', hide_index=True)
        else:
            st.warning(f"Không có dữ kiện được chọn: `{plan.get('error_reason')}`")

        trace_rows = plan.get('candidate_trace') or []
        if is_tech and trace_rows:
            st.markdown('**Chi tiết chấm điểm Relationship (`Score Breakdown` & Quyết định chọn/loại thực tế từ Backend):**')
            trace_df = pd.DataFrame([
                {
                    'Subject': f"{tr['subject_label']} ({tr['subject_id']})",
                    'Predicate': tr['predicate'],
                    'Object': f"{tr['object_label']} ({tr['object_id']})",
                    'Category': tr['predicate_category'],
                    'Base Score': tr['base_score'],
                    'Primary Bonus': tr['primary_bonus'],
                    'Sem Red Penalty': tr['semantic_redundancy_penalty'],
                    'Part-Whole Penalty': tr['part_whole_penalty'],
                    'Info Gain': tr['information_gain'],
                    'Diversity Bonus': tr['diversity_bonus'],
                    'Final Score': tr['final_score'],
                    'Decision': tr['decision'],
                    'Reason': tr['reason'],
                }
                for tr in trace_rows
            ])
            st.dataframe(trace_df, width='stretch', hide_index=True)

        c_dup, c_attr = st.columns(2)
        with c_dup:
            st.markdown(f"**Quan hệ trùng / ngược bị loại (`dropped_duplicates`: {len(plan['dropped_duplicates'])})**")
            if plan['dropped_duplicates']:
                st.dataframe(pd.DataFrame(plan['dropped_duplicates']), width='stretch', hide_index=True)
            else:
                st.caption('Không có quan hệ trùng bị loại.')
        with c_attr:
            dropped_attr_rows = []
            for eid_str, ent in (plan.get('entities') or {}).items():
                for da in ent.get('dropped_attributes') or []:
                    dropped_attr_rows.append({'object_id': eid_str, 'label': ent['label'], 'attr': da['attr'], 'reason': da['reason']})
            st.markdown(f"**Thuộc tính bị loại (`dropped_attributes`: {len(dropped_attr_rows)})**")
            if dropped_attr_rows:
                st.dataframe(pd.DataFrame(dropped_attr_rows), width='stretch', hide_index=True)
            else:
                st.caption('Không có thuộc tính bị loại.')

    with tabs[3]:
        applied_ids = {r['rule_id'] for r in k1['applied_rules']}
        st.markdown(f"**Các câu/cụm thành phần được sinh (`generated_fragments`: {len(k1['generated_fragments'])})**")
        if k1['generated_fragments']:
            for frag in k1['generated_fragments']:
                st.markdown(
                    f"""
<div class="frag-card">
  <b>{frag['fragment_id']}</b> · Rule: <code>{frag['rule_id']}</code> · Facts: <code>{frag['fact_ids']}</code><br/>
  <span style="font-size:1.05rem; color:#6ee7b7;">“{frag['text']}”</span>
</div>
""",
                    unsafe_allow_html=True,
                )
        else:
            st.info('Không có fragment được sinh.')

        st.markdown(f"**Thư viện 21 Template Rule** (Highlight xanh = đang áp dụng cho ảnh `{active_vid}`)")
        lib_df = pd.DataFrame([
            {
                'Active': '✅ APPLIED' if r.template_id in applied_ids else '',
                'Rule ID': r.template_id,
                'Type': r.plan_type,
                'Priority': r.priority,
                'Template': r.template,
                'Required Structure': r.required_structure,
                'Example': r.example_output,
            }
            for r in TEMPLATE_LIBRARY
        ])
        if is_tech:
            st.dataframe(
                lib_df.style.apply(lambda row: ['background-color: #064e3b; color: #ecfdf5' if row['Active'] else '' for _ in row], axis=1),
                width='stretch',
                hide_index=True,
            )
        else:
            active_df = lib_df[lib_df['Active'] != '']
            st.dataframe(active_df if not active_df.empty else lib_df.head(6), width='stretch', hide_index=True)
            with st.expander('Xem toàn bộ 21 Template Rules'):
                st.dataframe(lib_df, width='stretch', hide_index=True)

    with tabs[4]:
        st.markdown('**Quá trình Content Aggregation & Đồng sở chỉ theo `object_id`**')
        agg_rules = [r for r in k1['applied_rules'] if r['stage'] == 'aggregation']
        if agg_rules:
            st.dataframe(pd.DataFrame(agg_rules), width='stretch', hide_index=True)
        else:
            st.caption('Không cần luật gộp đa câu (chỉ có 1 fragment hoặc không có fragment).')

        cov_col1, cov_col2 = st.columns(2)
        with cov_col1:
            st.success(f"Covered Fact IDs ({len(k1['covered_fact_ids'])}): `{k1['covered_fact_ids']}`")
        with cov_col2:
            if k1['uncovered_fact_ids']:
                st.warning(f"Uncovered Fact IDs: `{k1['uncovered_fact_ids']}`")
            else:
                st.info('Uncovered Fact IDs: `[]` (Phủ 100% dữ kiện đã chọn)')

        st.markdown('**Fact Provenance (Truy vết dữ kiện về KG chuẩn hóa & KG gốc):**')
        st.json(k1['fact_provenance'])

    with tabs[5]:
        st.info(
            '🔒 **Khu vực Evaluation Cô lập:** Dữ liệu MS COCO bên dưới chỉ được truy xuất SAU KHI caption K1 đã sinh xong để đối chiếu trực quan. '
            'Pipeline sinh K1 tuyệt đối không đọc hay phụ thuộc vào caption tham chiếu.'
        )
        eval_refs = _cached_eval_refs(active_vid)
        if eval_refs['available']:
            st.markdown(f"**COCO Image ID:** `{eval_refs['coco_id']}` · **Split:** `{eval_refs['coco_split']}`")
            for idx, cap in enumerate(eval_refs['captions'], start=1):
                st.markdown(f"- **Ref {idx}** (`caption_id={cap['caption_id']}`): {cap['caption']}")
        else:
            st.warning(f"Ảnh VG `{active_vid}` không có bản ghi đối chiếu MS COCO duy nhất (`{eval_refs['reason']}`).")


if __name__ == '__main__':
    main()
