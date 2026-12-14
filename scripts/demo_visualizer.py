"""Self-contained interactive Dual-Pane VG Image + Knowledge Graph HTML/SVG widget."""
import base64
import json


def build_interactive_studio_html(
    *,
    image_bytes,
    img_size,
    vg_size,
    ranked_graph,
    selected_facts,
    preselected_oid=None,
):
    """Render synchronized VG Bounding Box viewer + zoom/pan Knowledge Graph SVG studio."""
    b64_img = base64.b64encode(image_bytes).decode('ascii')
    w = vg_size[0] or img_size[0] or 640
    h = vg_size[1] or img_size[1] or 480

    obj_map = {o['object_id']: o for o in ranked_graph.get('objects') or []}
    ranking = ranked_graph.get('ranking') or []

    selected_eids = {int(k) for k in (selected_facts.get('entities') or {}).keys()}
    primary_oid = selected_facts.get('primary_object_id')
    selected_rel_triples = {
        (r['subject_id'], r['predicate'], r['object_id']): r.get('fact_id', 'F_REL')
        for r in (selected_facts.get('selected_relations') or [])
    }

    nodes_payload = []
    for r in ranking:
        oid = r['object_id']
        obj = obj_map.get(oid, {})
        role = 'primary' if oid == primary_oid else ('selected' if oid in selected_eids else ('top10' if r['rank'] <= 10 else 'other'))
        nodes_payload.append({
            'id': oid,
            'label': obj.get('label', str(oid)),
            'rank': r['rank'],
            'score': round(r['score'], 4),
            'area': round(r['features']['area'], 4) if r['features']['area'] is not None else None,
            'center': round(r['features']['center'], 4) if r['features']['center'] is not None else None,
            'graph_score': round(r['features']['graph_score'], 4),
            'in_degree': r['features']['in_degree'],
            'out_degree': r['features']['out_degree'],
            'attributes': obj.get('attributes') or [],
            'selected_attributes': ((selected_facts.get('entities') or {}).get(str(oid)) or {}).get('selected_attributes', []),
            'flags': r.get('flags') or [],
            'bbox': obj.get('bbox'),
            'role': role,
        })

    edges_payload = []
    for idx, rel in enumerate(ranked_graph.get('relationships') or []):
        key = (rel['subject_id'], rel['predicate'], rel['object_id'])
        fid = selected_rel_triples.get(key)
        edges_payload.append({
            'id': f'e_{idx}',
            'source': rel['subject_id'],
            'target': rel['object_id'],
            'predicate': rel['predicate'],
            'selected_fact_id': fid,
            'is_selected': fid is not None,
        })

    payload = {
        'width': w,
        'height': h,
        'imgDataUri': f'data:image/jpeg;base64,{b64_img}',
        'nodes': nodes_payload,
        'edges': edges_payload,
        'preselectedId': preselected_oid if preselected_oid is not None else primary_oid,
    }
    data_json = json.dumps(payload, ensure_ascii=False)

    return f"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="utf-8" />
<style>
  * {{ box-sizing: border-box; font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }}
  body {{ margin: 0; background: #0b1120; color: #e2e8f0; overflow: hidden; }}
  .studio-wrap {{
    display: flex;
    flex-direction: column;
    height: 670px;
    border: 1px solid #1e293b;
    border-radius: 12px;
    background: #0f172a;
    overflow: hidden;
  }}
  .toolbar {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 8px 12px;
    background: #111c33;
    border-bottom: 1px solid #1e293b;
    gap: 8px;
    flex-wrap: wrap;
  }}
  .group {{ display: flex; align-items: center; gap: 6px; flex-wrap: wrap; }}
  .title-pill {{
    font-size: 12px;
    font-weight: 600;
    color: #93c5fd;
    letter-spacing: .02em;
    margin-right: 6px;
  }}
  .btn {{
    background: #1e293b;
    color: #cbd5e1;
    border: 1px solid #334155;
    border-radius: 6px;
    padding: 4px 9px;
    font-size: 12px;
    cursor: pointer;
    transition: all .15s ease;
  }}
  .btn:hover {{ background: #334155; color: #fff; }}
  .btn.active {{ background: #2563eb; border-color: #3b82f6; color: #fff; font-weight: 600; }}
  .panes {{
    display: grid;
    grid-template-columns: 1fr 1.15fr;
    flex: 1;
    min-height: 0;
  }}
  .pane {{
    position: relative;
    overflow: hidden;
    background: #090e1a;
  }}
  .pane-left {{ border-right: 1px solid #1e293b; }}
  .pane-badge {{
    position: absolute;
    top: 10px;
    left: 10px;
    z-index: 5;
    background: rgba(15, 23, 42, 0.85);
    border: 1px solid #334155;
    border-radius: 6px;
    padding: 4px 8px;
    font-size: 11px;
    color: #cbd5e1;
    pointer-events: none;
  }}
  .pane-controls {{
    position: absolute;
    top: 10px;
    right: 10px;
    z-index: 5;
    display: flex;
    gap: 4px;
  }}
  .legend {{
    position: absolute;
    bottom: 10px;
    left: 10px;
    z-index: 5;
    display: flex;
    gap: 10px;
    background: rgba(15, 23, 42, 0.88);
    border: 1px solid #1e293b;
    border-radius: 6px;
    padding: 4px 8px;
    font-size: 11px;
    pointer-events: none;
  }}
  .dot {{ display: inline-block; width: 9px; height: 9px; border-radius: 50%; margin-right: 4px; }}
  svg {{ width: 100%; height: 100%; display: block; user-select: none; }}
  .inspector {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 9px 14px;
    background: #0b1324;
    border-top: 1px solid #1e293b;
    min-height: 58px;
    font-size: 12px;
    gap: 12px;
  }}
  .insp-main {{ display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }}
  .chip {{
    background: #1e293b;
    border: 1px solid #334155;
    border-radius: 999px;
    padding: 2px 9px;
    font-size: 11px;
    color: #e2e8f0;
  }}
  .chip-primary {{ background: rgba(16, 185, 129, 0.16); border-color: #10b981; color: #6ee7b7; }}
  .chip-attr {{ background: rgba(59, 130, 246, 0.16); border-color: #3b82f6; color: #93c5fd; }}
  .chip-warn {{ background: rgba(245, 158, 11, 0.16); border-color: #f59e0b; color: #fcd34d; }}
  .empty-state {{
    display: flex; align-items: center; justify-content: center;
    height: 100%; color: #94a3b8; font-size: 13px; text-align: center; padding: 20px;
  }}
</style>
</head>
<body>
<div class="studio-wrap">
  <div class="toolbar">
    <div class="group">
      <span class="title-pill">BBOX HIỂN THỊ:</span>
      <button class="btn active" id="bboxSelBtn" onclick="setBboxMode('selected')">Selected Facts</button>
      <button class="btn" id="bboxTopBtn" onclick="setBboxMode('top10')">Top-10 Ranking</button>
      <button class="btn" id="bboxAllBtn" onclick="setBboxMode('all')">Tất cả Object</button>
    </div>
    <div class="group">
      <span class="title-pill">ĐỒ THỊ KG:</span>
      <button class="btn active" id="kgSubBtn" onclick="setKgMode('selected')">Subgraph K1 & Lân cận</button>
      <button class="btn" id="kgTopBtn" onclick="setKgMode('top15')">Top-15 Ranking</button>
      <button class="btn" id="kgAllBtn" onclick="setKgMode('all')">Toàn bộ KG</button>
    </div>
  </div>

  <div class="panes">
    <div class="pane pane-left" id="imgPane">
      <div class="pane-badge" id="imgBadge">VG Image + Bounding Boxes (Scroll: zoom, Drag: pan)</div>
      <div class="pane-controls">
        <button class="btn" onclick="zoomImage(1.2)">+</button>
        <button class="btn" onclick="zoomImage(0.83)">−</button>
        <button class="btn" onclick="resetImage()">Reset</button>
      </div>
      <svg id="imgSvg"></svg>
    </div>

    <div class="pane" id="kgPane">
      <div class="pane-badge" id="kgBadge">Knowledge Graph (Click node/drag, Scroll: zoom, Drag bg: pan)</div>
      <div class="pane-controls">
        <button class="btn" onclick="zoomGraph(1.2)">+</button>
        <button class="btn" onclick="zoomGraph(0.83)">−</button>
        <button class="btn" onclick="resetGraph()">Fit</button>
      </div>
      <svg id="kgSvg"></svg>
      <div class="legend">
        <span><span class="dot" style="background:#10b981;"></span>Primary Object</span>
        <span><span class="dot" style="background:#38bdf8;"></span>Selected Entity</span>
        <span><span class="dot" style="background:#f59e0b;"></span>Top-10 / Active</span>
        <span><span class="dot" style="background:#64748b;"></span>Context</span>
      </div>
    </div>
  </div>

  <div class="inspector" id="inspector">
    <div class="insp-main">Click vào node trong đồ thị hoặc bounding box trên ảnh để đối chiếu song song.</div>
  </div>
</div>

<script>
const DATA = {data_json};
let selectedId = DATA.preselectedId;
let bboxMode = 'selected';
let kgMode = DATA.nodes.length <= 28 ? 'all' : 'selected';
if (kgMode === 'all') {{
  document.getElementById('kgSubBtn').classList.remove('active');
  document.getElementById('kgAllBtn').classList.add('active');
}}

const ROLE_COLOR = {{
  primary: '#10b981',
  selected: '#38bdf8',
  top10: '#f59e0b',
  other: '#64748b',
}};

const nodeMap = new Map(DATA.nodes.map(n => [n.id, n]));

// --- IMAGE + BBOX PAN/ZOOM ---
const imgSvg = document.getElementById('imgSvg');
let imgZoom = 1, imgPanX = 0, imgPanY = 0;
let imgDragging = false, imgStartX = 0, imgStartY = 0;

function renderImage() {{
  const rect = imgSvg.getBoundingClientRect();
  const pw = rect.width || 500, ph = rect.height || 520;
  const scale = Math.min(pw / DATA.width, ph / DATA.height) * 0.94;
  const ox = (pw - DATA.width * scale) / 2;
  const oy = (ph - DATA.height * scale) / 2;

  imgSvg.innerHTML = '';
  const g = document.createElementNS('http://www.w3.org/2000/svg', 'g');
  g.setAttribute('transform', `translate(${{imgPanX}}, ${{imgPanY}}) scale(${{imgZoom}}) translate(${{ox}}, ${{oy}}) scale(${{scale}})`);

  const image = document.createElementNS('http://www.w3.org/2000/svg', 'image');
  image.setAttributeNS('http://www.w3.org/1999/xlink', 'href', DATA.imgDataUri);
  image.setAttribute('width', DATA.width);
  image.setAttribute('height', DATA.height);
  g.appendChild(image);

  const visibleNodes = DATA.nodes.filter(n => {{
    if (!n.bbox) return false;
    if (n.id === selectedId) return true;
    if (bboxMode === 'all') return true;
    if (bboxMode === 'top10') return n.rank <= 10 || n.role === 'primary' || n.role === 'selected';
    return n.role === 'primary' || n.role === 'selected';
  }});

  // Draw non-selected first, selected last so highlight stays on top.
  visibleNodes.sort((a, b) => (a.id === selectedId ? 1 : 0) - (b.id === selectedId ? 1 : 0));

  for (const n of visibleNodes) {{
    const isSel = n.id === selectedId;
    const color = isSel ? '#f43f5e' : (ROLE_COLOR[n.role] || '#64748b');
    const b = n.bbox;
    const box = document.createElementNS('http://www.w3.org/2000/svg', 'rect');
    box.setAttribute('x', b.x);
    box.setAttribute('y', b.y);
    box.setAttribute('width', b.w);
    box.setAttribute('height', b.h);
    box.setAttribute('fill', isSel ? 'rgba(244, 63, 94, 0.16)' : 'rgba(15, 23, 42, 0.05)');
    box.setAttribute('stroke', color);
    box.setAttribute('stroke-width', (isSel ? 3.5 : 2) / (scale * imgZoom));
    box.style.cursor = 'pointer';
    box.addEventListener('click', (ev) => {{ ev.stopPropagation(); selectNode(n.id); }});
    g.appendChild(box);

    if (isSel || bboxMode !== 'all' || n.rank <= 6) {{
      const fontSize = Math.max(11, 13 / (scale * imgZoom));
      const padX = 5 / (scale * imgZoom);
      const padY = 3 / (scale * imgZoom);
      const tag = `#${{n.rank}} ${{n.label}}`;
      const lblBg = document.createElementNS('http://www.w3.org/2000/svg', 'rect');
      const estW = tag.length * fontSize * 0.58 + padX * 2;
      const estH = fontSize + padY * 2;
      const ly = Math.max(0, b.y - estH);
      lblBg.setAttribute('x', b.x);
      lblBg.setAttribute('y', ly);
      lblBg.setAttribute('width', estW);
      lblBg.setAttribute('height', estH);
      lblBg.setAttribute('rx', 3 / (scale * imgZoom));
      lblBg.setAttribute('fill', color);
      lblBg.style.cursor = 'pointer';
      lblBg.addEventListener('click', (ev) => {{ ev.stopPropagation(); selectNode(n.id); }});
      g.appendChild(lblBg);

      const txt = document.createElementNS('http://www.w3.org/2000/svg', 'text');
      txt.setAttribute('x', b.x + padX);
      txt.setAttribute('y', ly + fontSize);
      txt.setAttribute('fill', '#ffffff');
      txt.setAttribute('font-size', fontSize);
      txt.setAttribute('font-weight', '700');
      txt.style.pointerEvents = 'none';
      txt.textContent = tag;
      g.appendChild(txt);
    }}
  }}
  imgSvg.appendChild(g);
}}

imgSvg.addEventListener('wheel', (e) => {{
  e.preventDefault();
  const factor = e.deltaY < 0 ? 1.12 : 0.89;
  zoomImage(factor, e);
}}, {{ passive: false }});
imgSvg.addEventListener('mousedown', (e) => {{ imgDragging = true; imgStartX = e.clientX - imgPanX; imgStartY = e.clientY - imgPanY; }});
window.addEventListener('mousemove', (e) => {{
  if (imgDragging) {{ imgPanX = e.clientX - imgStartX; imgPanY = e.clientY - imgStartY; renderImage(); }}
}});
window.addEventListener('mouseup', () => {{ imgDragging = false; }});

function zoomImage(factor, ev) {{
  const rect = imgSvg.getBoundingClientRect();
  const cx = ev ? ev.clientX - rect.left : rect.width / 2;
  const cy = ev ? ev.clientY - rect.top : rect.height / 2;
  const next = Math.max(0.5, Math.min(8, imgZoom * factor));
  imgPanX = cx - (cx - imgPanX) * (next / imgZoom);
  imgPanY = cy - (cy - imgPanY) * (next / imgZoom);
  imgZoom = next;
  renderImage();
}}
function resetImage() {{ imgZoom = 1; imgPanX = 0; imgPanY = 0; renderImage(); }}

function setBboxMode(mode) {{
  bboxMode = mode;
  document.getElementById('bboxSelBtn').classList.toggle('active', mode === 'selected');
  document.getElementById('bboxTopBtn').classList.toggle('active', mode === 'top10');
  document.getElementById('bboxAllBtn').classList.toggle('active', mode === 'all');
  renderImage();
}}

// --- KNOWLEDGE GRAPH ZOOM/PAN/DRAG ---
const kgSvg = document.getElementById('kgSvg');
let kgZoom = 1, kgPanX = 0, kgPanY = 0;
let kgDraggingBg = false, kgDragStartX = 0, kgDragStartY = 0;
let draggedNode = null;
let nodePositions = new Map();

function computeSubgraph() {{
  if (DATA.nodes.length === 0) return {{ nodes: [], edges: [] }};
  let keep = new Set();
  if (kgMode === 'all') {{
    DATA.nodes.forEach(n => keep.add(n.id));
  }} else if (kgMode === 'top15') {{
    DATA.nodes.filter(n => n.rank <= 15 || n.role === 'primary' || n.role === 'selected').forEach(n => keep.add(n.id));
  }} else {{
    DATA.nodes.filter(n => n.role === 'primary' || n.role === 'selected').forEach(n => keep.add(n.id));
    if (selectedId !== null) keep.add(selectedId);
    for (const e of DATA.edges) {{
      if (e.is_selected || keep.has(e.source) || keep.has(e.target)) {{
        if (keep.size < 20 || e.is_selected) {{
          keep.add(e.source);
          keep.add(e.target);
        }}
      }}
    }}
    if (keep.size === 0) DATA.nodes.slice(0, 10).forEach(n => keep.add(n.id));
  }}
  const subNodes = DATA.nodes.filter(n => keep.has(n.id));
  const subEdges = DATA.edges.filter(e => keep.has(e.source) && keep.has(e.target));
  return {{ nodes: subNodes, edges: subEdges }};
}}

function layoutGraph(sub) {{
  const rect = kgSvg.getBoundingClientRect();
  const W = rect.width || 560, H = rect.height || 520;
  const cx = W / 2, cy = H / 2;
  const nodes = sub.nodes;
  if (!nodes.length) return;

  // Deterministic initial placement by rank + deterministic force relaxation
  nodes.forEach((n, idx) => {{
    if (!nodePositions.has(n.id)) {{
      const ring = n.role === 'primary' ? 0 : (n.role === 'selected' ? 120 : 190 + (idx % 3) * 45);
      const angle = (idx / Math.max(1, nodes.length)) * Math.PI * 2;
      nodePositions.set(n.id, {{
        x: cx + ring * Math.cos(angle),
        y: cy + ring * Math.sin(angle),
      }});
    }}
  }});

  const kRepel = 3800;
  const kSpring = 0.04;
  const idealLen = 145;
  for (let iter = 0; iter < 90; iter++) {{
    const disp = new Map(nodes.map(n => [n.id, {{ dx: 0, dy: 0 }}]));
    for (let i = 0; i < nodes.length; i++) {{
      for (let j = i + 1; j < nodes.length; j++) {{
        const a = nodes[i], b = nodes[j];
        const pa = nodePositions.get(a.id), pb = nodePositions.get(b.id);
        let dx = pa.x - pb.x, dy = pa.y - pb.y;
        let dist2 = dx * dx + dy * dy + 0.01;
        let dist = Math.sqrt(dist2);
        let f = kRepel / dist2;
        disp.get(a.id).dx += (dx / dist) * f;
        disp.get(a.id).dy += (dy / dist) * f;
        disp.get(b.id).dx -= (dx / dist) * f;
        disp.get(b.id).dy -= (dy / dist) * f;
      }}
    }}
    for (const e of sub.edges) {{
      const pa = nodePositions.get(e.source), pb = nodePositions.get(e.target);
      if (!pa || !pb) continue;
      let dx = pb.x - pa.x, dy = pb.y - pa.y;
      let dist = Math.sqrt(dx * dx + dy * dy) + 0.01;
      let f = kSpring * (dist - idealLen);
      disp.get(e.source).dx += (dx / dist) * f;
      disp.get(e.source).dy += (dy / dist) * f;
      disp.get(e.target).dx -= (dx / dist) * f;
      disp.get(e.target).dy -= (dy / dist) * f;
    }}
    for (const n of nodes) {{
      const p = nodePositions.get(n.id);
      const d = disp.get(n.id);
      // Gentle gravity to center
      d.dx += (cx - p.x) * 0.015;
      d.dy += (cy - p.y) * 0.015;
      p.x += Math.max(-18, Math.min(18, d.dx));
      p.y += Math.max(-18, Math.min(18, d.dy));
    }}
  }}
}}

function renderGraph() {{
  kgSvg.innerHTML = '';
  const sub = computeSubgraph();
  if (!sub.nodes.length) {{
    kgSvg.innerHTML = '<foreignObject width="100%" height="100%"><div xmlns="http://www.w3.org/1999/xhtml" class="empty-state">Đồ thị rỗng (0 objects, 0 relationships) — Không có node/cạnh để hiển thị.</div></foreignObject>';
    return;
  }}

  const defs = document.createElementNS('http://www.w3.org/2000/svg', 'defs');
  for (const [id, col] of [['arrow-default', '#475569'], ['arrow-selected', '#2dd4bf'], ['arrow-active', '#f43f5e']]) {{
    const m = document.createElementNS('http://www.w3.org/2000/svg', 'marker');
    m.setAttribute('id', id);
    m.setAttribute('viewBox', '0 0 10 10');
    m.setAttribute('refX', '9');
    m.setAttribute('refY', '5');
    m.setAttribute('markerWidth', '7');
    m.setAttribute('markerHeight', '7');
    m.setAttribute('orient', 'auto-start-reverse');
    const path = document.createElementNS('http://www.w3.org/2000/svg', 'path');
    path.setAttribute('d', 'M 0 1 L 10 5 L 0 9 z');
    path.setAttribute('fill', col);
    m.appendChild(path);
    defs.appendChild(m);
  }}
  kgSvg.appendChild(defs);

  const g = document.createElementNS('http://www.w3.org/2000/svg', 'g');
  g.setAttribute('transform', `translate(${{kgPanX}}, ${{kgPanY}}) scale(${{kgZoom}})`);

  // Edges
  const pairCount = new Map();
  for (const e of sub.edges) {{
    const k = e.source < e.target ? `${{e.source}}_${{e.target}}` : `${{e.target}}_${{e.source}}`;
    pairCount.set(k, (pairCount.get(k) || 0) + 1);
  }}
  const pairIdx = new Map();

  for (const e of sub.edges) {{
    const ps = nodePositions.get(e.source), pt = nodePositions.get(e.target);
    if (!ps || !pt) continue;
    const isIncident = e.source === selectedId || e.target === selectedId;
    const color = isIncident ? '#f43f5e' : (e.is_selected ? '#2dd4bf' : '#475569');
    const marker = isIncident ? 'url(#arrow-active)' : (e.is_selected ? 'url(#arrow-selected)' : 'url(#arrow-default)');

    const k = e.source < e.target ? `${{e.source}}_${{e.target}}` : `${{e.target}}_${{e.source}}`;
    const cur = pairIdx.get(k) || 0;
    pairIdx.set(k, cur + 1);
    const curveOffset = pairCount.get(k) > 1 ? (cur % 2 === 0 ? 22 : -22) : 0;

    const dx = pt.x - ps.x, dy = pt.y - ps.y;
    const dist = Math.sqrt(dx * dx + dy * dy) || 1;
    const rTarget = 18 + (nodeMap.get(e.target)?.score || 0) * 14;
    const rSource = 18 + (nodeMap.get(e.source)?.score || 0) * 14;
    const sx = ps.x + (dx / dist) * rSource;
    const sy = ps.y + (dy / dist) * rSource;
    const tx = pt.x - (dx / dist) * (rTarget + 4);
    const ty = pt.y - (dy / dist) * (rTarget + 4);
    const mx = (sx + tx) / 2 - (dy / dist) * curveOffset;
    const my = (sy + ty) / 2 + (dx / dist) * curveOffset;

    const path = document.createElementNS('http://www.w3.org/2000/svg', 'path');
    path.setAttribute('d', `M ${{sx}} ${{sy}} Q ${{mx}} ${{my}} ${{tx}} ${{ty}}`);
    path.setAttribute('fill', 'none');
    path.setAttribute('stroke', color);
    path.setAttribute('stroke-width', e.is_selected || isIncident ? '2.4' : '1.3');
    path.setAttribute('stroke-opacity', e.is_selected || isIncident ? '0.95' : '0.55');
    path.setAttribute('marker-end', marker);
    g.appendChild(path);

    if (e.is_selected || isIncident || sub.edges.length <= 24) {{
      const lbl = document.createElementNS('http://www.w3.org/2000/svg', 'text');
      lbl.setAttribute('x', mx);
      lbl.setAttribute('y', my - 4);
      lbl.setAttribute('text-anchor', 'middle');
      lbl.setAttribute('fill', e.is_selected ? '#5eead4' : (isIncident ? '#fda4af' : '#94a3b8'));
      lbl.setAttribute('font-size', e.is_selected ? '11' : '10');
      lbl.setAttribute('font-weight', e.is_selected ? '700' : '500');
      lbl.textContent = e.selected_fact_id ? `${{e.predicate}} [${{e.selected_fact_id}}]` : e.predicate;
      g.appendChild(lbl);
    }}
  }}

  // Nodes
  for (const n of sub.nodes) {{
    const p = nodePositions.get(n.id);
    const isSel = n.id === selectedId;
    const r = 15 + n.score * 14;
    const color = ROLE_COLOR[n.role] || '#64748b';

    const ng = document.createElementNS('http://www.w3.org/2000/svg', 'g');
    ng.style.cursor = 'pointer';
    ng.addEventListener('mousedown', (ev) => {{
      ev.stopPropagation();
      draggedNode = n.id;
      selectNode(n.id);
    }});

    if (isSel) {{
      const ring = document.createElementNS('http://www.w3.org/2000/svg', 'circle');
      ring.setAttribute('cx', p.x);
      ring.setAttribute('cy', p.y);
      ring.setAttribute('r', r + 6);
      ring.setAttribute('fill', 'none');
      ring.setAttribute('stroke', '#f43f5e');
      ring.setAttribute('stroke-width', '2.5');
      ng.appendChild(ring);
    }}

    const circle = document.createElementNS('http://www.w3.org/2000/svg', 'circle');
    circle.setAttribute('cx', p.x);
    circle.setAttribute('cy', p.y);
    circle.setAttribute('r', r);
    circle.setAttribute('fill', color);
    circle.setAttribute('fill-opacity', '0.9');
    circle.setAttribute('stroke', isSel ? '#ffffff' : '#0f172a');
    circle.setAttribute('stroke-width', '2');
    ng.appendChild(circle);

    const rankTxt = document.createElementNS('http://www.w3.org/2000/svg', 'text');
    rankTxt.setAttribute('x', p.x);
    rankTxt.setAttribute('y', p.y + 4);
    rankTxt.setAttribute('text-anchor', 'middle');
    rankTxt.setAttribute('fill', '#ffffff');
    rankTxt.setAttribute('font-size', '11');
    rankTxt.setAttribute('font-weight', '700');
    rankTxt.textContent = `#${{n.rank}}`;
    ng.appendChild(rankTxt);

    const lbl = document.createElementNS('http://www.w3.org/2000/svg', 'text');
    lbl.setAttribute('x', p.x);
    lbl.setAttribute('y', p.y + r + 13);
    lbl.setAttribute('text-anchor', 'middle');
    lbl.setAttribute('fill', isSel ? '#ffffff' : '#cbd5e1');
    lbl.setAttribute('font-size', '11.5');
    lbl.setAttribute('font-weight', isSel ? '700' : '600');
    lbl.textContent = n.label;
    ng.appendChild(lbl);

    g.appendChild(ng);
  }}
  kgSvg.appendChild(g);
}}

kgSvg.addEventListener('wheel', (e) => {{
  e.preventDefault();
  zoomGraph(e.deltaY < 0 ? 1.12 : 0.89, e);
}}, {{ passive: false }});
kgSvg.addEventListener('mousedown', (e) => {{
  kgDraggingBg = true;
  kgDragStartX = e.clientX - kgPanX;
  kgDragStartY = e.clientY - kgPanY;
}});
window.addEventListener('mousemove', (e) => {{
  if (draggedNode !== null) {{
    const rect = kgSvg.getBoundingClientRect();
    nodePositions.set(draggedNode, {{
      x: (e.clientX - rect.left - kgPanX) / kgZoom,
      y: (e.clientY - rect.top - kgPanY) / kgZoom,
    }});
    renderGraph();
  }} else if (kgDraggingBg) {{
    kgPanX = e.clientX - kgDragStartX;
    kgPanY = e.clientY - kgDragStartY;
    renderGraph();
  }}
}});
window.addEventListener('mouseup', () => {{
  draggedNode = null;
  kgDraggingBg = false;
}});

function zoomGraph(factor, ev) {{
  const rect = kgSvg.getBoundingClientRect();
  const cx = ev ? ev.clientX - rect.left : rect.width / 2;
  const cy = ev ? ev.clientY - rect.top : rect.height / 2;
  const next = Math.max(0.35, Math.min(4, kgZoom * factor));
  kgPanX = cx - (cx - kgPanX) * (next / kgZoom);
  kgPanY = cy - (cy - kgPanY) * (next / kgZoom);
  kgZoom = next;
  renderGraph();
}}
function resetGraph() {{
  kgZoom = 1; kgPanX = 0; kgPanY = 0;
  nodePositions.clear();
  layoutGraph(computeSubgraph());
  renderGraph();
}}
function setKgMode(mode) {{
  kgMode = mode;
  document.getElementById('kgSubBtn').classList.toggle('active', mode === 'selected');
  document.getElementById('kgTopBtn').classList.toggle('active', mode === 'top15');
  document.getElementById('kgAllBtn').classList.toggle('active', mode === 'all');
  resetGraph();
}}

function updateInspector() {{
  const box = document.getElementById('inspector');
  const n = nodeMap.get(selectedId);
  if (!n) {{
    box.innerHTML = '<div class="insp-main">Không có đối tượng được chọn (đồ thị rỗng hoặc chưa chọn node).</div>';
    return;
  }}
  const attrs = n.attributes.length ? n.attributes.join(', ') : 'không có';
  const selAttrs = n.selected_attributes.length ? n.selected_attributes.join(', ') : '—';
  const flags = n.flags.length ? `<span class="chip chip-warn">flags: ${{n.flags.join(', ')}}</span>` : '';
  const rels = DATA.edges
    .filter(e => e.source === n.id || e.target === n.id)
    .slice(0, 4)
    .map(e => `${{nodeMap.get(e.source)?.label || e.source}} <b>${{e.predicate}}</b> ${{nodeMap.get(e.target)?.label || e.target}}`)
    .join(' · ');
  box.innerHTML = `
    <div class="insp-main">
      <span class="chip chip-primary">Rank #${{n.rank}} · ${{n.label}} (ID ${{n.id}})</span>
      <span class="chip">Score: <b>${{n.score}}</b> (A=${{n.area ?? 'null'}}, C=${{n.center ?? 'null'}}, G=${{n.graph_score}})</span>
      <span class="chip chip-attr">Attrs: ${{attrs}} | K1: ${{selAttrs}}</span>
      ${{flags}}
    </div>
    <div style="color:#94a3b8; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; max-width:34%;">
      ${{rels || 'Isolated node'}}
    </div>
  `;
}}

function selectNode(oid) {{
  selectedId = oid;
  renderImage();
  renderGraph();
  updateInspector();
}}

window.addEventListener('resize', () => {{ renderImage(); renderGraph(); }});
layoutGraph(computeSubgraph());
renderImage();
renderGraph();
updateInspector();
</script>
</body>
</html>
"""
