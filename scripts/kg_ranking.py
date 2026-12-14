"""Deterministic Object Ranking (OR0-OR5 and OR5I) on a normalized Visual Genome KG."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import islice
import json
from math import hypot, isfinite, sqrt
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
GRAPH = ROOT / 'data/processed/normalized/full/graphs.jsonl'
META = ROOT / 'data/raw/image_data.json'
METHODS = tuple(f'OR{i}' for i in range(6)) + ('OR5I',)
FEATURE_KEYS = ('area', 'center', 'graph_score')
OR5I_FEATURE_KEYS = ('area_salience', 'center', 'relative_degree', 'fg_prior')
VERSION = 'ranked-kg/1.0'

# Controlled Thing vs Stuff / Scene-Container semantic priors (Caesar et al., CVPR 2018).
SCENE_STUFF_LABELS = {
    'sky', 'wall', 'walls', 'floor', 'ground', 'grass', 'street', 'road', 'sidewalk',
    'field', 'water', 'ocean', 'sea', 'beach', 'snow', 'sand', 'dirt', 'mud', 'ice',
    'building', 'buildings', 'house', 'room', 'bathroom', 'kitchen', 'stadium',
    'court', 'track', 'ceiling', 'roof', 'mountain', 'mountains', 'hill', 'hills',
    'forest', 'park', 'yard', 'lot', 'pavement', 'asphalt', 'concrete', 'wood',
    'background', 'foreground', 'photo', 'picture', 'image', 'scene', 'view',
    'frame', 'shot', 'trees', 'tree', 'clouds', 'cloud', 'fence', 'railing',
    'window', 'windows', 'door', 'curtain', 'curtains', 'carpet', 'rug', 'lawn',
    'meadow', 'gravel', 'highway', 'alley', 'bridge', 'runway', 'shore', 'lake',
    'river', 'pond', 'stream', 'rock', 'rocks', 'stones', 'leaves', 'foliage',
}
SURFACE_FURNITURE_LABELS = {
    'table', 'desk', 'counter', 'countertop', 'bed', 'couch', 'sofa',
    'chair', 'chairs', 'bench', 'shelf', 'cabinet', 'stand', 'stool',
}
OR5I_DEFAULT_WEIGHTS = {
    'area_salience': 0.15,
    'center': 0.15,
    'relative_degree': 0.40,
    'fg_prior': 0.30,
}


def dimensions(meta_path=META):
    """Load VG image (width, height) keyed by image_id."""
    return {r['image_id']: (r['width'], r['height']) for r in json.loads(Path(meta_path).read_bytes())}


def _is_finite_number(value):
    return type(value) in (int, float) and isfinite(value)


def spatial(bbox, width, height):
    """Compute relative area and center proximity inside VG image bounds."""
    if not (_is_finite_number(width) and _is_finite_number(height) and width > 0 and height > 0):
        return None, None, 'invalid_size'
    if not isinstance(bbox, dict) or not all(_is_finite_number(bbox.get(k)) for k in 'xywh'):
        return None, None, 'missing_box'
    x, y, w, h = (bbox[k] for k in 'xywh')
    if min(w, h) <= 0:
        return None, None, 'degenerate'
    if min(x, y) < 0 or x + w > width or y + h > height:
        return None, None, 'outside'
    area = (w * h) / (width * height)
    center = 1.0 - hypot(2.0 * x + w - width, 2.0 * y + h - height) / hypot(width, height)
    return area, min(1.0, max(0.0, center)), None


def area_salience(area):
    """Non-linear saturating transform that prevents giant background boxes from dominating."""
    if area is None:
        return None
    if area <= 0.45:
        return min(1.0, sqrt(area / 0.35))
    return max(0.25, 1.0 - 0.9 * (area - 0.45))


def foreground_prior(label):
    """Continuous Thing-vs-Stuff prior in [0, 1]; never zeros out landscape objects."""
    lbl = ' '.join(str(label).lower().split())
    if lbl in SCENE_STUFF_LABELS:
        return 0.15
    if lbl in SURFACE_FURNITURE_LABELS:
        return 0.45
    return 1.0


def features(graph, size):
    """Extract spatial, graph-structural, and salience-prior features for all objects."""
    objects = graph.get('objects') or []
    nodes = {o['object_id']: o for o in objects}
    if len(nodes) != len(objects) or not all(type(i) is int for i in nodes):
        raise ValueError('Invalid or duplicate object_id')
    neighbors, predicates = defaultdict(set), defaultdict(set)
    incoming, outgoing, seen = Counter(), Counter(), set()
    for edge in graph.get('relationships') or []:
        a, p, b = (edge[k] for k in ('subject_id', 'predicate', 'object_id'))
        if a not in nodes or b not in nodes or not isinstance(p, str) or not p.strip():
            raise ValueError('Invalid relationship')
        if a == b or (a, p, b) in seen:
            continue
        seen.add((a, p, b))
        outgoing[a] += 1
        incoming[b] += 1
        neighbors[a].add(b)
        neighbors[b].add(a)
        predicates[a].add(p)
        predicates[b].add(p)
    rows = {}
    n_nodes = len(nodes)
    max_degree = max((len(neighbors[oid]) for oid in nodes), default=0)
    for oid, obj in nodes.items():
        area, center, issue = spatial(obj.get('bbox'), *size)
        degree = len(neighbors[oid])
        pred_count = len(predicates[oid])
        total_edges = incoming[oid] + outgoing[oid]
        rows[oid] = dict(
            area=area,
            area_salience=area_salience(area),
            center=center,
            box_issue=issue,
            distinct_neighbors=degree,
            in_degree=incoming[oid],
            out_degree=outgoing[oid],
            graph_score=degree / max(1, n_nodes - 1),
            relative_degree=(degree / max_degree) if max_degree > 0 else 0.0,
            fg_prior=foreground_prior(obj.get('label', '')),
            predicate_count=pred_count,
            predicate_diversity=pred_count / max(1, total_edges),
        )
    return rows


def weights(method, alpha=0.5, custom_weights=None):
    """Resolve feature weights for OR0-OR5 and OR5I."""
    if method not in METHODS:
        raise ValueError(f'Unknown method {method}; expected one of {METHODS}')
    expected_keys = OR5I_FEATURE_KEYS if method == 'OR5I' else FEATURE_KEYS
    if custom_weights is not None:
        if method not in ('OR5', 'OR5I'):
            raise ValueError('Custom weights are only supported for OR5 and OR5I')
        if not isinstance(custom_weights, dict):
            raise ValueError('custom_weights must be a dict')
        unknown = set(custom_weights) - set(expected_keys)
        if unknown:
            raise ValueError(f'Unsupported weight keys: {sorted(unknown)}')
        raw = {}
        for k in expected_keys:
            val = custom_weights.get(k, 0.0)
            if not _is_finite_number(val) or val < 0:
                raise ValueError(f'Invalid weight for {k}: {val}')
            raw[k] = float(val)
        total = sum(raw.values())
        if total <= 0:
            raise ValueError('Sum of custom weights must be positive')
        return {k: raw[k] / total for k in expected_keys}

    if method == 'OR5I':
        return dict(OR5I_DEFAULT_WEIGHTS)

    if not _is_finite_number(alpha) or not 0.0 <= alpha <= 1.0:
        raise ValueError('Expected 0 <= alpha <= 1')
    alpha = float(alpha)
    values = [
        (0.0, 0.0, 0.0),
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
        (0.5, 0.5, 0.0),
        (alpha / 2.0, alpha / 2.0, 1.0 - alpha),
    ]
    return dict(zip(FEATURE_KEYS, values[METHODS.index(method)]))


def rank_graph(graph, size, method='OR5', alpha=0.5, *, computed=None, custom_weights=None):
    """Rank all objects in a normalized KG and preserve original graph & provenance."""
    coeff = weights(method, alpha, custom_weights=custom_weights)
    config = dict(
        version=VERSION,
        method=method,
        alpha=float(alpha) if method == 'OR5' and custom_weights is None else None,
        weights=coeff,
    )
    checksum = sha256(json.dumps(config, sort_keys=True).encode('utf-8')).hexdigest()
    feat_map = features(graph, size) if computed is None else computed
    # Ensure computed dicts passed from older callers still support OR5I lazily if needed.
    if method == 'OR5I':
        obj_map = {o['object_id']: o for o in graph.get('objects') or []}
        max_deg = max((f['distinct_neighbors'] for f in feat_map.values()), default=0)
        for oid, f in feat_map.items():
            if 'area_salience' not in f:
                f['area_salience'] = area_salience(f.get('area'))
            if 'relative_degree' not in f:
                f['relative_degree'] = (f['distinct_neighbors'] / max_deg) if max_deg > 0 else 0.0
            if 'fg_prior' not in f:
                f['fg_prior'] = foreground_prior(obj_map[oid].get('label', ''))

    active_count = sum(1 for v in coeff.values() if v > 0)
    rows = []
    for oid, f in feat_map.items():
        valid = {k: w for k, w in coeff.items() if w > 0 and f[k] is not None}
        norm = sum(valid.values())
        parts = {k: w * f[k] / norm for k, w in valid.items()} if norm > 0 else {}
        flags = [f['box_issue']] if f['box_issue'] else []
        if not f['distinct_neighbors']:
            flags.append('isolated')
        if norm == 0 and method != 'OR0':
            flags.append('fallback')
        elif norm > 0 and len(valid) < active_count:
            flags.append('renormalized')
        score = sum(parts.values(), 0.0)
        rows.append(dict(object_id=oid, features=f, contributions=parts, score=score, flags=flags))

    def sort_key(row):
        return ('fallback' in row['flags'], -row['score'])

    rows.sort(key=lambda r: (*sort_key(r), r['object_id']))
    for idx, row in enumerate(rows):
        row['rank'] = 1 if idx == 0 else (rows[idx - 1]['rank'] if sort_key(row) == sort_key(rows[idx - 1]) else idx + 1)

    return dict(
        graph,
        schema_version=VERSION,
        method=method,
        config_hash=checksum,
        weights=coeff,
        width=size[0],
        height=size[1],
        ranking=rows,
    )


def _load_id_filter(path):
    data = json.loads(Path(path).read_bytes())
    if isinstance(data, dict) and 'vg_image_ids' in data:
        data = data['vg_image_ids']
    if not isinstance(data, list) or not all(type(x) is int for x in data):
        raise ValueError('image-ids JSON must be a list of integer VG image IDs')
    return set(data)


def run(args):
    sizes = dimensions(args.meta)
    id_filter = _load_id_filter(args.image_ids) if args.image_ids else None
    custom_weights = None
    if args.weights is not None:
        keys = OR5I_FEATURE_KEYS if args.method == 'OR5I' else FEATURE_KEYS
        if len(args.weights) != len(keys):
            raise ValueError(f'--weights for {args.method} requires {len(keys)} floats: {keys}')
        custom_weights = dict(zip(keys, args.weights))

    args.output.mkdir(parents=True, exist_ok=True)
    stats = Counter()
    top_labels = Counter()
    with TemporaryDirectory(dir=args.output) as tmp:
        stage = Path(tmp)
        out_path = stage / 'ranked_graphs.jsonl'
        with args.input.open('rb') as src, out_path.open('w', encoding='utf-8') as out:
            stream = (json.loads(line) for line in src)
            if id_filter is not None:
                stream = (g for g in stream if g['image_id'] in id_filter)
            if not args.full and args.limit is not None:
                stream = islice(stream, args.limit)
            for graph in stream:
                vid = graph['image_id']
                if vid not in sizes:
                    raise ValueError(f'Missing VG metadata dimensions for image_id {vid}')
                ranked = rank_graph(
                    graph,
                    sizes[vid],
                    method=args.method,
                    alpha=args.alpha,
                    custom_weights=custom_weights,
                )
                out.write(json.dumps(ranked, ensure_ascii=False, separators=(',', ':')) + '\n')
                stats['images'] += 1
                stats['objects'] += len(ranked['ranking'])
                stats['edges'] += len(ranked['relationships'])
                if not ranked['ranking']:
                    stats['empty_graphs'] += 1
                else:
                    top_row = ranked['ranking'][0]
                    lbl_map = {o['object_id']: o['label'] for o in ranked['objects']}
                    top_labels[lbl_map[top_row['object_id']]] += 1
                    if len(ranked['ranking']) > 1 and ranked['ranking'][1]['rank'] == 1:
                        stats['top1_ties'] += 1
                for r in ranked['ranking']:
                    if 'fallback' in r['flags']:
                        stats['fallback_objects'] += 1
                    if 'renormalized' in r['flags']:
                        stats['renormalized_objects'] += 1
                    if 'isolated' in r['flags']:
                        stats['isolated_objects'] += 1
        summary = dict(
            schema_version=VERSION,
            method=args.method,
            weights=weights(args.method, args.alpha, custom_weights=custom_weights),
            counts=dict(stats),
            top1_labels_top20=top_labels.most_common(20),
        )
        (stage / 'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
        out_path.replace(args.output / 'ranked_graphs.jsonl')
        (stage / 'summary.json').replace(args.output / 'summary.json')
    print(json.dumps(summary, indent=2, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=GRAPH)
    parser.add_argument('--meta', type=Path, default=META)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--method', choices=METHODS, default='OR5')
    parser.add_argument('--alpha', type=float, default=0.5)
    parser.add_argument('--weights', type=float, nargs='+')
    parser.add_argument('--image-ids', type=Path, help='Optional JSON file with list of VG image_ids')
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--limit', type=int)
    mode.add_argument('--full', action='store_true')
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error('--limit must be positive')
    run(args)


if __name__ == '__main__':
    main()
