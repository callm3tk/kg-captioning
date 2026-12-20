"""Conservative, provenance-preserving Entity Deduplication for VG Knowledge Graphs."""
from collections import defaultdict

from kg_captioning.graph.kg_ranking import rank_graph

COMPATIBLE_GROUPS = (
    {'person', 'child', 'boy', 'kid', 'toddler'},
    {'person', 'man', 'guy', 'gentleman', 'player', 'rider', 'skier', 'skater', 'batter', 'surfer', 'motorcyclist'},
    {'person', 'child', 'girl', 'kid', 'toddler'},
    {'person', 'woman', 'lady', 'player', 'rider', 'skier', 'skater', 'surfer'},
    {'phone', 'cell phone', 'cellphone', 'mobile phone', 'smartphone', 'telephone'},
    {'rail', 'railing', 'handrail', 'banister'},
    {'bike', 'bicycle', 'mountain bike'},
    {'motorcycle', 'motorbike'},
    {'plane', 'airplane', 'aeroplane', 'jet'},
    {'couch', 'sofa', 'loveseat'},
    {'shirt', 'tshirt', 't-shirt', 'tee', 'top', 'jersey'},
    {'hat', 'cap', 'baseball hat', 'baseballcap', 'baseball cap'},
    {'short', 'shorts'},
    {'pant', 'pants', 'trouser', 'trousers'},
    {'jean', 'jeans'},
    {'sunglass', 'sunglasses'},
    {'scissor', 'scissors'},
    {'laptop', 'laptop computer'},
    {'water bottle', 'waterbottle', 'bottled water', 'bottledwater'},
    {'baseball game', 'baseballgame', 'game'},
    {'drinkholder', 'cupholder', 'drink holder', 'cup holder'},
)
GENERIC_LABELS = {'person', 'people', 'object', 'thing', 'animal', 'vehicle', 'clothing', 'food', 'item', 'part'}
PLURAL_LABELS = {'people', 'men', 'women', 'children', 'spectators', 'crowd', 'group', 'trees', 'cars', 'buildings'}
COLOR_WORDS = {'white', 'black', 'blue', 'green', 'red', 'brown', 'yellow', 'gray', 'grey', 'orange', 'pink', 'purple', 'tan', 'silver', 'gold'}
OPPOSITE_PAIRS = (
    ({'left'}, {'right'}),
    ({'top', 'upper'}, {'bottom', 'lower'}),
    ({'young', 'little', 'small'}, {'old', 'elderly', 'large', 'big'}),
    ({'tall'}, {'short'}),
    ({'open'}, {'closed'}),
)


def box_iou(b1, b2):
    if not isinstance(b1, dict) or not isinstance(b2, dict):
        return 0.0, 0.0
    w1, h1 = b1.get('w', 0), b1.get('h', 0)
    w2, h2 = b2.get('w', 0), b2.get('h', 0)
    if min(w1, h1, w2, h2) <= 0:
        return 0.0, 0.0
    x1 = max(b1['x'], b2['x'])
    y1 = max(b1['y'], b2['y'])
    x2 = min(b1['x'] + w1, b2['x'] + w2)
    y2 = min(b1['y'] + h1, b2['y'] + h2)
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    a1, a2 = w1 * h1, w2 * h2
    union = a1 + a2 - inter
    iou = inter / union if union > 0 else 0.0
    area_ratio = min(a1, a2) / max(a1, a2) if max(a1, a2) > 0 else 0.0
    return iou, area_ratio


def _attributes_conflict(a1, a2):
    s1 = {x.lower().strip() for x in (a1 or [])}
    s2 = {x.lower().strip() for x in (a2 or [])}
    c1, c2 = s1 & COLOR_WORDS, s2 & COLOR_WORDS
    if c1 and c2 and not (c1 & c2):
        return True
    for g1, g2 in OPPOSITE_PAIRS:
        if (s1 & g1 and s2 & g2) or (s1 & g2 and s2 & g1):
            return True
    return False


def _labels_compatible(o1, o2, iou, shared_rel_count):
    l1 = ' '.join(o1['label'].lower().split())
    l2 = ' '.join(o2['label'].lower().split())
    if not l1 or not l2:
        return False, None
    # Never merge plural crowds with singular labels (except pluralia-tantum pairs like short/shorts).
    if (l1 in PLURAL_LABELS) != (l2 in PLURAL_LABELS):
        return False, None

    if l1 == l2:
        if iou >= 0.72:
            return True, 'same_label_high_iou'
        if iou >= 0.55 and shared_rel_count >= 1:
            return True, 'same_label_shared_relation'
        return False, None

    for grp in COMPATIBLE_GROUPS:
        if l1 in grp and l2 in grp:
            return True, 'compatible_semantic_group'

    # Check raw_names stem/synonym overlap (e.g. child raw_names=['child','littleboy','boys'] vs boy).
    r1 = {' '.join(str(x).lower().split()) for x in (o1.get('raw_names') or []) if isinstance(x, str)}
    r2 = {' '.join(str(x).lower().split()) for x in (o2.get('raw_names') or []) if isinstance(x, str)}
    if (r1 & r2) and iou >= 0.55:
        return True, 'raw_name_overlap'
    syn1 = set(o1.get('synsets') or [])
    syn2 = set(o2.get('synsets') or [])
    if (syn1 & syn2) and iou >= 0.60:
        return True, 'shared_synset_high_iou'
    return False, None


def _can_merge_pair(o1, o2, mutual_pairs, neighbor_sigs, iou_threshold=0.52):
    id1, id2 = o1['object_id'], o2['object_id']
    if (id1, id2) in mutual_pairs or (id2, id1) in mutual_pairs:
        return False, None, 0.0
    iou, area_ratio = box_iou(o1.get('bbox'), o2.get('bbox'))
    if iou < iou_threshold or area_ratio < 0.45:
        return False, None, iou
    if _attributes_conflict(o1.get('attributes'), o2.get('attributes')):
        return False, None, iou
    shared = len(neighbor_sigs[id1] & neighbor_sigs[id2])
    ok, reason = _labels_compatible(o1, o2, iou, shared)
    return ok, reason, iou


def deduplicate_entities(ranked_graph, *, iou_threshold=0.52):
    """Merge clearly coreferent duplicate VG boxes while preserving all IDs and provenance."""
    objects = ranked_graph.get('objects') or []
    relationships = ranked_graph.get('relationships') or []
    ranking = ranked_graph.get('ranking') or []
    if len(objects) < 2:
        return dict(ranked_graph, dedup_summary={'merged_clusters': 0, 'aliases_removed': 0, 'clusters': []})

    obj_map = {o['object_id']: o for o in objects}
    score_map = {r['object_id']: r['score'] for r in ranking}

    mutual_pairs = set()
    neighbor_sigs = defaultdict(set)
    for rel in relationships:
        s, p, o = rel['subject_id'], rel['predicate'], rel['object_id']
        mutual_pairs.add((s, o))
        neighbor_sigs[s].add(('out', p, o))
        neighbor_sigs[o].add(('in', p, s))

    # Build candidate compatible pairs sorted by descending IoU.
    candidates = []
    compat_edges = defaultdict(dict)
    ids = [o['object_id'] for o in objects]
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            o1, o2 = obj_map[ids[i]], obj_map[ids[j]]
            ok, reason, iou = _can_merge_pair(o1, o2, mutual_pairs, neighbor_sigs, iou_threshold=iou_threshold)
            if ok:
                candidates.append((iou, ids[i], ids[j], reason))
                compat_edges[ids[i]][ids[j]] = (iou, reason)
                compat_edges[ids[j]][ids[i]] = (iou, reason)

    candidates.sort(key=lambda x: (-x[0], x[1], x[2]))

    # Clique-safe greedy clustering: only merge clusters if EVERY cross-pair is pairwise compatible.
    cluster_of = {oid: oid for oid in ids}
    members_of = {oid: [oid] for oid in ids}
    merge_reasons = defaultdict(list)

    for iou, u, v, reason in candidates:
        cu, cv = cluster_of[u], cluster_of[v]
        if cu == cv:
            continue
        mu, mv = members_of[cu], members_of[cv]
        if all(b in compat_edges[a] for a in mu for b in mv):
            # Merge cv into cu.
            members_of[cu] = mu + mv
            del members_of[cv]
            for m in mv:
                cluster_of[m] = cu
            merge_reasons[cu].append({'pair': [u, v], 'iou': round(iou, 4), 'reason': reason})

    merged_clusters = [m for m in members_of.values() if len(m) > 1]
    if not merged_clusters:
        return dict(ranked_graph, dedup_summary={'merged_clusters': 0, 'aliases_removed': 0, 'clusters': []})

    # Choose canonical_id per cluster: specific non-generic label > higher score > more attributes > smallest ID.
    canonical_map = {}
    cluster_logs = []
    new_objects = []

    for root_id, members in members_of.items():
        if len(members) == 1:
            oid = members[0]
            canonical_map[oid] = oid
            new_objects.append(dict(obj_map[oid], alias_object_ids=[]))
            continue

        def _canon_key(oid):
            o = obj_map[oid]
            lbl = o['label'].lower().strip()
            is_specific = lbl not in GENERIC_LABELS
            return (is_specific, round(score_map.get(oid, 0.0), 6), len(o.get('attributes') or []), -oid)

        canon_id = max(members, key=_canon_key)
        aliases = sorted(oid for oid in members if oid != canon_id)
        for oid in members:
            canonical_map[oid] = canon_id

        c_obj = dict(obj_map[canon_id])
        merged_attrs = list(dict.fromkeys(a for oid in [canon_id, *aliases] for a in (obj_map[oid].get('attributes') or [])))
        merged_raw_attrs = list(dict.fromkeys(a for oid in [canon_id, *aliases] for a in (obj_map[oid].get('raw_attributes') or [])))
        merged_names = list(dict.fromkeys(n for oid in [canon_id, *aliases] for n in (obj_map[oid].get('names') or [])))
        merged_synsets = list(dict.fromkeys(s for oid in [canon_id, *aliases] for s in (obj_map[oid].get('synsets') or [])))
        c_obj.update(
            attributes=merged_attrs,
            raw_attributes=merged_raw_attrs,
            names=merged_names,
            synsets=merged_synsets,
            alias_object_ids=aliases,
            merged_from=[
                {
                    'object_id': oid,
                    'label': obj_map[oid]['label'],
                    'attributes': obj_map[oid].get('attributes') or [],
                    'bbox': obj_map[oid].get('bbox'),
                }
                for oid in [canon_id, *aliases]
            ],
        )
        new_objects.append(c_obj)
        cluster_logs.append({
            'canonical_id': canon_id,
            'canonical_label': c_obj['label'],
            'alias_object_ids': aliases,
            'alias_labels': [obj_map[a]['label'] for a in aliases],
            'evidence': merge_reasons[root_id],
        })

    # Remap relationships to canonical IDs, drop newly created self-loops, merge duplicate triples preserving sources.
    edge_map = {}
    dropped_self_loops = 0
    for rel in relationships:
        s = canonical_map[rel['subject_id']]
        o = canonical_map[rel['object_id']]
        p = rel['predicate']
        if s == o:
            dropped_self_loops += 1
            continue
        key = (s, p, o)
        if key not in edge_map:
            edge_map[key] = dict(subject_id=s, predicate=p, object_id=o, sources=[])
        edge_map[key]['sources'].extend(rel.get('sources') or [])

    dedup_graph = dict(
        ranked_graph,
        objects=new_objects,
        relationships=list(edge_map.values()),
    )

    # Recompute ranking cleanly on deduplicated graph using the same ranking method & weights.
    method = ranked_graph.get('method', 'OR5')
    size = (ranked_graph['width'], ranked_graph['height'])
    custom_weights = ranked_graph.get('weights') if method in ('OR5', 'OR5I') else None
    re_ranked = rank_graph(dedup_graph, size, method=method, custom_weights=custom_weights)

    alias_lookup = {o['object_id']: o.get('alias_object_ids', []) for o in new_objects}
    for row in re_ranked['ranking']:
        row['alias_object_ids'] = alias_lookup.get(row['object_id'], [])

    re_ranked['dedup_summary'] = {
        'merged_clusters': len(cluster_logs),
        'aliases_removed': sum(len(c['alias_object_ids']) for c in cluster_logs),
        'dropped_self_loops': dropped_self_loops,
        'clusters': cluster_logs,
    }
    return re_ranked
