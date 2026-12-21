"""Empirical survey of OR0-OR5, alpha sensitivity, and edge cases across VG and evaluable subsets."""
import argparse
from collections import Counter
import json
from pathlib import Path

from kg_captioning.graph.kg_ranking import GRAPH, ROOT, dimensions, features, rank_graph

EVAL_IMAGES = ROOT / 'data/processed/evaluation/matched_images.jsonl'
METHODS = ('OR0', 'OR1', 'OR2', 'OR3', 'OR4', 'OR5')
ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)


def load_evaluable_vg_ids(path=EVAL_IMAGES):
    """Read ONLY vg_image_id for subset reporting; never read caption or COCO text fields."""
    with Path(path).open('rb') as stream:
        return {json.loads(line)['vg_image_id'] for line in stream}


def _init_bucket():
    return dict(
        counts=Counter(),
        top1_tie_images=Counter(),
        fallback_images=Counter(),
        renormalized_images=Counter(),
        top1_agree_or5=Counter(),
        top3_jaccard_or5=Counter(),
        alpha_top1_agree=Counter(),
        alpha_top3_jaccard=Counter(),
        top1_labels={m: Counter() for m in METHODS},
    )


def _update_bucket(bucket, graph, size, feats):
    b_counts = bucket['counts']
    b_counts['images'] += 1
    if not feats:
        b_counts['empty'] += 1
        return
    b_counts['non_empty'] += 1
    if len(feats) == 1:
        b_counts['single_node'] += 1
    if not graph['relationships']:
        b_counts['no_edges'] += 1
    if any(f['box_issue'] for f in feats.values()):
        b_counts['has_box_issue'] += 1

    lbl = {o['object_id']: o['label'] for o in graph['objects']}
    ranked_by_m = {m: rank_graph(graph, size, method=m, alpha=0.5, computed=feats) for m in METHODS}
    r5_top1 = ranked_by_m['OR5']['ranking'][0]['object_id']
    r5_top3 = {r['object_id'] for r in ranked_by_m['OR5']['ranking'][:3]}

    for m, res in ranked_by_m.items():
        rows = res['ranking']
        bucket['top1_labels'][m][lbl[rows[0]['object_id']]] += 1
        if len(rows) > 1 and rows[1]['rank'] == 1:
            bucket['top1_tie_images'][m] += 1
        if any('fallback' in r['flags'] for r in rows):
            bucket['fallback_images'][m] += 1
        if any('renormalized' in r['flags'] for r in rows):
            bucket['renormalized_images'][m] += 1
        if rows[0]['object_id'] == r5_top1:
            bucket['top1_agree_or5'][m] += 1
        m_top3 = {r['object_id'] for r in rows[:3]}
        bucket['top3_jaccard_or5'][m] += len(m_top3 & r5_top3) / max(1, len(m_top3 | r5_top3))

    for alpha in ALPHAS:
        res_a = ranked_by_m['OR3'] if alpha == 0.0 else (
            ranked_by_m['OR4'] if alpha == 1.0 else (
                ranked_by_m['OR5'] if alpha == 0.5 else rank_graph(graph, size, method='OR5', alpha=alpha, computed=feats)
            )
        )
        rows = res_a['ranking']
        if rows[0]['object_id'] == r5_top1:
            bucket['alpha_top1_agree'][str(alpha)] += 1
        a_top3 = {r['object_id'] for r in rows[:3]}
        bucket['alpha_top3_jaccard'][str(alpha)] += len(a_top3 & r5_top3) / max(1, len(a_top3 | r5_top3))


def _finalize_bucket(bucket):
    n = max(1, bucket['counts']['non_empty'])
    return dict(
        counts=dict(bucket['counts']),
        top1_tie_rate={m: round(bucket['top1_tie_images'][m] / n, 6) for m in METHODS},
        fallback_image_count={m: bucket['fallback_images'][m] for m in METHODS},
        renormalized_image_count={m: bucket['renormalized_images'][m] for m in METHODS},
        top1_agreement_with_or5_05={m: round(bucket['top1_agree_or5'][m] / n, 6) for m in METHODS},
        top3_jaccard_with_or5_05={m: round(bucket['top3_jaccard_or5'][m] / n, 6) for m in METHODS},
        alpha_sweep_top1_vs_05={str(a): round(bucket['alpha_top1_agree'][str(a)] / n, 6) for a in ALPHAS},
        alpha_sweep_top3_jaccard_vs_05={str(a): round(bucket['alpha_top3_jaccard'][str(a)] / n, 6) for a in ALPHAS},
        top1_labels_top15={m: bucket['top1_labels'][m].most_common(15) for m in METHODS},
    )


def run(args):
    sizes = dimensions()
    evaluable_ids = load_evaluable_vg_ids()
    buckets = {'full': _init_bucket(), 'evaluable': _init_bucket()}
    with GRAPH.open('rb') as stream:
        for idx, line in enumerate(stream):
            if args.limit and idx >= args.limit:
                break
            g = json.loads(line)
            vid = g['image_id']
            size = sizes[vid]
            feats = features(g, size)
            _update_bucket(buckets['full'], g, size, feats)
            if vid in evaluable_ids:
                _update_bucket(buckets['evaluable'], g, size, feats)
            if (idx + 1) % 20000 == 0:
                print(f'Surveyed {idx + 1:,} graphs...', flush=True)

    report = {k: _finalize_bucket(v) for k, v in buckets.items()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print('Saved:', args.output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--output', type=Path, default=ROOT / 'reports/k1/ranking_survey.json')
    args = parser.parse_args()
    run(args)


if __name__ == '__main__':
    main()
