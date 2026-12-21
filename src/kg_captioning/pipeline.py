"""End-to-end K1 Pipeline: Normalized KG -> Object Ranking -> Entity Dedup -> Content Selection -> Multi-Rule Generation -> Content Aggregation."""
import argparse
from collections import Counter
from itertools import islice
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time

from kg_captioning import ROOT
from kg_captioning.generation.content_aggregator import aggregate_content
from kg_captioning.selection.content_selection import select_content
from kg_captioning.graph.entity_dedup import deduplicate_entities
from kg_captioning.graph.kg_ranking import (
    FEATURE_KEYS,
    GRAPH,
    META,
    METHODS,
    OR5I_FEATURE_KEYS,
    _load_id_filter,
    dimensions,
    rank_graph,
    weights,
)
from kg_captioning.generation.rule_generator import generate_fragments
from kg_captioning.generation.template_rules import export_library


def run_pipeline(args):
    frozen = ROOT / 'data/processed/k1/E0_baseline'
    if frozen.exists() and args.output.resolve().is_relative_to(frozen.resolve()):
        raise ValueError("The historical E0 directory is protected. Choose a fresh --output.")
    historical_e0 = args.preset_config == 'E0'
    sizes = dimensions(args.meta)
    id_filter = _load_id_filter(args.image_ids) if args.image_ids else None
    custom_weights = None
    if args.weights is not None:
        keys = OR5I_FEATURE_KEYS if args.method == 'OR5I' else FEATURE_KEYS
        if len(args.weights) != len(keys):
            raise ValueError(f'--weights for {args.method} requires {len(keys)} floats: {keys}')
        custom_weights = dict(zip(keys, args.weights))

    args.output.mkdir(parents=True, exist_ok=True)
    export_library(args.output / 'template_library.json')

    stats = Counter()
    rules_used = Counter()
    plan_types = Counter()
    errors = Counter()
    total_time = 0.0
    total_words = 0
    total_covered = 0
    total_facts = 0
    total_dedup_clusters = 0
    total_dedup_aliases = 0

    with TemporaryDirectory(dir=args.output) as tmp:
        stage = Path(tmp)
        p_rank = stage / 'ranked_graphs.jsonl'
        p_sel = stage / 'selected_facts.jsonl'
        p_k1 = stage / 'k1_captions.jsonl'
        with args.input.open('rb') as src, p_rank.open('w', encoding='utf-8') as f_rank, \
                p_sel.open('w', encoding='utf-8') as f_sel, p_k1.open('w', encoding='utf-8') as f_k1:
            stream = (json.loads(line) for line in src)
            if id_filter is not None:
                stream = (g for g in stream if g['image_id'] in id_filter)
            if not args.full and args.limit is not None:
                stream = islice(stream, args.limit)
            for graph in stream:
                t0 = time.perf_counter()
                vid = graph['image_id']
                ranked = rank_graph(
                    graph,
                    sizes[vid],
                    method=args.method,
                    alpha=args.alpha,
                    custom_weights=custom_weights,
                )
                if args.dedup:
                    ranked = deduplicate_entities(ranked)
                    ds = ranked.get('dedup_summary') or {}
                    total_dedup_clusters += ds.get('merged_clusters', 0)
                    total_dedup_aliases += ds.get('aliases_removed', 0)

                plan = select_content(
                    ranked,
                    max_relations=args.max_relations,
                    selection_mode=args.selection_mode,
                    expand_predicate_stems=not historical_e0,
                    age_diminutive_filter=args.grammar_fix,
                    semantic_redundancy_penalty=args.semantic_redundancy_penalty,
                    part_whole_penalty=args.part_whole_penalty,
                    adaptive_primary_bonus=args.adaptive_primary_bonus,
                    diversity_gain=args.diversity_gain,
                    lexical_fix=args.lexical_fix,
                )
                fragments, applied_rules = generate_fragments(
                    plan,
                    grammar_fix=args.grammar_fix,
                    lexical_fix=args.lexical_fix,
                )
                elapsed = round(time.perf_counter() - t0, 6)
                k1 = aggregate_content(
                    plan,
                    fragments,
                    applied_rules,
                    ranked_graph=ranked,
                    processing_time=elapsed,
                    coord_with_fix=args.coord_with_fix,
                    reorder_fragments=not historical_e0,
                )

                f_rank.write(json.dumps(ranked, ensure_ascii=False, separators=(',', ':')) + '\n')
                f_sel.write(json.dumps(plan, ensure_ascii=False, separators=(',', ':')) + '\n')
                f_k1.write(json.dumps(k1, ensure_ascii=False, separators=(',', ':')) + '\n')

                stats['images'] += 1
                stats[f"status_{k1['generation_status']}"] += 1
                plan_types[plan['plan_type']] += 1
                total_time += elapsed
                total_covered += len(k1['covered_fact_ids'])
                total_facts += len(plan.get('facts') or [])
                if k1['aggregated_caption']:
                    total_words += len(k1['aggregated_caption'].split())
                for rule in k1['applied_rules']:
                    rules_used[rule['rule_id']] += 1
                if k1['error_reason']:
                    errors[k1['error_reason']] += 1

        n_ok = max(1, stats['status_ok'])
        summary = dict(
            method=args.method,
            dedup=args.dedup,
            selection_mode=args.selection_mode,
            grammar_fix=args.grammar_fix,
            semantic_redundancy_penalty=args.semantic_redundancy_penalty,
            part_whole_penalty=args.part_whole_penalty,
            adaptive_primary_bonus=args.adaptive_primary_bonus,
            diversity_gain=args.diversity_gain,
            coord_with_fix=args.coord_with_fix,
            lexical_fix=args.lexical_fix,
            max_relations=args.max_relations,
            weights=weights(args.method, args.alpha, custom_weights=custom_weights),
            counts=dict(stats),
            dedup_stats=dict(merged_clusters=total_dedup_clusters, aliases_removed=total_dedup_aliases),
            plan_types=dict(plan_types),
            fact_coverage=dict(
                covered_facts=total_covered,
                total_selected_facts=total_facts,
                coverage_rate=round(total_covered / max(1, total_facts), 6),
            ),
            avg_caption_words=round(total_words / n_ok, 3),
            avg_processing_time_sec=round(total_time / max(1, stats['images']), 6),
            total_processing_time_sec=round(total_time, 4),
            rule_usage=rules_used.most_common(),
            error_reasons=dict(errors),
        )
        if historical_e0:
            summary['preset_config'] = 'E0'
        (stage / 'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
        for name in ('ranked_graphs.jsonl', 'selected_facts.jsonl', 'k1_captions.jsonl', 'summary.json'):
            (stage / name).replace(args.output / name)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=GRAPH)
    parser.add_argument('--meta', type=Path, default=META)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--method', choices=METHODS, default='OR5I')
    parser.add_argument('--alpha', type=float, default=0.5)
    parser.add_argument('--weights', type=float, nargs='+')
    parser.add_argument('--max-relations', type=int, default=3)
    parser.add_argument('--dedup', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--selection-mode', choices=('baseline', 'salience'), default='salience')
    parser.add_argument('--grammar-fix', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--semantic-redundancy-penalty', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--part-whole-penalty', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--adaptive-primary-bonus', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--diversity-gain', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--coord-with-fix', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--lexical-fix', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--preset-config', choices=('E0', 'S0', 'S1', 'S2', 'S3', 'S4', 'S5'))
    parser.add_argument('--image-ids', type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--limit', type=int)
    mode.add_argument('--full', action='store_true')
    args = parser.parse_args(argv)
    if args.preset_config == 'E0':
        if args.weights is not None or args.alpha != 0.5:
            parser.error('E0 requires standard OR5 weights and alpha=0.5')
        args.method = 'OR5'
        args.dedup = False
        args.selection_mode = 'baseline'
        args.max_relations = 3
        args.grammar_fix = False
        args.semantic_redundancy_penalty = False
        args.part_whole_penalty = False
        args.adaptive_primary_bonus = False
        args.diversity_gain = False
        args.coord_with_fix = False
        args.lexical_fix = False
    elif args.preset_config:
        lvl = int(args.preset_config[1:])
        args.method = 'OR5I'
        args.dedup = True
        args.selection_mode = 'salience'
        args.grammar_fix = True
        args.max_relations = 3
        args.semantic_redundancy_penalty = lvl >= 1
        args.part_whole_penalty = lvl >= 2
        args.adaptive_primary_bonus = lvl >= 3
        args.diversity_gain = lvl >= 4
        args.coord_with_fix = lvl >= 5
        args.lexical_fix = lvl >= 5
    if args.limit is not None and args.limit < 1:
        parser.error('--limit must be positive')
    run_pipeline(args)


if __name__ == '__main__':
    main()
