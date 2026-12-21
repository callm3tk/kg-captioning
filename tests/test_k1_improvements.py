"""Unit and regression tests for E1 (OR5I), E2 (Relationship Salience), E3 (Entity Dedup), and Section IV Grammar."""
import json
import unittest

from kg_captioning.generation.content_aggregator import aggregate_content
from kg_captioning.selection.content_selection import select_attributes, select_content
from kg_captioning.graph.entity_dedup import deduplicate_entities
from kg_captioning.graph import kg_ranking
from kg_captioning.generation.rule_generator import generate_caption, generate_fragments


def _obj(oid, label, bbox=None, attrs=None, raw_names=None, synsets=None):
    return {
        'object_id': oid,
        'label': label,
        'names': [label],
        'raw_names': raw_names or [label],
        'attributes': attrs or [],
        'raw_attributes': attrs or [],
        'synsets': synsets or [],
        'bbox': bbox,
    }


def _rel(sid, pred, oid, rid=1):
    return {
        'subject_id': sid,
        'predicate': pred,
        'object_id': oid,
        'sources': [{'relationship_id': rid, 'raw_predicate': pred, 'synsets': []}],
    }


class TestK1Improvements(unittest.TestCase):
    def test_regression_vg_2410647(self):
        norm_g = None
        with kg_ranking.GRAPH.open('rb') as f:
            for line in f:
                if b'"image_id":2410647,' in line:
                    norm_g = json.loads(line)
                    break
        self.assertIsNotNone(norm_g)
        size = kg_ranking.dimensions()[2410647]
        rk = deduplicate_entities(kg_ranking.rank_graph(norm_g, size, method='OR5I'))
        obj_map = {o['object_id']: o for o in rk['objects']}

        # Stadium must NOT rank #1 and hotdog must be top-5.
        self.assertNotEqual(obj_map[rk['ranking'][0]['object_id']]['label'], 'stadium')
        top5_labels = [obj_map[r['object_id']]['label'] for r in rk['ranking'][:5]]
        self.assertIn('hotdog', top5_labels)

        plan = select_content(rk, max_relations=3, selection_mode='salience', age_diminutive_filter=True)
        self.assertNotEqual(obj_map[plan['primary_object_id']]['label'], 'stadium')
        frags, rules = generate_fragments(plan, grammar_fix=True)
        k1 = aggregate_content(plan, frags, rules, ranked_graph=rk)
        cap = k1['aggregated_caption']
        self.assertIn('eating', cap.lower())
        self.assertIn('hotdog', cap.lower())
        self.assertNotIn('a white short.', cap.lower())
        self.assertNotIn('young little', cap.lower())
        self.assertNotIn('young child boy', cap.lower())
        self.assertEqual(k1['uncovered_fact_ids'], [])

    def test_entity_dedup_does_not_merge_distinct_people_nearby(self):
        # Two distinct men standing next to each other (IoU ~ 0.54, different shirts/actions, no shared target).
        g = {
            'image_id': 1001,
            'objects': [
                _obj(1, 'man', {'x': 10, 'y': 10, 'w': 40, 'h': 80}, attrs=['red']),
                _obj(2, 'man', {'x': 22, 'y': 10, 'w': 40, 'h': 80}, attrs=['blue']),
                _obj(3, 'ball', {'x': 70, 'y': 70, 'w': 15, 'h': 15}),
                _obj(4, 'bat', {'x': 5, 'y': 30, 'w': 10, 'h': 30}),
            ],
            'relationships': [
                _rel(1, 'kicking', 3, rid=1),
                _rel(2, 'holding', 4, rid=2),
            ],
        }
        rk = kg_ranking.rank_graph(g, (100, 100), method='OR5I')
        dedup = deduplicate_entities(rk)
        self.assertEqual(dedup['dedup_summary']['merged_clusters'], 0)
        self.assertEqual(len(dedup['objects']), 4)

        # Even if same label has no color conflict, IoU=0.54 without shared relation must NOT merge.
        g2 = {
            'image_id': 1002,
            'objects': [
                _obj(1, 'man', {'x': 10, 'y': 10, 'w': 40, 'h': 80}),
                _obj(2, 'man', {'x': 22, 'y': 10, 'w': 40, 'h': 80}),
            ],
            'relationships': [],
        }
        dedup2 = deduplicate_entities(kg_ranking.rank_graph(g2, (100, 100), method='OR5I'))
        self.assertEqual(dedup2['dedup_summary']['merged_clusters'], 0)

        # Mutual edge between overlapping person and woman must NEVER merge.
        g3 = {
            'image_id': 1003,
            'objects': [
                _obj(1, 'person', {'x': 10, 'y': 10, 'w': 50, 'h': 80}),
                _obj(2, 'woman', {'x': 15, 'y': 12, 'w': 45, 'h': 78}),
            ],
            'relationships': [_rel(1, 'looking at', 2, rid=5)],
        }
        dedup3 = deduplicate_entities(kg_ranking.rank_graph(g3, (100, 100), method='OR5I'))
        self.assertEqual(dedup3['dedup_summary']['merged_clusters'], 0)

    def test_entity_dedup_merges_coreferent_boxes_preserving_provenance(self):
        g = {
            'image_id': 1004,
            'objects': [
                _obj(10, 'child', {'x': 20, 'y': 10, 'w': 50, 'h': 80}, attrs=['child'], raw_names=['child', 'littleboy']),
                _obj(20, 'boy', {'x': 24, 'y': 12, 'w': 48, 'h': 78}, attrs=['young']),
                _obj(30, 'hotdog', {'x': 40, 'y': 50, 'w': 15, 'h': 10}),
            ],
            'relationships': [
                _rel(10, 'eating', 30, rid=101),
                _rel(20, 'eating', 30, rid=102),
            ],
        }
        dedup = deduplicate_entities(kg_ranking.rank_graph(g, (100, 100), method='OR5I'))
        self.assertEqual(dedup['dedup_summary']['merged_clusters'], 1)
        self.assertEqual(len(dedup['objects']), 2)
        canon = next(o for o in dedup['objects'] if o['object_id'] == 20)
        self.assertEqual(canon['alias_object_ids'], [10])
        self.assertEqual(len(dedup['relationships']), 1)
        self.assertEqual({s['relationship_id'] for s in dedup['relationships'][0]['sources']}, {101, 102})

    def test_grammar_pluralia_tantum_and_attribute_redundancy(self):
        # Pluralia tantum with raw_names=['short', 'shorts'] -> 'white shorts', never 'a white short'.
        g = {
            'image_id': 1005,
            'objects': [
                _obj(1, 'man', {'x': 10, 'y': 10, 'w': 30, 'h': 80}),
                _obj(2, 'short', {'x': 15, 'y': 50, 'w': 20, 'h': 20}, attrs=['white'], raw_names=['short', 'shorts']),
                _obj(3, 'pant', {'x': 50, 'y': 50, 'w': 20, 'h': 30}, attrs=['black']),
                _obj(4, 'sunglass', {'x': 20, 'y': 15, 'w': 10, 'h': 5}),
            ],
            'relationships': [_rel(1, 'wear', 2, rid=1)],
        }
        plan = select_content(kg_ranking.rank_graph(g, (100, 100), method='OR5I'), selection_mode='salience', age_diminutive_filter=True)
        frags, rules = generate_fragments(plan, grammar_fix=True)
        k1 = aggregate_content(plan, frags, rules, ranked_graph=None)
        self.assertEqual(k1['aggregated_caption'], 'A man is wearing white shorts.')

        # Distinct attribute meanings preserved; overlapping age/diminutive filtered with provenance.
        attrs_distinct, _ = select_attributes('table', ['brown', 'wooden'], age_diminutive_filter=True)
        self.assertEqual(attrs_distinct, ['brown', 'wooden'])
        attrs_child, dropped = select_attributes('boy', ['young', 'little', 'small', 'child'], age_diminutive_filter=True)
        self.assertEqual(attrs_child, ['young'])
        self.assertTrue(any(d['reason'] == 'semantic_overlap:age_diminutive' for d in dropped))
        self.assertTrue(any(d['reason'] == 'semantic_overlap:human_label_or_part' for d in dropped))

        # Verb stem overlap: 'holding' blocked when predicate is 'hold'.
        attrs_verb, dropped_verb = select_attributes('man', ['holding', 'tall'], blocked_words=['hold'], age_diminutive_filter=True)
        self.assertEqual(attrs_verb, ['tall'])
        self.assertTrue(any(d['reason'] == 'overlaps_predicate' for d in dropped_verb))

    def test_landscape_only_and_edge_cases(self):
        # Landscape-only graph must still select primary object and generate valid caption.
        g_land = {
            'image_id': 1006,
            'objects': [
                _obj(1, 'sky', {'x': 0, 'y': 0, 'w': 100, 'h': 40}, attrs=['blue']),
                _obj(2, 'mountain', {'x': 0, 'y': 30, 'w': 100, 'h': 40}, attrs=['snowy']),
                _obj(3, 'water', {'x': 0, 'y': 70, 'w': 100, 'h': 30}, attrs=['calm']),
            ],
            'relationships': [_rel(2, 'under', 1, rid=1), _rel(3, 'below', 2, rid=2)],
        }
        rk = kg_ranking.rank_graph(g_land, (100, 100), method='OR5I')
        plan = select_content(rk, selection_mode='salience', age_diminutive_filter=True)
        self.assertEqual(plan['status'], 'ok')
        frags, rules = generate_fragments(plan, grammar_fix=True)
        k1 = aggregate_content(plan, frags, rules, ranked_graph=rk)
        self.assertEqual(k1['generation_status'], 'ok')
        self.assertIn('mountain', k1['aggregated_caption'].lower())

        # Isolated objects (no edges) & empty graph.
        g_iso = {
            'image_id': 1007,
            'objects': [_obj(1, 'dog', {'x': 20, 'y': 20, 'w': 40, 'h': 40}, attrs=['brown'])],
            'relationships': [],
        }
        k1_iso = generate_caption(select_content(kg_ranking.rank_graph(g_iso, (100, 100), method='OR5I'), selection_mode='salience'), grammar_fix=True)
        self.assertEqual(k1_iso['aggregated_caption'], 'There is a brown dog.')

        g_empty = {'image_id': 1008, 'objects': [], 'relationships': []}
        k1_empty = generate_caption(select_content(kg_ranking.rank_graph(g_empty, (100, 100), method='OR5I'), selection_mode='salience'), grammar_fix=True)
        self.assertEqual(k1_empty['generation_status'], 'error')
        self.assertEqual(k1_empty['error_reason'], 'empty_graph')


if __name__ == '__main__':
    unittest.main()
