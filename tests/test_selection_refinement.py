"""Comprehensive unit and regression tests for K1 Content Selection Refinement (S1-S5)."""
import json
import unittest

from kg_captioning.generation.content_aggregator import aggregate_content
from kg_captioning.selection.content_selection import select_attributes, select_content
from kg_captioning.graph.entity_dedup import deduplicate_entities
from kg_captioning.graph import kg_ranking
from kg_captioning.generation.rule_generator import generate_fragments


def _obj(oid, label, bbox=None, attrs=None):
    return {
        'object_id': oid,
        'label': label,
        'names': [label],
        'raw_names': [label],
        'attributes': attrs or [],
        'raw_attributes': attrs or [],
        'synsets': [],
        'bbox': bbox,
    }


def _rel(sid, pred, oid, rid=1):
    return {
        'subject_id': sid,
        'predicate': pred,
        'object_id': oid,
        'sources': [{'relationship_id': rid, 'raw_predicate': pred, 'synsets': []}],
    }


def _run_cfg(graph, size=(500, 375), *, s1=True, s2=True, s3=True, s4=True, s5=True):
    rk = deduplicate_entities(kg_ranking.rank_graph(graph, size, method='OR5I'))
    plan = select_content(
        rk,
        max_relations=3,
        selection_mode='salience',
        age_diminutive_filter=True,
        semantic_redundancy_penalty=s1,
        part_whole_penalty=s2,
        adaptive_primary_bonus=s3,
        diversity_gain=s4,
        lexical_fix=s5,
    )
    frags, rules = generate_fragments(plan, grammar_fix=True, lexical_fix=s5)
    k1 = aggregate_content(plan, frags, rules, ranked_graph=rk, coord_with_fix=s5)
    return rk, plan, k1


class TestSelectionRefinement(unittest.TestCase):
    def test_s1_burner_vs_gas_burner_penalized_preserving_direction(self):
        # Stove with burner + gas burner vs teakettle on stove + plant on refrigerator.
        g = {
            'image_id': 9001,
            'objects': [
                _obj(1, 'stove', {'x': 100, 'y': 150, 'w': 200, 'h': 200}, attrs=['white', 'gas']),
                _obj(2, 'burner', {'x': 140, 'y': 170, 'w': 40, 'h': 30}),
                _obj(3, 'burner', {'x': 200, 'y': 170, 'w': 40, 'h': 30}, attrs=['gas']),
                _obj(4, 'teakettle', {'x': 150, 'y': 110, 'w': 60, 'h': 60}, attrs=['silver']),
                _obj(5, 'refrigerator', {'x': 310, 'y': 20, 'w': 150, 'h': 300}, attrs=['white']),
                _obj(6, 'plant', {'x': 340, 'y': 5, 'w': 50, 'h': 40}, attrs=['green']),
            ],
            'relationships': [
                _rel(1, 'with', 2, rid=1),
                _rel(1, 'with', 3, rid=2),
                _rel(4, 'on', 1, rid=3),
                _rel(6, 'on top of', 5, rid=4),
            ],
        }
        _, plan_s0, _ = _run_cfg(g, s1=False, s2=False, s3=False, s4=False, s5=False)
        _, plan_s1, k1_s5 = _run_cfg(g, s1=True, s2=True, s3=True, s4=True, s5=True)
        # S0 picks both burner edges; S1..S5 must avoid duplicate burner + preserve direction.
        s1_burners = [r for r in plan_s1['selected_relations'] if r['object_id'] in (2, 3)]
        self.assertLessEqual(len(s1_burners), 1)
        self.assertNotIn('stove is with', k1_s5['aggregated_caption'].lower())
        self.assertIn('plant is on top of a white refrigerator', k1_s5['aggregated_caption'].lower())

    def test_attribute_sensitive_contrasting_bears_preserved_and_coordinated(self):
        # Two contrasting bear cubs with distinct non-overlapping boxes and contrasting attrs.
        g = {
            'image_id': 9002,
            'objects': [
                _obj(1, 'bear', {'x': 150, 'y': 70, 'w': 50, 'h': 60}, attrs=['large', 'brown']),
                _obj(2, 'bear', {'x': 120, 'y': 100, 'w': 20, 'h': 25}, attrs=['walking', 'small']),
                _obj(3, 'bear', {'x': 80, 'y': 100, 'w': 20, 'h': 25}, attrs=['standing', 'dark brown']),
            ],
            'relationships': [
                _rel(1, 'with', 2, rid=10),
                _rel(1, 'with', 3, rid=11),
            ],
        }
        _, plan, k1 = _run_cfg(g)
        self.assertEqual(len(plan['selected_relations']), 2)
        self.assertEqual(k1['aggregated_caption'], 'There is a large brown bear with a walking small bear and a standing dark brown bear.')
        self.assertEqual(k1['uncovered_fact_ids'], [])

    def test_front_and_rear_wheel_distinction_and_part_whole_suppression(self):
        # Motorcycle front/rear wheel carry distinct directional spatial preps -> both kept.
        g_moto = {
            'image_id': 9003,
            'objects': [
                _obj(1, 'motorcycle', {'x': 100, 'y': 100, 'w': 200, 'h': 150}, attrs=['blue']),
                _obj(2, 'wheel', {'x': 105, 'y': 180, 'w': 60, 'h': 60}),
                _obj(3, 'wheel', {'x': 235, 'y': 180, 'w': 60, 'h': 60}),
                _obj(4, 'fence', {'x': 0, 'y': 50, 'w': 500, 'h': 150}),
            ],
            'relationships': [
                _rel(2, 'on front of', 1, rid=1),
                _rel(3, 'on back of', 1, rid=2),
                _rel(1, 'near', 4, rid=3),
            ],
        }
        _, plan_m, k1_m = _run_cfg(g_moto)
        preds = {r['predicate'] for r in plan_m['selected_relations']}
        self.assertIn('on front of', preds)
        self.assertIn('on back of', preds)

        # Bird with wing and belly (multiple part-whole 'with') vs bird on tree -> tree wins over belly!
        g_bird = {
            'image_id': 9004,
            'objects': [
                _obj(1, 'bird', {'x': 150, 'y': 80, 'w': 120, 'h': 150}, attrs=['perched']),
                _obj(2, 'wing', {'x': 160, 'y': 110, 'w': 60, 'h': 50}, attrs=['yellow']),
                _obj(3, 'belly', {'x': 170, 'y': 150, 'w': 50, 'h': 50}, attrs=['black']),
                _obj(4, 'tree', {'x': 50, 'y': 200, 'w': 400, 'h': 170}),
            ],
            'relationships': [
                _rel(1, 'with', 2, rid=4),
                _rel(1, 'with', 3, rid=5),
                _rel(1, 'on', 4, rid=6),
            ],
        }
        _, plan_b, _ = _run_cfg(g_bird)
        chosen_objs = {r['object_id'] for r in plan_b['selected_relations']}
        self.assertIn(4, chosen_objs)
        self.assertNotEqual(chosen_objs, {2, 3})

    def test_multiple_people_and_clothing_diversity(self):
        # Multiple people doing distinct/same actions, plus same predicate different objects.
        g_ppl = {
            'image_id': 9005,
            'objects': [
                _obj(1, 'man', {'x': 40, 'y': 50, 'w': 80, 'h': 200}, attrs=['tall']),
                _obj(2, 'man', {'x': 200, 'y': 50, 'w': 80, 'h': 200}, attrs=['short']),
                _obj(3, 'ball', {'x': 110, 'y': 210, 'w': 25, 'h': 25}),
                _obj(4, 'ball', {'x': 270, 'y': 210, 'w': 25, 'h': 25}),
            ],
            'relationships': [
                _rel(1, 'kicking', 3, rid=1),
                _rel(2, 'kicking', 4, rid=2),
            ],
        }
        _, plan_p, _ = _run_cfg(g_ppl)
        self.assertEqual(len(plan_p['selected_relations']), 2)

        g_wear = {
            'image_id': 9006,
            'objects': [
                _obj(1, 'woman', {'x': 150, 'y': 50, 'w': 100, 'h': 250}),
                _obj(2, 'shirt', {'x': 160, 'y': 80, 'w': 80, 'h': 70}, attrs=['white']),
                _obj(3, 'jeans', {'x': 160, 'y': 150, 'w': 80, 'h': 120}, attrs=['blue']),
            ],
            'relationships': [_rel(1, 'wear', 2, rid=1), _rel(1, 'wear', 3, rid=2)],
        }
        _, _, k1_w = _run_cfg(g_wear)
        self.assertEqual(k1_w['aggregated_caption'], 'A woman is wearing blue jeans and a white shirt.')

    def test_s5_coordinated_with_aggregation_and_reordering(self):
        # Object 'with' extension: tv above piano + piano with white keys.
        g1 = {
            'image_id': 9007,
            'objects': [
                _obj(1, 'tv', {'x': 150, 'y': 20, 'w': 150, 'h': 100}),
                _obj(2, 'piano', {'x': 120, 'y': 150, 'w': 220, 'h': 150}, attrs=['black']),
                _obj(3, 'keys', {'x': 150, 'y': 200, 'w': 160, 'h': 30}, attrs=['white']),
            ],
            'relationships': [_rel(1, 'above', 2, rid=1), _rel(2, 'with', 3, rid=2)],
        }
        _, _, k1_1 = _run_cfg(g1)
        self.assertEqual(k1_1['aggregated_caption'], 'A tv is above a black piano with white keys.')

        # 3-fragment reordering: boy holding controller, boy wearing shirt, boy with eyeglasses -> no stranded "is with".
        g2 = {
            'image_id': 9008,
            'objects': [
                _obj(1, 'boy', {'x': 100, 'y': 30, 'w': 120, 'h': 250}),
                _obj(2, 'controller', {'x': 180, 'y': 150, 'w': 30, 'h': 20}, attrs=['white']),
                _obj(3, 'shirt', {'x': 110, 'y': 90, 'w': 90, 'h': 80}, attrs=['red']),
                _obj(4, 'eyeglasses', {'x': 130, 'y': 50, 'w': 40, 'h': 15}),
            ],
            'relationships': [_rel(1, 'hold', 2, rid=1), _rel(1, 'wear', 3, rid=2), _rel(1, 'with', 4, rid=3)],
        }
        _, _, k1_2 = _run_cfg(g2)
        self.assertNotIn(' is with ', k1_2['aggregated_caption'].lower())
        self.assertEqual(k1_2['uncovered_fact_ids'], [])

    def test_real_vg_2410647_and_2410985_regression(self):
        targets = {}
        with kg_ranking.GRAPH.open('rb') as f:
            for line in f:
                if b'"image_id":2410647,' in line or b'"image_id":2410985,' in line:
                    g = json.loads(line)
                    targets[g['image_id']] = g
                    if len(targets) == 2:
                        break
        sizes = kg_ranking.dimensions()

        # VG 2410647: preserves eating hotdog AND fixes halfeaten -> half-eaten in S5 without breaking KG provenance.
        _, plan_647, k1_647 = _run_cfg(targets[2410647], sizes[2410647])
        self.assertIn('eating', k1_647['aggregated_caption'].lower())
        self.assertIn('half-eaten hotdog', k1_647['aggregated_caption'].lower())
        self.assertEqual(k1_647['used_relationships'][0]['predicate'], 'eating')
        self.assertEqual(k1_647['uncovered_fact_ids'], [])

        # VG 2410985: removes duplicate burner 'is with' and diversifies kitchen objects deterministically.
        _, plan_985_a, k1_985_a = _run_cfg(targets[2410985], sizes[2410985])
        _, _, k1_985_b = _run_cfg(targets[2410985], sizes[2410985])
        self.assertEqual(k1_985_a['aggregated_caption'], k1_985_b['aggregated_caption'])
        self.assertNotIn('burner', k1_985_a['aggregated_caption'].lower())
        self.assertNotIn(' is with ', k1_985_a['aggregated_caption'].lower())
        self.assertGreaterEqual(len(k1_985_a['used_object_ids']), 5)
        self.assertEqual(k1_985_a['uncovered_fact_ids'], [])
        # Score breakdown & candidate trace populated from real backend.
        self.assertIn('score_breakdown', plan_985_a['selected_relations'][0])
        self.assertTrue(len(plan_985_a['candidate_trace']) >= 3)

    def test_empty_no_edge_and_s0_backward_compatibility(self):
        # Empty graph
        g_empty = {'image_id': 9009, 'objects': [], 'relationships': []}
        _, plan_e, k1_e = _run_cfg(g_empty, (100, 100))
        self.assertEqual(plan_e['status'], 'no_usable_content')
        self.assertEqual(k1_e['generation_status'], 'error')

        # Graph without relationships
        g_no_rel = {
            'image_id': 9010,
            'objects': [_obj(1, 'cat', {'x': 10, 'y': 10, 'w': 40, 'h': 40}, attrs=['black'])],
            'relationships': [],
        }
        _, plan_nr, k1_nr = _run_cfg(g_no_rel, (100, 100))
        self.assertEqual(plan_nr['plan_type'], 'no_edge_existential')
        self.assertEqual(k1_nr['aggregated_caption'], 'There is a black cat.')

        # Provenance attribute check with lexical fix keeps KG attribute intact
        attrs, _ = select_attributes('hotdog', ['halfeaten'], age_diminutive_filter=True, lexical_fix=True)
        self.assertEqual(attrs, ['halfeaten'])


if __name__ == '__main__':
    unittest.main()
