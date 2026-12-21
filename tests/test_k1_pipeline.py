"""Unit and integration tests for Content Selection, Template Rules, and Rule Generator (K1)."""
import unittest

from kg_captioning.selection.content_selection import select_attributes, select_content
from kg_captioning.graph import kg_ranking
from kg_captioning.generation.rule_generator import choose_indefinite_article, format_np, generate_caption, noun_number
from kg_captioning.generation.template_rules import TEMPLATE_BY_ID, match_single_relation_template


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


class TestK1Pipeline(unittest.TestCase):
    def test_empty_and_placeholder_graphs(self):
        empty = kg_ranking.rank_graph({'image_id': 1, 'objects': [], 'relationships': []}, (100, 100))
        plan = select_content(empty)
        self.assertEqual(plan['status'], 'no_usable_content')
        self.assertEqual(plan['error_reason'], 'empty_graph')
        k1 = generate_caption(plan)
        self.assertEqual(k1['status'], 'error')
        self.assertIsNone(k1['caption'])

        placeholders = kg_ranking.rank_graph(
            {'image_id': 2, 'objects': [_obj(1, 'there'), _obj(2, 'an')], 'relationships': []},
            (100, 100),
        )
        plan2 = select_content(placeholders)
        self.assertEqual(plan2['error_reason'], 'no_usable_objects')

    def test_direction_preserved_when_target_ranks_first(self):
        # Huge centered bus ranks #1, smaller dog ranks #2; direction (dog, in front of, bus) must hold.
        g = {
            'image_id': 3,
            'objects': [
                _obj(10, 'bus', {'x': 5, 'y': 20, 'w': 90, 'h': 75}, attrs=['yellow']),
                _obj(20, 'dog', {'x': 40, 'y': 40, 'w': 15, 'h': 10}, attrs=['white']),
            ],
            'relationships': [_rel(20, 'in front of', 10, rid=55)],
        }
        ranked = kg_ranking.rank_graph(g, (100, 100), method='OR5', alpha=0.5)
        self.assertEqual(ranked['ranking'][0]['object_id'], 10)
        plan = select_content(ranked)
        self.assertEqual(plan['primary_relation']['subject_id'], 20)
        self.assertEqual(plan['primary_relation']['object_id'], 10)
        self.assertEqual(plan['primary_relation']['selection_reason'], 'top_ranked_as_object_direction_preserved')
        k1 = generate_caption(plan)
        self.assertEqual(k1['caption'], 'A white dog is in front of a yellow bus.')
        self.assertEqual(k1['used_relationships'][0]['sources'][0]['relationship_id'], 55)
        self.assertEqual(k1['used_attributes']['10'], ['yellow'])

    def test_duplicate_pair_suppression_and_attribute_cleaning(self):
        attrs, dropped = select_attributes(
            'man',
            ['here', 'his', 'walking', 'tall', 'young', 'white', 'blue', 'existing'],
            blocked_words=['walking on'],
        )
        self.assertEqual(attrs, ['young', 'tall'])
        self.assertTrue(any(d['reason'] == 'noise_attribute' for d in dropped))
        self.assertTrue(any(d['reason'] == 'overlaps_predicate' for d in dropped))

        g = {
            'image_id': 4,
            'objects': [
                _obj(1, 'man', {'x': 30, 'y': 20, 'w': 30, 'h': 70}, attrs=['tall', 'walking']),
                _obj(2, 'shirt', {'x': 35, 'y': 30, 'w': 20, 'h': 25}, attrs=['red']),
                _obj(3, 'sidewalk', {'x': 0, 'y': 70, 'w': 100, 'h': 30}),
            ],
            'relationships': [
                _rel(1, 'walking on', 3, rid=1),
                _rel(1, 'wear', 2, rid=2),
                _rel(2, 'on', 1, rid=3),
                _rel(1, 'has', 2, rid=4),
            ],
        }
        ranked = kg_ranking.rank_graph(g, (100, 100))
        plan = select_content(ranked)
        self.assertEqual(plan['plan_type'], 'multi_relation')
        self.assertEqual(len(plan['dropped_duplicates']), 2)
        k1 = generate_caption(plan)
        self.assertEqual(k1['template_id'], 'TR_2REL_SUBJ_MOD_ACTION')
        self.assertEqual(k1['aggregated_caption'], 'A tall man wearing a red shirt is walking on a sidewalk.')
        self.assertEqual(k1['uncovered_fact_ids'], [])

    def test_two_relation_coord_and_location_templates(self):
        g = {
            'image_id': 5,
            'objects': [
                _obj(1, 'woman', {'x': 30, 'y': 20, 'w': 30, 'h': 70}),
                _obj(2, 'shirt', {'x': 35, 'y': 30, 'w': 20, 'h': 20}, attrs=['white']),
                _obj(3, 'bag', {'x': 25, 'y': 50, 'w': 10, 'h': 15}, attrs=['pink']),
            ],
            'relationships': [_rel(1, 'wear', 2), _rel(1, 'hold', 3)],
        }
        plan = select_content(kg_ranking.rank_graph(g, (100, 100)))
        k1 = generate_caption(plan)
        self.assertEqual(k1['template_id'], 'TR_2REL_SUBJ_COORD_ACTIONS')
        self.assertEqual(k1['caption'], 'A woman is holding a pink bag and wearing a white shirt.')

    def test_no_edge_existential_fallback(self):
        g = {
            'image_id': 6,
            'objects': [
                _obj(1, 'bus', {'x': 10, 'y': 20, 'w': 70, 'h': 50}, attrs=['yellow']),
                _obj(2, 'trees', {'x': 80, 'y': 10, 'w': 15, 'h': 60}, attrs=['green']),
            ],
            'relationships': [],
        }
        plan = select_content(kg_ranking.rank_graph(g, (100, 100)))
        self.assertEqual(plan['plan_type'], 'no_edge_existential')
        k1 = generate_caption(plan)
        self.assertEqual(k1['template_id'], 'TR_EXIST_PAIR')
        self.assertEqual(k1['caption'], 'There is a yellow bus and green trees.')

    def test_grammar_articles_plurals_and_verbs(self):
        self.assertEqual(choose_indefinite_article('umbrella'), 'an')
        self.assertEqual(choose_indefinite_article('hour'), 'an')
        self.assertEqual(choose_indefinite_article('university'), 'a')
        self.assertEqual(noun_number('bus'), 'singular')
        self.assertEqual(noun_number('glass'), 'singular')
        self.assertEqual(noun_number('glasses'), 'plural')
        self.assertEqual(noun_number('people'), 'plural')
        self.assertEqual(noun_number('water'), 'mass')
        self.assertEqual(noun_number('sky'), 'unique')
        self.assertEqual(noun_number('pair of shoes'), 'singular')
        self.assertEqual(format_np({'label': 'black hair', 'selected_attributes': ['black']}), ('black hair', 'mass'))
        self.assertEqual(format_np({'label': 'two lights', 'selected_attributes': []}), ('two lights', 'plural'))

    def test_special_predicates_and_fallback(self):
        self.assertEqual(match_single_relation_template('are along'), 'TR_REL_SPATIAL_PREP')
        self.assertEqual(match_single_relation_template('sitting on a'), 'TR_REL_ING_PHRASE')
        self.assertEqual(match_single_relation_template('next'), 'TR_REL_PREPOSITIONAL_FIX')
        self.assertEqual(match_single_relation_template('says'), 'TR_REL_SAYS')
        self.assertEqual(match_single_relation_template('takes'), 'TR_REL_FINITE_S_VERB')
        self.assertEqual(match_single_relation_template('adjacent to'), 'TR_REL_FALLBACK')

        g = {
            'image_id': 7,
            'objects': [
                _obj(1, 'buildings', {'x': 10, 'y': 10, 'w': 60, 'h': 60}),
                _obj(2, 'street', {'x': 0, 'y': 70, 'w': 100, 'h': 30}, attrs=['paved']),
            ],
            'relationships': [_rel(1, 'are along', 2)],
        }
        k1 = generate_caption(select_content(kg_ranking.rank_graph(g, (100, 100))))
        self.assertEqual(k1['caption'], 'Buildings are along a paved street.')

        g_says = {
            'image_id': 8,
            'objects': [
                _obj(1, 'sign', {'x': 20, 'y': 20, 'w': 40, 'h': 40}, attrs=['red']),
                _obj(2, 'stop', {'x': 25, 'y': 30, 'w': 30, 'h': 15}, attrs=['white']),
            ],
            'relationships': [_rel(1, 'says', 2)],
        }
        k1_says = generate_caption(select_content(kg_ranking.rank_graph(g_says, (100, 100))))
        self.assertEqual(k1_says['caption'], 'A red sign says "stop".')
        self.assertEqual(k1_says['uncovered_fact_ids'], [])

    def test_multi_rule_shared_pred_coord_and_coreference(self):
        # 3 relations: woman wears shirt + woman wears jeans + dog next to woman.
        g = {
            'image_id': 9,
            'objects': [
                _obj(1, 'woman', {'x': 30, 'y': 10, 'w': 30, 'h': 70}, attrs=['tall']),
                _obj(2, 'shirt', {'x': 35, 'y': 20, 'w': 20, 'h': 20}, attrs=['white']),
                _obj(3, 'jeans', {'x': 35, 'y': 45, 'w': 20, 'h': 30}, attrs=['blue']),
                _obj(4, 'dog', {'x': 65, 'y': 50, 'w': 20, 'h': 25}, attrs=['brown']),
            ],
            'relationships': [
                _rel(1, 'wear', 2, rid=1),
                _rel(1, 'wear', 3, rid=2),
                _rel(4, 'next to', 1, rid=3),
            ],
        }
        ranked = kg_ranking.rank_graph(g, (100, 100))
        plan = select_content(ranked, max_relations=3)
        self.assertEqual(len(plan['selected_relations']), 3)
        k1 = generate_caption(plan)
        self.assertEqual(
            k1['aggregated_caption'],
            'A tall woman is wearing blue jeans and a white shirt. A brown dog is next to the woman.',
        )
        self.assertEqual(k1['uncovered_fact_ids'], [])
        self.assertEqual(len(k1['generated_fragments']), 3)
        rule_ids = {r['rule_id'] for r in k1['applied_rules']}
        self.assertIn('TR_AGG_SHARED_PRED_COORD', rule_ids)
        self.assertIn('TR_AGG_MULTI_SENTENCE', rule_ids)
        self.assertIn('TR_ATTR_PRENOMINAL', rule_ids)

    def test_distinct_object_ids_same_label_not_merged(self):
        # Two different cars (id 10 and id 20) must NOT collapse into "the car" on second entity.
        g = {
            'image_id': 10,
            'objects': [
                _obj(10, 'car', {'x': 10, 'y': 40, 'w': 30, 'h': 30}, attrs=['red']),
                _obj(20, 'car', {'x': 60, 'y': 40, 'w': 30, 'h': 30}, attrs=['blue']),
                _obj(30, 'street', {'x': 0, 'y': 60, 'w': 100, 'h': 40}),
            ],
            'relationships': [_rel(10, 'parked on', 30, rid=1), _rel(20, 'parked on', 30, rid=2)],
        }
        k1 = generate_caption(select_content(kg_ranking.rank_graph(g, (100, 100)), max_relations=3))
        self.assertEqual(
            k1['aggregated_caption'],
            'A red car is parked on a street. A blue car is parked on the street.',
        )

    def test_duplicate_surface_triple_and_trailing_dot_cleanup(self):
        # Two distinct 'window' objects on the same 'building' should not emit duplicate sentences.
        g = {
            'image_id': 12,
            'objects': [
                _obj(1, 'building', {'x': 0, 'y': 0, 'w': 100, 'h': 100}),
                _obj(2, 'window', {'x': 10, 'y': 10, 'w': 20, 'h': 20}),
                _obj(3, 'window', {'x': 40, 'y': 10, 'w': 20, 'h': 20}),
                _obj(4, 'snow.', {'x': 0, 'y': 80, 'w': 100, 'h': 20}),
            ],
            'relationships': [
                _rel(2, 'on', 1, rid=1),
                _rel(3, 'on', 1, rid=2),
                _rel(4, 'around', 1, rid=3),
            ],
        }
        plan = select_content(kg_ranking.rank_graph(g, (100, 100)), max_relations=3)
        self.assertEqual(len(plan['selected_relations']), 2)
        self.assertTrue(any(d['reason'] == 'duplicate_surface_triple' for d in plan['dropped_duplicates']))
        k1 = generate_caption(plan)
        self.assertNotIn('..', k1['aggregated_caption'])
        self.assertIn('Snow is around a building.', k1['aggregated_caption'])

    def test_attr_plus_label_equivalent_surface_dedup(self):
        # ('clouds' + ['white']) in ('sky' + ['blue']) == 'white clouds' in 'blue sky'
        g = {
            'image_id': 13,
            'objects': [
                _obj(1, 'clouds', {'x': 10, 'y': 0, 'w': 30, 'h': 20}, attrs=['white']),
                _obj(2, 'sky', {'x': 0, 'y': 0, 'w': 100, 'h': 40}, attrs=['blue']),
                _obj(3, 'white clouds', {'x': 50, 'y': 5, 'w': 30, 'h': 20}),
                _obj(4, 'blue sky', {'x': 0, 'y': 0, 'w': 100, 'h': 45}),
            ],
            'relationships': [
                _rel(1, 'in', 2, rid=1),
                _rel(3, 'in', 4, rid=2),
            ],
        }
        plan = select_content(kg_ranking.rank_graph(g, (100, 100)), max_relations=3)
        self.assertEqual(len(plan['selected_relations']), 1)
        self.assertTrue(any(d['reason'] == 'duplicate_surface_triple' for d in plan['dropped_duplicates']))

    def test_complete_k1_schema_and_boundary(self):
        from pathlib import Path
        from kg_captioning.generation import content_aggregator
        from kg_captioning.selection import content_selection
        from kg_captioning.generation import rule_generator
        from kg_captioning.generation import template_rules

        g = {
            'image_id': 11,
            'objects': [_obj(1, 'man', {'x': 20, 'y': 20, 'w': 30, 'h': 60}), _obj(2, 'hat', {'x': 25, 'y': 10, 'w': 15, 'h': 10})],
            'relationships': [_rel(1, 'wear', 2)],
        }
        ranked = kg_ranking.rank_graph(g, (100, 100))
        plan = select_content(ranked)
        frags, rules = rule_generator.generate_fragments(plan)
        k1 = content_aggregator.aggregate_content(plan, frags, rules, ranked_graph=ranked, processing_time=0.001)
        required_keys = {
            'image_id', 'ranking_method', 'ranked_objects', 'selected_facts',
            'applied_rules', 'generated_fragments', 'aggregated_caption',
            'covered_fact_ids', 'uncovered_fact_ids', 'fact_provenance',
            'generation_status', 'processing_time',
        }
        self.assertTrue(required_keys <= set(k1.keys()))
        self.assertEqual(k1['generation_status'], 'ok')
        self.assertEqual(k1['processing_time'], 0.001)

        for mod in (kg_ranking, content_selection, template_rules, rule_generator, content_aggregator):
            text = Path(mod.__file__).read_text(encoding='utf-8')
            self.assertNotIn('matched_captions', text)
            self.assertNotIn('verify_dataset_alignment', text)

    def test_template_library_integrity(self):
        self.assertGreaterEqual(len(TEMPLATE_BY_ID), 18)
        for tid, rule in TEMPLATE_BY_ID.items():
            self.assertEqual(tid, rule.template_id)
            self.assertTrue(rule.example_output)


if __name__ == '__main__':
    unittest.main()
