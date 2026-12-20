"""Unit and edge-case tests for Object Ranking (OR0-OR5)."""
import json
import unittest

from kg_captioning.graph import kg_ranking


def _obj(oid, label='object', bbox=None, attrs=None):
    return {
        'object_id': oid,
        'label': label,
        'names': [label],
        'raw_names': [label],
        'attributes': attrs or [],
        'raw_attributes': attrs or [],
        'synsets': [f'{label}.n.01'],
        'bbox': bbox,
    }


def _rel(sid, pred, oid, rid=1):
    return {
        'subject_id': sid,
        'predicate': pred,
        'object_id': oid,
        'sources': [{'relationship_id': rid, 'raw_predicate': pred, 'synsets': []}],
    }


class TestObjectRanking(unittest.TestCase):
    def test_empty_graph(self):
        g = {'image_id': 1, 'source': 'scene_graphs.json', 'objects': [], 'relationships': []}
        res = kg_ranking.rank_graph(g, (100, 100), method='OR5', alpha=0.5)
        self.assertEqual(res['ranking'], [])
        self.assertEqual(res['schema_version'], kg_ranking.VERSION)

    def test_single_node_and_no_edges(self):
        g1 = {'image_id': 2, 'objects': [_obj(10, 'dog', {'x': 25, 'y': 25, 'w': 50, 'h': 50})], 'relationships': []}
        r1 = kg_ranking.rank_graph(g1, (100, 100), method='OR5', alpha=0.5)
        self.assertEqual(len(r1['ranking']), 1)
        row = r1['ranking'][0]
        self.assertEqual(row['rank'], 1)
        self.assertEqual(row['features']['graph_score'], 0.0)
        self.assertIn('isolated', row['flags'])
        self.assertAlmostEqual(row['features']['area'], 0.25)
        self.assertAlmostEqual(row['features']['center'], 1.0)
        self.assertAlmostEqual(row['score'], 0.25 * 0.25 + 0.25 * 1.0 + 0.5 * 0.0)

        g2 = {
            'image_id': 3,
            'objects': [
                _obj(20, 'cat', {'x': 0, 'y': 0, 'w': 10, 'h': 10}),
                _obj(10, 'car', {'x': 10, 'y': 10, 'w': 80, 'h': 80}),
            ],
            'relationships': [],
        }
        r2 = kg_ranking.rank_graph(g2, (100, 100), method='OR3')
        self.assertEqual([x['object_id'] for x in r2['ranking']], [10, 20])
        self.assertEqual([x['rank'] for x in r2['ranking']], [1, 1])

    def test_self_loops_and_duplicate_triples_ignored(self):
        g = {
            'image_id': 4,
            'objects': [
                _obj(1, 'man', {'x': 10, 'y': 10, 'w': 20, 'h': 40}),
                _obj(2, 'hat', {'x': 15, 'y': 5, 'w': 10, 'h': 10}),
            ],
            'relationships': [
                _rel(1, 'on', 1, rid=1),
                _rel(1, 'wear', 2, rid=2),
                _rel(1, 'wear', 2, rid=3),
            ],
        }
        feats = kg_ranking.features(g, (100, 100))
        self.assertEqual(feats[1]['distinct_neighbors'], 1)
        self.assertEqual(feats[1]['out_degree'], 1)
        self.assertEqual(feats[1]['in_degree'], 0)
        self.assertEqual(feats[1]['predicate_diversity'], 1.0)

    def test_box_issues_renormalization_and_fallback_ordering(self):
        g = {
            'image_id': 5,
            'objects': [
                _obj(1, 'valid', {'x': 40, 'y': 40, 'w': 20, 'h': 20}),
                _obj(2, 'outside', {'x': -1, 'y': 0, 'w': 10, 'h': 10}),
                _obj(3, 'missing', None),
                _obj(4, 'degenerate', {'x': 10, 'y': 10, 'w': 0, 'h': 10}),
            ],
            'relationships': [_rel(2, 'near', 1)],
        }
        r_or4 = kg_ranking.rank_graph(g, (100, 100), method='OR4')
        self.assertEqual(r_or4['ranking'][0]['object_id'], 1)
        for row in r_or4['ranking'][1:]:
            self.assertIn('fallback', row['flags'])
            self.assertEqual(row['score'], 0.0)
            self.assertEqual(row['rank'], 2)

        r_or5 = kg_ranking.rank_graph(g, (100, 100), method='OR5', alpha=0.5)
        by_id = {r['object_id']: r for r in r_or5['ranking']}
        self.assertIn('outside', by_id[2]['flags'])
        self.assertIn('renormalized', by_id[2]['flags'])
        self.assertNotIn('fallback', by_id[2]['flags'])
        self.assertAlmostEqual(by_id[2]['score'], by_id[2]['features']['graph_score'])
        self.assertIn('missing_box', by_id[3]['flags'])
        self.assertIn('renormalized', by_id[3]['flags'])
        self.assertNotIn('fallback', by_id[3]['flags'])
        # When image size is invalid and alpha=1.0 (spatial only), all weighted features are None -> fallback.
        r_bad_size = kg_ranking.rank_graph(g, (0, 100), method='OR5', alpha=1.0)
        self.assertTrue(all('fallback' in r['flags'] for r in r_bad_size['ranking']))

    def test_alpha_endpoints_reproduce_or3_and_or4(self):
        g = {
            'image_id': 6,
            'objects': [
                _obj(1, 'man', {'x': 20, 'y': 20, 'w': 30, 'h': 60}),
                _obj(2, 'bike', {'x': 10, 'y': 40, 'w': 50, 'h': 40}),
                _obj(3, 'tree', {'x': 70, 'y': 10, 'w': 20, 'h': 70}),
            ],
            'relationships': [_rel(1, 'ride', 2), _rel(2, 'near', 3)],
        }
        r_or3 = kg_ranking.rank_graph(g, (100, 100), method='OR3')
        r_a0 = kg_ranking.rank_graph(g, (100, 100), method='OR5', alpha=0.0)
        self.assertEqual(
            [(r['object_id'], r['score'], r['rank']) for r in r_or3['ranking']],
            [(r['object_id'], r['score'], r['rank']) for r in r_a0['ranking']],
        )

        r_or4 = kg_ranking.rank_graph(g, (100, 100), method='OR4')
        r_a1 = kg_ranking.rank_graph(g, (100, 100), method='OR5', alpha=1.0)
        self.assertEqual(
            [(r['object_id'], r['score'], r['rank']) for r in r_or4['ranking']],
            [(r['object_id'], r['score'], r['rank']) for r in r_a1['ranking']],
        )

    def test_or0_deterministic_tie_order(self):
        g = {
            'image_id': 7,
            'objects': [_obj(30, 'c'), _obj(10, 'a'), _obj(20, 'b')],
            'relationships': [],
        }
        r0 = kg_ranking.rank_graph(g, (100, 100), method='OR0')
        self.assertEqual([r['object_id'] for r in r0['ranking']], [10, 20, 30])
        self.assertTrue(all(r['rank'] == 1 and r['score'] == 0.0 and 'fallback' not in r['flags'] for r in r0['ranking']))

    def test_configurable_weights_and_provenance_preservation(self):
        g = {
            'image_id': 8,
            'source': 'scene_graphs.json',
            'objects': [
                _obj(100, 'shirt', {'x': 40, 'y': 40, 'w': 20, 'h': 20}, attrs=['red']),
                _obj(200, 'man', {'x': 10, 'y': 10, 'w': 60, 'h': 80}, attrs=['tall']),
            ],
            'relationships': [_rel(200, 'wear', 100, rid=999)],
        }
        r_custom = kg_ranking.rank_graph(
            g, (100, 100), method='OR5',
            custom_weights={'area': 2.0, 'center': 1.0, 'graph_score': 1.0},
        )
        self.assertAlmostEqual(sum(r_custom['weights'].values()), 1.0)
        self.assertAlmostEqual(r_custom['weights']['area'], 0.5)
        self.assertEqual(r_custom['relationships'][0]['subject_id'], 200)
        self.assertEqual(r_custom['relationships'][0]['sources'][0]['relationship_id'], 999)
        self.assertEqual(r_custom['objects'][0]['attributes'], ['red'])

        with self.assertRaises(ValueError):
            kg_ranking.weights('OR5', custom_weights={'area': -1, 'center': 1, 'graph_score': 1})
        with self.assertRaises(ValueError):
            kg_ranking.weights('OR5', custom_weights={'area': 0, 'center': 0, 'graph_score': 0})

    def test_reproducibility_from_contributions(self):
        g = {
            'image_id': 9,
            'objects': [_obj(1, 'a', {'x': 10, 'y': 10, 'w': 30, 'h': 30}), _obj(2, 'b', {'x': 20, 'y': 20, 'w': 40, 'h': 40})],
            'relationships': [_rel(1, 'on', 2)],
        }
        res = kg_ranking.rank_graph(g, (100, 100), method='OR5', alpha=0.5)
        for row in res['ranking']:
            self.assertAlmostEqual(row['score'], sum(row['contributions'].values()))
            # JSON-serializable check without NaN
            json.dumps(row, allow_nan=False)


if __name__ == '__main__':
    unittest.main()
