"""Tests for KG Captioning Research Demo service, CLI consistency, edge cases, and visualizer."""
import json
import unittest

from demo import demo_service
from demo import demo_visualizer


class TestResearchDemo(unittest.TestCase):
    def test_streamlit_default_preset(self):
        from streamlit.testing.v1 import AppTest
        from kg_captioning import ROOT

        app = AppTest.from_file(str(ROOT / "demo/app.py")).run(timeout=90)
        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        self.assertEqual(app.session_state["method"], "OR5I")
        self.assertEqual(app.session_state["refinement_preset"], "S5")

    def test_demo_presets_match_cli_exactly(self):
        presets = demo_service.load_demo_presets()
        raw_map = demo_service.load_demo_raw_map()
        meta_map = demo_service.load_vg_metadata_map()
        self.assertEqual(len(presets), 11)

        cli_rows = {}
        cli_path = demo_service.ROOT / 'data/processed/k1/K1_final/k1_captions.jsonl'
        with cli_path.open('rb') as f:
            for line in f:
                r = json.loads(line)
                cli_rows[r['image_id']] = r

        for entry in presets:
            vid = entry['image_id']
            vg_meta = meta_map[vid]
            bundle = demo_service.run_k1_pipeline_for_graph(
                raw_graph=raw_map[vid],
                size=(vg_meta['width'], vg_meta['height']),
                refinement_preset='S0',
            )
            k1 = bundle['k1_result']
            cli = cli_rows[vid]
            self.assertEqual(k1['aggregated_caption'], cli['aggregated_caption'])
            self.assertEqual(k1['generation_status'], cli['generation_status'])
            self.assertEqual(k1['covered_fact_ids'], cli['covered_fact_ids'])
            self.assertEqual(k1['uncovered_fact_ids'], cli['uncovered_fact_ids'])
            self.assertEqual(k1['applied_rules'], cli['applied_rules'])
            self.assertEqual(k1['generated_fragments'], cli['generated_fragments'])
            self.assertTrue(bundle['is_experimental'])

    def test_recommended_s5_demo_matches_cli_and_exposes_trace(self):
        presets = demo_service.load_demo_presets()
        raw_map = demo_service.load_demo_raw_map()
        meta_map = demo_service.load_vg_metadata_map()
        s5_path = demo_service.ROOT / 'data/processed/k1/selection_ablation/S5/k1_captions.jsonl'
        with s5_path.open('rb') as f:
            cli_s5 = {r['image_id']: r for r in map(json.loads, f)}

        for entry in presets:
            vid = entry['image_id']
            vg_meta = meta_map[vid]
            bundle = demo_service.run_k1_pipeline_for_graph(
                raw_graph=raw_map[vid],
                size=(vg_meta['width'], vg_meta['height']),
            )
            k1 = bundle['k1_result']
            cli = cli_s5[vid]
            self.assertEqual(k1['aggregated_caption'], cli['aggregated_caption'])
            self.assertEqual(k1['generation_status'], cli['generation_status'])
            self.assertEqual(k1['covered_fact_ids'], cli['covered_fact_ids'])
            self.assertFalse(bundle['is_experimental'])
            if bundle['selected_facts'].get('selected_relations'):
                self.assertIn('score_breakdown', bundle['selected_facts']['selected_relations'][0])
                self.assertGreaterEqual(len(bundle['selected_facts'].get('candidate_trace') or []), 1)

    def test_experimental_or_and_custom_weights_in_memory(self):
        raw_map = demo_service.load_demo_raw_map()
        meta_map = demo_service.load_vg_metadata_map()
        vid = 2410878
        vg_meta = meta_map[vid]
        b_or3 = demo_service.run_k1_pipeline_for_graph(
            raw_graph=raw_map[vid],
            size=(vg_meta['width'], vg_meta['height']),
            method='OR3',
        )
        self.assertTrue(b_or3['is_experimental'])
        self.assertEqual(b_or3['ranked_graph']['method'], 'OR3')

        b_custom = demo_service.run_k1_pipeline_for_graph(
            raw_graph=raw_map[vid],
            size=(vg_meta['width'], vg_meta['height']),
            method='OR5',
            custom_weights={'area': 3.0, 'center': 1.0, 'graph_score': 0.0},
        )
        self.assertTrue(b_custom['is_experimental'])
        self.assertAlmostEqual(b_custom['ranked_graph']['weights']['area'], 0.75)

    def test_empty_graph_fallback_and_missing_image_placeholder(self):
        raw_map = demo_service.load_demo_raw_map()
        meta_map = demo_service.load_vg_metadata_map()

        # Empty graph (2399515)
        b_empty = demo_service.run_k1_pipeline_for_graph(
            raw_graph=raw_map[2399515],
            size=(meta_map[2399515]['width'], meta_map[2399515]['height']),
        )
        self.assertEqual(b_empty['k1_result']['generation_status'], 'error')
        self.assertEqual(b_empty['k1_result']['error_reason'], 'empty_graph')

        img_bytes, img_size, src = demo_service.load_vg_image_bytes(
            999999999,
            {'width': 500, 'height': 375, 'url': None},
            allow_download=False,
        )
        self.assertEqual(src, 'missing_image_placeholder')
        self.assertEqual(img_size, (500, 375))
        self.assertGreater(len(img_bytes), 100)

        html = demo_visualizer.build_interactive_studio_html(
            image_bytes=img_bytes,
            img_size=img_size,
            vg_size=(500, 375),
            ranked_graph=b_empty['ranked_graph'],
            selected_facts=b_empty['selected_facts'],
        )
        self.assertIn('studio-wrap', html)

        # Non-empty graph visualizer (2396789) + TR_REL_FALLBACK experimental / synthetic verification
        b_2396789 = demo_service.run_k1_pipeline_for_graph(
            raw_graph=raw_map[2396789],
            size=(meta_map[2396789]['width'], meta_map[2396789]['height']),
        )
        self.assertEqual(b_2396789['k1_result']['generation_status'], 'ok')
        b_fb_legacy = demo_service.run_k1_pipeline_for_graph(
            raw_graph=raw_map[2396789],
            size=(meta_map[2396789]['width'], meta_map[2396789]['height']),
            method='OR5',
            dedup=False,
            selection_mode='baseline',
            grammar_fix=False,
        )
        self.assertTrue(any(r['rule_id'] == 'TR_REL_FALLBACK' for r in b_fb_legacy['applied_rules']))
        img_fb, sz_fb, _ = demo_service.load_vg_image_bytes(2396789, meta_map[2396789], allow_download=False)
        html_fb = demo_visualizer.build_interactive_studio_html(
            image_bytes=img_fb,
            img_size=sz_fb,
            vg_size=(meta_map[2396789]['width'], meta_map[2396789]['height']),
            ranked_graph=b_2396789['ranked_graph'],
            selected_facts=b_2396789['selected_facts'],
        )
        self.assertIn('Knowledge Graph', html_fb)

    def test_evaluation_references_lookup_and_export(self):
        refs = demo_service.load_evaluation_references(2410878)
        self.assertTrue(refs['available'])
        self.assertGreaterEqual(len(refs['captions']), 1)

        raw_map = demo_service.load_demo_raw_map()
        meta_map = demo_service.load_vg_metadata_map()
        bundle = demo_service.run_k1_pipeline_for_graph(
            raw_graph=raw_map[2410878],
            size=(meta_map[2410878]['width'], meta_map[2410878]['height']),
        )
        payload = demo_service.build_export_payload(bundle, meta_map[2410878])
        json.dumps(payload, allow_nan=False)


if __name__ == '__main__':
    unittest.main()
