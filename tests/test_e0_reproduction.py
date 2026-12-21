"""Historical E0 compatibility and isolation from ordinary K1 runs."""
import hashlib
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from kg_captioning import ROOT, pipeline
from kg_captioning.selection.content_selection import select_attributes


class TestE0Reproduction(unittest.TestCase):
    def test_literal_predicate_filter_preserves_participles(self):
        for verb, attr in (("wear", "wearing"), ("ride", "riding"), ("hold", "holding")):
            with self.subTest(verb=verb):
                self.assertEqual(select_attributes("person", [attr], [verb])[0], [])
                selected, _ = select_attributes("person", [attr], [verb], expand_predicate_stems=False)
                self.assertEqual(selected, [attr])
                selected, _ = select_attributes("person", [attr], [attr], expand_predicate_stems=False)
                self.assertEqual(selected, [])

    def test_ordered_aggregation_only_considers_neighbors(self):
        from kg_captioning.generation.content_aggregator import aggregate_content
        from kg_captioning.generation.rule_generator import generate_fragments

        entities = {
            str(i): dict(object_id=i, label=label, rank=i, score=1 / i, selected_attributes=[])
            for i, label in enumerate(["man", "field", "woman", "hat", "ball"], 1)
        }
        triples = [(1, "standing on", 2), (3, "wear", 4), (1, "hold", 5)]
        relations = [
            dict(fact_id=f"R{i}", subject_id=s, predicate=p, object_id=o,
                 predicate_category="action", role="primary" if i == 1 else "secondary")
            for i, (s, p, o) in enumerate(triples, 1)
        ]
        plan = dict(image_id=1, status="ok", plan_type="multi_relation", entities=entities,
                    selected_relations=relations, facts=relations)
        fragments, rules = generate_fragments(plan)
        ordered = aggregate_content(plan, fragments, rules, reorder_fragments=False)
        default = aggregate_content(plan, fragments, rules)
        self.assertEqual(ordered["covered_fact_ids"], ["R1", "R2", "R3"])
        self.assertEqual(default["covered_fact_ids"], ["R1", "R3", "R2"])
        self.assertNotEqual(ordered["caption"], default["caption"])

    def test_frozen_directory_is_protected(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(pipeline, "ROOT", Path(tmp)):
            frozen = Path(tmp) / "data/processed/k1/E0_baseline"
            frozen.mkdir(parents=True)
            with self.assertRaisesRegex(ValueError, "protected"):
                pipeline.main(["--preset-config", "E0", "--full", "--output", str(frozen)])
            self.assertFalse(list(frozen.iterdir()))

    def test_frozen_dev_split(self):
        frozen = ROOT / "data/processed/k1/E0_baseline"
        captions = frozen / "k1_captions.jsonl"
        if not captions.exists():
            self.skipTest("Local frozen E0 artifact unavailable")
        with captions.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if json.loads((frozen / "summary.json").read_bytes()).get("preset_config") == "E0":
            self.skipTest("Reconstructed E0 cannot serve as an independent historical reference")
        self.assertEqual(digest, "52f4848afcd6570542c8e21c62cca56b2cab1959f6ab5ef9586f98490172e2aa")

        with tempfile.TemporaryDirectory() as tmp:
            # Use only normalized graph fields as input. Recompute all OR5 scores.
            graphs = Path(tmp) / "graphs.jsonl"
            with (frozen / "ranked_graphs.jsonl").open("rb") as src, graphs.open("w", encoding="utf8") as dst:
                for graph in map(json.loads, src):
                    print(json.dumps({k: graph[k] for k in ("image_id", "source", "objects", "relationships")}), file=dst)
            with redirect_stdout(io.StringIO()):
                pipeline.main(["--preset-config", "E0", "--full", "--input", str(graphs), "--output", tmp])
            with captions.open("rb") as src:
                expected = {row["image_id"]: row for row in map(json.loads, src)}
            self.assertEqual(len(expected), 500)
            with (Path(tmp) / "k1_captions.jsonl").open("rb") as stream:
                for row in map(json.loads, stream):
                    ref = expected.pop(row["image_id"])
                    with self.subTest(image_id=row["image_id"]):
                        for key in ("caption", "generation_status", "applied_rules", "generated_fragments",
                                    "used_relationships", "used_attributes", "covered_fact_ids", "uncovered_fact_ids"):
                            self.assertEqual(row[key], ref[key], key)
                        for fid, source in ref["fact_provenance"].items():
                            self.assertEqual({k: row["fact_provenance"][fid][k] for k in source}, source)
            self.assertFalse(expected)
