import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from kg_captioning.refinement import prompts
from kg_captioning.refinement.fact_serializer import serialize
from kg_captioning.refinement.k2_refiner import refine
from kg_captioning.refinement.k2b_refiner import SYSTEM, VERSION, input_bound, prompt, refine_facts
from kg_captioning.refinement.ollama_client import OllamaClient
from scripts import run_k2b as runner


def example():
    edges = [(24110, "near", 82450), (24110, "on", 41602)]
    facts = [dict(fact_type="relation", fact_id=str(i), subject_id=s, predicate=p, object_id=o)
             for i, (s, p, o) in enumerate(edges)]
    facts.append(dict(fact_type="attribute", fact_id="colour", object_id=24110, attributes=["red"]))
    sources = {str(i): dict(triple=list(edge)) for i, edge in enumerate(edges)}
    sources["colour"] = dict(attributes=["red"])
    entities = {str(i): {"label": name} for i, name in
                [(24110, "traffic light"), (82450, "traffic light"), (41602, "poles")]}
    return dict(image_id=123456, aggregated_caption="A red traffic light is near a traffic light and on poles.",
                selected_facts=dict(entities=entities, facts=facts), covered_fact_ids=list(sources),
                uncovered_fact_ids=[], fact_provenance=sources)


class TestSerialization(unittest.TestCase):
    def test_deterministic_and_shared(self):
        row = example()
        frozen = json.dumps(row)
        result = serialize(row)
        self.assertEqual(result, serialize(row))
        self.assertEqual(json.dumps(row), frozen)
        self.assertEqual(result["entity_mapping"], {"E1": 24110, "E2": 82450, "E3": 41602})
        self.assertEqual(result["structured_facts"]["relationships"],
                         [["E1", "near", "E2"], ["E1", "on", "E3"]])

    def test_identity_compounds_and_numbers(self):
        facts = serialize(example())["structured_facts"]
        self.assertEqual(facts["entities"]["E1"], ["traffic light", "red"])
        self.assertEqual(facts["entities"]["E2"], ["traffic light"])
        self.assertEqual(facts["plural"], ["E3"])

    def test_reversal(self):
        row = example()
        row["fact_provenance"]["0"]["triple"].reverse()
        with self.assertRaises(ValueError):
            serialize(row)

    def test_missing(self):
        for field in ("aggregated_caption", "covered_fact_ids", "fact_provenance"):
            row = example()
            row[field] = None if field == "aggregated_caption" else {}
            with self.assertRaises(ValueError):
                serialize(row)
        row = example()
        del row["selected_facts"]["entities"]["82450"]
        with self.assertRaises(ValueError):
            serialize(row)

    def test_no_edges(self):
        row = example()
        row["uncovered_fact_ids"] = ["0", "1"]
        facts = serialize(row)["structured_facts"]
        self.assertEqual(facts, {"entities": {"E1": ["traffic light", "red"]}, "relationships": []})

    def test_unrealized(self):
        row = example()
        row["aggregated_caption"] = row["aggregated_caption"].replace("red ", "")
        with self.assertRaises(ValueError):
            serialize(row)

    def test_isolation(self):
        row = example()
        baseline = prompt(serialize(row))
        row.update(coco_references=["secret"], ranked_objects=["secret"], bbox="secret",
                   inventory_review="secret", k2_caption="secret", agent_review="secret",
                   graph="secret", image="secret")
        plan = row["selected_facts"]
        plan["entities"]["24110"].update(raw_attributes=["secret"], bbox="secret")
        plan["entities"]["42"] = dict(label="secret")
        plan["facts"].append(dict(fact_id="unselected", predicate="secret"))
        row["fact_provenance"]["0"]["sources"] = ["secret"]
        self.assertEqual(baseline, prompt(serialize(row)))
        self.assertNotIn("24110", baseline)
        self.assertNotIn("123456", baseline)


class TestK2b(unittest.TestCase):
    def test_prompt_and_compatibility(self):
        client = OllamaClient()
        item = serialize(example())
        with patch.object(client, "_request", return_value=dict(
                done=True, done_reason="stop", response="Test.", eval_count=5,
                eval_duration=500000000, prompt_eval_count=45, prompt_eval_cached_count=7)) as post:
            result = refine_facts(client, item)
            self.assertEqual(post.call_args.args, ("generate", dict(
                client.config, system=SYSTEM, prompt=prompt(item))))
            self.assertTrue(SYSTEM.startswith(prompts.SYSTEM + "\n\nAdditional factual context"))
            self.assertEqual(result["prompt_version"], "k2b-v1")
            self.assertEqual(result["generation_tokens_per_second"], 10)
            self.assertEqual(result["prompt_eval_cached_count"], 7)
            self.assertNotIn("k2_caption", result)
            old = refine(client, 1, "Old.")
            self.assertEqual(old["prompt_version"], "k2-v1")
            self.assertEqual(post.call_args.args[1], dict(client.config, system=prompts.SYSTEM,
                                                         prompt="Caption: Old."))

    def test_overflow(self):
        item = serialize(example())
        item["k1_caption"] *= 60
        client = OllamaClient()
        with patch.object(client, "_request") as post:
            result = refine_facts(client, item)
        post.assert_not_called()
        self.assertEqual(result["status"], "failed")
        self.assertIn("context overflow", result["error"])
        self.assertIsNone(result["k2b_caption"])

    def test_truncated(self):
        client = OllamaClient()
        with patch.object(client, "_request", return_value=dict(done=True, done_reason="length",
                                                               response="Cut")):
            row = refine_facts(client, serialize(example()))
        self.assertEqual(row["status"], "truncated")
        self.assertIsNone(row["k2b_caption"])

    def test_frozen_inputs(self):
        config, rows = runner.inputs()
        self.assertEqual([r["image_id"] for r in rows], config["vg_image_ids"])
        self.assertEqual(len(rows), 20)
        self.assertEqual(sum(len(r["entity_mapping"]) for r in rows), 94)
        self.assertEqual(sum(len(r["structured_facts"]["relationships"]) for r in rows), 54)
        self.assertEqual(sum(len(v)-1 for r in rows for v in r["structured_facts"]["entities"].values()), 61)
        self.assertTrue(all(input_bound(r) + 96 <= 2048 for r in rows))

    def test_resume(self):
        item = serialize(example())
        client = OllamaClient()
        with patch.object(client, "_request", return_value=dict(done=True, response="Test.")):
            row = refine_facts(client, item)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            config = dict(method="k2b", prompt_version=VERSION, model_digest=client.digest,
                          generation_config=client.config)
            runner.dump(path / "manifest.json", runner.read(runner.FROZEN / "manifest.json"))
            runner.dump(path / "config.json", config)
            runner.save(path / "serialized_facts.jsonl", runner.jsonl([item]))
            runner.save(path / "results.jsonl", runner.jsonl([row]))
            self.assertEqual(runner.resume_rows(path, config, [item]), [row])
            with self.assertRaises(ValueError):
                runner.resume_rows(path, dict(config, model_digest="changed"), [item])
            with self.assertRaises(ValueError):
                runner.resume_rows(path, config, [dict(item, k1_caption="New")])
            runner.save(path / "results.jsonl", runner.jsonl([dict(row, prompt_version="old")]))
            with self.assertRaises(ValueError):
                runner.resume_rows(path, config, [item])


class TestPairedEvaluation(unittest.TestCase):
    def test_frozen_inventory(self):
        from experiments.evaluation.compare_k2b import inventory_check
        audit, refs, counts = inventory_check()
        self.assertEqual(sum(counts.values()), 220)
        self.assertEqual(counts, dict(object=94, attribute=63, relation=54, number=9))
        self.assertEqual(len(refs), 20)
        # The generation projection is deliberately independent of manual modifiers.
        _, items = runner.inputs()
        for item in items:
            key = item["image_id"]
            for m in audit.get(str(key), {}).get("modifiers", []):
                entity = next(e for e, oid in item["entity_mapping"].items() if oid == m["subject_id"])
                self.assertEqual(item["structured_facts"]["entities"][entity], [m["phrase"]])

    def test_transition_and_deltas(self):
        from experiments.evaluation.compare_k2b import transition, rate_table
        matrix = transition([("PASS", "PASS"), ("AMBIGUOUS", "FAIL"), ("FAIL", "PASS")])
        self.assertEqual(matrix["PASS"]["FAIL"], 0)
        self.assertEqual(matrix["AMBIGUOUS"]["FAIL"], 1)
        self.assertEqual(sum(sum(row.values()) for row in matrix.values()), 3)
        old = dict(metric=dict(numerator=1, denominator=4, micro=.25))
        new = dict(metric=dict(numerator=3, denominator=4, micro=.75))
        self.assertEqual(rate_table(old, new)[0]["delta_pp"], 50)
        new["metric"].update(denominator=0, numerator=0, micro=None)
        self.assertIsNone(rate_table(old, new)[0]["delta_pp"])

    def test_paired_coverage_and_blinding(self):
        from experiments.evaluation.compare_k2b import compare, read_csv, pairs
        base, rows = runner.inputs()
        with tempfile.TemporaryDirectory() as tmp:
            pilot = Path(tmp)
            runner.dump(pilot / "config.json", base)
            runner.dump(pilot / "manifest.json", runner.read(runner.FROZEN / "manifest.json"))
            candidates = [dict(r, prompt_version=VERSION, model_digest=base["model_digest"],
                               generation_config=base["generation_config"], k2b_caption=r["k1_caption"],
                               status="success", error=None, wall_clock_duration_ms=1, eval_count=1,
                               tokens_per_second=1, eval_duration_ms=1000, prompt_eval_count=1,
                               prompt_eval_cached_count=None) for r in rows]
            runner.save(pilot / "results.jsonl", runner.jsonl(candidates))
            report = compare(pilot, pilot / "diagnostics", None)
            self.assertNotIn("coding_agent", report)
            self.assertEqual(report["coverage"]["paired"], 20)
            mapped = read_csv(pilot / "diagnostics/private_mapping.csv")
            hidden = read_csv(pilot / "diagnostics/human_review.csv")
            self.assertEqual(len(mapped), 40)
            self.assertEqual(len(hidden), 440)
            self.assertTrue(all("method" not in r and "source" not in r and
                                not r["grammar"] and not r["preserved"] for r in hidden))
            candidates[0].update(status="failed", k2b_caption=None, error="timeout")
            runner.save(pilot / "results.jsonl", runner.jsonl(candidates))
            valid, failures = pairs(pilot)
            self.assertEqual(len(valid), 19)
            self.assertEqual(failures[0]["error"], "timeout")
            candidates[1]["k1_caption"] = "Changed."
            runner.save(pilot / "results.jsonl", runner.jsonl(candidates))
            with self.assertRaises(ValueError):
                pairs(pilot)

    def test_dry_run_offline(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(OllamaClient, "_request") as request:
            root = Path(tmp) / "dry"
            runner.run(root, dry_run=True)
            request.assert_not_called()
            self.assertEqual(runner.read(root / "dry_run.json")["count"], 20)
            self.assertFalse((root / "results.jsonl").exists())

    def test_digest(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(OllamaClient, "check", return_value="v"):
            with self.assertRaisesRegex(ValueError, "digest"):
                runner.run(Path(tmp) / "pilot")
