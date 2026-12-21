import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from experiments.evaluation import compare_k2_ablation as study
from experiments.evaluation import evaluate_k2a as evaluation
from kg_captioning.refinement import prompts
from kg_captioning.refinement.ollama_client import OllamaClient
from scripts import run_k2a as runner
from scripts.run_k2a import arm


class InstructionOnlyTests(unittest.TestCase):
    def setUp(self):
        self.base, self.items = runner.inputs()
        self.client = arm.InstructionClient()
        self.client.digest = self.base["model_digest"]

    def test_prompt_isolation(self):
        with patch.object(self.client, "_request", return_value={"done": True, "response": "Test."}) as post:
            for key, text in self.items:
                result = arm.refine_caption(self.client, key, text)
                self.assertEqual(result["prompt_version"], "k2a-v1")
                self.assertEqual(result["k2a_caption"], "Test.")
                self.assertEqual(post.call_args.args, ("generate", dict(
                    self.base["generation_config"], system=arm.SYSTEM, prompt="Caption: " + text)))
                self.assertNotIn(str(key), post.call_args.args[1]["prompt"])
            self.assertEqual(post.call_count, 20)
        self.assertTrue(arm.SYSTEM.startswith(prompts.SYSTEM + "\n\n"))
        self.assertNotRegex(arm.EXTENSION.lower(), r"structured|entity|identifier|provided facts")
        self.assertIn("Preserve explicit singular and plural distinctions.", arm.EXTENSION)

    def test_reject_metadata_and_empty_caption(self):
        for value in ({"selected_facts": [], "coco": "hidden", "k2_caption": "private",
                       "k2b_caption": "private", "review": "PRESERVED"}, " ", None):
            with self.assertRaises(ValueError):
                arm.payload(self.client.config, value)
        self.assertEqual(arm.refine_caption(self.client, 1, "")["status"], "skipped")

    def test_session_isolation(self):
        with patch.object(self.client, "_request", return_value={"done": True, "response": "Private."}) as post:
            self.client.generate("A first scene.")
            self.client.generate("A second scene.")
            body = json.dumps(post.call_args.args[1])
            self.assertNotIn("A first scene.", body)
            self.assertNotIn("Private.", body)
        with patch.object(OllamaClient, "_request", return_value={}) as post:
            OllamaClient().generate("Original.")
            self.assertEqual(post.call_args.args[1]["system"], prompts.SYSTEM)

    def test_settings(self):
        cfg = runner.configuration(self.client, self.base)
        self.assertEqual(cfg["generation_config"], self.base["generation_config"])
        self.assertEqual(cfg["timeout"], 120)
        self.assertEqual(cfg["parallel_requests"], 1)
        self.assertEqual(cfg["user_template"], self.base["user_template"])
        self.assertEqual(self.items, runner.inputs()[1])
        self.client.config["options"]["seed"] = 7
        with self.assertRaises(ValueError):
            runner.configuration(self.client, self.base)

    def test_dry_run_and_digest(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(arm.InstructionClient, "_request") as post:
            root = Path(temp)
            runner.run(root / "dry", dry_run=True)
            post.assert_not_called()
            self.assertEqual(runner.read(root / "dry/dry_run.json")["count"], 20)
            with patch.object(arm.InstructionClient, "check", return_value="x"):
                with self.assertRaisesRegex(ValueError, "digest"):
                    runner.run(root / "invalid")

    def test_failure_and_overflow(self):
        with patch.object(self.client, "_request", return_value=dict(
                done_reason="length", done=True, response="partial")) as post:
            cut = arm.refine_caption(self.client, 5, "A shoe.")
            self.assertIsNone(cut["k2a_caption"])
            self.assertEqual(cut["status"], "truncated")
            long = arm.refine_caption(self.client, 5, "A shoe. " * 500)
            self.assertEqual(long["status"], "failed")
            self.assertIn("overflow", long["error"])
            post.assert_called_once()

    def test_resume(self):
        def check(client):
            client.digest = self.base["model_digest"]
            return "v"

        with tempfile.TemporaryDirectory() as tmp, patch.object(arm.InstructionClient, "check", check), \
                patch.object(runner, "warmup", return_value=(-1, "Warm.")), \
                patch.object(arm.InstructionClient, "_request", return_value=dict(
                    done=True, response="Sample.", eval_count=1, eval_duration=1000000)) as post:
            path = Path(tmp) / "run"
            runner.run(path)
            self.assertEqual(post.call_count, 21)
            runner.run(path, resume=True)
            self.assertEqual(post.call_count, 21)
            results = path / "results.jsonl"
            results.write_bytes(b"".join(results.read_bytes().splitlines(keepends=True)[:18]))
            runner.run(path, resume=True)
            self.assertEqual(post.call_count, 23)
            cfg = runner.read(path / "config.json")
            runner.dump(path / "config.json", dict(cfg, prompt_version="changed"))
            with self.assertRaises(ValueError):
                runner.run(path, resume=True)



class PairedAblationTests(unittest.TestCase):
    def test_edit_groups(self):
        self.assertEqual(study.edit_type("A cat.", "A cat."), "unchanged")
        self.assertEqual(study.edit_type("A cat.", "The cat."), "article_only")
        self.assertEqual(study.edit_type("A cat.", "The cats."), "other")
        self.assertEqual(study.edit_type("A man has jeans.", "A man wears jeans."), "other")

    def test_transitions_use_image_and_direction(self):
        sample = [
            dict(image_id=17, K2="a", K2a="b", K2b="b",
                 K2_status="FAIL", K2a_status="PASS", K2b_status="PASS"),
            dict(image_id=9, K2="c", K2a="d", K2b="e",
                 K2_status="PASS", K2a_status="AMBIGUOUS", K2b_status="FAIL"),
        ]
        matrices, changes = study.paired_tables(sample)
        self.assertEqual(matrices["K2a-K2"]["FAIL"]["PASS"], 1)
        self.assertEqual(matrices["K2b-K2a"]["AMBIGUOUS"]["FAIL"], 1)
        self.assertEqual(matrices["K2b-K2"]["PASS"]["FAIL"], 1)
        self.assertEqual([c["image_id"] for c in changes if c["same_caption"]], [17])
        self.assertEqual(len(changes), 6)

    def test_frozen_prompt_diff(self):
        base, _ = runner.inputs()
        cfg = runner.configuration(arm.InstructionClient(), base)
        b = runner.read(study.B / "config.json")
        diff = study.prompt_diff({"K2": base, "K2a": cfg, "K2b": b})
        self.assertEqual(diff.count("~~~diff"), 3)
        self.assertIn("+Structured facts:", diff)
        extension = b["system"][b["system"].index("Preserve the direction"):]
        extension = extension.replace("the provided facts.", "the original caption states.")
        extension = extension.replace("entity identifiers, structured data\nor ", "")
        self.assertEqual(cfg["system"], base["system"] + "\n\n" + extension)
        self.assertEqual(cfg["generation_config"], b["generation_config"])

    def test_reject_changed_treatment(self):
        base, _ = runner.inputs()
        cfg = runner.configuration(arm.InstructionClient(), base)
        cfg["ollama_version"] = base["ollama_version"]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            for field, replacement in (("system", prompts.SYSTEM), ("parallel_requests", 2),
                                       ("model_digest", "wrong"), ("seed", 7),
                                       ("user_template", "{k2b_caption}"), ("k1_sha256", "wrong")):
                with self.subTest(field=field), self.assertRaises(ValueError):
                    runner.dump(path / "config.json", {**cfg, field: replacement})
                    study.check(path, path)

    def test_offline_paired_evaluation_and_empty_blind_sheet(self):
        # A deterministic echo fixture tests the complete pipeline without Ollama or local runs.
        base, items = runner.inputs()

        def check(client):
            client.digest = base["model_digest"]
            return base["ollama_version"]

        def echo(endpoint, body):
            self.assertEqual(endpoint, "generate")
            return dict(done=True, response=body["prompt"].removeprefix("Caption: "),
                        eval_count=1, eval_duration=1000000)

        with tempfile.TemporaryDirectory() as tmp, patch.object(arm.InstructionClient, "check", check), \
                patch.object(runner, "warmup", return_value=(-1, "Warm.")), \
                patch.object(arm.InstructionClient, "_request", side_effect=echo):
            pilot, scored, dest = (Path(tmp) / name for name in ["pilot", "scored", "compared"])
            runner.run(pilot)
            _, refs, _ = study.inventory_check()
            review = Path(tmp) / "echo_fixture.jsonl"
            with review.open("w", encoding="utf8") as out:
                for key, text in items:
                    facts = {f["fact_id"]: "PRESERVED" if f["covered"] else "K1_UNCOVERED" for f in refs[key]}
                    print(json.dumps(dict(image_id=key, k1_caption=text, k2a_caption=text,
                          facts=facts, source="coding_agent", evidence="Identity fixture", additions=[],
                          language={"K2a": [3] * 5, "note": "Test fixture"})), file=out)
            evaluation.run(pilot, scored, review)
            result = study.compare(pilot, scored, dest)
            self.assertEqual(result["paired_ids"], [key for key, _ in items])
            self.assertEqual(result["edits"]["K2a"]["unchanged"]["passed"], 20)
            self.assertEqual(result["transitions"]["K2a-K2"]["FAIL"]["PASS"], 7)
            self.assertEqual(result["transitions"]["K2b-K2a"]["PASS"]["PASS"], 16)
            for scores in result["coding_agent"].values():
                self.assertEqual([scores[k + "_preservation"]["denominator"] for k in
                                  ("object", "attribute", "relation", "number", "fact", "caption")],
                                 [94, 63, 54, 9, 220, 20])
            tasks = study.read_csv(dest / "human_review.csv")
            mapping = study.read_csv(dest / "private_mapping.csv")
            self.assertEqual(len(mapping), 60)
            self.assertEqual(len(tasks), 660)
            self.assertEqual({r["code"] for r in mapping}, {r["code"] for r in tasks})
            self.assertEqual({(int(r["image_id"]), r["method"]) for r in mapping},
                             {(key, m) for key, _ in items for m in study.ARMS})
            for row in tasks:
                self.assertFalse({"image_id", "method", "label", "source", "status"} & row.keys())
                self.assertFalse(any(list(row.values())[7:]))
            with (scored / "agent_review.jsonl").open("a", encoding="utf8") as out:
                out.write("\n")
            with self.assertRaisesRegex(ValueError, "independently"):
                study.check(pilot, scored)
            rows = (pilot / "results.jsonl").read_bytes().splitlines(keepends=True)
            (pilot / "results.jsonl").write_bytes(b"".join(reversed(rows)))
            with self.assertRaisesRegex(ValueError, "Mismatched"):
                evaluation.data(pilot)
