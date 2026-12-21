import io
import json
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError

from kg_captioning.refinement import prompts
from kg_captioning.refinement.k2_refiner import refine
from kg_captioning.refinement.ollama_client import BASE, MODEL, OllamaClient, OllamaError
from scripts import run_k2

OK = dict(done=True, done_reason="stop", response=" A bird. ", total_duration=2500000000,
          load_duration=1500000, eval_duration=2000000000, eval_count=20,
          prompt_eval_duration=1000000, prompt_eval_count=6, prompt_eval_cached_count=2)


def reply(value):
    return io.BytesIO(json.dumps(value).encode())


class TestRefinement(unittest.TestCase):
    def setUp(self):
        mock = patch("kg_captioning.refinement.ollama_client.urlopen")
        self.http = mock.start()
        self.addCleanup(mock.stop)
        self.client = OllamaClient(timeout=7)

    def test_connection_and_model(self):
        self.http.side_effect = [reply({"version": "v"}), reply({"models": []})]
        with self.assertRaises(OllamaError):
            self.client.check()
        self.http.side_effect = [reply({"version": "v"}),
                                 reply({"models": [{"name": MODEL, "digest": "d"}]})]
        self.assertEqual(self.client.check(), "v")
        self.assertEqual(self.client.digest, "d")

    def test_success(self):
        self.http.return_value = reply(OK)
        row = refine(self.client, 1, "Bird")
        self.assertEqual(row["status"], "success")
        self.assertEqual(row["raw_response"], " A bird. ")
        self.assertEqual(row["k2_caption"], "A bird.")
        self.assertEqual(row["total_duration_ms"], 2500)
        self.assertEqual(row["load_duration_ms"], 1.5)
        self.assertEqual(row["prompt_eval_duration_ms"], 1)
        self.assertEqual(row["tokens_per_second"], 10)
        self.assertEqual(row["prompt_eval_cached_count"], 2)
        self.assertEqual(self.http.call_args.kwargs["timeout"], 7)

    def test_empty_input(self):
        self.assertEqual(refine(self.client, 1, " ")["status"], "skipped")
        self.http.assert_not_called()

    def test_invalid_responses(self):
        for response, status in [(reply(dict(OK, response=" ")), "failed"),
                                 (reply(dict(OK, done=False)), "failed"),
                                 (reply(dict(OK, done_reason="length")), "truncated"),
                                 (reply({"error": "unavailable"}), "failed"),
                                 (io.BytesIO(b"{"), "failed")]:
            with self.subTest(status=status):
                self.http.return_value = response
                row = refine(self.client, 1, "Bird")
                self.assertEqual(row["status"], status)
                self.assertIsNone(row["k2_caption"])
                self.assertTrue(row["error"])

    def test_transport_errors(self):
        for error in (TimeoutError(), HTTPError(BASE, 500, "oops", {}, None)):
            self.http.side_effect = error
            row = refine(self.client, 1, "Bird")
            self.assertEqual(row["k1_caption"], "Bird")
            self.assertIsNone(row["k2_caption"])
            self.assertEqual(row["status"], "failed")
            self.assertIn(type(error).__name__, row["error"])

    def test_statistics(self):
        self.http.side_effect = [reply(OK), reply(dict(OK, done_reason="length")), TimeoutError()]
        rows = [refine(self.client, i, "Bird") for i in range(3)]
        for row, duration in zip(rows, [100, 200, 300]):
            row["wall_clock_duration_ms"] = duration
        summary = run_k2.summarize(rows, 10)
        self.assertEqual(summary["success"], 1)
        self.assertEqual(summary["changed"], 1)
        self.assertEqual(summary["failed"], 1)
        self.assertEqual(summary["truncated"], 1)
        self.assertEqual(summary["p95_ms"], 300)
        self.assertEqual(summary["estimated_dev_seconds"], 2)

    def test_sampling(self):
        pool = dict.fromkeys(range(100))
        ids = run_k2.select(pool, 42)
        self.assertEqual(ids, run_k2.select(dict.fromkeys(reversed(pool)), 42))
        self.assertEqual(len(set(ids)), 20)

    @patch.object(OllamaClient, "check", return_value="v")
    def test_isolation_resume_and_provenance(self, check):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            args = Namespace(source=base, output=base / "run", resume=False, limit=2,
                             seed=42, timeout=120, manifest=base / "sample.json")
            run_k2.dump(args.manifest, {"vg_image_ids": [3, 2]})
            run_k2.dump(base / "summary.json", dict(
                method="OR5I", selection_mode="salience", max_relations=3,
                weights=dict(area_salience=.15, center=.15, relative_degree=.4, fg_prior=.3),
                dedup=True, grammar_fix=True, semantic_redundancy_penalty=True,
                part_whole_penalty=True, adaptive_primary_bonus=True, diversity_gain=True,
                coord_with_fix=True, lexical_fix=True))
            source = base / "k1_captions.jsonl"
            rows = [dict(image_id=i, aggregated_caption=caption, generation_status="ok",
                         schema_version="k1-complete/2.0", ranking_method="OR5I",
                         selected_facts=["private"], coco_references=["secret"], bbox=[123])
                    for i, caption in enumerate(["warm", "Cat", "Bird"], 1)]
            source.write_text("\n".join(map(json.dumps, rows)), encoding="utf8")
            original = source.read_bytes()
            self.http.side_effect = [reply(OK), reply(OK), TimeoutError(), reply(OK), reply(OK)]
            with patch.object(run_k2, "DEV", base / "dev.json"):
                run_k2.dump(run_k2.DEV, {"vg_image_ids": [1, 2, 3]})
                run_k2.run(args)
                args.resume = True
                run_k2.run(args)
                run_k2.run(args)
                self.assertEqual(self.http.call_count, 5)
                for call, caption in zip(self.http.call_args_list, ["warm", "Bird", "Cat", "warm", "Cat"]):
                    request = call.args[0]
                    self.assertEqual(request.full_url, BASE + "generate")
                    self.assertEqual(json.loads(request.data), {
                        **self.client.config, "system": prompts.SYSTEM, "prompt": "Caption: " + caption})
                self.assertEqual(source.read_bytes(), original)
                self.assertEqual(run_k2.read(args.output / "summary.json")["success"], 2)
                args.seed = 9
                with self.assertRaises(ValueError):
                    run_k2.run(args)
                args.seed = 42
                source.write_bytes(original.replace(b"Bird", b"Fish"))
                with self.assertRaises(ValueError):
                    run_k2.run(args)
