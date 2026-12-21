import json
import tempfile
import unittest
from pathlib import Path

from experiments.evaluation.evaluate_semantic_preservation import evaluate
from kg_captioning import ROOT
from kg_captioning.evaluation.fact_inventory import inventory
from kg_captioning.evaluation.semantic_diagnostics import diagnose, normalize
from kg_captioning.evaluation.preservation_metrics import caption_status, metrics


def sample():
    return dict(aggregated_caption="Dogs chase a big cat.",
                selected_facts=dict(entities={"1": {"label": "dogs"}, "2": {"label": "cat"}},
                                    facts=[dict(fact_type="relation", fact_id="r", subject_id=1,
                                                predicate="chase", object_id=2),
                                           dict(fact_type="attribute", fact_id="a", object_id=2,
                                                attributes=["big"])]),
                covered_fact_ids=["r", "a"],
                fact_provenance={"r": {"triple": [1, "chase", 2]}, "a": {"attributes": ["big"]}})


def claim(label, kind="object", *errors):
    return dict(kind=kind, label=label, errors=errors)


class TestInventory(unittest.TestCase):
    def test_extraction_and_provenance(self):
        facts = inventory(sample())
        self.assertCountEqual([f["kind"] for f in facts],
                              ["object", "object", "number", "attribute", "relation"])
        self.assertEqual(facts[0]["sources"]["r"]["triple"], [1, "chase", 2])

    def test_dedup(self):
        row = sample()
        row["selected_facts"]["facts"].append(dict(row["selected_facts"]["facts"][0], fact_id="r2"))
        facts = inventory(row)
        self.assertEqual(len(facts), 5)
        self.assertEqual(set(facts[0]["sources"]), {"r", "r2"})

    def test_k1_gap(self):
        row = sample()
        row["uncovered_fact_ids"] = ["a"]
        self.assertEqual([f["kind"] for f in inventory(row) if not f["covered"]], ["attribute"])

    def test_missing_provenance(self):
        row = sample()
        del row["fact_provenance"]
        result = diagnose(inventory(row), row["aggregated_caption"], "")
        self.assertTrue(all("MISSING_PROVENANCE" in flags for flags in result["facts"].values()))

    def test_empty(self):
        row = sample()
        row["aggregated_caption"] = ""
        self.assertFalse(any(f["covered"] for f in inventory(row)))
        self.assertEqual(diagnose([], "", "")["review_status"], "NEEDS_REVIEW")


class TestDiagnostics(unittest.TestCase):
    def flags(self, text):
        row = sample()
        return diagnose(inventory(row), row["aggregated_caption"], text)["facts"]

    def test_synonym_and_object(self):
        self.assertEqual(normalize("Large!"), normalize("big"))
        flags = self.flags("Dogs chase a large cat.")
        self.assertEqual(flags["object:2:exists"], ["LEXICAL_MATCH"])
        self.assertEqual(flags["attribute:2:big"], ["LEXICAL_MATCH"])

    def test_attribute_gap(self):
        self.assertIn("LEXICAL_GAP", self.flags("Dogs chase a cat.")["attribute:2:big"])

    def test_relation_gap(self):
        self.assertIn("LEXICAL_GAP", self.flags("Dogs and a big cat.")["relation:1:chase:2"])

    def test_reversal(self):
        self.assertIn("POSSIBLE_REVERSAL", self.flags("A big cat chases dogs.")["relation:1:chase:2"])

    def test_number(self):
        self.assertIn("NUMBER_CHANGE", self.flags("A dog chases a cat.")["number:1:plural"])

    def test_entity_ambiguity(self):
        row = sample()
        row["selected_facts"]["entities"]["2"]["label"] = "dog"
        flags = diagnose(inventory(row), "Dogs chase a dog.", "A dog.")["facts"]
        self.assertIn("ENTITY_AMBIGUITY", flags["object:2:exists"])

    def test_addition(self):
        self.assertIn("pond", diagnose([], "A woman.", "A woman by a pond.")["possible_additions"])


class TestMetrics(unittest.TestCase):
    def test_zero(self):
        self.assertIsNone(metrics([])["fact_preservation"]["micro"])
        self.assertIsNone(metrics([[claim("PRESERVED")]])["unsupported"]["macro"])
        self.assertNotEqual(caption_status([]), "PASS")

    def test_aggregation(self):
        result = metrics([[claim("PRESERVED")] * 3, [claim("AMBIGUOUS")]])
        self.assertEqual(result["object_preservation"]["micro"], .75)
        self.assertEqual(result["fact_preservation"]["macro"], .5)
        self.assertEqual(result["caption_preservation"]["micro"], .5)
        self.assertEqual(result["ambiguity"]["numerator"], 1)

    def test_multiple_errors(self):
        group = [claim("UNSUPPORTED", "new", "UNSUPPORTED_INFERENCE", "RELATION_ADDITION"),
                 claim("OMITTED", "attribute", "ATTRIBUTE_OMISSION"),
                 claim("OMITTED", "relation", "RELATION_OMISSION"),
                 claim("CONTRADICTED", "relation", "RELATION_REVERSAL")]
        result = metrics([group])
        self.assertEqual(result["caption_counts"], {"FAIL": 1})
        self.assertEqual(result["unsupported"]["micro"], 1)
        self.assertEqual(result["attribute_preservation"]["micro"], 0)
        self.assertEqual(result["omission"]["denominator"], 3)
        self.assertEqual(sum(result["error_captions"].values()), 5)

    def test_unreviewed(self):
        with self.assertRaises(ValueError):
            metrics([[claim("NEEDS_REVIEW")]])

    def test_frozen_pilot(self):
        pilot = ROOT / "reports/k2/pilot_v1"
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            auto = evaluate(pilot, pilot / "k1.jsonl", out / "auto")
            self.assertNotIn("coding_agent", auto)
            result = evaluate(pilot, pilot / "k1.jsonl", out / "review", pilot / "agent_review.jsonl")
            self.assertNotIn("human_verified", result)
            self.assertEqual(result["automatic"], auto["automatic"])
            self.assertEqual(result["coding_agent"]["caption_preservation"]["denominator"], 20)
            labels = (pilot / "agent_review.jsonl").read_text(encoding="utf8").splitlines()
            first = json.loads(labels[0])
            first["k2_caption"] += " Changed."
            bad = out / "changed.jsonl"
            bad.write_text("\n".join([json.dumps(first), *labels[1:]]), encoding="utf8")
            with self.assertRaises(ValueError):
                evaluate(pilot, pilot / "k1.jsonl", out / "bad", bad)
