import csv
import tempfile
import unittest
from pathlib import Path

from experiments.evaluation.audit_semantic_preservation import (
    BASE, blind_review, compare_reviews, digest, lines, run)
from kg_captioning.evaluation.audit_v1_1 import audited_inventory, audited_metrics, number_evidence


def scene(label):
    return dict(aggregated_caption=f"A {label} is near a tree.", covered_fact_ids=["r"],
                selected_facts=dict(entities={"1": dict(label=label), "2": dict(label="tree")},
                                    facts=[dict(fact_type="relation", fact_id="r", subject_id=1,
                                                predicate="near", object_id=2)]),
                fact_provenance={"r": dict(triple=[1, "near", 2])})


def claim(key, label, kind="object", source="coding_agent"):
    return dict(fact_id=key, label=label, errors=[], kind=kind, source=source)


class InventoryAudit(unittest.TestCase):
    def test_compounds_and_endpoints(self):
        for label in ("traffic light", "fire hydrant", "hot dog", "tennis racket"):
            facts = audited_inventory(scene(label))
            self.assertEqual(len(facts), 3)
            self.assertEqual(facts[0]["subject"], label)
            self.assertIn("RELATION_ENDPOINT", facts[1]["evidence_types"])

    def test_embedded_and_duplicate(self):
        row = scene("sleeping cat")
        modifier = dict(subject_id=1, noun="cat", attribute="sleeping", phrase="sleeping cat")
        facts = audited_inventory(row, [modifier, modifier])
        self.assertEqual(facts[0]["subject"], "cat")
        self.assertEqual(facts[-1]["group"], "B")
        self.assertEqual(facts[-1]["sources"], {})
        self.assertEqual(len(facts), 4)
        row["selected_facts"]["facts"].append(dict(
            fact_type="attribute", fact_id="a", object_id=1, attributes=["sleeping", "sleeping"]))
        row["covered_fact_ids"].append("a")
        facts = audited_inventory(row, [modifier])
        self.assertEqual(len(facts), 4)
        self.assertEqual(facts[-1]["group"], "A")
        self.assertIn("EMBEDDED_LABEL", facts[-1]["evidence_types"])

    def test_caption_only_and_exclusion(self):
        row = scene("cat")
        row["aggregated_caption"] = "A tall cat."
        facts = audited_inventory(row, [dict(subject_id=1, noun="cat", attribute="tall",
                                              phrase="tall cat")], ["relation:1:near:2", "object:2:exists"])
        self.assertEqual(facts[-1]["evidence_types"], ["CAPTION_EXPLICIT"])
        self.assertEqual([f["group"] for f in facts].count("C"), 2)

    def test_number_evidence(self):
        for noun in ("children", "people", "geese", "mice", "men", "women"):
            self.assertTrue(number_evidence(noun, noun + " play."))
        for noun in ("news", "grass", "cheese", "hay", "water", "jeans", "bus", "physics"):
            self.assertFalse(number_evidence(noun, noun + " is here."))
        self.assertTrue(number_evidence("sheep", "Sheep are walking."))
        self.assertFalse(number_evidence("sheep", "A sheep is walking."))

    def test_same_name_not_identity(self):
        facts = audited_inventory(scene("tree"))
        self.assertEqual(len({f["subject_id"] for f in facts if f["kind"] == "object"}), 2)
        self.assertNotEqual(facts[0]["subject_id"], facts[0]["object_id"])

    def test_incompatible_labels(self):
        old = next(lines(BASE / "agent_review.jsonl"))
        row = next(r for r in lines(BASE / "k1.jsonl") if r["image_id"] == old["image_id"])
        with self.assertRaises(ValueError):
            compare_reviews(row, old, dict(old, facts={}), {})
        with self.assertRaises(ValueError):
            compare_reviews(row, old, dict(old, k2_caption="Changed"), {})


class MetricAudit(unittest.TestCase):
    def test_rates_and_coverage(self):
        groups = [[claim("a", "PRESERVED"), claim("b", "PRESERVED"), claim("c", "AMBIGUOUS")],
                  [claim("d", "OMITTED"), claim("n", "UNSUPPORTED", "new"),
                   claim("m", "UNSUPPORTED", "new")], [claim("e", "PRESERVED")]]
        m = audited_metrics(groups)
        self.assertEqual(m["known_fact_preservation"]["micro"], 3 / 4)
        self.assertEqual(m["known_fact_preservation"]["macro"], 2 / 3)
        self.assertEqual(m["fact_preservation"]["micro"], 3 / 5)
        for key in ("unsupported_claim_caption", "confirmed_failure", "ambiguous_caption"):
            self.assertEqual(m[key]["micro"], 1 / 3)
        self.assertEqual(m["unsupported"]["denominator"], 2)
        self.assertEqual(m["coding_agent_review_coverage"]["numerator"], 5)
        self.assertEqual(m["human_verified_review_coverage"]["numerator"], 0)
        self.assertEqual(m["human_verified_review_coverage"]["denominator"], 5)

    def test_unknown_and_duplicates(self):
        row = claim("x", "AMBIGUOUS")
        self.assertIsNone(audited_metrics([[row]])["known_fact_preservation"]["micro"])
        self.assertIsNone(audited_metrics([])["confirmed_failure"]["macro"])
        with self.assertRaises(ValueError):
            audited_metrics([[row, row]])

    def test_reproducible_blinding(self):
        items = [dict(image_id=1, k1_caption="A tree.", facts=audited_inventory(scene("tree")))]
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            methods = {"name_A": {1: "First."}, "name_B": {1: "Second."}}
            blind_review(out, items, methods, 42)
            before = (out / "human_review.csv").read_bytes()
            blind_review(out, items, methods, 42)
            self.assertEqual(before, (out / "human_review.csv").read_bytes())
            self.assertNotIn(b"name_", before)
            self.assertIn(b"name_", (out / "private_mapping.csv").read_bytes())

    def test_frozen_pilot(self):
        files = list(BASE.glob("*.*"))
        before = [digest(p) for p in files]
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp) / "audit"
            result = run(out)
            self.assertEqual(result["evaluation_version"], "1.1")
            self.assertEqual(result["inventory_version"], "1.1")
            self.assertTrue(result["input_checksums"])
            self.assertEqual(result["inventory_groups"], {"A": 209, "B": 11, "C": 0})
            m = result["coding_agent"]
            self.assertEqual(sum(m[k]["numerator"] for k in
                                 ("fact_preservation", "omission", "contradiction", "ambiguity")), 220)
            self.assertEqual(m["fact_preservation"]["numerator"], 198)
            self.assertEqual(len(list(lines(out / "inventory_changes.jsonl"))), 5)
            with (out / "human_review.csv").open(encoding="utf-8-sig") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 220)
            self.assertTrue(all(not r[k] for r in rows for k in
                                ("preserved", "omitted", "contradicted", "ambiguous",
                                 "unsupported_additions", "grammar", "fluency", "notes")))
        self.assertEqual(before, [digest(p) for p in files])
