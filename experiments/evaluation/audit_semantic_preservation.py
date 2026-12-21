"""Offline, versioned audit of the frozen caption pilot."""
import argparse
import json
import random
import subprocess
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from kg_captioning import ROOT
from kg_captioning.evaluation.fact_inventory import inventory
from kg_captioning.evaluation.preservation_metrics import ratio
from kg_captioning.evaluation.audit_v1_1 import audited_inventory, audited_metrics
from .evaluate_semantic_preservation import digest, evaluate, lines, read, write_csv, write_lines

BASE = ROOT / "reports/k2/pilot_v1"
AUDIT = BASE.parent / "evaluation_v1_1"
OUTPUT = ROOT / "runs/k2_semantic_eval_20_v1_1"


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def metadata(inputs, seed):
    status = git("status", "--porcelain", "-uall")
    code = [p for d in ("src/kg_captioning/evaluation", "experiments/evaluation")
            for p in sorted((ROOT / d).glob("*.py"))]
    return dict(evaluation_version="1.1", inventory_version="1.1",
                input_checksums={p.relative_to(ROOT).as_posix(): digest(p) for p in inputs},
                review_source="coding_agent", evaluation_config=dict(
                    seed=seed, ambiguous_in_denominator=True, review_unit="K1 reference fact",
                    unsupported_denominator="all reviewed new claims", blind=True),
                timestamp=datetime.now(timezone.utc).isoformat(), git_commit=git("rev-parse", "HEAD"),
                working_tree_status="dirty" if status else "clean",
                source_sha256={p.relative_to(ROOT).as_posix(): digest(p) for p in code})


def blind_review(output, inventories, methods, seed):
    """Shuffle candidate blocks, keeping each candidate's facts together."""
    tasks = [(item, method, candidates[item["image_id"]])
             for item in inventories for method, candidates in methods.items()]
    random.Random(seed).shuffle(tasks)
    mapping, rows = [], []
    for i, (item, method, candidate) in enumerate(tasks, 1):
        code = f"C{i:04d}"
        mapping.append(dict(code=code, image_id=item["image_id"], method=method))
        for fact in item["facts"]:
            if not fact["covered"]:
                continue
            rows.append(dict(code=code, k1=item["k1_caption"], candidate=candidate,
                             fact_id=fact["fact_id"], subject=fact["subject"],
                             predicate=fact["predicate"], object=fact["object"],
                             preserved="", omitted="", contradicted="", ambiguous="",
                             unsupported_additions="", grammar="", fluency="", notes=""))
    write_csv(output / "human_review.csv", rows, list(rows[0]))
    write_csv(output / "private_mapping.csv", mapping, list(mapping[0]))


def compare_reviews(row, old, new, patch):
    for key in ("image_id", "k1_caption", "k2_caption"):
        if old[key] != new[key] or row["image_id"] != new["image_id"]:
            raise ValueError("Review pair changed")
    before = {f["fact_id"]: f for f in inventory(row)}
    after = {f["fact_id"]: f for f in audited_inventory(row, **patch)}
    if set(before) != set(old["facts"]) or set(after) != set(new["facts"]):
        raise ValueError("Each inventory requires its own complete review")
    changes = []
    for key in sorted(before.keys() | after.keys()):
        a, b = before.get(key), after.get(key)
        if not a:
            action = "added"
        elif not b:
            action = "removed"
        elif any(a[k] != b[k] for k in ("subject", "object", "predicate", "covered")):
            action = "adjusted"
        elif old["facts"][key] != new["facts"][key]:
            action = "reclassified"
        else:
            continue
        changes.append(dict(image_id=row["image_id"], action=action, fact_id=key,
                            before=a, after=b, old_label=old["facts"].get(key),
                            reviewed_label=new["facts"].get(key), evidence=new["evidence"]))
    return changes


def run(output, seed=42):
    k1 = BASE / "k1.jsonl"
    review = AUDIT / "agent_review.jsonl"
    patch_path = AUDIT / "inventory_review.json"
    old_path = BASE / "agent_review.jsonl"
    inputs = [k1, old_path, BASE / "manifest.json", BASE / "results.jsonl",
              BASE.parent / "pilot_v1_sha256_portable.json", BASE.parent / "pilot_v1_config_portable.json", review, patch_path]
    hashes = read(BASE.parent / "pilot_v1_sha256_portable.json")
    for file in (k1, BASE / "manifest.json", BASE / "results.jsonl"):
        original = "reports/k2/pilot_v1/" if file == k1 else "runs/k2_pilot_20/"
        if digest(file) != hashes[original + file.name]:
            raise ValueError(f"Frozen input changed: {file.name}")
    config = read(BASE.parent / "pilot_v1_config_portable.json")
    if any(r[k] != config[k] for r in lines(BASE / "results.jsonl")
           for k in ("generation_config", "prompt_version", "model_digest")):
        raise ValueError("Pilot configuration mismatch")
    audit = read(patch_path)
    bases = {r["image_id"]: r for r in lines(k1)}
    changes = []
    for old, new in zip(lines(old_path), lines(review), strict=True):
        key = new["image_id"]
        changes.extend(compare_reviews(bases[key], old, new, audit.get(str(key), {})))
    provenance = metadata(inputs, seed)
    summary = evaluate(BASE, k1, output, review, audit=audit)
    items = list(lines(output / "fact_inventory.jsonl"))
    counts = Counter(f["group"] for item in items for f in item["facts"])
    by_group = {}
    reviewed = {r["image_id"]: r["facts"] for r in lines(review)}
    for key in "AB":
        labels = [[reviewed[item["image_id"]][f["fact_id"]].split()[0]
                   for f in item["facts"] if f["group"] == key] for item in items]
        by_group[key] = ratio((group.count("PRESERVED"), len(group)) for group in labels)
    summary["group_preservation"] = by_group
    summary.update(provenance, inventory_groups={k: counts[k] for k in "ABC"})
    write_lines(output / "inventory_changes.jsonl", changes)
    old_groups = []
    for review_row in lines(old_path):
        old_group = []
        for fact in inventory(bases[review_row["image_id"]]):
            label, *errors = review_row["facts"][fact["fact_id"]].split()
            if label != "K1_UNCOVERED":
                old_group.append(dict(fact, label=label, errors=errors, source=review_row["source"]))
        for n, addition in enumerate(review_row["additions"]):
            old_group.append(dict(addition, kind="new", fact_id=f"new:{n}"))
        old_groups.append(old_group)
    previous = audited_metrics(old_groups)
    comparison = []
    for key, value in summary["coding_agent"].items():
        if "micro" in value:
            comparison.append(dict(metric=key, **{f"{v}_{field}": data[field]
                              for v, data in (("v1", previous[key]), ("v1_1", value))
                              for field in ("numerator", "denominator", "micro", "macro")}))
    write_csv(output / "comparison_v1.csv", comparison, list(comparison[0]))
    blind_review(output, items, {"K2 v1": {x["image_id"]: x["k2_caption"] for x in items}}, seed)
    (output / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    with (output / "report.md").open("a", encoding="utf8") as report:
        print("\n## Evaluation 1.1 · coding agent\n", file=report)
        print("A, B, C", summary["inventory_groups"], file=report)
        print("\nUnsupported uses reviewed new claims only. Entity merging counts textual "
              "merges, not verified physical identity errors. No human labels.\n", file=report)
        for change in changes:
            print("-", change["image_id"], change["action"], change["fact_id"], change["evidence"],
                  file=report)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run(args.output, args.seed)
