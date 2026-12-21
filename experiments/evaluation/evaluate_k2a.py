"""Score K2a against frozen K1 only, before any paired analysis."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from kg_captioning import ROOT
from scripts.run_k2a import OUTPUT as PILOT, inputs, validate
from .audit_semantic_preservation import BASE, AUDIT, metadata
from .compare_k2b import DIMENSIONS, inventory_check, score, table
from .evaluate_semantic_preservation import digest, lines, read

OUTPUT = ROOT / "runs/k2a_semantic_eval_20_v1_1"


def data(pilot):
    base, items = inputs()
    cfg = read(pilot / "config.json")
    if (digest(pilot / "manifest.json") != digest(BASE / "manifest.json")
            or cfg["method"] != "k2a" or cfg["prompt_version"] != "k2a-v1"
            or any(cfg[k] != base[k] for k in ("model_digest", "generation_config", "timeout",
                                               "user_template", "endpoint", "seed"))):
        raise ValueError("Incompatible K2a configuration")
    rows, failed = [], []
    for row, item in zip(lines(pilot / "results.jsonl"), items, strict=True):
        validate(row, item, cfg)
        if row["status"] == "success":
            rows.append(dict(row, k2_caption=row["k2a_caption"]))
        else:
            failed.append(dict(image_id=item[0], status=row["status"], error=row["error"]))
    return rows, failed


def reviews(path):
    records = []
    for r in lines(path):
        scores = r["language"]["K2a"]
        if (r["source"] != "coding_agent" or not r["language"]["note"].strip()
                or len(scores) != len(DIMENSIONS) or not all(type(s) is int and 1 <= s <= 5 for s in scores)):
            raise ValueError("Expected a complete independent agent review")
        records.append(dict(r, k2_caption=r["k2a_caption"]))
    return records


def run(pilot, output, review_path=None):
    if output.exists() and any(p != review_path for p in output.iterdir()):
        raise FileExistsError("Choose an unused evaluation directory")
    audit, refs, counts = inventory_check()
    rows, failed = data(pilot)
    if not rows:
        raise ValueError(f"No completed K2a captions: {failed}")
    labels = reviews(review_path) if review_path else None
    files = [BASE / "k1.jsonl", BASE / "manifest.json", AUDIT / "inventory_review.json",
             pilot / "config.json", pilot / "results.jsonl"]
    meta = metadata([f for f in files if f.is_relative_to(ROOT)], 42)
    meta["evaluation_config"]["blind"] = False
    meta["review_source"] = "coding_agent" if labels else "automatic"
    meta.update(method="K2a", reference_inventory=counts, generation_failures=failed,
                successful=len(rows), pilot_sha256=digest(pilot / "results.jsonl"))
    if labels is not None:
        meta["review_sha256"] = digest(review_path)
    with TemporaryDirectory() as directory:
        work = Path(directory)
        dest = work / "score"
        result = score(work / "input", rows, labels, audit, dest)
        if any(r["facts"] != refs[r["image_id"]] for r in lines(dest / "fact_inventory.jsonl")):
            raise ValueError("Inventory changed")
        output.mkdir(parents=True, exist_ok=True)
        result.pop("inputs")  # Replace temporary adapter paths with the real inputs.
        result.update(meta)
        for p in dest.iterdir():
            if p.name != "metrics.json":
                text = p.read_text(encoding="utf8").replace("k2_caption", "k2a_caption")
                text = text.replace("| K2 |", "| K2a |").replace("# K1 fidelity", "# K2a · K1 fidelity")
                (output / p.name).write_text(text, encoding="utf8")
    if labels:
        if review_path != output / "agent_review.jsonl":
            (output / "agent_review.jsonl").write_bytes(review_path.read_bytes())
        table(output / "language_review.csv", [dict(image_id=r["image_id"], source=r["source"],
              **dict(zip(DIMENSIONS, r["language"]["K2a"])), note=r["language"]["note"]) for r in labels])
    (output / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, default=PILOT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--review", type=Path)
    args = parser.parse_args()
    report = run(args.pilot.resolve(), args.output.resolve(), args.review.resolve() if args.review else None)
    print(report["successful"], report["reference_inventory"], report["review_source"])
