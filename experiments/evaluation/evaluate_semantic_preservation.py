"""Offline evaluation of frozen caption pairs, optionally with a complete review."""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

from kg_captioning import ROOT
from kg_captioning.evaluation.audit_v1_1 import audited_inventory, audited_metrics
from kg_captioning.evaluation.fact_inventory import inventory
from kg_captioning.evaluation.semantic_diagnostics import diagnose
from kg_captioning.evaluation.preservation_metrics import ERRORS, caption_status, metrics

PILOT = ROOT / "runs/k2_pilot_20"
K1 = ROOT / "data/processed/k1/selection_ablation/S5/k1_captions.jsonl"


def read(path):
    return json.loads(path.read_bytes())


def lines(path):
    with path.open(encoding="utf8") as stream:
        for line in stream:
            yield json.loads(line)


def write_lines(path, rows):
    with path.open("w", encoding="utf8") as stream:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False), file=stream)


def write_csv(path, rows, fields):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def review_pair(pair, facts, diagnostic, review):
    source = review["source"] if review else "automatic"
    if review:
        if any(review[k] != v for k, v in pair.items()):
            raise ValueError("Review and caption pair differ")
        if not review["evidence"].strip() or set(review["facts"]) != {f["fact_id"] for f in facts}:
            raise ValueError("Incomplete fact review")
    claims = []
    for f in facts:
        key = f["fact_id"]
        default = "NEEDS_REVIEW" if f["covered"] else "K1_UNCOVERED"
        label, *errors = review["facts"][key].split() if review else [default]
        if not f["covered"] and label != "K1_UNCOVERED":
            raise ValueError("Uncovered K1 fact cannot be scored")
        claims.append(dict(f, label=label, errors=errors, diagnostic=diagnostic["facts"][key]))
    if review:
        seen = set()
        for new in review["additions"]:
            claim = new["claim"].strip().casefold()
            if not claim or claim in seen or new["label"] == "K1_UNCOVERED":
                raise ValueError("Invalid or duplicate new claim")
            seen.add(claim)
            claims.append(dict(fact_id=f"new:{len(seen)}", kind="new", predicate=new["claim"],
                               label=new["label"], errors=new["errors"], diagnostic=["REVIEW_ONLY"]))
    for c in claims:
        if set(c["errors"]) - set(ERRORS):
            raise ValueError("Unknown taxonomy code")
        c.update(pair, source=source, evidence=review["evidence"] if review else "")
    return claims


def evaluate(pilot, k1, output, review_path=None, *, audit=None):
    ids = read(pilot / "manifest.json")["vg_image_ids"]
    pairs = list(lines(pilot / "results.jsonl"))
    if not ids or len(set(ids)) != len(ids) or [p["image_id"] for p in pairs] != ids:
        raise ValueError("Manifest mismatch")
    selected = [r for r in lines(k1) if r["image_id"] in ids]
    original = {r["image_id"]: r for r in selected}
    if len(selected) != len(ids) or set(original) != set(ids):
        raise ValueError("Missing or duplicate K1 record")
    reviews = list(lines(review_path)) if review_path else []
    if review_path and ([r["image_id"] for r in reviews] != ids or
                        len({r["source"] for r in reviews}) != 1 or
                        reviews[0]["source"] not in {"coding_agent", "human_verified"}):
        raise ValueError("Require one complete, consistently sourced review in manifest order")
    source = reviews[0]["source"] if reviews else "automatic"
    inventories, diagnostics, claims, captions, groups = [], [], [], [], []
    for i, row in enumerate(pairs):
        pair = {k: row[k] for k in ("image_id", "k1_caption", "k2_caption")}
        base = original[row["image_id"]]
        if (row["status"] != "success" or not row["k2_caption"].strip()
                or base["aggregated_caption"] != row["k1_caption"]):
            raise ValueError("Invalid pair or changed K1")
        if audit is None:
            facts = inventory(base)
        else:
            patch = audit.get(str(row["image_id"]), {})
            facts = audited_inventory(base, patch.get("modifiers", []), patch.get("excluded", []))
        diag = diagnose(facts, row["k1_caption"], row["k2_caption"])
        inventories.append(dict(pair, facts=facts))
        diagnostics.append(dict(pair, **diag))
        review = reviews[i] if reviews else None
        current = review_pair(pair, facts, diag, review)
        claims.extend(current)
        group = [c for c in current if c["label"] != "K1_UNCOVERED"]
        groups.append(group)
        captions.append(dict(pair, source=source,
                             status=caption_status(group) if review else "NEEDS_REVIEW",
                             errors=" ".join(sorted({e for c in group for e in c["errors"]})),
                             evidence=review["evidence"] if review else "",
                             ambiguous=sum(c["label"] == "AMBIGUOUS" for c in group),
                             additions=" ".join(diag["possible_additions"])))

    cues = Counter(flag for d in diagnostics for flags in d["facts"].values() for flag in flags)
    summary = dict(automatic=dict(flags=dict(cues), captions_with_novel_terms=sum(
        bool(d["possible_additions"]) for d in diagnostics)),
        k1_uncovered=sum(c["label"] == "K1_UNCOVERED" for c in claims),
        inputs={p.name: digest(p) for p in [pilot / "manifest.json", pilot / "results.jsonl", k1]})
    if review_path:
        summary[source] = metrics(groups) if audit is None else audited_metrics(groups)
        summary["inputs"][review_path.name] = digest(review_path)
    output.mkdir(parents=True, exist_ok=False)
    write_lines(output / "fact_inventory.jsonl", inventories)
    write_lines(output / "diagnostics.jsonl", diagnostics)
    write_csv(output / "caption_review.csv", captions, list(captions[0]))
    fields = ("image_id k1_caption k2_caption fact_id kind subject_id subject predicate object_id "
              "object sources covered diagnostic label errors source evidence").split()
    if audit is not None:
        fields.extend(["group", "evidence_types", "text_evidence", "original_subject", "original_object"])
    for c in claims:
        for key in ("sources", "diagnostic", "errors"):
            c[key] = json.dumps(c.get(key), ensure_ascii=False)
    write_csv(output / "fact_review.csv", claims, fields)
    write_csv(output / "error_analysis.csv", [c for c in claims if c["errors"] != "[]"], fields)
    (output / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    report = [f"# K1 fidelity · {source}", "", "Đối chiếu với K1. Không chấm ảnh, COCO hay văn phong.",
              "Cờ tự động chỉ dùng để rà soát. Xem fact_review.csv và metrics.json.", ""]
    if reviews:
        report.extend(["| Chỉ số | Tử / mẫu | Micro | Macro |", "|---|---|---|---|"])
        for name, value in summary[source].items():
            if "micro" in value:
                scores = [f"{value[k]:.2%}" if value[k] is not None else "NA" for k in ("micro", "macro")]
                report.append(f"| {name} | {value['numerator']}/{value['denominator']} | "
                              f"{scores[0]} | {scores[1]} |")
    report.extend(["", "| ID | K1 | K2 | Review | Evidence |", "|---|---|---|---|---|"])
    for c in captions:
        report.append("| " + " | ".join(str(c[k]).replace("|", "&#124;") for k in
                      ("image_id", "k1_caption", "k2_caption", "status", "evidence")) + " |")
    (output / "report.md").write_text("\n".join(report) + "\n", encoding="utf8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, default=PILOT)
    parser.add_argument("--k1", type=Path, default=K1)
    parser.add_argument("--review", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "runs/k2_semantic_eval_20")
    args = parser.parse_args()
    evaluate(args.pilot, args.k1, args.output, args.review)
