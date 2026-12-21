"""Matched comparison of frozen K2, independent K2a review and frozen K2b."""
import argparse
from difflib import unified_diff
import json
from pathlib import Path
import re
from statistics import mean
from tempfile import TemporaryDirectory

from kg_captioning import ROOT
from kg_captioning.refinement import k2a_refiner
from . import evaluate_k2a as a
from .audit_semantic_preservation import BASE, AUDIT, blind_review, metadata
from .compare_k2b import (DIMENSIONS, STATES, inventory_check, pairs, read_csv, runtime,
                          score, table, transition)
from .evaluate_semantic_preservation import digest, lines, read

B = ROOT / "reports/k2b/pilot_v1"
OUTPUT = ROOT / "runs/k2_ablation_pilot_20"
ARMS = ("K2", "K2a", "K2b")
CONTRASTS = (("K2", "K2a"), ("K2a", "K2b"), ("K2", "K2b"))
EDITS = ("unchanged", "article_only", "other")
RATES = ("object_preservation", "attribute_preservation", "relation_preservation",
         "number_preservation", "fact_preservation", "caption_preservation",
         "unsupported_claim_caption", "confirmed_failure", "ambiguous_caption",
         "entity_merging", "omission", "contradiction", "ambiguity", "unsupported")


def edit_type(caption, candidate):
    if caption == candidate:
        return "unchanged"
    # Same article removal rule as the frozen K2b report.
    if re.sub(r"\b(?:an?|the)\s+", "", caption, flags=re.I) == re.sub(
            r"\b(?:an?|the)\s+", "", candidate, flags=re.I):
        return "article_only"
    return "other"


def check(pilot, directory):
    for key, expected in read(B / "sha256.json").items():
        if digest(ROOT / key) != expected:
            raise ValueError("Frozen checksum mismatch: " + key)
    configs = {"K2": read(BASE.parent / "pilot_v1_config_portable.json"),
               "K2a": read(pilot / "config.json"), "K2b": read(B / "config.json")}
    for arm in ARMS:
        if any(configs[arm][k] != configs["K2"][k] for k in
               ("generation_config", "timeout", "seed", "model_digest", "endpoint", "ollama_version")):
            raise ValueError("Incompatible treatment settings")
    if any(configs[m]["parallel_requests"] != 1 for m in ("K2a", "K2b")):
        raise ValueError("Only serial pilot requests are comparable")
    if (configs["K2a"]["k1_sha256"] != digest(BASE / "k1.jsonl")
            or configs["K2a"]["manifest_sha256"] != digest(BASE / "manifest.json")):
        raise ValueError("Changed K2a source or manifest")
    if (configs["K2a"]["extension"] != k2a_refiner.EXTENSION or
            configs["K2a"]["system"] != k2a_refiner.SYSTEM or
            configs["K2a"]["user_template"] != configs["K2"]["user_template"]):
        raise ValueError("Unexpected instruction-only prompt")
    result = read(directory / "metrics.json")
    if (result["method"] != "K2a" or result["review_source"] != "coding_agent" or result["evaluation_version"] != "1.1"
            or result["pilot_sha256"] != digest(pilot / "results.jsonl")
            or result["review_sha256"] != digest(directory / "agent_review.jsonl")):
        raise ValueError("K2a must be scored independently first")
    return configs


def prompt_diff(configs):
    def text(arm):
        c = configs[arm]
        return "[system]\n" + c["system"] + "\n\n[user]\n" + c["user_template"]

    blocks = ["# K2 · K2a · K2b", "", "| Method | Version | User template |", "|---|---|---|"]
    for m in ARMS:
        c = configs[m]
        user = c["user_template"].replace("\n", "\\n")
        blocks.append(f"| {m} | {c['prompt_version']} | `{user}` |")
    for m in ARMS:
        blocks.extend(["", "## " + m, "", "~~~text", text(m), "~~~"])
    for left, right in CONTRASTS:
        diff = unified_diff(text(left).splitlines(), text(right).splitlines(), left, right, lineterm="")
        blocks.extend(["", f"## {left} → {right}", "", "~~~diff", *diff, "~~~"])
    return "\n".join(blocks) + "\n"


def metric_table(scores, language, perf, edits):
    rows = []

    def add(key, unit, values):
        delta = {}
        for left, right in CONTRASTS:
            x, y = values[left], values[right]
            delta[right + "-" + left] = y - x if x is not None and y is not None else None
        rows.append(dict(metric=key, unit=unit, **values, **delta))

    for key in RATES:
        values = {m: scores[m][key]["micro"] for m in ARMS}
        add(key, "%", {m: v * 100 if v is not None else None for m, v in values.items()})
    for key in EDITS:
        add(key, "%", {m: 100 * edits[m][key]["total"] / perf[m]["total"] for m in ARMS})
    for key in DIMENSIONS:
        add(key, "/5", {m: language[m][key] for m in ARMS})
    for key in ("mean_ms", "median_ms", "p95_ms", "wall_seconds", "tokens_per_second",
                "prompt_eval_count", "prompt_eval_cached_count", "eval_count", "mean_words"):
        unit = "ms" if key.endswith("_ms") else ("tokens" if key.endswith("_count") else "")
        add(key, unit, {m: perf[m][key] for m in ARMS})
    return rows


def paired_tables(rows):
    matrices, changes = {}, []
    for left, right in CONTRASTS:
        key = right + "-" + left
        pairs = [(r[left + "_status"], r[right + "_status"]) for r in rows]
        matrices[key] = transition(pairs)
        for (x, y), r in zip(pairs, rows, strict=True):
            changes.append(dict(contrast=key, image_id=r["image_id"], before=x, after=y,
                                same_caption=r[left] == r[right]))
    return matrices, changes


def edit_summary(rows):
    counts = {}
    for m in ARMS:
        counts[m] = {}
        for kind in EDITS:
            group = [r for r in rows if r[m + "_edit"] == kind]
            counts[m][kind] = dict(total=len(group), ids=[r["image_id"] for r in group],
                                   passed=sum(r[m + "_status"] == "PASS" for r in group))
    return counts


def compare(pilot, directory, output):
    configs = check(pilot, directory)
    audit, refs, counts = inventory_check()
    new, failed = a.data(pilot)
    frozen, failures = pairs(B)
    ids = [r["image_id"] for r in new]
    if failures or not ids:
        raise ValueError("Frozen pair missing or no K2a results")
    records = {"K2": [x for x, _ in frozen if x["image_id"] in ids], "K2a": new,
               "K2b": [dict(y, k2_caption=y["k2b_caption"]) for _, y in frozen if y["image_id"] in ids]}
    labels = {"K2": [r for r in lines(AUDIT / "agent_review.jsonl") if r["image_id"] in ids],
              "K2a": a.reviews(directory / "agent_review.jsonl"),
              "K2b": [dict(r, k2_caption=r["k2b_caption"]) for r in lines(B / "agent_review.jsonl")
                      if r["image_id"] in ids]}
    scores, status, perf, captions = {}, {}, {}, {}
    with TemporaryDirectory() as t:
        for m in ARMS:
            dest = Path(t) / m
            scores[m] = score(Path(t) / (m + "_input"), records[m], labels[m], audit, dest)["coding_agent"]
            inv = list(lines(dest / "fact_inventory.jsonl"))
            if ([r["image_id"] for r in inv] != ids or
                    any(r["facts"] != refs[r["image_id"]] for r in inv)):
                raise ValueError("Unpaired reference facts")
            status[m] = {int(r["image_id"]): r["status"] for r in read_csv(dest / "caption_review.csv")}
            perf[m] = dict(runtime(records[m]), total=len(ids))
            captions[m] = {r["image_id"]: r["k2_caption"] for r in records[m]}
    if scores["K2a"] != read(directory / "metrics.json")["coding_agent"]:
        raise ValueError("Independent K2a scores changed")
    stored = read(B / "metrics.json")
    if not failed and (scores["K2"] != stored["baseline"] or scores["K2b"] != stored["coding_agent"]):
        raise ValueError("Frozen scores changed")
    rows, ratings = [], []
    for i, item in enumerate(inv):
        key = item["image_id"]
        row = dict(image_id=key, K1=item["k1_caption"])
        for m in ARMS:
            row[m] = captions[m][key]
            row[m + "_status"] = status[m][key]
            row[m + "_edit"] = edit_type(row["K1"], row[m])
        rows.append(row)
        for m in ("K1", *ARMS):
            language = labels["K2a" if m == "K2a" else "K2b"][i]["language"]
            ratings.append(dict(image_id=key, method=m, source="coding_agent",
                                **dict(zip(DIMENSIONS, language[m], strict=True))))
    means = {m: {k: mean(r[k] for r in ratings if r["method"] == m)
                 for k in DIMENSIONS} for m in ("K1", *ARMS)}
    matrices, changes = paired_tables(rows)
    edits = edit_summary(rows)
    metrics = metric_table(scores, means, perf, edits)
    files = [BASE / "k1.jsonl", BASE / "results.jsonl", BASE / "manifest.json",
             AUDIT / "agent_review.jsonl", AUDIT / "inventory_review.json", B / "sha256.json",
             B / "agent_review.jsonl", B / "results.jsonl", B / "metrics.json",
             BASE.parent / "pilot_v1_config_portable.json", B / "config.json",
             directory / "agent_review.jsonl", directory / "metrics.json",
             pilot / "config.json", pilot / "results.jsonl"]
    result = metadata([p for p in files if p.is_relative_to(ROOT)], 42)
    for p in files:
        if not p.is_relative_to(ROOT):
            result["input_checksums"]["external/" + p.name] = digest(p)
    result["evaluation_config"].update(blind=False, blind_human_template=True)
    result.update(full_inventory=counts, paired_ids=ids, generation_failures=failed, coding_agent=scores,
                  language=means, runtime=perf, transitions=matrices, edits=edits)
    output.mkdir(parents=True, exist_ok=False)
    table(output / "comparison.csv", rows)
    table(output / "metrics.csv", metrics)
    table(output / "paired_transitions.csv", changes)
    table(output / "language_review.csv", ratings)
    (output / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf8")
    (output / "prompt_diff.md").write_text(prompt_diff(configs), encoding="utf8")
    blind_review(output, inv, captions, 42)
    blind = read_csv(output / "human_review.csv")
    for r in blind:
        r.update(coherence="", non_redundancy="", naturalness="")
    table(output / "human_review.csv", blind)
    write_report(output, rows, metrics, matrices, edits)
    return result


def write_report(output, rows, metrics, matrices, edits):
    report = ["# K2 · K2a · K2b", "", f"Evaluation 1.1 trên {len(rows)}/20 bộ câu cùng ID.",
              "Nhãn và điểm do coding agent cung cấp. Chưa có đánh giá của con người.",
              "Với tỷ lệ, chênh lệch tính bằng điểm phần trăm. Với điểm ngôn ngữ, 5 là tốt nhất.",
              "Non-redundancy càng cao, câu càng ít lặp. Xem [prompt](prompt_diff.md).", "",
              "| Chỉ số | K2 | K2a | K2b | K2a − K2 | K2b − K2a | K2b − K2 |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for r in metrics:
        values = ["NA" if v is None else f"{v:.2f}" for v in list(r.values())[2:]]
        report.append(f"| {r['metric']} {r['unit']} | " + " | ".join(values) + " |")
    for pair, matrix in matrices.items():
        report.extend(["", "## " + pair, "", "| Trước ↓ / sau → | PASS | FAIL | AMBIGUOUS |",
                       "|---|---:|---:|---:|"])
        for status in STATES:
            report.append(f"| {status} | " + " | ".join(str(matrix[status][k]) for k in STATES) + " |")
    report.extend(["", "## PASS theo kiểu sửa K1", "", "| Nhóm | K2 | K2a | K2b |", "|---|---:|---:|---:|"])
    for k in EDITS:
        report.append(f"| {k} | " + " | ".join(f"{edits[m][k]['passed']}/{edits[m][k]['total']}"
                                               if edits[m][k]["total"] else "NA" for m in ARMS) + " |")
    report.extend(["", "## Đối chiếu nguyên văn", "", "| ID | K1 | K2 | K2a | K2b | Trạng thái theo thứ tự |",
                   "|---|---|---|---|---|---|"])
    for r in rows:
        cells = [r[m].replace("|", "&#124;") for m in ("K1", *ARMS)]
        cells.append(" → ".join(r[m + "_status"] for m in ARMS))
        report.append(f"| {r['image_id']} | " + " | ".join(cells) + " |")
    (output / "report.md").write_text("\n".join(report) + "\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, default=a.PILOT)
    parser.add_argument("--evaluation", type=Path, default=a.OUTPUT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    result = compare(args.pilot.resolve(), args.evaluation.resolve(), args.output.resolve())
    print(result["transitions"])
