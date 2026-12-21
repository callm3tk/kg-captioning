"""Paired K2/K2b study. All access to review files occurs offline."""
import argparse
import csv
import json
from collections import Counter
from datetime import datetime, timezone
import re
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

from kg_captioning import ROOT
from kg_captioning.evaluation.audit_v1_1 import audited_inventory
from scripts.run_k2 import summarize
from .audit_semantic_preservation import BASE, AUDIT, blind_review, metadata
from .evaluate_semantic_preservation import digest, evaluate, lines, read, write_csv, write_lines

PILOT = ROOT / "runs/k2b_pilot_20"
OUTPUT = ROOT / "runs/k2b_semantic_eval_20_v1_1"
STATES = ("PASS", "FAIL", "AMBIGUOUS")
DIMENSIONS = ("grammar", "fluency", "coherence", "non_redundancy", "naturalness")
METHODS = ("K1", "K2", "K2b")


def inventory_check():
    hashes = read(BASE.parent / "pilot_v1_sha256_portable.json")
    for path, key in (("manifest.json", "runs/k2_pilot_20/manifest.json"),
                      ("results.jsonl", "runs/k2_pilot_20/results.jsonl"),
                      ("k1.jsonl", "reports/k2/pilot_v1/k1.jsonl")):
        if digest(BASE / path) != hashes[key]:
            raise ValueError("Frozen input changed: " + path)
    audit = read(AUDIT / "inventory_review.json")
    refs = {r["image_id"]: audited_inventory(r, **audit.get(str(r["image_id"]), {}))
            for r in lines(BASE / "k1.jsonl")}
    totals = Counter(f["kind"] for facts in refs.values() for f in facts if f["covered"])
    if totals != dict(object=94, attribute=63, relation=54, number=9):
        raise ValueError(f"Evaluation 1.1 inventory mismatch: {totals}")
    return audit, refs, totals


def pairs(pilot):
    manifest = read(BASE / "manifest.json")
    config = read(BASE.parent / "pilot_v1_config_portable.json")
    baseline = list(lines(BASE / "results.jsonl"))
    candidates = list(lines(pilot / "results.jsonl"))
    ids = manifest["vg_image_ids"]
    if (read(pilot / "manifest.json") != manifest or len(set(ids)) != len(ids)
            or [r["image_id"] for r in baseline] != ids
            or [r["image_id"] for r in candidates] != ids):
        raise ValueError("Incomplete or mismatched pilot")
    paired, failed = [], []
    for a, b in zip(baseline, candidates, strict=True):
        if (a["k1_caption"] != b["k1_caption"] or b["prompt_version"] != "k2b-v1"
                or any(r[k] != config[k] for r in (a, b) for k in ("model_digest", "generation_config"))):
            raise ValueError("Changed treatment or K1 caption")
        if a["status"] == b["status"] == "success":
            paired.append((a, b))
        else:
            failed.append(dict(image_id=a["image_id"], k2=a["status"], k2b=b["status"],
                               error=b["error"] or a["error"]))
    return paired, failed


def score(tmp, rows, reviews, audit, dest):
    # The frozen v1.1 API calls any candidate k2_caption.
    tmp.mkdir()
    (tmp / "manifest.json").write_text(json.dumps(dict(vg_image_ids=[r["image_id"] for r in rows])))
    write_lines(tmp / "results.jsonl", rows)
    review = None
    if reviews is not None:
        review = tmp / "agent_review.jsonl"
        write_lines(review, reviews)
    return evaluate(tmp, BASE / "k1.jsonl", dest, review, audit=audit)


def runtime(rows):
    data = summarize(rows, len(rows))
    values = {k: data[k] for k in ("mean_ms", "median_ms", "p95_ms", "tokens_per_second",
                                  "k2_mean_words", "unchanged")}
    values["mean_words"] = values.pop("k2_mean_words")
    values["unchanged_rate"] = values["unchanged"] / len(rows)
    values["wall_seconds"] = sum(r["wall_clock_duration_ms"] for r in rows) / 1000
    for k in ("prompt_eval_count", "prompt_eval_cached_count", "eval_count"):
        values[k] = sum(r[k] for r in rows) if all(r[k] is not None for r in rows) else None
    return values


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def table(path, rows):
    write_csv(path, rows, list(rows[0]))


def transition(pairs):
    matrix = {a: dict.fromkeys(STATES, 0) for a in STATES}
    for a, b in pairs:
        matrix[a][b] += 1
    return matrix


def rate_table(old, new):
    rows = []
    for key, left in old.items():
        if "micro" not in left:
            continue
        right = new[key]
        a, b = left["micro"], right["micro"]
        change = None if a is None or b is None else 100 * (b - a)
        rows.append(dict(metric=key, k2=a, k2b=b, delta_pp=change,
                         k2_counts=f"{left['numerator']}/{left['denominator']}",
                         k2b_counts=f"{right['numerator']}/{right['denominator']}"))
    return rows


def edit_groups(rows):
    """Descriptive post-hoc comparison. It does not affect the v1.1 scores."""
    def without_articles(text):
        return re.sub(r"\b(?:an?|the)\s+", "", text, flags=re.I)

    groups = {}
    for row in rows:
        if row["k1"] == row["k2b"]:
            name = "Verbatim"
        elif without_articles(row["k1"]) == without_articles(row["k2b"]):
            name = "Articles only"
        else:
            name = "Other changes"
        subset = groups.setdefault(name, dict(total=0, K2=0, K2b=0, image_ids=[]))
        subset["total"] += 1
        subset["image_ids"].append(row["image_id"])
        before, after = row["transition"].split(" → ")
        subset["K2"] += int(before == "PASS")
        subset["K2b"] += int(after == "PASS")
    return groups


def compare(pilot, output, review_path):
    audit, refs, totals = inventory_check()
    valid, failures = pairs(pilot)
    ids = [a["image_id"] for a, b in valid]
    coverage = dict(paired=len(ids), failures=failures, total=len(ids) + len(failures))
    if not ids:
        output.mkdir(parents=True, exist_ok=False)
        result = dict(coverage=coverage, evaluation_version="1.1", review_source=None,
                      timestamp=datetime.now(timezone.utc).isoformat())
        (output / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf8")
        return result
    if output.exists() and any(p != review_path for p in output.iterdir()):
        raise FileExistsError("Choose a fresh comparison directory")
    original = [a for a, b in valid]
    adapted = [dict(b, k2_caption=b["k2b_caption"]) for a, b in valid]
    reviews = list(lines(review_path)) if review_path else None
    if reviews is not None:
        if any(r["source"] != "coding_agent" for r in reviews):
            raise ValueError("Agent review expected")
        reviews = [dict(r, k2_caption=r["k2b_caption"]) for r in reviews]
    inputs = [BASE / "manifest.json", BASE / "k1.jsonl", BASE / "results.jsonl",
              AUDIT / "inventory_review.json", AUDIT / "agent_review.jsonl",
              pilot / "results.jsonl", pilot / "config.json"]
    provenance = metadata([p for p in inputs if p.is_relative_to(ROOT)], 42)
    for p in inputs:
        if not p.is_relative_to(ROOT):
            provenance["input_checksums"]["external_pilot/" + p.name] = digest(p)
    provenance["evaluation_config"].update(blind=False, blind_human_template=True)
    if review_path:
        provenance["input_checksums"]["k2b_review"] = digest(review_path)
    else:
        provenance["review_source"] = "automatic"
    with TemporaryDirectory() as temp:
        work = Path(temp)
        new = score(work / "input", adapted, reviews, audit, work / "new")
        inventory = list(lines(work / "new/fact_inventory.jsonl"))
        if any(x["facts"] != refs[x["image_id"]] for x in inventory):
            raise ValueError("Reference IDs or provenance changed")
        old_reviews = [r for r in lines(AUDIT / "agent_review.jsonl") if r["image_id"] in ids]
        old = score(work / "base", original, old_reviews, audit, work / "old")
        if [x["facts"] for x in lines(work / "old/fact_inventory.jsonl")] != [x["facts"] for x in inventory]:
            raise ValueError("Unpaired inventory")
        output.mkdir(parents=True, exist_ok=True)
        if review_path and review_path != output / "agent_review.jsonl":
            (output / "agent_review.jsonl").write_bytes(review_path.read_bytes())
        for filename in ("fact_review.csv", "caption_review.csv", "error_analysis.csv",
                         "diagnostics.jsonl", "fact_inventory.jsonl"):
            source = work / "new" / filename
            text = source.read_text(encoding="utf8").replace("k2_caption", "k2b_caption")
            (output / filename).write_text(text, encoding="utf8")
        blind_review(output, inventory, {"K2": {a["image_id"]: a["k2_caption"] for a in original},
                                       "K2b": {b["image_id"]: b["k2_caption"] for b in adapted}}, 42)
        blind = read_csv(output / "human_review.csv")
        for row in blind:
            row.update(coherence="", non_redundancy="", naturalness="")
        table(output / "human_review.csv", blind)
        captions = read_csv(work / "new/caption_review.csv")
        baseline = read_csv(work / "old/caption_review.csv")
    result = dict(provenance, coverage=coverage, full_inventory=totals, automatic=new["automatic"],
                  baseline_automatic=old["automatic"],
                  runtime={"K2": runtime(original), "K2b": runtime(adapted)})
    report = ["# K2 và K2b · Evaluation 1.1", "",
              f"Đủ {len(ids)}/{coverage['total']} cặp. Lỗi sinh ghi riêng trong coverage của metrics.json.",
              "Không tính warm-up. Chưa có nhãn người. Cờ tự động chỉ dùng để rà soát.", ""]
    if reviews:
        result.update(coding_agent=new["coding_agent"], baseline=old["coding_agent"],
                      transition=transition((a["status"], b["status"]) for a, b in zip(baseline, captions)))
        rates = rate_table(result["baseline"], result["coding_agent"])
        table(output / "rates.csv", rates)
        report.extend(["| Chỉ số | K2 | K2b | Δ điểm % |", "|---|---:|---:|---:|"])
        for r in rates:
            delta = "NA" if r["delta_pp"] is None else f"{r['delta_pp']:+.2f}"
            report.append(f"| {r['metric']} | {r['k2_counts']} | {r['k2b_counts']} | {delta} |")
        report.extend(["", "| K2 → K2b | PASS | FAIL | AMBIGUOUS |", "|---|---:|---:|---:|"])
        for state, values in result["transition"].items():
            report.append(f"| {state} | " + " | ".join(map(str, values.values())) + " |")
    report.extend(["", "| ID | K1 | K2 | K2b | K2 → K2b |", "|---|---|---|---|---|"])
    pairs_out = []
    for a, b in zip(baseline, captions, strict=True):
        k = int(a["image_id"])
        if k != int(b["image_id"]):
            raise ValueError("Unpaired review")
        pairs_out.append(dict(image_id=k, k1=a["k1_caption"], k2=a["k2_caption"],
                              k2b=b["k2_caption"], transition=a["status"] + " → " + b["status"]))
        report.append("| " + " | ".join(str(x).replace("|", "&#124;") for x in pairs_out[-1].values()) + " |")
    table(output / "comparison.csv", pairs_out)
    if reviews:
        report.extend(["", "## Đánh giá từng cặp của coding agent", "",
                       "| ID | Căn cứ bảo toàn K2b | Nhận xét ngôn ngữ |", "|---|---|---|"])
        for r in reviews:
            report.append(f"| {r['image_id']} | {r['evidence']} | {r['language']['note']} |")
        language = [dict(image_id=r["image_id"], method=m,
                         **dict(zip(DIMENSIONS, r["language"][m], strict=True)),
                         source="coding_agent", note=r["language"]["note"]) for r in reviews for m in METHODS]
        if any(not 1 <= r[d] <= 5 for r in language for d in DIMENSIONS):
            raise ValueError("Language scores must be between 1 and 5")
        table(output / "language_review.csv", language)
        result["language_means"] = {m: {d: mean(r[d] for r in language if r["method"] == m)
                                         for d in DIMENSIONS} for m in METHODS}
        report.extend(["", "## Ngôn ngữ · coding agent", "",
                       "Thang 1–5, cao hơn là tốt hơn. Non-redundancy cao nghĩa là ít lặp.",
                       "", "| Tiêu chí | K1 | K2 | K2b |", "|---|---:|---:|---:|"])
        for dimension in DIMENSIONS:
            scores = [f"{result['language_means'][m][dimension]:.2f}" for m in METHODS]
            report.append("| " + dimension + " | " + " | ".join(scores) + " |")
        result["edit_groups"] = edit_groups(pairs_out)
        report.extend(["", "## Phân nhóm theo thay đổi K2b so với K1", "",
                       "Phân tích mô tả sau sinh. Các nhóm phụ thuộc đầu ra của mô hình.", "",
                       "| Nhóm | Số cặp | K2 PASS | K2b PASS |", "|---|---:|---:|---:|"])
        for name, subset in result["edit_groups"].items():
            report.append(f"| {name} | {subset['total']} | {subset['K2']} | {subset['K2b']} |")
    report.extend(["", "## Thời gian và độ dài", "", "| Chỉ số | K2 | K2b |", "|---|---:|---:|"])
    for k, v in result["runtime"]["K2"].items():
        values = [result["runtime"][m][k] for m in ("K2", "K2b")]
        cells = [f"{x:.3f}" if isinstance(x, float) else str(x) for x in values]
        report.append(f"| {k} | {cells[0]} | {cells[1]} |")
    report.extend(["", "Chỉ số unsupported tính trên claim mới. K2b thêm cả facts lẫn hướng dẫn. "
                   "Không suy ra ý nghĩa thống kê từ pilot. Xem docs/k2b_refinement.md."])
    (output / "report.md").write_text("\n".join(report) + "\n", encoding="utf8")
    (output / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, default=PILOT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--review", type=Path)
    args = parser.parse_args()
    summary = compare(args.pilot.resolve(), args.output.resolve(),
                      args.review.resolve() if args.review else None)
    print(summary["coverage"], summary.get("transition"))
