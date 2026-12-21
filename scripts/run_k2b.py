"""Run only the frozen K2b pilot. Generation has no evaluation imports."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess

from kg_captioning import ROOT
from kg_captioning.refinement import prompts, k2b_refiner as k2b
from kg_captioning.refinement.fact_serializer import serialize
from kg_captioning.refinement.ollama_client import BASE, OllamaClient, OllamaError
if __package__:
    from .run_k2 import dump, read, save, summarize
else:
    from run_k2 import dump, read, save, summarize

FROZEN = ROOT / "reports/k2/pilot_v1"
OUTPUT = ROOT / "runs/k2b_pilot_20"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def jsonl(rows):
    return "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)


def inputs():
    base = read(FROZEN.parent / "pilot_v1_config_portable.json")
    checksums = read(FROZEN.parent / "pilot_v1_sha256_portable.json")
    path = FROZEN / "k1.jsonl"
    manifest = FROZEN / "manifest.json"
    if (digest(manifest) != checksums["runs/k2_pilot_20/manifest.json"]
            or digest(path) != checksums["reports/k2/pilot_v1/k1.jsonl"]):
        raise ValueError("Frozen manifest or K1 snapshot mismatch")
    ids = read(manifest)["vg_image_ids"]
    rows = list(map(json.loads, path.read_bytes().splitlines()))
    by_id = {r["image_id"]: r for r in rows}
    if (len(ids) != 20 or ids != base["vg_image_ids"] or len(rows) != len(ids)
            or len(set(ids)) != len(ids) or set(ids) != by_id.keys()):
        raise ValueError("Pilot mismatch")
    items = []
    for key in ids:
        row = by_id[key]
        item = serialize(row)
        if item != serialize(row):
            raise ValueError("Nondeterministic serialization")
        edges = [(item["entity_mapping"][s], p, item["entity_mapping"][o])
                 for s, p, o in item["structured_facts"]["relationships"]]
        expected = [(f["subject_id"], f["predicate"], f["object_id"])
                    for f in row["selected_facts"]["facts"] if f["fact_type"] == "relation"
                    and f["fact_id"] in item["covered_fact_ids"]]
        if edges != expected:
            raise ValueError("Directed relation mismatch")
        items.append(item)
    return base, items


def warmup_item(base):
    path = ROOT / base["source"] / "k1_captions.jsonl"
    if digest(path) != base["k1_sha256"]:
        raise ValueError("S5 checksum mismatch")
    with path.open(encoding="utf8") as stream:
        warm = min((r for r in map(json.loads, stream)
                    if r["image_id"] not in base["vg_image_ids"] and r["generation_status"] == "ok"
                    and r["aggregated_caption"].strip()), key=lambda r: r["image_id"])
    return serialize(warm)


def resume_rows(output, config, items):
    if read(output / "config.json") != config or read(output / "manifest.json") != read(FROZEN / "manifest.json"):
        raise ValueError("Incompatible run configuration")
    if (output / "serialized_facts.jsonl").read_text(encoding="utf8") != jsonl(items):
        raise ValueError("Changed inputs")
    path = output / "results.jsonl"
    rows = list(map(json.loads, path.read_bytes().splitlines())) if path.exists() else []
    if len(rows) > len(items):
        raise ValueError("Extra results")
    for row, item in zip(rows, items):
        if (any(row[k] != v for k, v in item.items())
                or any(row[k] != config[k] for k in ("method", "prompt_version", "model_digest", "generation_config"))
                or row["status"] not in {"failed", "success", "truncated", "skipped"}):
            raise ValueError("Inconsistent result")
        if row["status"] == "success" and (not row["k2b_caption"] or row["error"]
                or row["raw_response"].strip() != row["k2b_caption"]
                or row["done_reason"] not in ("stop", None)):
            raise ValueError("Invalid completed row")
    return rows


def export(output, rows):
    stats = summarize([dict(r, k2_caption=r["k2b_caption"]) for r in rows], len(rows))
    stats["k2b_mean_words"] = stats.pop("k2_mean_words")
    stats.pop("estimated_dev_seconds")
    for k in ("prompt_eval_count", "prompt_eval_cached_count", "eval_count"):
        stats[k] = sum(r[k] for r in rows) if all(r[k] is not None for r in rows) else None
    dump(output / "summary.json", stats)
    with (output / "comparison.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, ["image_id", "k1_caption", "k2b_caption", "status", "error"],
                                extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    save(output / "report.md", "# K2b v1 · Pilot dev_500\n\n"
         f"Hoàn tất {stats['success']}/{len(rows)} request. Warm-up được loại riêng. "
         "Xem comparison.csv, summary.json và báo cáo semantic evaluation độc lập.\n")


def run(output, dry_run=False, resume=False):
    base, items = inputs()
    client = OllamaClient(seed=base["seed"], timeout=base["timeout"])
    if (base["generation_config"] != client.config or base["endpoint"] != BASE + "generate"
            or base["system"] != prompts.SYSTEM or base["user_template"] != prompts.USER):
        raise ValueError("K2 configuration mismatch")
    options = client.config["options"]
    limits = {r["image_id"]: k2b.input_bound(r) for r in items}
    problems = {key: "context overflow" for key, bound in limits.items()
                if bound + options["num_predict"] > options["num_ctx"]}
    dry = dict(count=len(items), input_bounds=limits, errors=problems)
    if dry_run or not resume:
        output.mkdir(parents=True, exist_ok=False)
        (output / "manifest.json").write_bytes((FROZEN / "manifest.json").read_bytes())
        save(output / "serialized_facts.jsonl", jsonl(items))
        dump(output / "dry_run.json", dry)
    if problems:
        raise OllamaError(str(problems))
    print(f"Checked {len(items)} K1 inputs. Largest input bound {max(limits.values())}", flush=True)
    if dry_run:
        return
    version = client.check()
    if client.digest != base["model_digest"]:
        raise ValueError("Model digest mismatch")
    config = dict(method="k2b", prompt_version=k2b.VERSION, system=k2b.SYSTEM,
                  user_template=k2b.USER, extension=k2b.EXTENSION, model_digest=client.digest,
                  endpoint=base["endpoint"], ollama_version=version, timeout=client.timeout,
                  generation_config=client.config, seed=base["seed"], parallel_requests=1,
                  manifest_sha256=digest(FROZEN / "manifest.json"), k1_sha256=digest(FROZEN / "k1.jsonl"),
                  source_sha256={p.name: digest(p) for p in [Path(__file__), Path(k2b.__file__),
                                 Path(k2b.__file__).with_name("fact_serializer.py")]},
                  git_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip())
    if not resume:
        dump(output / "config.json", config)
    rows = resume_rows(output, config, items)
    if len(rows) == len(items):
        print("All attempts already recorded")
        export(output, rows)
        return
    warm_path = output / "warmup.json"
    if not warm_path.exists():
        warm = warmup_item(base)
        print("Warm-up", warm["image_id"], flush=True)
        dump(warm_path, k2b.refine_facts(client, warm))
    if read(warm_path)["status"] != "success":
        raise RuntimeError("Warm-up failed. See warmup.json")
    for item in items[len(rows):]:
        row = k2b.refine_facts(client, item)
        rows.append(row)
        save(output / "results.jsonl", jsonl(rows))
        print(len(rows), row["image_id"], row["status"], row["prompt_eval_count"], flush=True)
    export(output, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--dry-run", action="store_true")
    group.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    output = args.output or (OUTPUT.with_name(OUTPUT.name + "_dry") if args.dry_run else OUTPUT)
    run(output, args.dry_run, args.resume)
