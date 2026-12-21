"""Run sequential K2 refinement on frozen S5 development captions."""
import argparse
import csv
import hashlib
import json
import math
import random
import subprocess
from pathlib import Path
from statistics import mean, median

from kg_captioning import ROOT
from kg_captioning.refinement import prompts
from kg_captioning.refinement.k2_refiner import refine
from kg_captioning.refinement.ollama_client import BASE, OllamaClient

DEV = ROOT / "data/manifests/dev_vg_ids.json"
S5 = ROOT / "data/processed/k1/selection_ablation/S5"


def read(path):
    return json.loads(path.read_bytes())


def save(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(value, encoding="utf8")
    temp.replace(path)


def dump(path, value):
    save(path, json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def load_s5(source):
    summary = read(source / "summary.json")
    flags = ("dedup", "grammar_fix", "semantic_redundancy_penalty", "part_whole_penalty",
             "adaptive_primary_bonus", "diversity_gain", "coord_with_fix", "lexical_fix")
    if (summary["method"] != "OR5I" or summary["selection_mode"] != "salience"
            or summary["max_relations"] != 3 or not all(summary.get(k) is True for k in flags)
            or summary["weights"] != dict(area_salience=.15, center=.15, relative_degree=.4, fg_prior=.3)):
        raise ValueError("Expected S5 with default OR5I weights")

    captions = {}
    seen = set()
    data = (source / "k1_captions.jsonl").read_bytes()
    for line in data.splitlines():
        row = json.loads(line)
        key = row["image_id"]
        if (key in seen or row["schema_version"] != "k1-complete/2.0"
                or row["ranking_method"] != "OR5I"):
            raise ValueError(f"Duplicate or incompatible K1 record {key}")
        seen.add(key)
        caption = row["aggregated_caption"]
        if row["generation_status"] == "ok" and isinstance(caption, str) and caption.strip():
            captions[key] = caption
    if seen != set(read(DEV)["vg_image_ids"]):
        raise ValueError("Expected the complete dev split")
    return captions, hashlib.sha256(data).hexdigest()


def select(captions, seed, manifest=None, limit=None):
    if manifest:
        ids = read(manifest)["vg_image_ids"]
        if not ids or len(set(ids)) != len(ids) or not set(ids) <= captions.keys():
            raise ValueError("Manifest must contain unique valid dev IDs")
        return ids[:limit]
    return random.Random(seed).sample(sorted(captions), limit or 20)


def summarize(rows, eligible):
    ok = [r for r in rows if r["status"] == "success"]
    times = sorted(r["wall_clock_duration_ms"] for r in rows if r["status"] != "skipped")
    changed = sum(r["k1_caption"] != r["k2_caption"] for r in ok)
    timed = [r for r in ok if r["tokens_per_second"] is not None]
    return dict(
        total=len(rows), success=len(ok), changed=changed, unchanged=len(ok) - changed,
        **{s: sum(r["status"] == s for r in rows) for s in ("failed", "truncated", "skipped")},
        **{f"{k}_mean_words": mean(len(r[k + "_caption"].split()) for r in ok) if ok else None
           for k in ("k1", "k2")},
        mean_ms=mean(times) if times else None, median_ms=median(times) if times else None,
        p95_ms=times[math.ceil(.95 * len(times)) - 1] if times else None,
        tokens_per_second=(1000 * sum(r["eval_count"] for r in timed)
                           / sum(r["eval_duration_ms"] for r in timed)) if timed else None,
        estimated_dev_seconds=mean(times) * eligible / 1000 if times else None,
    )


def export(output, rows, eligible):
    dump(output / "summary.json", summarize(rows, eligible))
    with (output / "comparison.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, ["image_id", "k1_caption", "k2_caption", "status", "error"],
                                extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def run(args):
    captions, checksum = load_s5(args.source)
    ids = select(captions, args.seed, args.manifest, args.limit)
    output = args.output
    results = output / "results.jsonl"
    config_path = output / "config.json"
    manifest = dict(seed=args.seed, vg_image_ids=ids, split="dev_500")
    client = OllamaClient(args.seed, args.timeout)
    version = client.check()
    config = dict(**manifest, source=str(args.source.resolve()), k1_sha256=checksum,
                  preset="S5", eligible=len(captions), endpoint=BASE + "generate",
                  generation_config=client.config, timeout=args.timeout, model_digest=client.digest,
                  ollama_version=version, prompt_version=prompts.VERSION, system=prompts.SYSTEM,
                  user_template=prompts.USER)
    records = {}
    if args.resume:
        previous = read(config_path)
        if any(previous[k] != v for k, v in config.items()) or read(output / "manifest.json") != manifest:
            raise ValueError("Run mismatch. Choose a fresh output directory")
        if results.exists():
            for line in results.read_bytes().splitlines():
                row = json.loads(line)
                key = row["image_id"]
                if key not in ids or key in records or row["k1_caption"] != captions[key]:
                    raise ValueError("Inconsistent result file")
                if (row["generation_config"] != client.config or row["model_digest"] != client.digest
                        or row["prompt_version"] != prompts.VERSION
                        or row["status"] not in ("success", "failed", "skipped", "truncated")
                        or (row["status"] == "success" and (
                            row["error"] or not row["k2_caption"] or row["done_reason"] == "length"
                            or row["raw_response"].strip() != row["k2_caption"]))):
                    raise ValueError("Inconsistent result metadata")
                records[key] = row
        if len(records) == len(ids) and all(r["status"] == "success" for r in records.values()):
            print(f"Resuming with {len(ids)} completed samples")
    else:
        output.mkdir(parents=True, exist_ok=False)
        config["git_commit"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        dump(config_path, config)
        dump(output / "manifest.json", manifest)

    pending = [key for key in ids if records.get(key, {}).get("status") != "success"]
    if pending:
        warm_id = next(iter(sorted(captions.keys() - set(ids))), ids[0])
        print("Warm-up", warm_id, flush=True)
        warm = refine(client, warm_id, captions[warm_id])
        dump(output / "warmup.json", warm)
        if warm["status"] != "success":
            raise RuntimeError(warm["error"])
    for i, key in enumerate(pending, 1):
        row = refine(client, key, captions[key])
        records[key] = row
        save(results, "".join(json.dumps(records[k], ensure_ascii=False) + "\n"
                              for k in ids if k in records))
        print(f"{i}/{len(pending)} {key} {row['status']} {row['wall_clock_duration_ms']:.0f} ms",
              flush=True)
    export(output, [records[k] for k in ids], len(captions))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=S5)
    parser.add_argument("--output", type=Path, default=ROOT / "runs/k2_pilot_20")
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if not math.isfinite(args.timeout) or args.timeout <= 0 or (args.limit is not None and args.limit <= 0):
        parser.error("Timeout and limit must be positive")
    run(args)


if __name__ == "__main__":
    main()
