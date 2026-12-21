"""Run the instruction-only arm of the frozen K2 pilot."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess

from kg_captioning import ROOT
from kg_captioning.refinement import k2a_refiner as arm, prompts
from kg_captioning.refinement.ollama_client import BASE

if __package__:
    from .run_k2 import dump, load_s5, read, save, summarize
else:
    from run_k2 import dump, load_s5, read, save, summarize

PILOT = ROOT / "reports/k2/pilot_v1"
OUTPUT = ROOT / "runs/k2a_pilot_20"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inputs():
    config = read(PILOT.parent / "pilot_v1_config_portable.json")
    checks = read(PILOT.parent / "pilot_v1_sha256_portable.json")
    manifest = PILOT / "manifest.json"
    snapshot = PILOT / "k1.jsonl"
    if (digest(manifest) != checks["runs/k2_pilot_20/manifest.json"]
            or digest(snapshot) != checks["reports/k2/pilot_v1/k1.jsonl"]):
        raise ValueError("Frozen inputs differ")
    ids = read(manifest)["vg_image_ids"]
    with snapshot.open(encoding="utf8") as stream:
        captions = {r["image_id"]: r["aggregated_caption"] for r in map(json.loads, stream)}
    if ids != config["vg_image_ids"] or len(ids) != 20 or len(set(ids)) != 20 or set(ids) != captions.keys():
        raise ValueError("Invalid pilot manifest")
    return config, [(i, captions[i]) for i in ids]


def warmup(config, items):
    pool, checksum = load_s5(ROOT / config["source"])
    if checksum != config["k1_sha256"] or any(pool[i] != text for i, text in items):
        raise ValueError("Frozen S5 mismatch")
    key = min(pool.keys() - dict(items).keys())
    return key, pool[key]


def configuration(client, base):
    if (base["system"] != prompts.SYSTEM or base["user_template"] != prompts.USER
            or base["endpoint"] != BASE + "generate" or client.config != base["generation_config"]
            or client.timeout != base["timeout"]):
        raise ValueError("K2 settings changed")
    return dict(method="k2a", prompt_version=arm.VERSION, system=arm.SYSTEM,
                user_template=prompts.USER, extension=arm.EXTENSION,
                endpoint=base["endpoint"], model_digest=base["model_digest"],
                generation_config=client.config, seed=base["seed"], timeout=client.timeout,
                parallel_requests=1, k1_sha256=digest(PILOT / "k1.jsonl"),
                manifest_sha256=digest(PILOT / "manifest.json"),
                source_sha256={p.name: digest(p) for p in (Path(__file__), Path(arm.__file__))},
                git_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip())


def validate(row, item, config):
    if ((row["image_id"], row["k1_caption"]) != item or
            any(row[k] != config[k] for k in ("method", "prompt_version", "model_digest", "generation_config"))
            or row["status"] not in ("success", "failed", "skipped", "truncated")):
        raise ValueError("Mismatched record")
    if row["status"] == "success":
        if (not row["k2a_caption"] or row["error"] or row["done_reason"] not in ("stop", None)
                or row["k2a_caption"] != row["raw_response"].strip()):
            raise ValueError("Invalid success")
    elif row["k2a_caption"] is not None:
        raise ValueError("Unexpected fallback")


def resume_rows(output, items, config):
    if read(output / "config.json") != config or digest(output / "manifest.json") != config["manifest_sha256"]:
        raise ValueError("Incompatible K2a run")
    path = output / "results.jsonl"
    rows = list(map(json.loads, path.read_bytes().splitlines())) if path.exists() else []
    if len(rows) > len(items):
        raise ValueError("Extra results")
    for row, item in zip(rows, items):
        validate(row, item, config)
    return rows


def export(output, rows):
    stats = summarize([dict(r, k2_caption=r["k2a_caption"]) for r in rows], len(rows))
    stats["k2a_mean_words"] = stats.pop("k2_mean_words")
    stats.pop("estimated_dev_seconds")
    for k in ("prompt_eval_count", "prompt_eval_cached_count", "eval_count"):
        stats[k] = sum(r[k] for r in rows) if all(r[k] is not None for r in rows) else None
    dump(output / "summary.json", stats)
    with (output / "comparison.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, ["image_id", "k1_caption", "k2a_caption", "status", "error"],
                                extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def run(output, dry_run=False, resume=False):
    base, items = inputs()
    client = arm.InstructionClient()
    config = configuration(client, base)
    limits = {key: arm.input_bound(text) for key, text in items}
    for _, caption in items:
        arm.payload(client.config, caption)
    opts = client.config["options"]
    if max(limits.values()) + opts["num_predict"] > opts["num_ctx"]:
        raise ValueError("Input budget exceeded")
    print(f"{len(items)} K1 captions, largest bound {max(limits.values())}", flush=True)
    if not dry_run:
        config["ollama_version"] = client.check()
        if client.digest != base["model_digest"]:
            raise ValueError("Model digest mismatch")
    if not resume:
        output.mkdir(parents=True, exist_ok=False)
        (output / "manifest.json").write_bytes((PILOT / "manifest.json").read_bytes())
        dump(output / "config.json", config)
        dump(output / "dry_run.json", dict(count=len(items), input_bounds=limits))
    if dry_run:
        return
    rows = resume_rows(output, items, config)
    if len(rows) < len(items):
        warm = warmup(base, items)
        path = output / "warmup.json"
        if not path.exists():
            print("Warm-up", warm[0], flush=True)
            dump(path, arm.refine_caption(client, *warm))
        validate(read(path), warm, config)
        if read(path)["status"] != "success":
            raise RuntimeError("Warm-up failed")
    for item in items[len(rows):]:
        row = arm.refine_caption(client, *item)
        rows.append(row)
        save(output / "results.jsonl", "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        print(len(rows), item[0], row["status"], row["prompt_eval_count"], flush=True)
    export(output, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    folder = args.output or (OUTPUT.with_name(OUTPUT.name + "_dry") if args.dry_run else OUTPUT)
    run(folder, args.dry_run, args.resume)
