"""Reproduce the cumulative and isolated treatments on the fixed VG splits."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from kg_captioning import ROOT
from kg_captioning.graph.kg_ranking import GRAPH
from kg_captioning.pipeline import main as generate

TREATMENTS = {
    "E0_baseline": ("OR5", "baseline", "--no-dedup"),
    "E1_ranking": ("OR5I", "baseline", "--no-dedup"),
    "E2_relationship": ("OR5", "salience", "--no-dedup"),
    "E3_entity_dedup": ("OR5", "baseline", "--dedup"),
    "E4_combined": ("OR5I", "salience", "--dedup"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "data/processed/k1")
    args = parser.parse_args()
    selection = args.output / "selection_ablation"
    jobs = [(args.output / name, "dev", ["--method", method, "--selection-mode", mode,
                                         dedup, "--no-grammar-fix"])
            for name, (method, mode, dedup) in TREATMENTS.items()]
    jobs.append((args.output / "K1_final", "dev", ["--preset-config", "S0"]))
    for split, prefix, levels in [("dev", "", range(6)), ("val", "val_", (0, 5))]:
        for level in levels:
            preset = f"S{level}"
            jobs.append((selection / (prefix + preset), split, ["--preset-config", preset]))
    jobs.append((selection / "S5_agg_only", "dev", [
        "--semantic-redundancy-penalty", "--part-whole-penalty", "--adaptive-primary-bonus",
        "--diversity-gain", "--coord-with-fix", "--no-lexical-fix"]))
    for folder, _, _ in jobs:
        if folder.exists() and not all((folder / name).is_file() for name in
                                       ("ranked_graphs.jsonl", "selected_facts.jsonl",
                                        "k1_captions.jsonl", "summary.json")):
            raise FileExistsError(f"Incomplete run at {folder}. Choose a fresh --output path.")
    jobs = [job for job in jobs if not job[0].exists()]
    if any(folder.name == "E0_baseline" for folder, _, _ in jobs):
        print("Recomputing OR5 with current rules. See README for historical E0 differences.")
    if not jobs:
        print("All run directories exist. Use --output with a fresh path to regenerate.")
        return
    ids = {}
    for split in ("dev", "val"):
        manifest = ROOT / f"data/manifests/{split}_vg_ids.json"
        ids[split] = set(json.loads(manifest.read_bytes())["vg_image_ids"])
    if ids["dev"] & ids["val"] or any(len(group) != 500 for group in ids.values()):
        raise ValueError("Expected two disjoint 500-image splits")
    with TemporaryDirectory() as tmp:
        dev, val = Path(tmp) / "dev", Path(tmp) / "val"
        with GRAPH.open("rb") as source, dev.open("wb") as d, val.open("wb") as v:
            for line in source:
                image_id = json.loads(line)["image_id"]
                for split, stream in (("dev", d), ("val", v)):
                    if image_id in ids[split]:
                        stream.write(line)
                        ids[split].remove(image_id)
        if any(ids.values()):
            raise ValueError("Missing manifest IDs in normalized graphs")
        for folder, split, flags in jobs:
            print(folder)
            generate(["--input", str(Path(tmp) / split), "--full", "--output", str(folder), *flags])


if __name__ == "__main__":
    main()
