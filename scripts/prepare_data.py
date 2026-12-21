"""Build the normalized graph, VG–COCO mapping and evaluation references."""
import argparse
import json

import ijson

from kg_captioning import ROOT

from experiments.dataset import audit_vg_coco_ids, match_vg_coco
from experiments.dataset.prepare_alignment import GRAPH, RAW
from experiments.dataset.verify_dataset_alignment import build_references, verify
from kg_captioning.graph import normalize_graph


def prepare_demo_graphs(output):
    """Stream the raw VG source once for the curated demo IDs."""
    if output.exists():
        return
    cases = json.loads((ROOT / "reports/k1/gvhd_demo_examples.json").read_bytes())
    needed = {case["image_id"] for case in cases}
    records = []
    with (RAW / "scene_graphs.json").open("rb") as stream:
        for graph in ijson.items(stream, "item", use_float=True):
            if graph["image_id"] in needed:
                records.append(json.dumps(graph, ensure_ascii=False, separators=(",", ":")))
                needed.remove(graph["image_id"])
                if not needed:
                    break
    if needed:
        raise ValueError(f"Missing demo graphs: {sorted(needed)}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf8") as target:
        target.write("\n".join(records) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    if not GRAPH.exists():
        normalize_graph.run(argparse.Namespace(input=RAW / "scene_graphs.json",
                                               output=GRAPH.parents[1], full=True, limit=None))
    audit_vg_coco_ids.main()
    match_vg_coco.run()
    build_references()
    verify()
    prepare_demo_graphs(ROOT / "data/processed/k1/demo_raw_graphs.jsonl")


if __name__ == "__main__":
    main()
