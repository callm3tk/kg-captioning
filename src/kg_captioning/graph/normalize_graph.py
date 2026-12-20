"""Normalize Visual Genome graphs with --limit 100 or --full."""
import argparse
import json
from collections import Counter
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory

import ijson

from kg_captioning import ROOT
# Conservative English surface variants. Direction is always preserved.
GROUPS = {
    "wear": ["wears", "wearing", "wearing a", "wearing an", "is wearing", "are wearing"],
    "hold": ["holds", "holding", "holding a", "holding an", "is holding", "are holding"],
    "ride": ["rides", "riding", "riding a", "riding an", "is riding", "are riding"],
    "has": ["has a", "has an", "have", "have a", "have an"],
    "on": ["on a", "on an", "is on", "are on"],
    "in": ["in a", "in an", "is in", "are in"],
    "of": ["of a", "of an"],
    "with": ["with a", "with an"],
}
ALIASES = {variant: key for key, variants in GROUPS.items() for variant in variants}


def clean(value):
    return " ".join(value.lower().split()) if isinstance(value, str) else ""


def strings(value):
    if isinstance(value, str):
        value = [value]
    return list(dict.fromkeys(clean(s) for s in (value or []) if clean(s)))


def normalize(graph, stats, frequencies, issues):
    image_id = graph["image_id"]
    objects = graph.get("objects") or []
    ids = Counter(o.get("object_id") for o in objects)
    nodes = {}
    for obj in objects:
        oid = obj.get("object_id")
        names = strings(obj.get("names")) or strings(obj.get("name"))
        if oid is None or ids[oid] != 1 or not names:
            stats["invalid_objects"] += 1
            issues.append({"reason": "invalid_object", "record": obj})
            continue
        box = {k: obj.get(k) for k in ("x", "y", "w", "h")}
        if not all(isinstance(v, (int, float)) for v in box.values()) or min(box["w"], box["h"]) <= 0:
            stats["missing_or_invalid_box"] += 1
            box = None
        raw_attrs = obj.get("attributes") or []
        attrs = ["gray" if a == "grey" else a for a in strings(raw_attrs)]
        nodes[oid] = dict(object_id=oid, label=names[0], names=names,
                          raw_names=obj.get("names") or obj.get("name"),
                          bbox=box, synsets=obj.get("synsets") or [],
                          attributes=list(dict.fromkeys(attrs)), raw_attributes=raw_attrs)

    edges = {}
    original = set()
    for rel in graph.get("relationships") or []:
        stats["raw_relationships"] += 1
        subject, target = rel.get("subject_id"), rel.get("object_id")
        raw = clean(rel.get("predicate"))
        if not raw or subject not in nodes or target not in nodes:
            stats["invalid_relationships"] += 1
            issues.append({"reason": "missing_predicate_or_endpoint", "record": rel})
            continue
        original.add((subject, raw, target))
        predicate = ALIASES.get(raw, raw)
        key = (subject, predicate, target)
        if key not in edges:
            edges[key] = dict(subject_id=subject, predicate=predicate, object_id=target, sources=[])
        edges[key]["sources"].append(dict(relationship_id=rel.get("relationship_id"),
                                          raw_predicate=rel["predicate"],
                                          synsets=rel.get("synsets") or []))
    frequencies.update(k[1] for k in edges)
    stats["objects"] += len(nodes)
    stats["unique_before_mapping"] += len(original)
    stats["unique_after_mapping"] += len(edges)
    stats["extra_merges"] += len(original) - len(edges)
    stats["images_without_edges"] += not edges
    return dict(image_id=image_id, source="scene_graphs.json",
                objects=list(nodes.values()), relationships=list(edges.values()))


def run(args):
    folder = args.output / ("full" if args.full else f"first_{args.limit}")
    folder.mkdir(parents=True, exist_ok=True)
    seen = set()
    stats, frequencies = Counter(), Counter()
    with TemporaryDirectory(dir=folder) as tmp:
        stage = Path(tmp)
        with args.input.open("rb") as src, (stage / "graphs.jsonl").open("w", encoding="utf-8", newline="\r\n") as out, \
                (stage / "issues.jsonl").open("w", encoding="utf-8") as log:
            for graph in islice(ijson.items(src, "item", use_float=True), args.limit):
                image_id = graph.get("image_id")
                if image_id is None or image_id in seen:
                    raise ValueError(f"Missing or repeated image_id: {image_id}")
                seen.add(image_id)
                issues = []
                record = normalize(graph, stats, frequencies, issues)
                out.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
                for issue in issues:
                    log.write(json.dumps(dict(image_id=image_id, **issue), ensure_ascii=False) + "\n")
                if len(seen) % 5000 == 0:
                    print(f"Processed {len(seen):,} images", flush=True)
        if not seen:
            raise ValueError("No images. Expected a JSON array.")
        stats["images"] = len(seen)
        stats["duplicates_before_mapping"] = (stats["raw_relationships"]
            - stats["invalid_relationships"] - stats["unique_before_mapping"])
        summary = {**stats, "invalid_relationships": stats["invalid_relationships"],
                   "top_20_after_mapping": frequencies.most_common(20), "mapping": GROUPS}
        (stage / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        for name in ("graphs.jsonl", "issues.jsonl", "summary.json"):
            (stage / name).replace(folder / name)
        print(json.dumps(dict(stats), indent=2))
        print("Output:", folder)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "data/raw/scene_graphs.json")
    parser.add_argument("--output", type=Path, default=ROOT / "data/processed/normalized")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--limit", type=int)
    mode.add_argument("--full", action="store_true")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    run(args)


if __name__ == "__main__":
    main()
