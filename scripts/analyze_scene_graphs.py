"""Task 2.3: stream Visual Genome scene graphs and report raw vs distinct triples."""
import argparse
import csv
import json
from collections import Counter
from itertools import islice
from pathlib import Path

import ijson


def labels(value):
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list):
        return []
    return list(dict.fromkeys(" ".join(s.lower().split()) for s in value
                              if isinstance(s, str) and s.strip()))


def analyze(records):
    stats = Counter(dict.fromkeys([
        "records", "missing_image_id", "duplicate_image_records", "objects",
        "missing_object_id", "duplicate_object_ids", "unlabeled_objects",
        "objects_with_attributes", "raw_relationships", "invalid_relationships",
        "duplicate_triples", "unique_valid_triples", "images_with_repeated_labels",
        "images_with_multiple_person_candidates", "images_with_different_degrees",
        "images_without_valid_triples"
    ], 0))
    seen_images = set()
    objects, attributes, raw, unique = Counter(), Counter(), Counter(), Counter()
    examples = []
    people = {"person", "man", "woman", "boy", "girl", "child", "lady", "guy"}
    for graph in records:
        stats["records"] += 1
        image_id = graph.get("image_id")
        if image_id is None:
            stats["missing_image_id"] += 1
            continue
        if image_id in seen_images:
            stats["duplicate_image_records"] += 1
            continue
        seen_images.add(image_id)
        if len(seen_images) % 5000 == 0:
            print(f"Processed {len(seen_images):,} images...", flush=True)
        nodes = graph.get("objects") or []
        edges = graph.get("relationships") or []
        if not isinstance(nodes, list) or not isinstance(edges, list):
            raise ValueError(f"Unexpected graph structure for image {image_id}")
        ids = Counter(node.get("object_id") for node in nodes)
        stats["objects"] += len(nodes)
        stats["missing_object_id"] += ids.pop(None, 0)
        stats["duplicate_object_ids"] += sum(n - 1 for n in ids.values())
        degree = {key: 0 for key, n in ids.items() if n == 1}
        names_in_image = Counter()
        person_count = 0
        for node in nodes:
            names = labels(node.get("names")) or labels(node.get("name"))
            if names:
                objects[names[0]] += 1
                if node.get("object_id") in degree:
                    names_in_image[names[0]] += 1
                    person_count += bool(people.intersection(names))
            else:
                stats["unlabeled_objects"] += 1
            attrs = labels(node.get("attributes"))
            attributes.update(attrs)
            stats["objects_with_attributes"] += bool(attrs)
        stats["images_with_repeated_labels"] += any(n > 1 for n in names_in_image.values())
        stats["images_with_multiple_person_candidates"] += person_count >= 2
        triples = {}
        for edge in edges:
            stats["raw_relationships"] += 1
            subject = edge.get("subject_id")
            target = edge.get("object_id")
            predicates = labels(edge.get("predicate"))
            if predicates:
                raw[predicates[0]] += 1
            if not predicates or subject not in degree or target not in degree:
                stats["invalid_relationships"] += 1
                continue
            key = (subject, predicates[0], target)
            if key in triples:
                stats["duplicate_triples"] += 1
                if len(examples) < 10:
                    examples.append({"image_id": image_id, "triple": key,
                                     "ids": [triples[key], edge.get("relationship_id")]})
                continue
            triples[key] = edge.get("relationship_id")
            unique[predicates[0]] += 1
            degree[subject] += 1
            degree[target] += 1
        stats["unique_valid_triples"] += len(triples)
        stats["images_without_valid_triples"] += not triples
        stats["images_with_different_degrees"] += len(set(degree.values())) > 1
    count = len(seen_images)
    if not count:
        raise ValueError("No graph with an image_id found. Check the input JSON array.")
    summary = dict(stats, images=count, duplicate_examples=examples,
                   objects_per_image=round(stats["objects"] / count, 3),
                   unique_triples_per_image=round(stats["unique_valid_triples"] / count, 3))
    return summary, {"objects": objects, "attributes": attributes,
                     "predicates_raw": raw, "predicates_unique": unique}


def main():
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=root / "data/raw/scene_graphs.json")
    parser.add_argument("--output", type=Path, default=root / "reports")
    parser.add_argument("--limit", type=int, help="Read only the first N records")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if not args.input.is_file():
        parser.error(f"File not found: {args.input}")
    with args.input.open("rb") as stream:
        summary, tables = analyze(islice(ijson.items(stream, "item"), args.limit))
    folder = args.output / (f"first_{args.limit}" if args.limit else "full")
    folder.mkdir(parents=True, exist_ok=True)
    report = folder / "summary.json"
    report.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    for name, frequencies in tables.items():
        with (folder / f"{name}.csv").open("w", encoding="utf-8-sig", newline="") as out:
            writer = csv.writer(out)
            writer.writerow(["label", "count"])
            writer.writerows(frequencies.most_common())
    for key, value in summary.items():
        if key != "duplicate_examples":
            print(f"{key}: {value}")
    print("Top 10 distinct-triple predicates:", tables["predicates_unique"].most_common(10))
    print("Reports:", folder)


if __name__ == "__main__":
    main()