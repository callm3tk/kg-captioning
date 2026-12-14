"""Audit Visual Genome metadata before joining captions. No COCO files required."""
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    raw = (ROOT / "data/raw/image_data.json").read_bytes()
    records = json.loads(raw)
    groups = defaultdict(list)
    flickr = defaultdict(set)
    ids = set()
    for r in records:
        if r["image_id"] in ids:
            raise ValueError(f"Duplicate VG image_id {r['image_id']}")
        ids.add(r["image_id"])
        cid = r.get("coco_id")
        if cid is None:
            continue
        if min(cid, r["width"], r["height"]) <= 0:
            raise ValueError(f"Invalid metadata for {r['image_id']}")
        groups[cid].append(r)
        if r.get("flickr_id"):
            flickr[r["flickr_id"]].add(cid)

    rows = []
    for cid, group in sorted(groups.items()):
        if len(group) < 2:
            continue
        ratios = [r["width"] / r["height"] for r in group]
        fids = {r.get("flickr_id") for r in group}
        rows.append(dict(
            coco_id=cid,
            vg_ids="|".join(str(r["image_id"]) for r in group),
            dimensions="|".join(f"{r['width']}x{r['height']}" for r in group),
            same_flickr_id=len(fids) == 1 and None not in fids,
            same_size=len({(r["width"], r["height"]) for r in group}) == 1,
            aspect_ratio_spread=max(ratios)/min(ratios)-1,
        ))
    summary = dict(
        scope="Visual Genome image_data.json only; caption availability not checked",
        source_sha256=hashlib.sha256(raw).hexdigest(),
        vg_records=len(ids), with_coco_id=sum(map(len, groups.values())),
        unique_coco_ids=len(groups), singleton_coco_ids=len(groups)-len(rows),
        repeated_coco_ids=len(rows), max_group_size=max(map(len, groups.values()), default=0),
        repeated_with_same_flickr_id=sum(r["same_flickr_id"] for r in rows),
        repeated_with_different_size=sum(not r["same_size"] for r in rows),
        repeated_aspect_spread_above_1pct=sum(r["aspect_ratio_spread"] > .01 for r in rows),
        flickr_ids_with_multiple_coco_ids=sum(len(v)>1 for v in flickr.values()),
    )
    out = ROOT / "reports/evaluation"
    out.mkdir(parents=True, exist_ok=True)
    with (out/"repeated_coco_ids.csv").open("w", encoding="utf-8-sig", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=["coco_id","vg_ids","dimensions",
                                               "same_flickr_id","same_size","aspect_ratio_spread"])
        writer.writeheader()
        writer.writerows(rows)
    result = json.dumps(summary, indent=2)
    (out/"vg_metadata.json").write_text(result+"\n", encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
