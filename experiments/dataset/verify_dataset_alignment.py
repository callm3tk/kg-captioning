"""Verify evaluation references against COCO and the preserved VG join. Read only."""
import json
from pathlib import Path
from experiments.dataset.prepare_alignment import CAPS, FROZEN, OUT, verify_inputs


def rows(path):
    with path.open('rb') as stream:
        for line in stream:
            yield json.loads(line)


def references(images, sources):
    """Only evaluation consumes reference text. Preserve repeated texts with distinct IDs."""
    pairs = {}
    seen = set()
    for image in images:
        cid, vg = image['coco_id'], image['vg_image_id']
        if cid in pairs or vg in seen:
            raise ValueError('Ambiguous VG/COCO mapping')
        pairs[cid] = (vg, image['coco_split'], image['caption_count'])
        seen.add(vg)
    ids = set()
    for source in sources:
        split = source.stem.split('_')[1]
        annotations = json.loads(source.read_bytes())['annotations']
        for annotation in annotations:
            cid = annotation['image_id']
            if cid not in pairs:
                continue
            vg, expected, count = pairs[cid]
            key = annotation['id']
            text = annotation['caption']
            if split != expected or key in ids or count <= 0 or not isinstance(text, str):
                raise ValueError(f'Invalid caption ID or split: {key}')
            ids.add(key)
            pairs[cid] = vg, expected, count-1
            yield dict(vg_image_id=vg, coco_id=cid, coco_split=split, caption_id=key, caption=text)
    if not pairs or any(count for _, _, count in pairs.values()):
        raise ValueError('Incomplete COCO references')


def build_references():
    """Populate missing COCO references without replacing frozen entity annotations."""
    from tempfile import TemporaryDirectory
    from shutil import copyfile

    FROZEN.mkdir(parents=True, exist_ok=True)
    images = FROZEN / 'matched_images.jsonl'
    captions = FROZEN / 'matched_captions.jsonl'
    rebuilt = OUT / 'matched_images.jsonl'
    if images.exists() and list(rows(images)) != list(rows(rebuilt)):
        raise ValueError('Rebuilt mapping differs from frozen mapping')
    with TemporaryDirectory(dir=FROZEN) as tmp:
        stage = Path(tmp)
        if not captions.exists():
            with (stage / captions.name).open('w', encoding='utf8') as stream:
                for record in references(rows(rebuilt), CAPS):
                    print(json.dumps(record, ensure_ascii=False), file=stream)
            (stage / captions.name).replace(captions)
        if not images.exists():
            copyfile(rebuilt, stage / images.name)
            (stage / images.name).replace(images)


def verify():
    verify_inputs()
    images = list(rows(FROZEN / 'matched_images.jsonl'))
    rebuilt = OUT / 'matched_images.jsonl'
    if rebuilt.exists() and list(rows(rebuilt)) != images:
        raise ValueError('Rebuilt mapping differs from frozen mapping')
    expected = {r['caption_id']: r for r in references(images, CAPS)}
    total = len(expected)
    for row in rows(FROZEN / 'matched_captions.jsonl'):
        ref = expected.pop(row['caption_id'], None)
        if ref is None or any(row[k] != v for k, v in ref.items()):
            raise ValueError(f"Reference mismatch: {row['caption_id']}")
    if expected:
        raise ValueError('Missing reference captions')
    print(f'Verified {len(images)} VG–COCO images, {total} references including exact text.')


if __name__ == '__main__':
    verify()
