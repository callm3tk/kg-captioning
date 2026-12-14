"""Paths and I/O for offline VG–COCO evaluation. Never imported by generation."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'data/raw'
VG = RAW / 'image_data.json'
GRAPH = ROOT / 'data/processed/normalized/full/graphs.jsonl'
CAPS = [RAW / f'coco/captions_{s}2014.json' for s in ('train', 'val')]
MANIFEST = ROOT / 'data/manifests/dataset_manifest.json'
FROZEN = ROOT / 'data/processed/alignment'
OUT = ROOT / 'data/processed/evaluation'
REPORT = ROOT / 'reports/evaluation'


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False)+'\n', encoding='utf8')


def verify_inputs():
    files = json.loads(MANIFEST.read_bytes())['files']
    for p in [VG, GRAPH, RAW / 'scene_graphs.json', *CAPS]:
        with p.open('rb') as f:
            if hashlib.file_digest(f, 'sha256').hexdigest() != files[p.relative_to(ROOT).as_posix()]['sha256']:
                raise ValueError(f'Input changed: {p.name}')


if __name__ == '__main__':
    verify_inputs()
    print('Verified VG, normalized KG and COCO Captions inputs.')
