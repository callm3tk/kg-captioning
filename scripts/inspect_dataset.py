from pathlib import Path
import ijson
import json

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"

FILES = [
    "image_data.json",
    "region_descriptions.json",
    "region_graphs.json",
    "scene_graphs.json"
]


def inspect_file(filename):
    path = RAW_DIR / filename

    if not path.exists():
        print(f"Không tìm thấy {filename}")
        return

    print("=" * 60)
    print(f"FILE: {filename}")
    print(f"Dung lượng: {path.stat().st_size / (1024**3):.3f} GB")

    with path.open("rb") as file:
        records = ijson.items(file, "item")
        first_record = next(records, None)

    if first_record is None:
        print("Không có dữ liệu")
        return

    print("Các trường dữ liệu:")
    print(list(first_record.keys()))

    print("Dữ liệu mẫu:")
    print(json.dumps(first_record, indent=2, ensure_ascii=False,
                     default=str)[:3000])


if __name__ == "__main__":
    for filename in FILES:
        inspect_file(filename)