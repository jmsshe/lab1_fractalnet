"""Проверка чтения и точных дубликатов. Исходные фотографии не изменяются."""

import hashlib
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

from check_data import DATA_DIR, IMAGE_EXTENSIONS, PROJECT_DIR


def inspect_image(path):
    record = {
        "path": path.relative_to(DATA_DIR).as_posix(),
        "class_folder": path.parent.relative_to(DATA_DIR).as_posix(),
    }
    try:
        record["file_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        # Проверяем структуру файла и затем полностью декодируем изображение.
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            image.load()
            record["width"], record["height"] = image.size
            record["mode"] = image.mode
            rgb = image.convert("RGB")
            signature = hashlib.sha256()
            signature.update(f"RGB:{rgb.width}:{rgb.height}:".encode("ascii"))
            signature.update(rgb.tobytes())
            record["pixels_sha256"] = signature.hexdigest()
        record["valid"] = True
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as error:
        record["valid"] = False
        record["error"] = f"{type(error).__name__}: {error}"
    return record


def duplicate_groups(records, key):
    groups = defaultdict(list)
    for record in records:
        if key in record:
            groups[record[key]].append(record)
    return [items for items in groups.values() if len(items) > 1]


def main():
    paths = sorted(
        path for path in DATA_DIR.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not paths:
        raise SystemExit(f"Нет фотографий в {DATA_DIR}")

    print(f"Проверяем {len(paths)} изображений. Файлы не изменяются.", flush=True)
    records = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for number, record in enumerate(pool.map(inspect_image, paths), 1):
            records.append(record)
            if number % 2000 == 0 or number == len(paths):
                print(f"Проверено: {number} из {len(paths)}", flush=True)

    valid = [record for record in records if record["valid"]]
    invalid = [record for record in records if not record["valid"]]
    byte_groups = duplicate_groups(valid, "file_sha256")
    pixel_groups = duplicate_groups(valid, "pixels_sha256")
    conflicts = [
        group for group in pixel_groups
        if len({record["class_folder"] for record in group}) > 1
    ]
    counts = Counter(record["class_folder"] for record in valid)
    summary = {
        "total_files": len(records),
        "valid_files": len(valid),
        "invalid_files": len(invalid),
        "class_folders_total": len({record["class_folder"] for record in records}),
        "class_folders_with_valid_images": len(counts),
        "identical_file_groups": len(byte_groups),
        "identical_rgb_image_groups": len(pixel_groups),
        "extra_exact_rgb_copies": sum(len(group) - 1 for group in pixel_groups),
        "duplicate_groups_with_conflicting_labels": len(conflicts),
        "minimum_images_per_class": min(counts.values(), default=0),
        "maximum_images_per_class": max(counts.values(), default=0),
    }
    report = {
        "summary": summary,
        "method": "Pillow verify and full decode; SHA-256 of file bytes and full-resolution RGB pixels with dimensions",
        "scope": "Detects exact file or decoded RGB duplicates; does not detect all near-duplicates or verify breed labels.",
        "class_counts": dict(sorted(counts.items())),
        "invalid_images": invalid,
        "identical_file_groups": [[r["path"] for r in group] for group in byte_groups],
        "identical_rgb_image_groups": [[r["path"] for r in group] for group in pixel_groups],
        "conflicting_label_groups": [[r["path"] for r in group] for group in conflicts],
        "images": records,
    }
    output_dir = PROJECT_DIR / "results"
    output_dir.mkdir(exist_ok=True)
    report_path = output_dir / "data_audit.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print("\nПРОВЕРКА ЗАВЕРШЕНА")
    print("Всего изображений:", summary["total_files"])
    print("Успешно открываются:", summary["valid_files"])
    print("Не удалось открыть:", summary["invalid_files"])
    print("Пород с исправными изображениями:", summary["class_folders_with_valid_images"])
    print("Групп одинаковых файлов:", summary["identical_file_groups"])
    print("Групп изображений с одинаковыми RGB-пикселями:", summary["identical_rgb_image_groups"])
    print("Лишних точных копий:", summary["extra_exact_rgb_copies"])
    print("Групп копий с разными метками пород:", summary["duplicate_groups_with_conflicting_labels"])
    print("Отчёт сохранён:", report_path)
    print("Похожие, но не полностью одинаковые снимки эта проверка не обнаруживает.")


if __name__ == "__main__":
    main()
