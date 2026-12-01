"""Очистка списков и воспроизводимое разбиение 70/15/15 по породам.

Исходные фотографии остаются на месте. Все три эксперимента должны читать
одни и те же сохранённые CSV, а не создавать новое разбиение.
"""

import csv
import hashlib
import json
import random
from collections import defaultdict

from check_data import DATA_DIR, IMAGE_EXTENSIONS, PROJECT_DIR

SEED = 42


def allocate(counts, percent, target):
    """Целые квоты по классам с распределением остатка до общего target."""
    quotas = {name: count * percent // 100 for name, count in counts.items()}
    order = sorted(counts, key=lambda name: (-(counts[name] * percent % 100), name))
    remainder = target - sum(quotas.values())
    if not 0 <= remainder <= len(order):
        raise ValueError("Некорректное распределение квот")
    for name in order[:remainder]:
        quotas[name] += 1
    return quotas


def write_csv(path, rows, fields):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    audit_path = PROJECT_DIR / "results" / "data_audit.json"
    if not audit_path.is_file():
        raise SystemExit("Сначала запусти audit_data.py")
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    records = audit["images"]
    expected = {r["path"] for r in records}
    actual = {
        path.relative_to(DATA_DIR).as_posix()
        for path in DATA_DIR.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    }
    if expected != actual or len(expected) != len(records):
        raise SystemExit("Список фотографий изменился. Сначала повтори audit_data.py")

    print("Проверяем, что файлы не изменились после проверки...", flush=True)
    for record in records:
        path = DATA_DIR / record["path"]
        if "file_sha256" not in record or hashlib.sha256(path.read_bytes()).hexdigest() != record["file_sha256"]:
            raise SystemExit(f"Изменился файл {record['path']}. Повтори audit_data.py")

    groups = defaultdict(list)
    excluded = []
    for record in records:
        if record["valid"]:
            groups[record["pixels_sha256"]].append(record)
        else:
            excluded.append({"path": record["path"], "reason": "unreadable", "kept_path": ""})

    retained = []
    same_label_removed = 0
    conflicting_removed = 0
    for digest in sorted(groups):
        group = sorted(groups[digest], key=lambda record: record["path"])
        if len({record["class_folder"] for record in group}) > 1:
            for record in group:
                excluded.append({"path": record["path"], "reason": "conflicting_labels", "kept_path": ""})
                conflicting_removed += 1
        else:
            retained.append(group[0])
            for record in group[1:]:
                excluded.append({"path": record["path"], "reason": "exact_duplicate", "kept_path": group[0]["path"]})
                same_label_removed += 1

    classes = sorted({record["class_folder"] for record in records})
    if len(classes) != 120:
        raise SystemExit(f"Ожидалось 120 пород, обнаружено {len(classes)}")
    class_to_idx = {name: index for index, name in enumerate(classes)}
    by_class = {name: [] for name in classes}
    for record in retained:
        by_class[record["class_folder"]].append(record)
    counts = {name: len(items) for name, items in by_class.items()}
    if min(counts.values()) < 7:
        raise SystemExit("В одной из пород слишком мало изображений для трёх выборок")

    total = len(retained)
    train_target = (total * 70 + 50) // 100
    val_target = (total * 15 + 50) // 100
    train_counts = allocate(counts, 70, train_target)
    val_counts = allocate(counts, 15, val_target)
    splits = {"train": [], "validation": [], "test": []}
    per_class = {}
    generator = random.Random(SEED)
    for name in classes:
        items = sorted(by_class[name], key=lambda record: record["path"])
        generator.shuffle(items)
        a = train_counts[name]
        b = a + val_counts[name]
        pieces = {"train": items[:a], "validation": items[a:b], "test": items[b:]}
        per_class[name] = {key: len(piece) for key, piece in pieces.items()}
        assert all(per_class[name].values()), f"Порода отсутствует в одной из частей: {name}"
        for key, piece in pieces.items():
            for record in piece:
                splits[key].append({
                    "path": record["path"],
                    "class_id": class_to_idx[name],
                    "class_name": name,
                    "pixels_sha256": record["pixels_sha256"],
                })

    # Независимые проверки списков: пути, метки и точные копии.
    all_paths = [row["path"] for split in splits.values() for row in split]
    all_hashes = [row["pixels_sha256"] for split in splits.values() for row in split]
    assert len(all_paths) == len(set(all_paths)) == total
    assert len(all_hashes) == len(set(all_hashes)) == total
    assert set(all_paths).isdisjoint(row["path"] for row in excluded)
    assert len(all_paths) + len(excluded) == len(records)
    assert len(splits["train"]) == train_target
    assert len(splits["validation"]) == val_target
    assert all(len({r["class_id"] for r in split}) == 120 for split in splits.values())

    output_dir = PROJECT_DIR / "splits"
    output_dir.mkdir(exist_ok=True)
    for key, rows in splits.items():
        write_csv(output_dir / f"{key}.csv", rows, ["path", "class_id", "class_name", "pixels_sha256"])
    write_csv(output_dir / "excluded.csv", sorted(excluded, key=lambda row: row["path"]), ["path", "reason", "kept_path"])
    (output_dir / "class_to_idx.json").write_text(json.dumps(class_to_idx, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    summary = {
        "seed": SEED,
        "source_images": len(records),
        "removed_same_label_exact_copies": same_label_removed,
        "excluded_conflicting_label_images": conflicting_removed,
        "excluded_unreadable_images": len(audit["invalid_images"]),
        "retained_images": total,
        "classes": len(classes),
        "splits": {
            key: {"images": len(rows), "percent": round(len(rows) / total * 100, 4), "classes": len({row["class_id"] for row in rows})}
            for key, rows in splits.items()
        },
        "per_class": per_class,
        "audit_sha256": hashlib.sha256(audit_path.read_bytes()).hexdigest(),
        "checks": {"no_path_overlap": True, "no_exact_pixel_duplicates": True, "all_classes_in_each_split": True, "excluded_files_not_used": True},
        "policy": "Keep lexicographically first exact RGB copy within one class; exclude every image in exact RGB groups with conflicting classes. No source files deleted.",
        "near_duplicates_checked": False,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("\nРАЗДЕЛЕНИЕ ЗАВЕРШЕНО")
    print("Исходных изображений:", len(records))
    print("Не используем лишних копий с одинаковой меткой:", same_label_removed)
    print("Не используем фотографий с противоречивыми метками:", conflicting_removed)
    print("Осталось для экспериментов:", total)
    for key, info in summary["splits"].items():
        print(f"{key}: {info['images']} изображений ({info['percent']:.2f}%), пород: {info['classes']}")
    print("Пересечений и точных копий между частями нет.")
    print("Списки сохранены в папке splits. Исходные фотографии не удалены.")


if __name__ == "__main__":
    main()
