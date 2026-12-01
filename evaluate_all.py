"""Итоговая проверка лучших моделей A, B и C на test, без обучения."""

import argparse
import csv
import hashlib
import json
import math
import os
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".matplotlib"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch import nn

from data import make_loader
from metrics import calculate_metrics, update_confusion
from scratch_model import create_scratch_model

RUNS = [
    ("A", "Pretrained + Adam", "pretrained_adam"),
    ("B", "Pretrained + AdaSmoothDelta", "pretrained_adasmoothdelta_server"),
    ("C", "From scratch + Adam", "scratch_adam_server"),
]


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_best(folder, continued=False):
    checkpoint = torch.load(folder / "best.pth", map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    if config.get("debug"):
        raise ValueError(f"{folder}: сохранение пробного запуска")
    for name in ["fractalnet_source.py", "data.py", "metrics.py",
                 "splits/class_to_idx.json", "splits/train.csv", "splits/validation.csv"]:
        if digest(ROOT / name) != config["fingerprints"][name]:
            raise ValueError(f"{folder}: изменился файл {name}")
    with (folder / "history.csv").open() as stream:
        history = list(csv.DictReader(stream))
    expected_epochs = 10
    if continued:
        completion = json.loads((folder / "completion.json").read_text())
        expected_epochs = completion["last_epoch"]
        if completion["reason"] not in {"early_stopping", "epoch_limit"}:
            raise ValueError(f"{folder}: неизвестная причина завершения")
        if completion["best_epoch"] != checkpoint["epoch"]:
            raise ValueError(f"{folder}: выбранная эпоха отличается от completion.json")
    if [int(row["epoch"]) for row in history] != list(range(1, expected_epochs + 1)):
        raise ValueError(f"{folder}: история эпох неполна или нарушен порядок")
    selected = max(history, key=lambda row: float(row["val_f1_macro"]))
    if int(selected["epoch"]) != checkpoint["epoch"]:
        raise ValueError(f"{folder}: best.pth не соответствует выбранной эпохе")
    if not math.isclose(float(selected["val_f1_macro"]),
                        checkpoint["validation"]["f1_macro"], abs_tol=1e-12):
        raise ValueError(f"{folder}: показатели best.pth и истории различаются")
    return checkpoint


def save_details(output, matrix, predictions, names):
    write_csv(output / "predictions.csv", predictions)
    with (output / "confusion_matrix.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["true/predicted"] + names)
        writer.writerows([[name] + row for name, row in zip(names, matrix.tolist())])
    values = matrix.double()
    tp = values.diag()
    precision = tp / values.sum(0).clamp_min(1)
    recall = tp / values.sum(1).clamp_min(1)
    f1 = 2 * precision * recall / (precision + recall).clamp_min(1e-15)
    write_csv(output / "per_class.csv", [
        {"class_id": i, "class_name": names[i], "support": int(values[i].sum()),
         "precision": precision[i].item(), "recall": recall[i].item(), "f1": f1[i].item()}
        for i in range(len(names))
    ])
    fig, ax = plt.subplots(figsize=(10, 9))
    normalized = values / values.sum(1, keepdim=True).clamp_min(1)
    picture = ax.imshow(normalized.numpy(), vmin=0, vmax=1, cmap="Blues")
    ax.set(xlabel="Predicted class ID", ylabel="True class ID",
           title="Test confusion matrix (row-normalized)")
    fig.colorbar(picture, ax=ax, label="Fraction of images in true class")
    fig.tight_layout()
    fig.savefig(output / "confusion_matrix.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["mps", "cpu", "cuda:0"], default="mps")
    parser.add_argument("--continued", action="store_true", help="Проверить модели после продолжения обучения")
    parser.add_argument("--check-only", action="store_true", help="Проверить сохранения без доступа к test")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(42)
    if args.device == "cuda:0":
        if not torch.cuda.is_available():
            parser.error("CUDA недоступна")
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    runs = [(code, label, f"continued_{code}") for code, label, _ in RUNS] if args.continued else RUNS
    # Сначала проверяем ВСЕ три сохранения, затем обращаемся к test.
    model = create_scratch_model()
    for code, label, folder in runs:
        checkpoint = load_best(ROOT / "runs" / folder, args.continued)
        model.load_state_dict(checkpoint["model_state"], strict=True)
        print(f"{code}: сохранение проверено, лучшая эпоха {checkpoint['epoch']}", flush=True)
    if args.check_only:
        print("Все три сохранения исправны. Test не использовался.")
        return
    if args.device == "mps" and not torch.backends.mps.is_available():
        parser.error("Ускорение MPS недоступно. Запусти из терминала Mac или выбери --device cpu.")
    output = (args.output or ROOT / "results" / ("final_test_continued" if args.continued else "final_test")).resolve()
    if output.exists() and any(output.iterdir()):
        parser.error("Папка результатов уже заполнена. Выбери новую через --output.")
    output.mkdir(parents=True, exist_ok=True)
    loader = make_loader("test", batch_size=4, seed=42)
    names = [loader.dataset.idx_to_class[i] for i in range(120)]
    device = torch.device(args.device)
    criterion = nn.CrossEntropyLoss(reduction="sum")
    summaries = []
    for code, label, folder in runs:
        checkpoint = load_best(ROOT / "runs" / folder, args.continued)
        model.cpu().load_state_dict(checkpoint["model_state"], strict=True)
        model.to(device).eval()
        target = output / code
        target.mkdir()
        matrix = torch.zeros(120, 120, dtype=torch.int64)
        predictions, loss_sum, offset = [], 0.0, 0
        start = time.perf_counter()
        print(f"\n{code}: {label}. Проверяем {len(loader.dataset)} фотографий.", flush=True)
        with torch.inference_mode():
            for step, (images, labels) in enumerate(loader, 1):
                logits = model(images.to(device))
                loss_sum += criterion(logits, labels.to(device)).item()
                probabilities, guessed = logits.softmax(1).max(1)
                if not math.isfinite(loss_sum):
                    raise RuntimeError("Некорректная потеря при проверке")
                update_confusion(matrix, labels, guessed)
                for truth, guess, probability in zip(labels.tolist(), guessed.cpu().tolist(), probabilities.cpu().tolist()):
                    predictions.append({"path": loader.dataset.rows[offset]["path"],
                                        "true_class_id": truth, "predicted_class_id": guess,
                                        "confidence": probability})
                    offset += 1
                if step % 100 == 0 or step == len(loader):
                    print(f"  Проверено {offset}/{len(loader.dataset)}", flush=True)
        assert offset == len(loader.dataset) == int(matrix.sum())
        summary = {"experiment": code, "description": label,
                   "best_epoch": checkpoint["epoch"], "test_images": offset,
                   "test_loss": loss_sum / offset, **calculate_metrics(matrix)}
        metadata = {**summary, "seconds": time.perf_counter() - start,
                    "checkpoint_sha256": digest(ROOT / "runs" / folder / "best.pth"),
                    "test_split_sha256": digest(ROOT / "splits" / "test.csv"),
                    "class_mapping_sha256": digest(ROOT / "splits" / "class_to_idx.json"),
                    "evaluator_sha256": digest(Path(__file__)),
                    "torch": str(torch.__version__), "device": str(device),
                    "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                    "continued": args.continued,
                    "selection": "highest validation macro F1, first epoch wins ties",
                    "macro_classes": 120, "zero_division": 0}
        (target / "metrics.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2))
        save_details(target, matrix, predictions, names)
        summaries.append(summary)
        write_csv(output / "comparison.csv", summaries)
        print(f"{code}: test accuracy={summary['accuracy']:.2%}; F1={summary['f1_macro']:.4f}", flush=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, key in zip(axes, ["accuracy", "f1_macro"]):
        ax.bar([r["experiment"] for r in summaries], [r[key] for r in summaries])
        ax.set(title=f"Test {key}", ylim=(0, 1), xlabel="Experiment")
    fig.tight_layout()
    fig.savefig(output / "comparison.png", dpi=160)
    plt.close(fig)
    print(f"\nПРОВЕРКА ВСЕХ МОДЕЛЕЙ ЗАВЕРШЕНА. Результаты: {output}", flush=True)


if __name__ == "__main__":
    main()
