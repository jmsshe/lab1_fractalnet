"""Эксперимент A: предобученная FractalNet + Adam, без доступа к test."""

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import random
import time
from itertools import islice
from pathlib import Path

import numpy as np
import torch
from torch import nn

from data import IMAGE_SIZE, MEAN, STD, PROJECT_DIR, make_loader
from main import create_model
from metrics import calculate_metrics, update_confusion
from plot_history import plot_history


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic_torch_save(value, path):
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def write_history(history, path):
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    os.replace(temporary, path)


def synchronize(device):
    if device.type == "mps":
        torch.mps.synchronize()


def run_epoch(model, loader, device, criterion, optimizer=None, limit=None):
    training = optimizer is not None
    model.train(training)
    matrix = torch.zeros(120, 120, dtype=torch.int64)
    loss_sum, count = 0.0, 0
    batches = len(loader) if limit is None else min(limit, len(loader))
    phase = "Обучение" if training else "Валидация"
    start = time.perf_counter()
    with torch.set_grad_enabled(training):
        for step, (images, labels) in enumerate(islice(loader, batches), 1):
            images, labels = images.to(device), labels.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss_value = loss.detach().item()
            if not math.isfinite(loss_value):
                raise RuntimeError(f"{phase}: некорректный loss на пакете {step}")
            if training:
                loss.backward()
                optimizer.step()
            loss_sum += loss_value * labels.numel()
            count += labels.numel()
            update_confusion(matrix, labels, outputs.detach().argmax(dim=1))
            if step % 100 == 0 or step == batches:
                synchronize(device)
                elapsed = time.perf_counter() - start
                remaining = elapsed / step * (batches - step) / 60
                print(f"  {phase}: {step}/{batches} пакетов; средний loss={loss_sum/count:.4f}; осталось около {remaining:.1f} мин", flush=True)
    if count == 0:
        raise RuntimeError("Выборка пуста")
    return {"loss": loss_sum / count, **calculate_metrics(matrix)}, count


def capture_rng(train_loader, validation_loader, device):
    state = {
        "torch": torch.get_rng_state(),
        "python": random.getstate(),
        "train_loader": train_loader.generator.get_state(),
        "validation_loader": validation_loader.generator.get_state(),
    }
    if device.type == "mps":
        state["mps"] = torch.mps.get_rng_state().cpu()
    return state


def restore_rng(state, train_loader, validation_loader, device):
    torch.set_rng_state(state["torch"])
    random.setstate(state["python"])
    train_loader.generator.set_state(state["train_loader"])
    validation_loader.generator.set_state(state["validation_loader"])
    if device.type == "mps":
        torch.mps.set_rng_state(state["mps"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "mps"], default="mps")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=0.0001)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run-dir", type=Path, default=PROJECT_DIR / "runs" / "pretrained_adam")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--debug", action="store_true", help="Только 2 пакета train и 2 validation; не итоговый эксперимент")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.lr <= 0 or not math.isfinite(args.lr):
        parser.error("epochs, batch-size и lr должны быть положительными")
    if args.device == "mps" and not torch.backends.mps.is_available():
        parser.error("MPS недоступен этому запуску. Запусти из своего терминала или выбери --device cpu")
    if args.debug and args.run_dir.resolve() == (PROJECT_DIR / "runs" / "pretrained_adam").resolve():
        parser.error("Для --debug укажи отдельный --run-dir, чтобы не смешивать проверку с экспериментом")
    run_dir = args.run_dir.resolve()
    last_path = run_dir / "last.pth"
    if args.resume and not last_path.is_file():
        parser.error("Нет last.pth для продолжения")
    if not args.resume and run_dir.exists() and any(run_dir.iterdir()):
        parser.error("Папка запуска уже содержит файлы. Для продолжения добавь --resume или выбери другой --run-dir")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.set_num_threads(2)
    device = torch.device(args.device)
    train_loader = make_loader("train", args.batch_size, args.seed)
    validation_loader = make_loader("validation", args.batch_size, args.seed)
    config = {
        "experiment": "A: pretrained FractalNet + Adam",
        "initialization": "ImageNet100 pretrained weights",
        "optimizer": "Adam", "lr": args.lr, "betas": [0.9, 0.999], "eps": 1e-8,
        "weight_decay": 0, "scheduler": None, "loss": "CrossEntropyLoss",
        "batch_size": args.batch_size, "seed": args.seed, "device": str(device),
        "image_size": IMAGE_SIZE, "mean": MEAN, "std": STD,
        "all_layers_trainable": True, "drop_path": False,
        "architecture_source": "ABrain-One/nn-dataset FractalNet, 5 blocks, 3 columns",
        "train_transform": "RandomResizedCrop(160, scale=(0.5,1.0)), RandomHorizontalFlip(0.5), ToTensor, Normalize",
        "eval_transform": "Resize(184), CenterCrop(160), ToTensor, Normalize",
        "best_model_selection": "highest validation macro F1; first epoch wins ties",
        "macro_classes": 120, "zero_division": 0, "debug": args.debug,
        "torch": torch.__version__, "python": platform.python_version(),
        "hardware": platform.platform(), "machine": platform.machine(),
        "fingerprints": {name: file_hash(PROJECT_DIR / name) for name in [
            "FractalNet.pth", "fractalnet_source.py", "main.py", "data.py", "metrics.py", "train.py", "plot_history.py",
            "splits/train.csv", "splits/validation.csv", "splits/class_to_idx.json",
        ]},
    }
    # Храним только JSON-типы, чтобы сравнение после чтения было однозначным.
    config = json.loads(json.dumps(config))
    checkpoint = None
    if args.resume:
        checkpoint = torch.load(last_path, map_location="cpu", weights_only=True)
        if checkpoint["config"] != config:
            parser.error("Настройки, код или списки данных отличаются от сохранённого запуска")
    model = create_model()
    if checkpoint:
        model.load_state_dict(checkpoint["model_state"], strict=True)
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss()
    history, best_score, best_epoch, first_epoch = [], -1.0, 0, 1
    if checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        history = checkpoint["history"]
        best_score, best_epoch = checkpoint["best_score"], checkpoint["best_epoch"]
        first_epoch = checkpoint["epoch"] + 1
        restore_rng(checkpoint["rng"], train_loader, validation_loader, device)
        del checkpoint
    if first_epoch > args.epochs:
        print("Запрошенные эпохи уже выполнены. История:", run_dir / "history.csv")
        return
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Эксперимент A. Устройство: {device.type.upper()}. Эпохи: {first_epoch}–{args.epochs}.", flush=True)
    print(f"Train: {len(train_loader.dataset)}; validation: {len(validation_loader.dataset)}. Test не используется.", flush=True)
    if args.debug:
        print("ТЕХНИЧЕСКАЯ ПРОВЕРКА: только два пакета каждой части за эпоху.", flush=True)
    for epoch in range(first_epoch, args.epochs + 1):
        synchronize(device)
        start = time.perf_counter()
        print(f"\nЭПОХА {epoch}/{args.epochs}", flush=True)
        limit = 2 if args.debug else None
        train, train_count = run_epoch(model, train_loader, device, criterion, optimizer, limit)
        validation, val_count = run_epoch(model, validation_loader, device, criterion, limit=limit)
        synchronize(device)
        row = {
            "epoch": epoch,
            **{f"train_{key}": value for key, value in train.items()},
            **{f"val_{key}": value for key, value in validation.items()},
            "train_images": train_count, "val_images": val_count,
            "seconds": time.perf_counter() - start,
        }
        history.append(row)
        if validation["f1_macro"] > best_score:
            best_score, best_epoch = validation["f1_macro"], epoch
            atomic_torch_save({"model_state": model.state_dict(), "epoch": epoch, "validation": validation, "config": config}, run_dir / "best.pth")
        # Продолжение идёт с конца последней полностью завершённой эпохи.
        atomic_torch_save({
            "model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
            "epoch": epoch, "history": history, "best_score": best_score,
            "best_epoch": best_epoch, "config": config,
            "rng": capture_rng(train_loader, validation_loader, device),
        }, last_path)
        write_history(history, run_dir / "history.csv")
        plot_history(run_dir)
        print(f"Итог: train loss={train['loss']:.4f}; validation loss={validation['loss']:.4f}; validation accuracy={validation['accuracy']:.2%}; macro F1={validation['f1_macro']:.4f}", flush=True)
        print(f"Сохранено. Лучшая эпоха: {best_epoch}. Время эпохи: {row['seconds']/60:.1f} мин.", flush=True)
    print("\nОБУЧЕНИЕ ЗАВЕРШЕНО. Результаты:", run_dir, flush=True)
    print("Тестовая выборка не использовалась. Итоговую оценку выполним отдельно.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nОбучение остановлено. Для продолжения с конца последней сохранённой эпохи используй --resume.")
