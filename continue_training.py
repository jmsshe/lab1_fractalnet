"""Продолжение A/B/C с сохранением первого этапа и ранней остановкой."""

import argparse
import json
import math
import platform
import random
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from adasmoothdelta import AdaSmoothDelta
from data import PROJECT_DIR, make_loader
from plot_history import plot_history
from scratch_model import create_scratch_model
from train import atomic_torch_save, capture_rng, file_hash, restore_rng, run_epoch, write_history

SOURCES = {"A": "pretrained_adam_import", "B": "pretrained_adasmoothdelta", "C": "scratch_adam"}


def stopping_count(history):
    best, stale = -1.0, 0
    for row in history:
        score = float(row["val_f1_macro"])
        if score > best:
            best, stale = score, 0
        else:
            stale += 1
    return best, stale


def restore(saved, model, optimizer, train_loader, val_loader, device):
    model.load_state_dict(saved["model_state"], strict=True)
    optimizer.load_state_dict(saved["optimizer_state"])
    restore_rng(saved["rng"], train_loader, val_loader, torch.device("cpu"))
    if device.type == "cuda" and "cuda" in saved["rng"]:
        torch.cuda.set_rng_state(saved["rng"]["cuda"], device)
    # A переезжает с MPS: CUDA RNG задаётся seed, MPS RNG не переносится.


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", choices=list(SOURCES), required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()
    if args.epochs < 11 or args.patience < 1:
        parser.error("Нужны epochs >= 11 и patience >= 1")
    device = torch.device(args.device)
    if device.type not in {"cpu", "cuda"}:
        parser.error("Поддерживаются cpu и cuda")
    torch.set_num_threads(4)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            parser.error("CUDA недоступна")
        torch.cuda.set_device(device)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    source = PROJECT_DIR / "runs" / SOURCES[args.experiment]
    run_dir = PROJECT_DIR / "runs" / (("check_continue_" if args.debug else "continued_") + args.experiment)
    parent = torch.load(source / "last.pth", map_location="cpu", weights_only=True)
    if parent["epoch"] != 10 or len(parent["history"]) != 10 or parent["config"].get("debug"):
        raise ValueError("Ожидалось полное сохранение после 10 эпох")
    for name, expected in parent["config"]["fingerprints"].items():
        if file_hash(PROJECT_DIR / name) != expected:
            raise ValueError(f"Исходный код или разбиение изменились: {name}")
    reference = parent["config"]
    seed = reference["seed"]
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    model = create_scratch_model().to(device)
    if args.experiment == "B":
        optimizer = AdaSmoothDelta(model.parameters(), lr=reference["lr"],
                                   rho1=reference["rho1"], rho2=reference["rho2"], eps=reference["eps"])
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=reference["lr"],
                                     betas=tuple(reference["betas"]), eps=reference["eps"],
                                     weight_decay=reference["weight_decay"])
    train_loader = make_loader("train", reference["batch_size"], seed)
    val_loader = make_loader("validation", reference["batch_size"], seed)
    config = dict(reference)
    config.update({
        "device": str(device), "torch": str(torch.__version__), "python": platform.python_version(),
        "hardware": platform.platform(), "machine": platform.machine(),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "debug": args.debug,
        "continuation": {
            "source_run": SOURCES[args.experiment], "source_epoch": 10,
            "source_last_sha256": file_hash(source / "last.pth"),
            "source_best_sha256": file_hash(source / "best.pth"),
            "parent_config": reference, "max_epochs_total": args.epochs,
            "early_stopping": "validation macro F1; strict improvement; includes prior history",
            "patience": args.patience,
            "platform_note": "A moves from Mac/MPS to Linux/CUDA with another torch version; model and optimizer states are restored, but CUDA dropout RNG starts at seed 42. B/C restore CUDA RNG too. Exact cross-platform trajectory is not claimed.",
        },
    })
    config["fingerprints"] = dict(reference["fingerprints"])
    config["fingerprints"]["continue_training.py"] = file_hash(PROJECT_DIR / "continue_training.py")
    last_path = run_dir / "last.pth"
    saved = torch.load(last_path, map_location="cpu", weights_only=True) if last_path.exists() else parent
    if last_path.exists() and saved["config"] != config:
        raise ValueError("Настройки продолжения отличаются от сохранённых")
    history = saved["history"]
    best_score, best_epoch = saved["best_score"], saved["best_epoch"]
    expected_best, stale = stopping_count(history)
    if not math.isclose(expected_best, best_score, abs_tol=1e-12):
        raise ValueError("История и сохранённое лучшее значение F1 не совпадают")
    restore(saved, model, optimizer, train_loader, val_loader, device)
    # Диагностика без обучения: исправные параметры, оптимизатор и повторяемость eval.
    for value in model.state_dict().values():
        if value.is_floating_point() and not torch.isfinite(value).all():
            raise ValueError("В сохранённых параметрах есть NaN/Inf")
    for state in optimizer.state.values():
        for value in state.values():
            if isinstance(value, torch.Tensor) and not torch.isfinite(value).all():
                raise ValueError("В состоянии оптимизатора есть NaN/Inf")
    model.eval()
    images, _ = next(iter(val_loader))
    with torch.inference_mode():
        first = model(images.to(device))
        second = model(images.to(device))
    if first.shape != (reference["batch_size"], 120) or not torch.isfinite(first).all():
        raise ValueError("Некорректный ответ сети")
    if not torch.equal(first, second):
        raise ValueError("Повторная валидация меняет ответ сети")
    # Убираем влияние проверки на RNG перед продолжением.
    restore_rng(saved["rng"], train_loader, val_loader, torch.device("cpu"))
    if device.type == "cuda" and "cuda" in saved["rng"]:
        torch.cuda.set_rng_state(saved["rng"]["cuda"], device)
    first_epoch = saved["epoch"] + 1
    print(f"{args.experiment}: веса и оптимизатор восстановлены; следующая эпоха {first_epoch}; лучшая {best_epoch}; без улучшения {stale} эпох.", flush=True)
    if args.check_only:
        print("ПРОВЕРКА ПРОДОЛЖЕНИЯ ПРОЙДЕНА. Test не использовался.", flush=True)
        return
    del parent, saved
    run_dir.mkdir(parents=True, exist_ok=True)
    if not (run_dir / "best.pth").exists():
        shutil.copy2(source / "best.pth", run_dir / "best.pth")
    (run_dir / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n")
    print(f"Продолжаем {args.experiment}: эпохи {first_epoch}–{args.epochs}, patience={args.patience}, GPU={config['gpu']}. Test не используется.", flush=True)
    criterion = nn.CrossEntropyLoss()
    reason = "epoch_limit"
    for epoch in range(first_epoch, args.epochs + 1):
        if stale >= args.patience:
            reason = "early_stopping"
            break
        if args.experiment == "B":
            optimizer.reset_epoch()
        start = time.perf_counter()
        print(f"\nЭПОХА {epoch}/{args.epochs}", flush=True)
        train, ntrain = run_epoch(model, train_loader, device, criterion, optimizer, 2 if args.debug else None)
        validation, nval = run_epoch(model, val_loader, device, criterion, limit=2 if args.debug else None)
        row = {"epoch": epoch, **{f"train_{k}": v for k, v in train.items()},
               **{f"val_{k}": v for k, v in validation.items()},
               "train_images": ntrain, "val_images": nval, "seconds": time.perf_counter() - start}
        history.append(row)
        if validation["f1_macro"] > best_score:
            best_score, best_epoch, stale = validation["f1_macro"], epoch, 0
            atomic_torch_save({"model_state": model.state_dict(), "epoch": epoch,
                               "validation": validation, "config": config}, run_dir / "best.pth")
        else:
            stale += 1
        rng = capture_rng(train_loader, val_loader, torch.device("cpu"))
        if device.type == "cuda":
            rng["cuda"] = torch.cuda.get_rng_state(device).cpu()
        atomic_torch_save({"model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
                           "epoch": epoch, "history": history, "best_score": best_score,
                           "best_epoch": best_epoch, "config": config, "rng": rng}, last_path)
        write_history(history, run_dir / "history.csv")
        plot_history(run_dir)
        print(f"Сохранено: val loss={validation['loss']:.4f}; accuracy={validation['accuracy']:.2%}; F1={validation['f1_macro']:.4f}; лучшая эпоха {best_epoch}; без улучшения {stale}/{args.patience}.", flush=True)
    if stale >= args.patience:
        reason = "early_stopping"
    (run_dir / "completion.json").write_text(json.dumps({"reason": reason, "last_epoch": history[-1]["epoch"],
                                                        "best_epoch": best_epoch, "best_f1": best_score}, indent=2))
    print(f"ПРОДОЛЖЕНИЕ {args.experiment} ЗАВЕРШЕНО: {reason}; лучшая эпоха {best_epoch}.", flush=True)


if __name__ == "__main__":
    main()
