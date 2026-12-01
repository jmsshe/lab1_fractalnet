"""Эксперимент B: предобученная FractalNet + AdaSmoothDelta. Отдельно от A."""

import argparse
import hashlib
import json
import math
import platform
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from adasmoothdelta import AdaSmoothDelta
from data import PROJECT_DIR, make_loader
from main import create_model
from plot_history import plot_history
from train import atomic_torch_save, file_hash, run_epoch, write_history, capture_rng, restore_rng


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=0.5)
    parser.add_argument("--run-dir", type=Path, default=PROJECT_DIR / "runs" / "pretrained_adasmoothdelta")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1 or args.lr <= 0 or not math.isfinite(args.lr):
        parser.error("epochs и lr должны быть положительными")
    device = torch.device(args.device)
    if device.type not in {"cpu", "cuda"}:
        parser.error("Для B поддерживаются cpu и cuda")
    if device.type == "cuda":
        if not torch.cuda.is_available():
            parser.error("CUDA недоступна")
        torch.cuda.set_device(device)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    run_dir = args.run_dir.resolve()
    if args.debug and run_dir == (PROJECT_DIR / "runs" / "pretrained_adasmoothdelta").resolve():
        parser.error("Для debug нужна отдельная папка")
    if args.resume and not (run_dir / "last.pth").is_file():
        parser.error("Нет last.pth для продолжения")
    if not args.resume and run_dir.exists() and any(run_dir.iterdir()):
        parser.error("Папка уже содержит результат. Добавь --resume или выбери другую папку")

    reference = json.loads((PROJECT_DIR / "experiment_a_reference.json").read_text())
    seed, batch_size = reference["seed"], reference["batch_size"]
    for name, expected in reference["fingerprints"].items():
        if file_hash(PROJECT_DIR / name) != expected:
            raise RuntimeError(f"Файл отличается от эксперимента A: {name}")
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.set_num_threads(4)
    model = create_model()
    model.output.load_state_dict(torch.load(PROJECT_DIR / "initial_classifier.pth", map_location="cpu", weights_only=True), strict=True)
    classifier_hash = hashlib.sha256(model.output.weight.detach().numpy().tobytes() + model.output.bias.detach().numpy().tobytes()).hexdigest()
    if classifier_hash != reference["initial_classifier_sha256"]:
        raise RuntimeError("Начальный классификатор не совпал с эталоном A")
    model.to(device)
    optimizer = AdaSmoothDelta(model.parameters(), lr=args.lr, rho1=0.5, rho2=0.99, eps=1e-6)
    criterion = nn.CrossEntropyLoss()
    train_loader = make_loader("train", batch_size, seed)
    val_loader = make_loader("validation", batch_size, seed)
    config = dict(reference)
    config.update({
        "experiment": "B: pretrained FractalNet + AdaSmoothDelta",
        "optimizer": "AdaSmoothDelta", "lr": args.lr,
        "rho1": 0.5, "rho2": 0.99, "eps": 1e-6,
        "optimizer_variant": "fixed update average, equation 22; lagged numerator; eps in both RMS; actual scaled updates in history; first ER=1; ER reset per epoch",
        "optimizer_source": "https://arxiv.org/pdf/2204.00825 section 3.3",
        "device": str(device), "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "torch": str(torch.__version__), "python": platform.python_version(),
        "hardware": platform.platform(), "machine": platform.machine(), "debug": args.debug,
        "initial_classifier_sha256": classifier_hash,
        "comparison_limitation": "A uses Mac MPS, B uses Linux CUDA and a different available torch/torchvision version; do not attribute elapsed-time differences to the optimizer alone.",
    })
    config.pop("betas", None)
    config["fingerprints"] = dict(reference["fingerprints"])
    for name in ["adasmoothdelta.py", "train_b.py", "experiment_a_reference.json", "initial_classifier.pth"]:
        config["fingerprints"][name] = file_hash(PROJECT_DIR / name)
    history, best_score, best_epoch, start_epoch = [], -1.0, 0, 1
    if args.resume:
        saved = torch.load(run_dir / "last.pth", map_location="cpu", weights_only=True)
        if saved["config"] != config:
            parser.error("Конфигурация отличается от сохранённого запуска")
        model.load_state_dict(saved["model_state"], strict=True)
        optimizer.load_state_dict(saved["optimizer_state"])
        history = saved["history"]
        best_score, best_epoch = saved["best_score"], saved["best_epoch"]
        start_epoch = saved["epoch"] + 1
        restore_rng(saved["rng"], train_loader, val_loader, torch.device("cpu"))
        if device.type == "cuda":
            torch.cuda.set_rng_state(saved["rng"]["cuda"], device)
        del saved
    if start_epoch > args.epochs:
        print("Запрошенные эпохи уже выполнены.")
        return
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n")
    print(f"Эксперимент B: AdaSmoothDelta. Устройство: {device}. GPU: {config['gpu']}. LR: {args.lr}", flush=True)
    print(f"Проверено совпадение исходных весов, нового классификатора и списков с A. Batch={batch_size}, seed={seed}.", flush=True)
    if args.debug:
        print("DEBUG: 20 пакетов train и 4 validation за эпоху, не итоговый результат.", flush=True)
    for epoch in range(start_epoch, args.epochs + 1):
        optimizer.reset_epoch()
        start = time.perf_counter()
        print(f"\nЭПОХА {epoch}/{args.epochs}", flush=True)
        train, ntrain = run_epoch(model, train_loader, device, criterion, optimizer, 20 if args.debug else None)
        validation, nval = run_epoch(model, val_loader, device, criterion, limit=4 if args.debug else None)
        row = {"epoch": epoch, **{f"train_{k}": v for k, v in train.items()},
               **{f"val_{k}": v for k, v in validation.items()},
               "train_images": ntrain, "val_images": nval, "seconds": time.perf_counter() - start}
        history.append(row)
        if validation["f1_macro"] > best_score:
            best_score, best_epoch = validation["f1_macro"], epoch
            atomic_torch_save({"model_state": model.state_dict(), "epoch": epoch, "validation": validation, "config": config}, run_dir / "best.pth")
        rng = capture_rng(train_loader, val_loader, torch.device("cpu"))
        if device.type == "cuda":
            rng["cuda"] = torch.cuda.get_rng_state(device).cpu()
        atomic_torch_save({"model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
                           "epoch": epoch, "history": history, "best_score": best_score,
                           "best_epoch": best_epoch, "config": config, "rng": rng}, run_dir / "last.pth")
        write_history(history, run_dir / "history.csv")
        plot_history(run_dir)
        print(f"Итог: train loss={train['loss']:.4f}; val loss={validation['loss']:.4f}; val accuracy={validation['accuracy']:.2%}; macro F1={validation['f1_macro']:.4f}", flush=True)
        print(f"Сохранено. Лучшая эпоха: {best_epoch}. Время: {row['seconds']/60:.1f} мин.", flush=True)
    print("ОБУЧЕНИЕ B ЗАВЕРШЕНО. Test не использовался.", flush=True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Остановлено. Продолжение с последней сохранённой эпохи: --resume")
