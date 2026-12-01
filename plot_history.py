"""Графики истории обучения из сохранённого history.csv."""

import csv
import os
from pathlib import Path


def plot_history(run_dir):
    run_dir = Path(run_dir)
    os.environ.setdefault("MPLCONFIGDIR", str(run_dir / ".matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with (run_dir / "history.csv").open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    if not rows:
        return
    epochs = [int(row["epoch"]) for row in rows]
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), constrained_layout=True)
    for axis, key, title in zip(axes.flat, ["loss", "accuracy", "precision_macro", "recall_macro", "f1_macro"], [
        "Cross entropy loss", "Accuracy", "Macro Precision", "Macro Recall", "Macro F1"
    ]):
        for split, label in [("train", "Train"), ("val", "Validation")]:
            axis.plot(epochs, [float(row[f"{split}_{key}"]) for row in rows], marker="o", markersize=3, label=label)
        axis.set(title=title, xlabel="Epoch")
        if key != "loss":
            axis.set_ylim(0, 1)
        axis.set_xticks(epochs)
        axis.grid(alpha=0.25)
        axis.legend()
    axes.flat[-1].axis("off")
    axes.flat[-1].text(0, 0.9, "Train: augmented images, weights change.\nValidation: fixed images, no weight updates.\nAll 120 classes included in macro metrics.\nTest set is not used.", va="top", fontsize=11, linespacing=1.6)
    fig.savefig(run_dir / "learning_curves.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir")
    plot_history(parser.parse_args().run_dir)
