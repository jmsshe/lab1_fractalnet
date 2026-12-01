"""Метрики многоклассовой классификации с macro-усреднением."""

import torch


def update_confusion(matrix, true_labels, predicted_labels):
    # Строка — правильная порода, столбец — предсказанная.
    classes = matrix.shape[0]
    labels = true_labels.detach().to(device="cpu", dtype=torch.int64)
    predictions = predicted_labels.detach().to(device="cpu", dtype=torch.int64)
    counts = torch.bincount(labels * classes + predictions, minlength=classes * classes)
    matrix += counts.reshape(classes, classes)


def calculate_metrics(matrix):
    values = matrix.to(dtype=torch.float64, device="cpu")
    correct = values.diag()
    # Если знаменатель равен нулю, показатель класса принимается равным 0.
    precision = correct / values.sum(dim=0).clamp_min(1)
    recall = correct / values.sum(dim=1).clamp_min(1)
    f1 = 2 * precision * recall / (precision + recall).clamp_min(1e-15)
    return {
        "accuracy": (correct.sum() / values.sum().clamp_min(1)).item(),
        "precision_macro": precision.mean().item(),
        "recall_macro": recall.mean().item(),
        "f1_macro": f1.mean().item(),
    }
