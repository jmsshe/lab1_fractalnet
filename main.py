"""Первый шаг лабораторной: загрузка исходной FractalNet на 100 классов."""

import json
from pathlib import Path

import torch
from torch import nn

from fractalnet_source import Net


PROJECT_DIR = Path(__file__).resolve().parent


def create_model():
    # Настройки, с которыми автор обучал исходную модель.
    metadata = json.loads((PROJECT_DIR / "all_models.json").read_text())
    parameters = metadata["FractalNet"]["prm"]

    # Сначала создаём исходную сеть на 100 классов.
    model = Net(
        in_shape=(1, 3, 160, 160),
        out_shape=(100,),
        prm=parameters,
        device=torch.device("cpu"),
    )

    # Загружаем готовые веса. strict=True проверяет совпадение всех слоёв.
    weights = torch.load(
        PROJECT_DIR / "FractalNet.pth",
        map_location="cpu",
        weights_only=True,
    )
    model.load_state_dict(weights, strict=True)
    print("Готовые веса успешно загружены.")

    # заменяем последний слой под 120 пород собак.
    model.output = nn.Linear(model.output.in_features, 120)

    return model


def main():
    torch.set_num_threads(2)
    model = create_model()
    print("Последний слой:", model.output)

    # Искусственное изображение: проверяем только работоспособность сети.
    model.eval()
    test_image = torch.randn(1, 3, 160, 160)
    with torch.no_grad():
        result = model(test_image)

    print("Размер ответа:", result.shape)
    print("Техническая проверка завершена. Распознавание собак ещё не проверялось.")


if __name__ == "__main__":
    main()
