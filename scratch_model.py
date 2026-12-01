"""Та же архитектура FractalNet, созданная без загрузки весов."""

import json
from pathlib import Path

import torch
from torch import nn

from fractalnet_source import Net


def create_scratch_model():
    root = Path(__file__).resolve().parent
    # Из JSON берём только настройку dropout, не обученные параметры.
    parameters = json.loads((root / "all_models.json").read_text())["FractalNet"]["prm"]
    model = Net(
        in_shape=(1, 3, 160, 160), out_shape=(120,),
        prm=parameters, device=torch.device("cpu"),
    )
    # Конструктор делает служебный проход для определения размеров слоёв.
    # Его статистика не должна становиться начальной статистикой обучения.
    for layer in model.modules():
        if isinstance(layer, nn.modules.batchnorm._BatchNorm):
            layer.reset_running_stats()
    print("Создана FractalNet со случайными весами. Предобученные веса не загружались.", flush=True)
    return model
