# Лабораторная работа 1 — вариант 5

Классификация 120 пород собак на Stanford Dogs с помощью FractalNet. Сравниваются предобученная сеть с Adam, предобученная сеть с AdaSmoothDelta и обучение с нуля с Adam. Все три эксперимента завершены.

## Результаты

Лучшие веса выбраны по **validation macro F1**, итоговая оценка выполнена на 3068 тестовых фотографиях.

| Модель | Выбранная эпоха | Accuracy | Precision macro | Recall macro | F1 macro |
|---|---:|---:|---:|---:|---:|
| A — предобученная + Adam | 18 | 60,79% | 61,30% | 60,10% | 0,5944 |
| B — предобученная + AdaSmoothDelta | 28 | 56,91% | 58,38% | 56,04% | 0,5559 |
| C — с нуля + Adam | 28 | 31,49% | 33,67% | 30,88% | 0,2938 |

Каждая порода имеет одинаковый вес при macro-усреднении; нулевой знаменатель даёт 0. Macro F1 — среднее F1 отдельных классов.

![Итоговое качество](results/final_test_continued/comparison.png)

В этих запусках предобучение помогло, а Adam дал лучшее качество, чем выбранные настройки AdaSmoothDelta. Это результат конкретных настроек и бюджета обучения, а не универсальное сравнение оптимизаторов.

## Файлы

| Файлы | Назначение |
|---|---|
| `fractalnet_source.py`, `main.py`, `scratch_model.py` | Архитектура, загрузка готовых весов и сеть с нуля |
| `adasmoothdelta.py`, `check_optimizer.py` | Оптимизатор варианта и численные проверки |
| `check_data.py`, `audit_data.py`, `split_data.py` | Подготовка фотографий и разбиение |
| `data.py`, `splits/` | Обработка и зафиксированные списки изображений |
| `train.py`, `train_b.py`, `train_c.py` | Первые 10 эпох A, B и C |
| `continue_training.py` | Продолжение с восстановлением оптимизатора и ранней остановкой |
| `metrics.py`, `plot_history.py`, `evaluate_all.py` | Метрики, графики и тестирование |
| `results/training/` | Истории, конфигурации и графики полного обучения |
| `results/final_test_continued/` | Итоговые метрики, ответы и матрицы ошибок |
| `results/final_test/` | Метрики первого этапа для сравнения |

Отчёт Word и архив пробных проверок хранятся рядом с проектом. Фотографии и большие веса находятся локально в `data/`, `runs/`, `FractalNet.pth` и исключены из Git. Основные файлы обучения сохранены без изменения, чтобы их контрольные суммы соответствовали сохранённым экспериментам.

## Установка

Python 3.12, из папки проекта:

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Это версии начального запуска A на Mac. На сервере использовались:

```sh
python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install numpy==2.5.4 pillow==13.0.0 matplotlib==3.11.2
```

Серверные версии также перечислены в `requirements-server.txt`; PyTorch для CUDA устанавливается из отдельного индекса, как показано выше. На текущем Mac уже есть окружение: вместо `python` можно писать `../проверка_FractalNet/.venv/bin/python`.

## Данные

Скачать [Stanford Dogs с Kaggle](https://www.kaggle.com/datasets/jessicali9530/stanford-dogs-dataset). Распаковать так, чтобы папки пород лежали непосредственно внутри `data/stanford_dogs/`:

```text
data/stanford_dogs/
    n02085620-Chihuahua/
        n02085620_....jpg
    n02085782-Japanese_spaniel/
        ...
```

Во всех запусках используются готовые CSV из `splits/`:

| Часть | Фотографий | Пород |
|---|---:|---:|
| train | 14318 | 120 |
| validation | 3068 | 120 |
| test | 3068 | 120 |

Из исходных 20580 фотографий исключены 52 лишние точные копии и 74 изображения из 37 групп с противоречивыми метками. Осталось 20454 изображения. Разбиение выполнено по породам с seed 42, без пересечений путей и точных RGB-копий. Поиск похожих, но не полностью одинаковых снимков не проводился.

Заново выполнить подготовку исходного набора можно командами:

```sh
python check_data.py
python audit_data.py
python split_data.py
```

Аудит заново создаст локальный `results/data_audit.json`, который исключён из Git. Исходные фотографии не удаляются. Для проверки уже обученных моделей заново разбивать данные не нужно.

## Предобученная модель

[Исходный файл FractalNet.py](https://github.com/ABrain-One/nn-dataset/blob/42fb8e28797c8f82978731ddf769dc33dd70e9b3/ab/nn/nn/FractalNet.py) взят из ABrain-One/nn-dataset. Лицензия сохранена в `LICENSE-MIT-NNs`.

Веса ImageNet100 опубликованы в [NN-Dataset/checkpoints-imagenet100-epoch-50](https://huggingface.co/NN-Dataset/checkpoints-imagenet100-epoch-50/tree/cb4176f043109136ee34dbfedf2cbda24c51d167). Для нового клона скачать в корень проекта:

```sh
curl -L --fail 'https://huggingface.co/NN-Dataset/checkpoints-imagenet100-epoch-50/resolve/cb4176f043109136ee34dbfedf2cbda24c51d167/FractalNet.pth' -o FractalNet.pth
shasum -a 256 FractalNet.pth
```

Ожидаемая SHA-256:

```text
6e6c1108794344f9de6a1dc979f7d41acf88c874055b0713e60f442d1c96cf45
```

На текущем Mac файл уже загружен. `all_models.json` содержит исходные настройки. В A/B веса загружаются в сеть на 100 классов, затем классификатор заменяется на `Linear(12800, 120)`. Небольшой `initial_classifier.pth` (около 6 МБ) содержит только случайные исходные веса нового слоя. Он включён в проект, поскольку нужен B для того же старта классификатора, что у A. `experiment_a_reference.json` фиксирует начальные настройки и контрольные суммы.

У всех моделей 35255608 обучаемых параметров. Выбранная сторонняя версия имеет пять блоков, три столбца и Dropout2d. Drop-path в ней фактически не реализован; результаты относятся к этой реализации.

## Настройки

- Вход RGB 160 × 160, batch size 4, seed 42, обучаются все слои.
- Train: RandomResizedCrop с площадью `(0.5, 1.0)` и отражение с вероятностью 0.5.
- Validation/test: Resize короткой стороны до 184, CenterCrop 160, без случайных изменений.
- Mean `(0.485, 0.456, 0.406)`, std `(0.229, 0.224, 0.225)`.
- CrossEntropyLoss; scheduler и weight decay не используются.
- Adam: lr `0.0001`, betas `(0.9, 0.999)`, eps `1e-8`.
- AdaSmoothDelta: lr `0.5`, rho1 `0.5`, rho2 `0.99`, eps `1e-6`.

Вариант собственного AdaSmoothDelta, начальные соглашения и источник описаны в [ADASMOOTHDELTA.md](ADASMOOTHDELTA.md). Проверка: `python check_optimizer.py`.

## Запуски обучения

Команды запускают новое обучение; для просмотра результатов они не нужны. Непустые папки результатов защищены от случайной перезаписи.

```sh
# A на Mac; без MPS можно выбрать cpu
python train.py --device mps --epochs 10
# B/C на сервере; без CUDA можно выбрать cpu
python train_b.py --device cuda:0 --epochs 10
python train_c.py --device cuda:0 --epochs 10
```

B требует исходные веса, `initial_classifier.pth` и `experiment_a_reference.json`; C не загружает предобученные веса. Код проверяет совпадение зафиксированных исходных файлов и списков.

Продолжение серверных сохранений первого этапа:

```sh
python continue_training.py --experiment A --epochs 30 --patience 5
python continue_training.py --experiment B --epochs 30 --patience 5
python continue_training.py --experiment C --epochs 30 --patience 5
```

Нужны `last.pth` и `best.pth` в папках `runs/pretrained_adam_import/` для A, `runs/pretrained_adasmoothdelta/` для B и `runs/scratch_adam/` для C. A — полное сохранение, перенесённое с Mac на сервер. На Mac нет полных серверных `last.pth` B/C; они сохранены на сервере. Поэтому эти команды нельзя выполнить в новом клоне без соответствующих файлов.

Продолжение начинается с 11-й эпохи без сброса оптимизатора. Предел — 30 эпох суммарно; остановка — пять эпох без улучшения validation macro F1. Новые результаты пишутся в `runs/continued_A/`, `runs/continued_B/`, `runs/continued_C/`. Повторный запуск загружает последнее сохранение продолжения. A завершился после 23 эпох, B/C — после 30; выбраны 18-я, 28-я и 28-я эпохи.

## Итоговая оценка

При наличии фотографий и лучших весов в `runs/continued_A/`, `runs/continued_B/`, `runs/continued_C/`:

```sh
python evaluate_all.py --continued --check-only --device cpu
python evaluate_all.py --continued --device mps --output results/repeated_test
```

На сервере используется `cuda:0`, на обычном процессоре — `cpu`. Большие обученные веса не включены в GitHub: после клонирования можно изучать код, метрики и графики без них, но для повторной оценки нужны локальные `best.pth` или обучение заново. Исходный ImageNet100 checkpoint не заменяет дообученные веса.

Готовые результаты уже есть в `results/final_test_continued/`; повторять тестирование для отчёта не нужно. Новая папка `--output` защищает итоговые цифры от перезаписи.

## Графики

- [Обучение A](results/training/A/learning_curves.png), [B](results/training/B/learning_curves.png), [C](results/training/C/learning_curves.png).
- [Итоговые метрики](results/final_test_continued/comparison.csv).
- [Матрица A](results/final_test_continued/A/confusion_matrix.png), [B](results/final_test_continued/B/confusion_matrix.png), [C](results/final_test_continued/C/confusion_matrix.png).
- В подпапках A/B/C итоговой оценки есть `per_class.csv` и `predictions.csv` с метриками пород и ответами по фотографиям.

## Ограничения сравнения

Первые 10 эпох A выполнены на Mac/MPS с PyTorch 2.15.0; B/C и продолжение всех моделей — на RTX 3060 с PyTorch 2.11.0+cu128. Итоговая оценка после продолжения выполнена на одной RTX 3060 для всех моделей. Время разных платформ нельзя считать чистым сравнением оптимизаторов.

Использован один seed, полного подбора гиперпараметров нет. B/C достигли предела 30 эпох, поэтому их предельная сходимость не установлена. Тест использовался после первого этапа и повторно после продолжения; это оценка на одном разбиении, а не новый независимый тест. Выбор сохранений и остановка опирались на валидацию.

## Публикация

В Git включаются код, лицензия, настройки, `splits/`, небольшие таблицы и итоговые графики. `.gitignore` исключает фотографии, большие веса, кэши и Word-файлы. Подробная инструкция коммита и отправки на GitHub находится рядом с проектом в папке лабораторной.
