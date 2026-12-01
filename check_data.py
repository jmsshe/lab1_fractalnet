"""Подсчёт изображений и пород. Содержимое изображений пока не проверяется."""

from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data" / "stanford_dogs"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def main():
    if not DATA_DIR.is_dir():
        print("Папка для фотографий не найдена:")
        print(DATA_DIR)
        return

    # Ищем фотографии и во вложенной папке Images, если она есть.
    images = sorted(
        path for path in DATA_DIR.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )

    if not images:
        print("Фотографии пока не найдены.")
        print("Помести распакованные изображения в папку:")
        print(DATA_DIR)
        print("Сохрани отдельные подпапки пород, не складывай все снимки вместе.")
        return

    # У Stanford Dogs фотографии лежат в отдельных папках пород.
    breed_folders = {}
    for image in images:
        breed_folders[image.parent] = breed_folders.get(image.parent, 0) + 1

    print("Найдено папок с фотографиями:", len(breed_folders))
    print("Найдено изображений:", len(images))
    print("\nПервые пять папок:")
    for folder, count in sorted(breed_folders.items())[:5]:
        print(f"{folder.relative_to(DATA_DIR)}: {count} фотографий")

    if len(breed_folders) == 120 and len(images) == 20580:
        print("\nКоличество папок и изображений совпадает с полным Stanford Dogs.")
    else:
        print("\nОжидается 120 папок пород и 20 580 изображений.")
        print("Если числа отличаются, сначала проверь структуру и полноту распаковки.")

    print("Эта проверка только считает файлы. Повреждения и дубликаты проверим отдельно.")


if __name__ == "__main__":
    main()
