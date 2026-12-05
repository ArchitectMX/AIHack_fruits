# Командная модель

Файл `fruit-yolo11n-balanced.pt` — лучший checkpoint дообучения YOLO11n на `dataset/balanced_v4`.

## Настройки запуска

Параметры находятся в `ml/config.json` и загружаются `ml.detector`:

- размер изображения: 640;
- порог уверенности: 0.25;
- устройство по умолчанию: CPU (на Mac можно задать `FRUITS_DEVICE=mps`);
- порядок классов весов: apple, banana, pear, orange; адаптер переводит ID в интерфейс приложения.

SHA-256 весов: `fad5adf9c00cfee61f2eb4b1cb2a18b6937b445a635f032e0c0d1cb81764ab90`.

Обучение: 25 эпох, размер 640, batch 8, AdamW, начальный learning rate 0.0001, patience 10, MPS. Итоговый best checkpoint выбран самим Ultralytics по validation fitness.

На зафиксированном `hard_v3` наборе (326 изображений), при IoU 0.50 и conf 0.25, отчёт обучения показывает mAP50 0.492 и mAP50–95 0.324. На тех же изображениях отдельная оценка с жадным сопоставлением рамок при IoU 0.50 даёт Macro F1 0.519; F1 по классам: apple 0.538, banana 0.462, pear 0.527, orange 0.551. Это метрики одной конкретной выборки, не гарантия качества на произвольных пользовательских фотографиях.

Запуск сайта из корня репозитория: `make run` (macOS/Linux) или `run.cmd` (Windows). `scripts/launch.py` установит зависимости из `requirements-ml.txt`; веса уже включены в репозиторий. Для MPS: `FRUITS_DEVICE=mps make run`.
