# Собственный валидационный набор: 5 декабря 2026

Архив `fruits_timur.zip` — набор собственных фотографий команды, отложенный в split `test`. ZIP содержит 121 JPEG, соответствующие YOLO TXT-разметки, `data.yaml`, `inventory.csv` и исходный `README.txt`. Размер архива — 23 263 410 байт; SHA-256: `c0686979a67daa442bf9f70b861a433f8f69fa82257ba28344456768218865e6`.

## Состав

- 121 фото: 115 с целевыми фруктами и 6 с пустой разметкой.
- 249 рамок: 91 apple, 69 banana, 49 pear, 40 orange.
- В исходном README указано: 42 изображения размечены участником команды, 79 — Codex по фото участника. Независимая ручная проверка всех 79 AI-разметок не зафиксирована; учитывайте это при интерпретации метрик.
- Все шесть кадров с пустой разметкой визуально содержат лимоны. Лимоны не входят в целевые классы по условиям задачи.
- Метки имеют стандартные пять полей YOLO: `class_id x_center y_center width height`; веса фруктов в граммах не размечались.

## Результат проверки

Проверены текущие веса `models/fruit-yolo11n-whole-v6-refine.pt`, без дообучения на этом архиве. Параметры: imgsz=640, confidence=0.25, NMS IoU=0.7, max_det=300; сопоставление GT/prediction — IoU≥0.50; mAP confidence floor=0.001.

- mAP50 0.9333; mAP50:95 0.7715.
- Macro F1 0.8781; MAE подсчёта 0.1054 на класс изображения.
- По классам P/R/F1: apple 0.977/0.934/0.955; banana 0.792/0.884/0.836; pear 0.772/0.898/0.830; orange 0.860/0.925/0.892.
- Модель предсказала по одной груше на каждом из шести кадров с лимонами (confidence 0.366–0.915).

Полный JSON-отчёт с TP/FP/FN, параметрами и SHA checkpoint: [`reports/fruits_timur_v6_refine.json`](../../reports/fruits_timur_v6_refine.json).

## Повторить оценку

Из корня репозитория:

```sh
mkdir -p /tmp/fruits_timur_eval
unzip -q dataset/validation_timur_2026-12-05/fruits_timur.zip -d /tmp/fruits_timur_eval
.venv/bin/python scripts/evaluate.py \
  --images /tmp/fruits_timur_eval/images/test \
  --labels /tmp/fruits_timur_eval/labels/test \
  --dataset-name fruits_timur_v6_refine \
  --output reports/fruits_timur_v6_refine.json
```
