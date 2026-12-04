# Детектор фруктов на хакатон

**Первый прогон — YOLO11n Detect из предобученных весов `yolo11n.pt`.** Это базовая модель по [AGENTS.md](../AGENTS.md) для четырёх фиксированных классов. Сначала получить рабочие веса и оценку на своих фото. Если после этого остаётся время, повторить обучение с `yolo11s.pt` на том же разбиении, с теми же настройками и отдельным именем запуска. В COCO уже есть яблоко, банан и апельсин, а груша получает свой класс при дообучении. [Ultralytics YOLO11](https://docs.ultralytics.com/models/yolo11) · [Классы COCO](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/datasets/coco.yaml)

| Веса Detect | Параметры, млн | COCO mAP50:95 при 640 |
| --- | ---: | ---: |
| `yolo11n.pt` | 2,6 | 39,5% |
| `yolo11s.pt` | 9,4 | 47,0% |
| `yolo26n.pt` | 2,4 | 40,9% с NMS · 40,1% без NMS |
| `yolo26s.pt` | 9,5 | 48,6% с NMS · 47,8% без NMS |

Опубликованные показатели описывают детекцию на COCO. Качество подсчёта фруктов и время обучения на Mac измеряются отдельно. Если приоритет второго прогона — проверить новое семейство, взять `yolo26n.pt` вместо `yolo11s.pt` и установить одинаковый режим NMS для валидации, приложения и пакетного прогона. Связки бананов стоит проверить отдельно из-за перекрывающихся рамок. [Таблица YOLO11](https://docs.ultralytics.com/models/yolo11#performance-metrics) · [Таблица YOLO26](https://docs.ultralytics.com/models/yolo26#performance-metrics)

Если под `yolo-svg` имелся в виду SVG, в инструментах Ultralytics это формат диаграммы архитектуры. Если имелся в виду YOLO-World, он ищет классы по текстовым подсказкам. Для четырёх заданных классов достаточно обычного Detect. RT-DETR — отдельное семейство детекторов с трансформером, и готовые веса Ultralytics доступны в крупных вариантах L и X. Для первого ночного запуска остаёмся на YOLO11n. [SVG-диаграммы](https://docs.ultralytics.com/integrations/yaml2modelgraph) · [YOLO-World](https://docs.ultralytics.com/models/yolo-world) · [RT-DETR](https://docs.ultralytics.com/models/rtdetr)

## Сегодня ночью · MacBook с M1 Pro

Команды выполняются из корня репозитория после проверки квот из [AGENTS.md](../AGENTS.md). [`fruits.yaml`](../fruits.yaml) ожидает изображения в `data/own/images/{train,val}` и соответствующие метки в `data/own/labels/{train,val}` с ID `0 apple`, `1 banana`, `2 pear`, `3 orange`. Разбивать по сериям. Для кадров без целевых объектов Ultralytics допускает отсутствие файла метки. При первом запуске нужные предобученные веса загружаются из Ultralytics, либо их можно заранее положить в `weights/`. [Формат данных](https://docs.ultralytics.com/datasets/detect) · [Обучение Detect](https://docs.ultralytics.com/tasks/detect)

На проверенном Mac Apple M1 Pro с 32 ГБ в `.venv` стоят Python 3.12.13, Ultralytics 8.4.226 и PyTorch 2.15.0. В среде Codex PyTorch собран с MPS, но `is_available()` вернул `False`. Повторить проверку в обычном терминале и сверить устройство в первой строке лога Ultralytics, поскольку эта версия при недоступном MPS выбирает CPU. [PyTorch MPS](https://docs.pytorch.org/docs/main/notes/mps.html) · [Обучение Ultralytics на MPS](https://docs.ultralytics.com/modes/train#apple-silicon-mps-training)

```sh
.venv/bin/python -c 'import torch; print(torch.__version__, torch.backends.mps.is_available())'

.venv/bin/yolo detect train model=weights/yolo11n.pt data="$PWD/fruits.yaml" \
  device=mps imgsz=640 batch=8 workers=0 amp=False seed=42 \
  epochs=1 project="$PWD/runs/fruit" name=yolo11n-smoke
```

Сверить фактическое устройство, прочитанные кадры, фоновые сцены и рамки в `train_batch*.jpg` и `val_batch*_labels.jpg`. Замерить время с валидацией. При нехватке памяти снизить `batch` до 4 и повторить пробу. Если PyTorch сообщает о неподдерживаемой операции MPS, повторить с `PYTORCH_ENABLE_MPS_FALLBACK=1` перед командой. При недоступном MPS явно указать `device=cpu` и пересчитать бюджет по пробной эпохе. [Переменные MPS](https://docs.pytorch.org/docs/stable/mps_environment_variables.html) · [Настройки обучения](https://docs.ultralytics.com/modes/train#train-settings)

Начальный план — до 60 эпох с ранней остановкой после 15 эпох без улучшения. Если оценка `60 × время эпохи` выходит за доступное окно, уменьшить `epochs` с запасом на финальную валидацию и проверку весов. В ночном запуске начать снова с исходного `yolo11n.pt`. В `device` и `batch` подставить значения, подтверждённые пробой. [Настройки и артефакты обучения](https://docs.ultralytics.com/modes/train)

```sh
caffeinate -i .venv/bin/yolo detect train model=weights/yolo11n.pt data="$PWD/fruits.yaml" \
  device=mps imgsz=640 batch=8 workers=0 amp=False seed=42 \
  epochs=60 patience=15 close_mosaic=10 save_period=10 \
  project="$PWD/runs/fruit" name=yolo11n-baseline
```

## Завтра · Mac с M4 Pro, окно 7–8 часов

Перенести тот же набор с тем же разбиением и базовый `best.pt` вместе с `args.yaml` и `results.csv`. Для чистой копии создать окружение командой `python3.12 -m venv .venv` и установить Ultralytics командой `.venv/bin/python -m pip install -r requirements-pretrained.txt`. После проверки MPS запустить одну пробную эпоху YOLO11s. Затем запустить полный прогон, если замер времени позволяет закончить обучение и валидацию до конца окна. Для сравнения начать с тех же `imgsz`, `batch`, `seed` и числа эпох, которые использовались для YOLO11n. Если ночной прогон сорвался, использовать это окно для завершения базового YOLO11n. Оценивать обе модели на одном компьютере с одинаковыми версиями PyTorch и Ultralytics и одинаковыми настройками предсказания.

```sh
.venv/bin/yolo detect train model=weights/yolo11s.pt data="$PWD/fruits.yaml" \
  device=mps imgsz=640 batch=8 workers=0 amp=False seed=42 \
  epochs=1 project="$PWD/runs/fruit" name=yolo11s-smoke

caffeinate -i .venv/bin/yolo detect train model=weights/yolo11s.pt data="$PWD/fruits.yaml" \
  device=mps imgsz=640 batch=8 workers=0 amp=False seed=42 \
  epochs=60 patience=15 close_mosaic=10 save_period=10 \
  project="$PWD/runs/fruit" name=yolo11s-comparison
```

## Выбор весов и порога

1. Сохранить `weights/best.pt`, `args.yaml` и `results.csv` из каталога прогона. `best.pt` выбирается по метрике валидации Ultralytics. Повторно вычислить mAP50 и mAP50:95 на том же `val` с низким порогом `conf=0.001` до рабочего отсечения. [Артефакты обучения](https://docs.ultralytics.com/modes/train) · [Валидация](https://docs.ultralytics.com/modes/val)
2. Для каждого кандидата на том же `val` выбрать единый порог уверенности по максимуму Macro F1. Сопоставлять рамки того же класса один к одному при IoU ≥ 0,50. Отчёт включает Precision/Recall/F1 по классам, Macro F1 и MAE подсчёта. Вычислить `MAE = Σᵢ Σ꜀ |прогнозᵢ꜀ − разметкаᵢ꜀| / (4 × число кадров)` по всем кадрам и классам. Включить кадры с нулевым числом объектов. При близком Macro F1 сравнить MAE, затем время локального предсказания.
3. До открытия набора организаторов записать в конфиг веса, `imgsz`, рабочий порог и настройки NMS. Сверить SHA-256 весов и подтвердить одинаковый результат приложения и пакетного прогона на контрольных кадрах.

На момент проверки в рабочей копии не было подготовленных каталогов `train` и `val`, поэтому обучение и метрики на фото команды ещё не проверены.
