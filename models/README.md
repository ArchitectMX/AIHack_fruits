# Веса команды

Текущая модель приложения: `fruit-yolo11n-whole-v6-refine.pt` (5,5 MB), SHA-256 `38c85a9433c720754461feb115841749dd0e0b130e0a0791f91bffde9976244a`.

Веса включены в сдаваемый Git tag. Единственный источник параметров запуска — `ml/config.json`: 640, confidence 0.45, NMS IoU 0.7 и дополнительный cross-class NMS, max_det 300, CPU. Модель выдаёт apple/banana/pear/orange, адаптер переводит YOLO ID 0..3 в ID приложения 1..4. Ошибка загрузки не подменяется пустым результатом.

Исходный для дообучения checkpoint — `fruit-yolo11n-dfv16.pt`, SHA-256 `ee9c28f3becb62f9cf9791b223076b01c5209e64e0dfe2ab4ef8b749e6061c44`. Он также включён для воспроизводимости fine-tuning. Ранее опубликованный `fruit-yolo11n-balanced.pt` оставлен для сравнения, сайт его не использует.

Журнал последнего дообучения: `reports/training-v6-friend-refine/`, параметры: `reports/friend-refinement-v1.json`. Базовая v6 обучалась от DFV16; refine — от `fruit-yolo11n-whole-v6.pt`. Веса используют архитектуру и предобучение Ultralytics YOLO11n; условия компонентов см. https://github.com/ultralytics/ultralytics . Не выдаём архитектуру за собственную разработку.
