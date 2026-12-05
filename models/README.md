# Веса команды

Текущая модель приложения: `fruit-yolo11n-whole-v6.pt` (5,5 MB), SHA-256 `c009b418b91faf1bab8fa620adec8361e026b483bd156d5e42ea27dc99b3f661`.

Веса включены в сдаваемый Git tag. Единственный источник параметров запуска — `ml/config.json`: 640, confidence 0.25, NMS IoU 0.7, max_det 300, CPU. Модель выдаёт apple/banana/pear/orange, адаптер переводит YOLO ID 0..3 в ID приложения 1..4. Ошибка загрузки не подменяется пустым результатом.

Исходный для дообучения checkpoint — `fruit-yolo11n-dfv16.pt`, SHA-256 `ee9c28f3becb62f9cf9791b223076b01c5209e64e0dfe2ab4ef8b749e6061c44`. Он также включён для воспроизводимости fine-tuning. Ранее опубликованный `fruit-yolo11n-balanced.pt` оставлен для сравнения, сайт его не использует.

Журнал/параметры последнего обучения: `reports/training-v6/`. Веса используют архитектуру и предобучение Ultralytics YOLO11n; условия компонентов см. https://github.com/ultralytics/ultralytics . Не выдаём архитектуру за собственную разработку.
