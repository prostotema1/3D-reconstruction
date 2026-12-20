# Diploma Photos v9 A+

## Результат

[Интерактивное сравнение 9A и 9A+](../data/output/toy/v9a_plus/final/compare.html) содержит 11 ракурсов по 768×768 и переключатель на исходное фото. Сборка через scripts/compare_v9a_plus.py с путём к ComfyUI. Все 33 встроенных изображения проверены на чтение и размер.

Полный граф из 30 узлов проверен через локальный MCP-мост и scripts/test_v8_server.py --version v9a_plus в отдельном процессе DiplomaWorkflow на порту 8198. Prompt ae36ed7b-53ac-4bc9-aa47-2349bcd613b8, 102,97 с. [История](../data/output/toy/v9a_plus/check/history.json). Для таблицы использована сохранённая сетка v8, поскольку при повторной генерации геометрия может немного отличаться.

[Модель 9A+](../data/output/toy/v9a_plus/final/A_plus.glb) · [Крупные планы](../data/output/toy/v9a_plus/final/details.png) · [Все виды](../data/output/toy/v9a_plus/final/comparison.jpg) · [Проверка 8+3](../data/output/toy/v9a_plus/final/split/comparison.jpg). На листах слева направо идут фото, v8, 9A, 9A+. Локальные файлы data/output не входят в Git. Проверенная копия находится в ComfyUI-Shared/output/diploma_v9a_plus/toy/A_plus.glb.

Исходная сетка и текстура data/output/toy/v8/pixal_v8_axes.glb, предыдущий результат data/output/toy/v9/smooth/A_texture.glb. A+ заменяет этап оптимизации A. Обе ветки стартуют с одной и той же текстуры v8. Сравнение после повторной загрузки GLB подтвердило точное совпадение координат вершин, UV и индексов с A. Сохранены 219 998 треугольников, Y=0 и текстура 4096×4096.

## Изменения

Для каждого вида вычисляется доля видимых пикселей внутри маски с исходной средней абсолютной ошибкой RGB ниже 0,045. Если эта доля велика и конкретный пиксель тоже хорошо совпадает, возрастает его вес в функции потерь. Имена кадров в алгоритме не заданы. На toy наибольшее согласие у 12212 (95,4%) и 12217 (89,2%). Для рендера используются 640 пикселей по стороне. Поправки цвета строятся на сетках 256, 512 и 1024 за 18, 22 и 18 шагов Adam. Темп обучения снижается, поправки сглаживаются перед переносом на исходный атлас.

Проверены три настройки на 11 исходных видах. Сильная защита на двух масштабах дала MAE 0,09514. Три масштаба с коэффициентом защиты 1,5 дали 0,08727, но на шляпе сзади ошибка выросла до 0,0372 против 0,0355 у A. Выбран коэффициент 3, при котором на обоих опорных видах ошибка меньше, чем у A. На 12212 она снизилась с 0,0256 до 0,0203, на 12217 с 0,0355 до 0,0322. На 12213, 12216 и 12218 есть ухудшение. На обоих опорных снимках v8 остаётся точнее.

| Набор | Модель | MAE RGB ↓ | Расстояние палитр ↓ | Ошибка деталей ↓ |
|---|---|---:|---:|---:|
| 11 входных | v8 | 0,10175 | 0,03167 | 0,04525 |
| 11 входных | 9A | 0,09104 | 0,02880 | 0,04403 |
| 11 входных | 9A+ | 0,08927 | 0,02754 | 0,04368 |
| 3 отложенных | v8 | 0,13618 | 0,03916 | 0,05424 |
| 3 отложенных | 9A | 0,13351 | 0,03791 | 0,05465 |
| 3 отложенных | 9A+ | 0,13368 | 0,03805 | 0,05510 |

[Метрики 11 фото](../data/output/toy/v9a_plus/final/metrics.json) и [контроль](../data/output/toy/v9a_plus/final/split/metrics.json) получены по методике [v9](pipeline-v9.md). На контроле применена отдельная сетка из восьми фото, исключены 12213, 12216 и 12219. Настройка выбрана на полной сборке до повторной проверки 8+3. Кадры и калибровка известны по предыдущим опытам. Выигрыш при смене ракурса не подтверждён.

## Запуск

После перезапуска ComfyUI в DiplomaWorkflow открыть **Diploma Photos v9 A+** или [UI JSON](../workflows/v9a_plus/photos_to_model.ui.json). Указать каталог в DiplomaPrepareV5. [API JSON](../workflows/v9a_plus/photos_to_model.api.json) для MCP. Нужны узлы v5, v7, v8, v9 и [diploma_v9a_plus](../comfy_nodes/diploma_v9a_plus). Выход в output/diploma_v5/<запуск>/v9a_plus/A_plus.glb. Прежний workflow v9 сохранён.

Повтор на сохранённых моделях из PowerShell в корне проекта

```powershell
$comfy = 'D:\Comfy-Desktop\ComfyUI-Installs\DiplomaWorkflow\ComfyUI'
$py = "$comfy\.venv\Scripts\python.exe"
$toy = 'data/output/toy'
$v = "$toy/v8"
$w = "$toy/v9/smooth"
$q = "$toy/v9a_plus/repeat"
$run = "$v/split/run/output/diploma_v5/20261214_111623_430303"
& $py scripts/run_v9.py "$v/pixal_v8_axes.glb" "$toy/v5" $q --comfy $comfy --plus
& $py scripts/run_v9.py "$run/photo_v8_axes.glb" $run "$q/split" --comfy $comfy --plus
& $py scripts/compare_textures.py --comfy $comfy --refs "$toy/v5" --undo-alignment --perspective "$v/dual.json" --out $q "$v/pixal_v8_axes.glb" "$w/A_texture.glb" "$q/A_plus.glb"
& $py scripts/compare_textures.py --comfy $comfy --refs "$toy/v5" --undo-alignment --perspective "$v/split/cameras.json" --out "$q/split" "$run/photo_v8_axes.glb" "$w/split/A_texture.glb" "$q/split/A_plus.glb"
```

## Точка продолжения

Для дальнейшего улучшения проверить регистрацию 12213 и 12216 по локальным соответствиям до запекания. Сравнить новую калибровку при неизменных параметрах A+ и контрольных камерах. У шляпы на боковых видах всё ещё неверный объём. Следующая проверка требует новых ракурсов, которые не использовались для выбора вариантов.
