# Проверка Diploma Photos v9 A+ на mac и sneaker

Оба набора запущены из D:\Diploma\data\input через scripts/test_v8_server.py и MCP-мост в отдельном процессе установки DiplomaWorkflow на 8198. Каталог открытой сессии ComfyUI не менялся. Запуски лежат в data/output/<объект>/v9a_plus. В check использованы исходные настройки, в tuned изменены опорное фото и угол обзора. В каждом каталоге есть run.api.json, server.log и history.json.

Исходный выбор по резкости дал 8318.jpg для sneaker и 8348.jpg для mac. На кроссовке белая полоса сбоку и пятка искажены, при регистрации многие боковые фото получили наклон 60–80°. На mac исходный кадр снят почти со стороны торца крышки, на готовой модели клавиатура сильно размыта.

В DiplomaPrepareV5 добавлено необязательное поле anchor_name. Пустое значение сохраняет автоматический выбор. Вручную можно указать имя пригодного снимка из входной папки. Для повторного прогона выбраны виды с видимыми боковиной и носком у кроссовка, экраном и клавиатурой у ноутбука. Угол обзора оценён по эквивалентному фокусному расстоянию 23 мм, диагонали кадра и ширине квадратного фрагмента.

## Повтор запуска

Итоговые файлы находятся в [mac](../data/output/mac/v9a_plus/final/) и [sneaker](../data/output/sneaker/v9a_plus/final/). Копии в ComfyUI-Shared/output/diploma_v9a_plus/mac и sneaker проверены по SHA-256. В каждом каталоге есть GLB, параметры камер, before_after.jpg, views.jpg, comparison.jpg и метрики. Данные в data/output исключены из Git.

| Набор | Опорное фото и угол | В финальной текстуре | Граней | IoU до → после | MAE RGB до → после |
|---|---|---:|---:|---:|---:|
| sneaker | 8310.jpg, 56,6° | 24 из 24 | 219 992 | 0,807 → 0,916 | 0,10484 → 0,06183 |
| mac | 8337.jpg, 50° | 29 из 39 | 219 996 | 0,843 → 0,918 | 0,12068 → 0,12062 |

В common.json взято пересечение кадров, оценённых во всех четырёх вариантах (24 для sneaker и 25 для mac). В metrics.json лежат все оценки финальной версии. Для mac суммарная ошибка цвета почти не изменилась. Лучше читаются клавиатура и узор крышки, но мелкий текст, грани и нижняя крышка переданы с дефектами. У sneaker остались искажения на шнурках и пятке.

Дополнительный этап после полного запуска выполнялся из Python DiplomaWorkflow по исходникам проекта. В poses проверены приближённые углы, в priority дополнительно уточнены веса и отдельные ракурсы. Для кроссовка вручную разделены виды с пятки и носка, увеличен вклад 8317 и 8326. Для ноутбука оси заданы по нормалям плоскостей клавиатуры и экрана, усилены 8337 и 8355. Десять кадров с неполным объектом, бликами или неудачной регистрацией исключены из финальной проекции через null. Их данные могут участвовать в предшествующей обработке v5. Параметры в JSON относятся только к этим двум съёмкам. Автоматический граф не подставляет их в другие проекты.

Из корня проекта в PowerShell. Каталог --work для новых экспериментов лучше указывать отдельно, чтобы сохранить журналы первой проверки.

```powershell
$comfy = 'D:\Comfy-Desktop\ComfyUI-Installs\DiplomaWorkflow\ComfyUI'
$py = "$comfy\.venv\Scripts\python.exe"
$config = Join-Path $env:APPDATA 'Comfy Desktop\instance-model-paths\inst-1797107586329.yaml' # Укажите YAML своего экземпляра
& $py scripts/test_v8_server.py --comfy $comfy --config $config --input D:\Diploma\data\input --work data/output/sneaker/v9a_plus/repeat --version v9a_plus --folder sneaker --anchor 8310.jpg --fov 56.6
& $py scripts/test_v8_server.py --comfy $comfy --config $config --input D:\Diploma\data\input --work data/output/mac/v9a_plus/repeat --version v9a_plus --folder mac --anchor 8337.jpg --fov 50
foreach ($name in 'sneaker','mac') {
    $base = "data/output/$name/v9a_plus"
    $run = (Get-ChildItem "$base/tuned/output/diploma_v5" -Directory | Sort-Object Name -Descending | Select-Object -First 1).FullName
    $dest = "$base/reprojected"
    & $py scripts/reproject_views.py $run "workflows/v9a_plus/${name}_views.json" $dest --comfy $comfy
    & $py scripts/inspect_object.py $dest "$dest/eval" --comfy $comfy
    & $py scripts/compare_textures.py --comfy $comfy --refs $dest --perspective "$dest/photo_v8_axes.json" --undo-alignment --out "$dest/eval" "$dest/photo_v8_axes.glb" "$dest/v9a_plus/A_plus.glb"
}
```

Для точного сравнения второй этап читает сохранённые результаты tuned. Чтобы обработать свежий прогон, замените tuned на repeat. При изменении геометрии проверьте нормали для mac. Продолжение работы — автоматический выбор опоры по видимости нескольких сторон и исключение неверных пар камер на симметричных объектах.

Контрольные изображения scripts/inspect_object.py строятся с фиксированных мировых направлений. Углы указаны в градусах как азимут и высота. Для сопоставления с фотографиями используется scripts/compare_textures.py с --perspective и --undo-alignment. Позиции камер подбираются отдельно для каждой реконструкции. Все кадры использованы при построении, поэтому это диагностика, независимой проверки здесь нет.
