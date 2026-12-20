# План моделей и workflow

Цель: сравнить модели на одних фотографиях объекта. Работать по очереди: 8 ГБ видеопамяти не позволяют уверенно запускать все тяжёлые модели одновременно.

| Модель | Роль | Где взять workflow и веса |
| --- | --- | --- |
| Qwen-Image 2.1 | Подготовка/редактирование входных снимков, создание недостающего ракурса; не восстанавливает 3D самостоятельно | [Руководство ComfyUI](https://docs.comfy.org/tutorials/image/qwen/qwen-image-2-1), [веса](https://huggingface.co/Comfy-Org/Qwen-Image-2.1) |
| TRELLIS.2 | Генерация текстурированного меша | [Руководство ComfyUI](https://docs.comfy.org/tutorials/3d/trellis2), встроенный шаблон 3D, [веса Comfy-Org](https://huggingface.co/Comfy-Org/TRELLIS.2) |
| TripoSR | Быстрый одноракурсный базовый результат | [Локальные узлы и простой workflow](https://github.com/flowtyone/ComfyUI-Flowty-TripoSR), [веса](https://huggingface.co/stabilityai/TripoSR) |
| Hunyuan3D-2.1 | Альтернативный 3D результат для сравнения | [официальный шаблон ComfyUI](https://github.com/Comfy-Org/workflow_templates/blob/main/templates/3d_hunyuan3d-v2.1.json), [веса](https://huggingface.co/Comfy-Org/hunyuan3D_2.1_repackaged) |

## Порядок установки

1. В Comfy Desktop выяснить активные каталоги `models`, `custom_nodes`, версию ComfyUI и Python. Обновить ComfyUI через интерфейс приложения.
2. Открыть официальный шаблон **Hunyuan3D 2.1**. Он требует `hunyuan_3d_v2.1.safetensors` в `models/checkpoints/`; это первый проверяемый 3D вариант.
3. Открыть встроенный шаблон **TRELLIS.2**. Скачать указанные в его загрузчиках веса из репозитория Comfy-Org. Для базового варианта потребуются `trellis_2_int8_convrot.safetensors` (`diffusion_models/`), `trellis_2_shape_vae_bf16.safetensors`, `trellis_2_texture_vae_bf16.safetensors` (`vae/`) и `dino_v3_L_naf_fp32.safetensors` (`clip_vision/`).
4. Для **TripoSR** установить именно `flowtyone/ComfyUI-Flowty-TripoSR` через ComfyUI Manager, затем загрузить его `workflow_simple.json`. Файл `model.ckpt` берётся из `stabilityai/TripoSR`; точную папку для веса проверить по README установленной версии узла. Узлы `ComfyUI-Tripo` обращаются к облачному API и не являются TripoSR.
5. Для **Qwen-Image 2.1** открыть встроенный шаблон Image Edit и скачать только перечисленные в нём веса. Его использовать как отдельный этап подготовки изображения, поскольку новые ракурсы могут менять форму объекта.
6. После каждого запуска экспортировать workflow в `workflows/`, результат `.glb` в `data/output/<object_id>/`, записать время, расход памяти и визуальные дефекты. Сравнивать на одинаковом исходном снимке; затем перейти к нескольким ракурсам.

## ComfyUI-MCP

В текущей сессии подключённого инструмента ComfyUI-MCP нет. Когда локальный сервер MCP будет подключён к Codex, сначала запросить список узлов и активные пути моделей, затем проверить workflow через API ComfyUI. Конкретный MCP-пакет и его настройки следует выбирать под установленную версию Comfy Desktop; этот репозиторий не содержит выдуманной конфигурации сервера.

## Ограничения эксперимента

TripoSR, Hunyuan3D-2.1 и стандартный TRELLIS.2 workflow обычно начинают с одного изображения. Для прямого использования нескольких настоящих фото уже предусмотрен Pixal3D MultiView из основного README. Генерация недостающих видов через Qwen может помочь внешнему виду, но не подтверждает геометрическую точность.
