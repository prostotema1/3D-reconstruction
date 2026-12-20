# MCP для локального ComfyUI

Codex настроен на локальный MCP-мост [scripts/comfyui_mcp.py](../scripts/comfyui_mcp.py). Запись `[mcp_servers.comfyui]` добавлена в `%USERPROFILE%\.codex\config.toml`. Она запускает Python из `DiplomaWorkflow/standalone-env` и обращается только к `http://127.0.0.1:8188`. После перезапуска или перезагрузки Codex инструменты должны появиться под именем `comfyui`.

Доступны `comfy_health`, `comfy_queue`, `comfy_get_run`, `comfy_list_nodes`, `comfy_get_node` и `comfy_run_workflow`. Последний принимает **API-format JSON** внутри `D:\Diploma`, например `workflows/v4/photos_to_pixal.api.json`; UI JSON не подходит. Запуск тяжёлого workflow выполняется только по явной задаче пользователя.

Проверено через MCP stdio: `initialize`, `tools/list`, `comfy_health`, `comfy_get_node` для `DiplomaSelectFourViews` и `comfy_queue`. `comfy_health` вернул активный ComfyUI 0.48.2 на порту 8188 с RTX 4060 Ti. Новой генерации при проверке не запускали.

Планировалось установить [comfyui-mcp](https://github.com/yutianxiao6/comfyui-mcp), который также поставляет skill и больше инструментов. Исходники скачаны в `tools/comfyui-mcp`, но `pip install -e` не завершился: соединение сбрасывалось при загрузке `hatchling` с `files.pythonhosted.org`. Папка `tools/` исключена из Git. После восстановления доступа к PyPI можно установить этот пакет в отдельный venv и заменить команду MCP в `config.toml`; смешивать два сервера под одним именем не следует.

Работающий мост не требует новых пакетов и не меняет окружение ComfyUI. Он покрывает чтение состояния, схем узлов и отправку наших workflow. Редактирование графа через MCP и синхронизация открытого canvas пока не реализованы; для этого нужен полный сервер `comfyui-mcp`.
