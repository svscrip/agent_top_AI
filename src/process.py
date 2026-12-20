# Вспомогательные функции: настройка MCP-клиента, модели и извлечение данных.
import sys  # sys.executable даёт путь к текущему Python, который запустит MCP-сервер.
from pathlib import Path  # Path используется для построения путей проекта.
from langchain_core.messages import ToolMessage  # ToolMessage содержит результаты вызовов инструментов.
from langchain_mcp_adapters.client import MultiServerMCPClient  # Клиент для подключения к MCP-серверам.
from langchain_openai import ChatOpenAI  # ChatOpenAI — клиент OpenAI-совместимого API RouterAI.
from loguru import logger  # logger пишет диагностические сообщения.
from src.utils.secrets import ROUTERAI_API_KEY  # Ключ доступа к RouterAI.
from src.utils.secrets import ROUTERAI_BASE_URL  # Базовый URL API RouterAI.
from src.utils.secrets import ROUTERAI_MODEL  # Имя используемой модели RouterAI.

PROJECT_ROOT = Path(__file__).resolve().parents[1]  # Корень проекта: каталог на уровень выше src.


def get_tools_used(response):  # Извлекает инструменты, вызванные агентом, из результата ainvoke.
    tools = []  # Список для накопления описаний использованных инструментов.
    for m in response["messages"]:  # Проходим по всем сообщениям диалога.
        if isinstance(m, ToolMessage):  # ToolMessage означает, что инструмент действительно вызывался.
            tools.append({  # Добавляем компактное описание вызова инструмента.
                "name": getattr(m, "name", ""),  # Имя инструмента.
                "result": m.content,  # Результат, который вернул инструмент.
                "tool_call_id": getattr(m, "tool_call_id", ""),  # Идентификатор вызова инструмента.
            })  # Завершаем описание одного вызова.
    return tools  # Возвращаем список использованных инструментов.


def get_resource_content(resources, uri="entry-weather-example://weather-letter"):  # Достаёт текст ресурса по точному URI.
    for blob in resources:  # Перебираем все ресурсы, полученные от MCP-сервера.
        blob_uri = str(blob.metadata.get("uri", ""))  # Читаем URI ресурса безопасно, без KeyError.
        logger.info(f"URI: {blob_uri}, MIME type: {blob.mimetype}")  # Логируем URI и MIME-тип ресурса.
        if blob_uri == uri:  # Сравниваем URI целиком, а не подстрокой, как в старой версии.
            return blob.as_string()  # Возвращаем содержимое найденного ресурса как строку.
    return ""  # Если ресурс не найден, возвращаем пустую строку.


def get_resources_map(resources) -> dict[str, str]:  # Строит словарь «URI ресурса -> его текст».
    mapping = {}  # Пустой словарь для результата.
    for blob in resources:  # Перебираем все ресурсы от MCP-сервера.
        blob_uri = str(blob.metadata.get("uri", ""))  # Получаем URI ресурса без риска KeyError.
        if not blob_uri:  # Пропускаем ресурсы без URI, если такие встретятся.
            continue  # Переходим к следующему ресурсу.
        mapping[blob_uri] = blob.as_string()  # Сохраняем текст ресурса под его URI.
    return mapping  # Возвращаем готовый словарь ресурсов.


def client_setup(include_web_search: bool = True) -> MultiServerMCPClient:  # Создаёт MCP-клиент с нужными серверами.
    connections = {  # Словарь подключений к MCP-серверам.
        "main": {  # Основной локальный сервер из mcp-server.py.
            "transport": "stdio",  # Общаемся с сервером через stdio.
            "command": sys.executable,  # Запускаем сервер тем же Python, что и клиент.
            "args": [str(PROJECT_ROOT / "mcp-server.py")],  # Передаём абсолютный путь к файлу сервера.
            "cwd": str(PROJECT_ROOT),  # Рабочий каталог сервера — корень проекта для чтения src/data.
            "env": {"IS_STDIO": "True", "PYTHONIOENCODING": "utf-8"},  # Форсируем stdio и UTF-8 в дочернем процессе.
        },  # Закрываем описание основного сервера.
    }  # Закрываем словарь подключений.
    if include_web_search:  # Внешний сервер поиска нужен только основному сценарию main.py.
        connections["web_search"] = {  # Добавляем внешний MCP-сервер поиска в интернете.
            "transport": "stdio",  # Он тоже запускается как дочерний процесс через stdio.
            "command": "uvx",  # Утилита uvx запускает Python-пакет без ручной установки.
            "args": ["duckduckgo-mcp-server"],  # Пакет MCP-сервера DuckDuckGo.
        }  # Закрываем описание сервера web_search.
    return MultiServerMCPClient(connections)  # Создаём клиент с собранной конфигурацией.


def model_setup(max_tokens: int = 1200) -> ChatOpenAI:  # Создаёт модель ChatOpenAI через RouterAI.
    if not ROUTERAI_API_KEY:  # Без ключа обращаться к API бессмысленно.
        raise RuntimeError("Не задан ROUTERAI_API_KEY. Добавьте ключ в .env (см. .env.example).")  # Понятная ошибка вместо сетевого сбоя.
    model = ChatOpenAI(  # Создаём клиент чат-модели.
        model=ROUTERAI_MODEL,  # Имя модели берём из переменной окружения.
        base_url=ROUTERAI_BASE_URL,  # Указываем OpenAI-совместимый эндпоинт RouterAI.
        temperature=0.0,  # Детерминированные ответы удобны для сравнения экспериментов.
        api_key=ROUTERAI_API_KEY,  # Передаём ключ RouterAI.
        max_tokens=max_tokens,  # Ограничиваем длину ответа для экономии бюджета.
        timeout=60,  # Ограничиваем время ожидания одного запроса.
    )  # Завершаем создание модели.
    return model  # Возвращаем настроенную модель.
