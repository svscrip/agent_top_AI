# Модуль для загрузки переменных окружения из файла .env.
import os  # Стандартный модуль os нужен для чтения переменных окружения.
from dotenv import load_dotenv  # Функция load_dotenv читает пары ключ=значение из .env.

load_dotenv()  # Загружаем .env в переменные окружения процесса при импорте модуля.

is_stdio = os.getenv("IS_STDIO", "True")  # Режим MCP-сервера: "True" — stdio, иначе streamable-http.
OPEN_AI_KEY = os.getenv("OPEN_AI_KEY")  # Ключ OpenAI (используется только при необходимости).
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")  # Ключ OpenRouter для прежних экспериментов.
ROUTERAI_API_KEY = os.getenv("ROUTERAI_API_KEY")  # Ключ RouterAI для основного агента и экспериментов.
ROUTERAI_BASE_URL = os.getenv("ROUTERAI_BASE_URL", "https://routerai.ru/api/v1")  # Базовый URL OpenAI-совместимого API RouterAI.
ROUTERAI_MODEL = os.getenv("ROUTERAI_MODEL", "openai/gpt-oss-20b")  # Имя модели RouterAI по умолчанию.
