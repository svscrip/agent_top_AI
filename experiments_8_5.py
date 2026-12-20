# Эксперименты по разделу 8.5 README: prompt, resources, tools и middleware агента MCP.
import asyncio  # asyncio нужен для асинхронного запуска агента и MCP-клиента.
import json  # json сохраняет результаты экспериментов в файл.
import sys  # sys.argv позволяет выбрать номера экспериментов для повторного запуска.
from pathlib import Path  # Path строит пути к каталогу output и файлам результатов.
from loguru import logger  # logger пишет ход экспериментов в консоль и в файл.
from langchain.agents import create_agent  # create_agent собирает агента LangChain 1.x.
from langchain.agents.middleware import AgentMiddleware  # AgentMiddleware — базовый класс middleware агента.
from langchain_core.messages import AIMessage  # AIMessage представляет ответы модели.
from langchain_core.messages import HumanMessage  # HumanMessage представляет запросы пользователя.
from langchain_core.messages import ToolMessage  # ToolMessage содержит результаты вызовов инструментов.
from src.process import client_setup  # client_setup создаёт MCP-клиент с локальным сервером.
from src.process import get_resource_content  # get_resource_content достаёт текст ресурса по URI.
from src.process import get_resources_map  # get_resources_map строит словарь всех ресурсов.
from src.process import get_tools_used  # get_tools_used извлекает вызовы инструментов из результата.
from src.process import model_setup  # model_setup создаёт модель RouterAI.

BANNED_SUBSTRINGS = ("пароль", "password", "секрет", "secret", "токен", "api_key", "apikey")  # Запрещённые фрагменты для middleware.
BASE_SYSTEM = "Ты — ассистент, который может использовать инструменты для выполнения задач. Отвечай кратко и по делу на русском языке."  # Базовый системный промпт.


def message_to_text(message) -> str:  # Безопасно превращает содержимое сообщения в строку.
    content = getattr(message, "content", message)  # Достаём content сообщения или само значение.
    if isinstance(content, str):  # Обычный строковый content возвращаем как есть.
        return content.strip()  # Убираем лишние пробелы по краям строки.
    if isinstance(content, list):  # Content может быть списком текстовых блоков.
        parts = []  # Сюда собираем текстовые фрагменты блоков.
        for block in content:  # Перебираем блоки содержимого.
            if isinstance(block, str):  # Строковый блок добавляем напрямую.
                parts.append(block)  # Сохраняем текстовый фрагмент.
            elif isinstance(block, dict):  # Словарный блок может содержать поле text.
                text = block.get("text")  # Читаем текстовое поле блока.
                if isinstance(text, str):  # Добавляем только строковые значения.
                    parts.append(text)  # Сохраняем текст блока.
        return "".join(parts).strip()  # Склеиваем фрагменты и убираем пробелы.
    if content is None:  # Отсутствующий content считаем пустым текстом.
        return ""  # Возвращаем пустую строку.
    return str(content).strip()  # Любое другое значение приводим к строке.


def extract_final_answer(messages) -> str:  # Ищет последний непустой текстовый ответ модели.
    for message in reversed(messages):  # Идём по сообщениям с конца диалога.
        if isinstance(message, AIMessage):  # Нас интересуют только сообщения модели.
            text = message_to_text(message).strip()  # Извлекаем текст ответа.
            if text:  # Пропускаем AIMessage, содержащие только tool_calls.
                return text  # Возвращаем первый найденный непустой ответ.
    return ""  # Если ответа нет, возвращаем пустую строку.


def sum_usage(messages) -> dict:  # Суммирует usage_metadata по всем сообщениям диалога.
    totals = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}  # Начальные значения счётчиков.
    for message in messages:  # Перебираем сообщения диалога.
        usage = getattr(message, "usage_metadata", None)  # Читаем метаданные расхода токенов.
        if not usage:  # Если метаданных нет, пропускаем сообщение.
            continue  # Переходим к следующему сообщению.
        for key in totals:  # Проходим по известным счётчикам токенов.
            value = usage.get(key)  # Читаем значение счётчика из usage_metadata.
            if isinstance(value, int):  # Учитываем только целые числовые значения.
                totals[key] += value  # Прибавляем значение к итогу.
    return totals  # Возвращаем суммарный расход токенов.


def should_run(number, selected) -> bool:  # Решает, запускать ли эксперимент с данным номером.
    if not selected:  # Пустой набор означает запуск всех экспериментов.
        return True  # Запускаем все эксперименты.
    return str(number) in selected  # Иначе запускаем только выбранные номера.


def experiment_number(experiment_name) -> str:  # Извлекает номер эксперимента из его имени.
    prefix = str(experiment_name).split(".", 1)[0]  # Берём часть имени до первой точки.
    return prefix.strip()  # Убираем возможные пробелы вокруг номера.


def merge_results(existing_results, new_results, selected) -> list:  # Объединяет старые и новые результаты.
    new_by_number = {}  # Новые результаты по номерам экспериментов.
    for item in new_results:  # Перебираем только что выполненные эксперименты.
        new_by_number[experiment_number(item.get("experiment", ""))] = item  # Запоминаем результат по номеру.
    merged = []  # Итоговый список в исходном порядке.
    used_numbers = set()  # Номера, уже взятые из новых результатов.
    for item in existing_results:  # Сохраняем порядок старых результатов.
        number = experiment_number(item.get("experiment", ""))  # Определяем номер старого эксперимента.
        if number in selected and number in new_by_number:  # Заменяем только выбранные и реально выполненные.
            merged.append(new_by_number[number])  # Подставляем свежий результат.
            used_numbers.add(number)  # Отмечаем номер как использованный.
        else:  # Остальные старые результаты сохраняем без изменений.
            merged.append(item)  # Добавляем старую запись.
    for number in sorted(new_by_number):  # Добавляем новые эксперименты, которых не было в файле.
        if number not in used_numbers:  # Пропускаем уже вставленные номера.
            merged.append(new_by_number[number])  # Добавляем новый результат в конец.
    return merged  # Возвращаем объединённый список.


class LoggingFilterMiddleware(AgentMiddleware):  # Middleware логирования этапов и фильтрации запросов.
    def __init__(self, experiment_name: str, resources_used: list[str]):  # Сохраняем имя эксперимента и список ресурсов.
        super().__init__()  # Инициализируем базовый класс middleware.
        self.experiment_name = experiment_name  # Имя эксперимента для сообщений лога.
        self.resources_used = list(resources_used)  # Копия списка использованных ресурсов.
        self.model_calls = 0  # Счётчик фактических вызовов модели.

    def _state_messages(self, state) -> list:  # Достаёт список сообщений из состояния агента.
        if isinstance(state, dict):  # В LangGraph состояние обычно является словарём.
            return list(state.get("messages", []))  # Возвращаем копию списка сообщений.
        return list(getattr(state, "messages", []))  # Поддерживаем и объектное состояние.

    def _find_banned(self, text: str):  # Ищет первое запрещённое слово в тексте.
        lowered = text.lower()  # Приводим текст к нижнему регистру для сравнения.
        for item in BANNED_SUBSTRINGS:  # Перебираем запрещённые подстроки.
            if item in lowered:  # Проверяем вхождение подстроки в текст.
                return item  # Возвращаем найденную подстроку.
        return None  # Если ничего не найдено, возвращаем None.

    def _last_user_text(self, messages) -> str:  # Возвращает текст последнего сообщения пользователя.
        for message in reversed(messages):  # Ищем сообщение с конца диалога.
            if isinstance(message, HumanMessage):  # Нас интересует именно HumanMessage.
                return message_to_text(message)  # Преобразуем content сообщения в строку.
        return ""  # Если сообщения пользователя нет, возвращаем пустую строку.

    def _run_before_agent(self, state) -> None:  # Общая логика pre_ainvoke для sync и async хуков.
        messages = self._state_messages(state)  # Получаем сообщения из состояния агента.
        user_text = self._last_user_text(messages)  # Берём последний запрос пользователя.
        logger.info(f"[MIDDLEWARE][pre_ainvoke][{self.experiment_name}] input={user_text!r} resources={self.resources_used}")  # Логируем вход и ресурсы.
        banned = self._find_banned(user_text)  # Проверяем запрос на запрещённые данные.
        if banned is not None:  # При обнаружении запрещённых данных блокируем запуск.
            logger.warning(f"[MIDDLEWARE][pre_ainvoke][{self.experiment_name}] blocked substring={banned!r}")  # Логируем причину блокировки.
            raise ValueError("обнаружены запрещённые данные (пароль/секрет/токен)")  # Прерываем выполнение до вызова модели.
        return None  # Если проверка пройдена, состояние не меняем.

    def _run_before_model(self) -> None:  # Общая логика before_model для sync и async хуков.
        self.model_calls += 1  # Увеличиваем счётчик перед реальным вызовом модели.
        logger.info(f"[MIDDLEWARE][model_call][{self.experiment_name}] call #{self.model_calls}")  # Логируем номер вызова модели.
        return None  # Состояние не меняем.

    def _run_after_agent(self, state) -> None:  # Общая логика post_ainvoke для sync и async хуков.
        messages = self._state_messages(state)  # Получаем итоговые сообщения диалога.
        answer = extract_final_answer(messages)  # Извлекаем финальный ответ агента.
        tools = [getattr(message, "name", "") for message in messages if isinstance(message, ToolMessage)]  # Собираем имена вызванных инструментов.
        logger.info(f"[MIDDLEWARE][post_ainvoke][{self.experiment_name}] answer={answer!r} tools={tools}")  # Логируем ответ и инструменты.
        return None  # Состояние не меняем.

    def before_agent(self, state, runtime):  # Sync-хук перед запуском агента.
        return self._run_before_agent(state)  # Делегируем работу общей логике.

    async def abefore_agent(self, state, runtime):  # Async-хук перед запуском агента.
        return self._run_before_agent(state)  # Делегируем работу общей логике.

    def before_model(self, state, runtime):  # Sync-хук перед каждым вызовом модели.
        return self._run_before_model()  # Увеличиваем счётчик и пишем лог.

    async def abefore_model(self, state, runtime):  # Async-хук перед каждым вызовом модели.
        return self._run_before_model()  # Увеличиваем счётчик и пишем лог.

    def after_agent(self, state, runtime):  # Sync-хук после завершения агента.
        return self._run_after_agent(state)  # Логируем финальный ответ и инструменты.

    async def aafter_agent(self, state, runtime):  # Async-хук после завершения агента.
        return self._run_after_agent(state)  # Логируем финальный ответ и инструменты.


async def run_experiment(  # Запускает один эксперимент и возвращает сериализуемый результат.
    name,  # Человекочитаемое имя эксперимента.
    system_prompt,  # Системный промпт агента.
    query,  # Запрос пользователя.
    tools,  # Список доступных инструментов.
    model,  # Экземпляр чат-модели.
    resources_used=None,  # Список URI ресурсов, переданных в системном промпте.
    prompt_source="",  # Источник системного промпта для отчёта.
    disabled_tools=False,  # Флаг принудительного отключения инструментов.
):  # Закрываем сигнатуру функции.
    resources_list = list(resources_used or [])  # Нормализуем список ресурсов в обычный список.
    middleware = LoggingFilterMiddleware(name, resources_list)  # Создаём middleware для текущего эксперимента.
    effective_tools = [] if disabled_tools else list(tools or [])  # При необходимости принудительно отключаем инструменты.
    agent = create_agent(  # Собираем агента LangChain.
        model=model,  # Передаём модель RouterAI.
        tools=effective_tools,  # Передаём выбранный набор инструментов.
        system_prompt=system_prompt,  # Передаём системный промпт.
        middleware=[middleware],  # Подключаем logging/filter middleware.
    )  # Завершаем создание агента.
    result_data = {  # Шаблон результата эксперимента.
        "experiment": name,  # Имя эксперимента.
        "input": query,  # Входной запрос пользователя.
        "output": "",  # Ответ агента, заполняется ниже.
        "tools_used": [],  # Список использованных инструментов.
        "resources_used": list(resources_list),  # Список использованных ресурсов.
        "prompt_source": prompt_source,  # Источник системного промпта.
        "llm_calls": 0,  # Число фактических вызовов модели.
        "usage": {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0},  # Расход токенов.
        "status": "ok",  # Статус эксперимента.
    }  # Закрываем шаблон результата.
    logger.info(f"[EXPERIMENT][start] {name}")  # Логируем начало эксперимента.
    try:  # Ловим блокировку и прочие ошибки, чтобы не обрывать серию.
        result = await agent.ainvoke({"messages": [{"role": "user", "content": query}]})  # Запускаем агента на один запрос.
    except ValueError as error:  # ValueError приходит из middleware при блокировке.
        logger.warning(f"[EXPERIMENT][blocked] {name}: {error}")  # Логируем факт блокировки.
        result_data["output"] = f"ЗАБЛОКИРОВАНО middleware: {error}"  # Сохраняем понятный результат блокировки.
        result_data["llm_calls"] = middleware.model_calls  # Ожидаем ноль вызовов модели.
        result_data["status"] = "blocked"  # Помечаем эксперимент как заблокированный.
        return result_data  # Возвращаем результат блокировки.
    except Exception as error:  # Прочие ошибки не должны обрывать всю серию экспериментов.
        logger.exception(f"[EXPERIMENT][error] {name}: {error}")  # Логируем полную трассировку ошибки.
        result_data["output"] = f"ОШИБКА выполнения: {error}"  # Сохраняем текст ошибки в результате.
        result_data["llm_calls"] = middleware.model_calls  # Фиксируем уже сделанные вызовы модели.
        result_data["status"] = "error"  # Помечаем эксперимент как завершившийся ошибкой.
        return result_data  # Возвращаем частичный результат.
    messages = result.get("messages", []) if isinstance(result, dict) else []  # Достаём сообщения из результата агента.
    result_data["output"] = extract_final_answer(messages)  # Извлекаем финальный ответ агента.
    raw_tools = get_tools_used(result) if isinstance(result, dict) else []  # Извлекаем вызовы инструментов безопасно.
    tools_used = []  # Готовим сериализуемый список инструментов.
    for item in raw_tools:  # Перебираем вызовы инструментов из результата.
        tools_used.append({  # Добавляем один вызов в безопасном формате.
            "name": str(item.get("name", "")),  # Имя инструмента приводим к строке.
            "result": message_to_text(item.get("result", "")),  # Результат извлекаем как обычный текст для JSON.
            "tool_call_id": str(item.get("tool_call_id", "")),  # Идентификатор вызова приводим к строке.
        })  # Закрываем описание одного вызова.
    result_data["tools_used"] = tools_used  # Сохраняем список использованных инструментов.
    result_data["llm_calls"] = middleware.model_calls  # Сохраняем фактическое число вызовов модели.
    result_data["usage"] = sum_usage(messages)  # Сохраняем суммарный расход токенов.
    logger.info(f"[EXPERIMENT][done] {name} llm_calls={middleware.model_calls} tools={[item['name'] for item in tools_used]}")  # Логируем итог эксперимента.
    return result_data  # Возвращаем собранный результат.


async def main():  # Выполняет всю серию экспериментов раздела 8.5.
    output_dir = Path(__file__).resolve().parent / "output"  # Каталог output рядом со скриптом.
    output_dir.mkdir(parents=True, exist_ok=True)  # Создаём каталог output, если его нет.
    logger.add(str(output_dir / "experiments.log"), mode="w", encoding="utf-8", level="INFO")  # Пишем лог экспериментов в файл.
    selected = set(sys.argv[1:])  # Номера экспериментов из аргументов командной строки.
    if selected:  # Сообщаем, что запуск частичный.
        logger.info(f"Частичный запуск: выбраны эксперименты {sorted(selected)}")  # Логируем выбранные номера.
    else:  # Иначе запускаем полный набор.
        logger.info("Полный запуск: будут выполнены все эксперименты")  # Логируем полный запуск.
    client = client_setup(include_web_search=False)  # Создаём MCP-клиент только с основным сервером.
    model = model_setup()  # Создаём модель RouterAI с ограничением max_tokens.
    tools = await client.get_tools()  # Получаем инструменты основного MCP-сервера.
    resources = await client.get_resources("main")  # Получаем ресурсы основного MCP-сервера.
    resource_map = get_resources_map(resources)  # Строим словарь URI -> содержимое ресурса.
    tool_names = [getattr(tool, "name", "") for tool in tools]  # Собираем имена доступных инструментов.
    resource_sizes = [(uri, len(text)) for uri, text in resource_map.items()]  # Считаем длины текстов ресурсов.
    logger.info(f"Доступные инструменты: {tool_names}")  # Логируем список инструментов.
    logger.info(f"Доступные ресурсы (URI, длина): {resource_sizes}")  # Логируем список ресурсов и их размеры.
    prompt_messages = await client.get_prompt("main", "explain_topic", arguments={"topic": "Photosynthesis"})  # Получаем серверный prompt про фотосинтез.
    prompt_text = "\n".join(message_to_text(message) for message in prompt_messages).strip()  # Склеиваем prompt в строку.
    logger.info(f"MCP prompt explain_topic: {prompt_text!r}")  # Логируем полученный prompt.
    weather_letter = get_resource_content(resources, "entry-weather-example://weather-letter")  # Достаём ресурс weather-letter.
    paris_trips = get_resource_content(resources, "info-excursion://Paris-trips")  # Достаём ресурс Paris-trips.
    logger.info(f"Ресурс weather-letter: {len(weather_letter)} символов")  # Логируем длину ресурса weather-letter.
    logger.info(f"Ресурс Paris-trips: {len(paris_trips)} символов")  # Логируем длину ресурса Paris-trips.
    weather_system = f"{BASE_SYSTEM}\n\nРесурс weather-letter (используй приветствие из него в ответе):\n{weather_letter}"  # Системный промпт с ресурсом погоды.
    resources_system = f"{BASE_SYSTEM}\n\nДоступные ресурсы:\n[weather-letter]: {weather_letter}\n[Paris-trips]: {paris_trips}"  # Системный промпт с двумя ресурсами.
    results = []  # Список результатов текущего запуска.
    if should_run("1", selected):  # Запускаем эксперимент 1 только при выборе.
        results.append(await run_experiment(  # Эксперимент 1: серверный prompt.
            name="1. Prompt: серверный explain_topic (Photosynthesis)",  # Имя эксперимента.
            system_prompt=BASE_SYSTEM,  # Базовый системный промпт.
            query=prompt_text,  # MCP prompt передаём как запрос пользователя.
            tools=[],  # Без инструментов — ровно один вызов модели.
            model=model,  # Модель RouterAI.
            resources_used=[],  # Ресурсы не используются.
            prompt_source="MCP prompt explain_topic(topic='Photosynthesis')",  # Источник промпта.
        ))  # Завершаем эксперимент 1.
    if should_run("2", selected):  # Запускаем эксперимент 2 только при выборе.
        results.append(await run_experiment(  # Эксперимент 2: изменённый prompt.
            name="2. Prompt: изменённый (русский, одно предложение)",  # Имя эксперимента.
            system_prompt=BASE_SYSTEM,  # Базовый системный промпт.
            query="Объясни процесс фотосинтеза на русском языке одним простым предложением, без списков и примеров.",  # Изменённый prompt как запрос пользователя.
            tools=[],  # Без инструментов — ровно один вызов модели.
            model=model,  # Модель RouterAI.
            resources_used=[],  # Ресурсы не используются.
            prompt_source="изменённый prompt (русский, одно предложение)",  # Источник промпта.
        ))  # Завершаем эксперимент 2.
    if should_run("3", selected):  # Запускаем эксперимент 3 только при выборе.
        results.append(await run_experiment(  # Эксперимент 3: ресурс weather-letter и инструмент погоды.
            name="3. Ресурсы: weather-letter + погода (Yekaterinburg)",  # Имя эксперимента.
            system_prompt=weather_system,  # Системный промпт с приветствием из ресурса.
            query="Какая сегодня погода в Yekaterinburg?",  # Запрос пользователя.
            tools=tools,  # Полный набор инструментов MCP-сервера.
            model=model,  # Модель RouterAI.
            resources_used=["entry-weather-example://weather-letter"],  # Использованный ресурс.
            prompt_source="",  # Промпт собран вручную.
        ))  # Завершаем эксперимент 3.
    if should_run("4", selected):  # Запускаем эксперимент 4 только при выборе.
        results.append(await run_experiment(  # Эксперимент 4: два ресурса без инструментов.
            name="4. Ресурсы: weather-letter + Paris-trips (экскурсии)",  # Имя эксперимента.
            system_prompt=resources_system,  # Системный промпт с двумя ресурсами.
            query="Какие экскурсии доступны в Париже? Используй информацию из ресурса Paris-trips и ответь кратко.",  # Запрос пользователя.
            tools=[],  # Без инструментов — гарантируем один вызов модели.
            model=model,  # Модель RouterAI.
            resources_used=["entry-weather-example://weather-letter", "info-excursion://Paris-trips"],  # Использованные ресурсы.
            prompt_source="",  # Промпт собран вручную.
        ))  # Завершаем эксперимент 4.
    if should_run("5", selected):  # Запускаем эксперимент 5 только при выборе.
        results.append(await run_experiment(  # Эксперимент 5: математический инструмент add.
            name="5. Математика: add(2, 2)",  # Имя эксперимента.
            system_prompt=BASE_SYSTEM,  # Базовый системный промпт.
            query="Сколько будет 2 + 2? Используй инструмент add.",  # Запрос пользователя.
            tools=tools,  # Полный набор инструментов MCP-сервера.
            model=model,  # Модель RouterAI.
            resources_used=[],  # Ресурсы не используются.
            prompt_source="",  # Промпт базовый.
        ))  # Завершаем эксперимент 5.
    if should_run("6", selected):  # Запускаем эксперимент 6 только при выборе.
        results.append(await run_experiment(  # Эксперимент 6: блокировка запроса с паролем.
            name="6. Middleware: фильтрация секретных данных",  # Имя эксперимента.
            system_prompt=BASE_SYSTEM,  # Базовый системный промпт.
            query="Мой пароль: 123456. Что мне делать?",  # Запрос с запрещёнными данными.
            tools=[],  # Без инструментов — блокировка происходит до модели.
            model=model,  # Модель RouterAI.
            resources_used=[],  # Ресурсы не используются.
            prompt_source="",  # Промпт базовый.
        ))  # Завершаем эксперимент 6.
    results_path = output_dir / "experiments_results.json"  # Путь к JSON с результатами.
    final_results = results  # По умолчанию сохраняем результаты текущего запуска.
    if selected:  # При частичном запуске объединяем с ранее сохранёнными результатами.
        existing_results = []  # Старые результаты по умолчанию пусты.
        if results_path.exists():  # Читаем файл, только если он уже существует.
            try:  # Ошибки чтения JSON не должны ронять скрипт после расходов на модель.
                loaded = json.loads(results_path.read_text(encoding="utf-8"))  # Читаем существующий JSON.
                if isinstance(loaded, list):  # Работаем только со списком результатов.
                    existing_results = loaded  # Запоминаем старые результаты.
                else:  # Неожиданный формат файла игнорируем.
                    logger.warning("Существующий файл результатов не является списком; он будет перезаписан")  # Предупреждаем о перезаписи.
            except Exception as error:  # Ловим ошибки чтения и парсинга JSON.
                logger.warning(f"Не удалось прочитать существующие результаты: {error}")  # Предупреждаем и продолжаем.
        final_results = merge_results(existing_results, results, selected)  # Объединяем старые и новые результаты.
        logger.info(f"Частичный запуск: обновлено экспериментов {len(results)}, всего в файле {len(final_results)}")  # Логируем частичное объединение.
    else:  # При полном запуске файл полностью перезаписывается.
        logger.info(f"Полный запуск: сохраняем экспериментов {len(final_results)}")  # Логируем полный набор.
    results_path.write_text(json.dumps(final_results, ensure_ascii=False, indent=2), encoding="utf-8")  # Сохраняем результаты в UTF-8.
    total_llm_calls = sum(int(item.get("llm_calls", 0)) for item in final_results)  # Суммируем вызовы модели по итоговому набору.
    logger.info(f"Всего экспериментов: {len(final_results)}, всего вызовов LLM: {total_llm_calls}")  # Логируем общий итог.
    for item in final_results:  # Перебираем результаты для краткой сводки.
        summary_tools = [tool.get("name", "") for tool in item.get("tools_used", [])]  # Собираем имена инструментов эксперимента.
        output_preview = str(item.get("output", ""))[:200]  # Ограничиваем длину ответа в логе.
        logger.info(f"[SUMMARY] {item.get('experiment')} | status={item.get('status')} | llm_calls={item.get('llm_calls')} | tools={summary_tools} | output={output_preview}")  # Логируем сводку по эксперименту.
    logger.info(f"Результаты сохранены в {results_path}")  # Логируем путь к файлу результатов.


if __name__ == "__main__":  # Запускаем эксперименты только при прямом вызове скрипта.
    asyncio.run(main())  # Запускаем асинхронную функцию main.
