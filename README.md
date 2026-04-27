# Kyrgyzstan Tourism — Semantic Search

Пайплайн для сбора публичного контента туристических сайтов Кыргызстана и
семантического поиска по нему. Парсер → нормализация → эмбеддинги
(EmbeddingGemma) → Qdrant → FastAPI с веб-интерфейсом.

## Стек

- **Парсинг:** `httpx`, `BeautifulSoup`, `trafilatura`
- **Эмбеддинги:** `google/embeddinggemma-300m` (768-мерные, мультиязычные, ru/en/ky)
- **Векторное хранилище:** Qdrant (Docker или локальный файловый режим)
- **API:** FastAPI + минималистичный HTML/JS-фронт

## Структура

```
parser.py             — обход сайтов из kyrgyzstan_tourism_sites.json
                        (для SPA kettiktours.com внутри есть отдельный сборщик
                         через JSON-API, выбирается автоматически по домену)
normalize.py          — приведение к единой плоской схеме документов
embed.py              — построение эмбеддингов (чанки + агрегат документа)
qdrant_upload.py      — загрузка в Qdrant (две коллекции: docs / chunks)
qdrant_search.py      — CLI-поиск по Qdrant
search.py             — CLI-поиск по локальным .npz без Qdrant
api.py                — FastAPI: /search, /filters, /stats, /health, /ui
static/index.html     — веб-интерфейс
docker-compose.yml    — Qdrant в Docker
kyrgyzstan_tourism_sites.json — список источников
```

## Установка

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                # затем отредактируй
```

## Пайплайн

```bash
# 1. Скрапим сайты (несколько минут)
python parser.py

# 2. Чистим и нормализуем в плоскую схему
python normalize.py

# 3. Считаем эмбеддинги (на CPU — 5-15 минут, первая загрузка модели ~600 МБ)
python embed.py

# 4. Поднимаем Qdrant и заливаем
docker compose up -d
python qdrant_upload.py

# 5. Запускаем API
uvicorn api:app --host 0.0.0.0 --port 8000
# открой http://localhost:8000/ui
```

Альтернатива без Qdrant: `python search.py "юрт-кемпы на Иссык-Куле" --k 10`

## Конфигурация

Переменные окружения (см. `.env.example`):

- `QDRANT_URL` — адрес Qdrant (по умолчанию `http://localhost:6333`)
- `QDRANT_API_KEY` — API-ключ Qdrant. Без него `docker-compose` поднимет
  Qdrant без аутентификации — нормально для локалки, не выставляй такой
  инстанс наружу.
- `MODEL_NAME` — имя модели для `SentenceTransformer` (по умолчанию
  `google/embeddinggemma-300m`)
- `HF_TOKEN` — нужен только при первом скачивании модели, если HuggingFace
  потребует логин

## API

| Метод | Путь       | Назначение                                  |
| ----- | ---------- | ------------------------------------------- |
| GET   | `/ui`      | HTML-интерфейс                              |
| GET   | `/health`  | статус API и Qdrant                         |
| GET   | `/stats`   | размеры коллекций, имя модели               |
| GET   | `/filters` | доступные категории / источники / языки     |
| POST  | `/search`  | семантический поиск (см. `SearchRequest`)   |

Пример запроса:

```bash
curl -X POST http://localhost:8000/search \
  -H 'Content-Type: application/json' \
  -d '{"query":"трекинг на Иссык-Куле","k":5,"mode":"docs","language":"ru"}'
```

## О данных

Артефакты пайплайна (`parsed_data.json`, `unified_data.json`,
`embeddings.json`, `embeddings.npz`) **не хранятся в репозитории** — они
содержат скрапленный текст с чужих сайтов, авторские права на который
принадлежат их владельцам. Каждый, кто хочет работать с поиском, собирает
данные у себя локально, запустив пайплайн выше.

Парсер работает с публично доступными страницами и не обходит платные/
закрытые разделы. Если ты владелец одного из перечисленных в
`kyrgyzstan_tourism_sites.json` сайтов и не хочешь, чтобы его упоминали
в списке источников — открой issue.

## Лицензия

Код — MIT (см. [LICENSE](LICENSE)). Лицензия распространяется только на
исходный код этого репозитория, но не на контент сторонних сайтов, который
ты можешь собрать его инструментами.
