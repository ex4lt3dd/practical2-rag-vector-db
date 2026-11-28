# Практическая №2 — RAG и векторная база данных

Пример системы, которая индексирует документы и отвечает на вопросы по найденным фрагментам. Для dense-векторов и BM25 используется FastEmbed, для хранения и гибридного поиска — Qdrant, для генерации — Ollama с `qwen2.5:1.5b`.

## Запуск

Нужен Docker Desktop. Из этой папки выполните:

```powershell
docker compose up -d --build
docker compose logs -f ollama-init
docker compose run --rm ingest
```

Дождитесь завершения `ollama-init`, затем выполните индексацию. Запрос к API:

```powershell
Invoke-RestMethod -Method Post -Uri http://localhost:8000/ask -ContentType 'application/json' -Body '{"question":"Какие есть стадии RAG?"}'
```

API: `http://localhost:8000`, проверка состояния: `GET /health`. Qdrant: `http://localhost:6333`.

## Данные

Учебный документ находится в `data/docs/rag_basics.md`. Дополнительные `.md`, `.txt` и `.pdf` можно положить в эту папку. URL для индексации указываются по одному в `data/docs/urls.txt`.

Подробности реализации и фактический статус запуска описаны в [отчёте](отчет.md). Исходная схема — [architecture.drawio](architecture.drawio), изображение — [architecture.png](architecture.png).
