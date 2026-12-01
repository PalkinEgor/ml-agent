# ML-агент на основе MLZero (ветка `mlzero`)

Агент для AlfaHack AutoML: по `task.md` и CSV строит модель и пишет `submission.csv`.
Схема взята из статьи [MLZero](https://arxiv.org/abs/2505.13941) (линейный вариант, без дерева поиска),
промпты адаптированы из [autogluon-assistant](https://github.com/autogluon/autogluon-assistant) (Apache-2.0).
Основной вклад в качество даёт AutoGluon Tabular 1.3.1; LLM пишет код вызова и чинит ошибки.

## Как работает один запуск

```
старт ──► страховка: фиксированный AutoGluon high_quality в фоне (~15 мин)
     │
     ├─► восприятие: LLM пишет код чтения каждого файла → описание данных
     ├─► описание задачи (LLM, pydantic) + сверка с файлами: таргет, id, тип, метрика
     ├─► выбор библиотеки из реестра (LLM): autogluon.tabular / flaml / machine learning
     │
     └─► цикл ≤ 5 итераций:
           выбор туториалов → Coder → smoke → full → Executer FINISH/FIX
           FIX → Error Analyzer → Coder чинит; FINISH → стоп
     └─► (если есть время, ~3 ч на задачу):
           draft-diversity (альтернативный корень) → короткий CAAFE → hypotheses → final retrain
итог: лучший по holdout кандидат → submission.csv
```


- **Валидация принадлежит харнессу:** он откладывает 20% train (стратифицированно), отдаёт скрипту
  признаки без таргета и сам считает метрику. LLM не может «нарисовать» себе скор.
- **Сабмит есть всегда:** сразу после старта пишется аварийный ответ (HistGradientBoosting), затем его
  перезаписывает каждый лучший кандидат. Если LLM ничего не дал и время осталось, запускается
  `rescue_best_quality` — тот же фиксированный скрипт с `best_quality`.
- **Ретривер без эмбеддингов:** LLM выбирает до 3 туториалов по заголовку и summary (как reranker в
  MLZero). Интернета и предобученных моделей на платформе нет.

## Файлы

Всё, что идёт в ZIP, лежит в корне (платформа копирует только корневые `.py`):

| Файл | Что внутри |
|---|---|
| `solution.py` | точка входа `python3 solution.py task.md` |
| `mlz_agent.py` | оркестратор: фазы, цикл, выбор лучшего кандидата |
| `mlz_prompts.py` | промпты и pydantic-схемы ответов |
| `mlz_llm.py` | клиент на openai SDK, JSON через pydantic с одним повтором |
| `mlz_data.py` | поиск файлов, эвристическая спецификация, holdout, проверка предсказаний, метрики |
| `mlz_runner.py` | запуск сгенерированного кода в подпроцессе с таймаутом |
| `mlz_tools.py` | реестр библиотек и подсказки под версии из requirements |
| `mlz_docs.py` | туториалы AutoGluon (генерируется `scripts/build_docs.py`) |
| `mlz_fallback.py` | фиксированный скрипт AutoGluon для страховки |
| `mlz_config.py` | настройки; любую можно переопределить переменной окружения |

`scripts/` и `tests/` в ZIP не попадают. Старое решение лежит в `oldcode/` только для справки.

## Запуск

```bash
python3 -m venv .venv
.venv/bin/pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install -r requirements.txt pytest

.venv/bin/python scripts/make_bench.py                 # маленькие копии задач в bench_local/
.venv/bin/python scripts/run_local.py bench_local/clf_small --budget 1500
.venv/bin/python scripts/run_local.py bench_local/reg_small --no-llm
.venv/bin/python scripts/run_local.py hackaton_materials/Регрессия --score --budget 900
.venv/bin/python -m pytest -q tests
.venv/bin/python scripts/build_zip.py                  # → dist/solution.zip
```

`run_local.py` копирует задачу во временную папку и подставляет `OPENAI_*` из `.env`
(ключ команды AlfaHack + `https://changellenge.up.railway.app/v1`, модель `qwen/qwen3.8-27b`).
Запасной URL: `https://api.alfahack-gateway26.ru/v1` (`--base-url` или в `.env`). См. `.env.example`.
Перед запуском с LLM вызывается `scripts/check_budget.py` (остаток дневного бюджета 600 ₽ через LiteLLM `/key/info`).
Отдельно: `.venv/bin/python scripts/check_budget.py`.

С `--score`: из `train` вырезается секретный holdout (метки вне папки задачи), считается фиксированный
бейзлайн (HistGradientBoosting), затем печатаются баллы по формулам лидерборда из `automl.pdf`
(`S = 100·max(0, 1−M/B)` для RMSE, `S = 100·max(0, (M−B)/(1−B))` для Macro F1). Абсолютный `S` не
совпадёт с платформой (у организаторов другой B и другой тест), но формула та же.

## Главные настройки (`mlz_config.py`)

| Переменная | По умолчанию | Смысл |
|---|---|---|
| `MLZ_TIME_BUDGET_SEC` | 10200 (170 мин) | бюджет одного запуска; платформа даёт 3 ч на задачу |
| `MLZ_FINAL_RESERVE_SEC` | 600 | запас в конце: сабмит окончательный к 2:40 |
| `MLZ_FALLBACK_TIME_LIMIT_SEC` | 900 | время страховки (high_quality) |
| `MLZ_MAX_ITERATIONS` | 5 | итерации цикла (как в статье) |
| `MLZ_DRAFT_DIVERSITY` | 1 | альтернативных корня после FINISH (0 = выкл.) |
| `MLZ_FEATURE_PHASE_MAX_SEC` | 720 | потолок CAAFE; drafts идут раньше features |
| `MLZ_MAX_FIT_SEC` | 5400 | потолок `time_limit` одного полного прогона |
