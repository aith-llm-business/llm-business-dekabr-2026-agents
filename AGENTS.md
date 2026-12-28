# Инструкции для агента разработки

Задача проекта и описание процесса до и после внедрения находятся в [README.md](README.md).

## Границы проекта

- MVP покрывает один сценарий: вопрос клиента → поиск регламентов в `data/kb/` → JSON для сотрудника поддержки (`answer`, `clarify`, `escalate`).
- В базе только синтетические правила магазина. Реальных персональных данных клиентов нет. Вопросы из `eval/testset.jsonl` можно передавать во внешний LLM-шлюз курса.
- Нельзя коммитить `.env` и ключи API. Нельзя менять критерий «задача решена» задним числом после прогона. Подключение нового провайдера или смена формата журнала согласовать с командой.

## Работа с репозиторием

- База знаний: `data/kb/`. Поиск: `eval/baseline_retriever.py` и `context/retriever.py`. Прогон моделей: `economics/`.
- Перед сдачей: `python eval/validate_testset.py`, `python -m unittest economics.test_economics economics.test_costs economics.test_server`, затем `python -m economics.summarize`, `python -m economics.costs`, `python -m economics.server`.
- Инструкции по локальному запуску поддерживай в [README.md](README.md).
- Храни ключи и токены в локальном `.env`. В `.env.example` указывай имена переменных и безопасные значения для примера.
