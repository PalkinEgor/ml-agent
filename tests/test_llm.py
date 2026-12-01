import pytest

from mlz_llm import LLMError, extract_code, parse_json, strip_thinking
from mlz_prompts import DocSelection, TaskInfo


def test_extract_code_takes_the_longest_python_block():
    reply = "text\n```python\nprint(1)\n```\nmore\n```python\nimport os\nprint(os.name)\n```"
    assert extract_code(reply) == "import os\nprint(os.name)\n"
    with pytest.raises(LLMError):
        extract_code("no code here")


def test_parse_json_accepts_fenced_and_bare_objects():
    assert parse_json('```json\n{"selected": [2, 1]}\n```', DocSelection).selected == [2, 1]
    assert parse_json('Sure! {"selected": [3]} done', DocSelection).selected == [3]


def test_parse_json_validates_with_pydantic():
    bad = '{"target_column": "y", "problem_type": "ranking", "metric": "rmse"}'
    with pytest.raises(Exception):
        parse_json(bad, TaskInfo)


def test_strip_thinking():
    assert strip_thinking("<think>long reasoning</think>\nanswer") == "answer"


def test_kill_all_stops_background_jobs(tmp_path):
    import time

    import mlz_runner

    script = tmp_path / "sleep.py"
    script.write_text("import time\ntime.sleep(60)\n")
    job = mlz_runner.Job(script, [], tmp_path, 120, "sleep")
    time.sleep(0.5)
    assert not job.done()
    mlz_runner.kill_all()
    assert job.done()
