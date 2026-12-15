import asyncio
import json

import httpx
import pytest

from orchestration.repl_memory.distillation.pipeline import DistillationPipeline, DistillationReport
from orchestration.repl_memory.distillation.teachers import LocalLlamaTeacher, parse_skills_from_response
from scripts.memory import harvest_harness_skills as hh


def test_local_teacher_request_and_cleanup(monkeypatch):
    seen = {}

    def handler(request):
        seen['url'] = str(request.url)
        seen['payload'] = json.loads(request.content)
        return httpx.Response(200, json={'choices': [{'message': {'content': '<think>ignore {"title":"wrong"}</think>\n```json\n[{"title":"right"}]\n```'}}]})

    async def run():
        teacher = hh.make_teacher('local')
        assert teacher._timeout >= 120
        teacher._client = httpx.AsyncClient(transport=httpx.MockTransport(handler), timeout=teacher._timeout)
        result = await teacher.distill('test')
        await teacher.close()
        return result

    result = asyncio.run(run())
    assert seen['url'] == 'http://127.0.0.1:8070/v1/chat/completions'
    assert seen['payload']['chat_template_kwargs'] == {'enable_thinking': False}
    assert seen['payload']['max_tokens'] >= 2048
    assert parse_skills_from_response(result) == [{'title': 'right'}]


def test_timeout_error_has_type(caplog):
    class FailingTeacher:
        model_id = 'test'

        async def distill(self, prompt):
            raise httpx.ReadTimeout('')

    pipeline = DistillationPipeline(FailingTeacher(), None)
    report = DistillationReport()
    asyncio.run(pipeline._distill_category([{'task_id': 'a'}], 'routing', '', report))
    assert 'Teacher error on routing batch 0: ReadTimeout:' in caplog.text
    assert 'ReadTimeout:' in report.errors[0]


@pytest.mark.parametrize('flag', ['--timeout', '--per-call-timeout'])
def test_cli_timeout_forwarded(tmp_path, monkeypatch, capsys, flag):
    trajectories = tmp_path / 'trajectories.jsonl'
    trajectories.write_text('')
    seen = {}

    def distill(*args, **kwargs):
        seen.update(kwargs)
        return {}

    monkeypatch.setattr(hh, 'distill_trajectories', distill)
    assert hh.main(['distill', '--trajectories', str(trajectories), '--db-dir', str(tmp_path / 'db'), flag, '123.5']) == 0
    assert seen['per_call_timeout'] == 123.5
    assert json.loads(capsys.readouterr().out) == {}


def test_teacher_accepts_fractional_timeout():
    assert hh.make_teacher('local', timeout=123.5)._timeout == 123.5
    assert LocalLlamaTeacher()._timeout >= 120
