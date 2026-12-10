"""New Harness contracts: shared accounting, durable usage and safe boundaries."""
import copy
import pytest
from nano_agent.control import BUDGETS, Config
from nano_agent.demo import call
from nano_agent.loop import Agent, MockModel
from nano_agent.protocol import IncompleteResponse, ModelResponse


@pytest.mark.parametrize('policy, expected', [('local-v1', 1), ('shared-v2', 0)])
def test_child_cannot_take_reserved_parent_tool_slots(tmp_path, policy, expected):
    (tmp_path / 'x').write_text('evidence')
    child = MockModel([call('read_file', path='x'), 'child done'])
    request = call('spawn_subagent', task='inspect x')
    request['tool_calls'].extend(call('read_file', path='x')['tool_calls'])
    parent = MockModel([request, 'parent done'], child=child)
    agent = Agent(tmp_path, parent, Config(max_tool_calls=2, budget_policy=policy), hooks_config={})
    result = agent.run('inspect x using child and parent')
    assert result['status'] == 'success'
    if expected:
        assert sum(m['role'] == 'tool' for m in child.requests[-1]['messages']) == expected
    else:
        assert len(child.requests) == 1
    if policy == 'shared-v2':
        assert result['budget_used']['tool_calls'] == 2


@pytest.mark.parametrize('policy, expected', [('local-v1', 'success'), ('shared-v2', 'turn_limit')])
def test_child_model_calls_are_part_of_shared_limit(tmp_path, policy, expected):
    child = MockModel(['child done'])
    model = MockModel([call('spawn_subagent', task='brief investigation'), 'parent done'], child=child)
    agent = Agent(tmp_path, model, Config(max_turns=2, budget_policy=policy), hooks_config={})
    result = agent.run('investigate')
    assert result['status'] == expected
    if policy == 'shared-v2':
        assert result['budget_used']['model_calls'] == 2 and len(model.requests) == 1


def test_shared_child_usage_survives_crash_and_resume(tmp_path):
    first = Agent(tmp_path, MockModel(), Config(budget_policy='shared-v2'), hooks_config={})
    first.session.start_turn('task')
    first.session.emit('subagent_usage', model_calls=2, tool_calls=1)
    model = MockModel()
    resumed = Agent(tmp_path, model, Config(max_turns=2), session_path=first.session.path, hooks_config={})
    assert resumed.budget.name == 'shared-v2'
    assert resumed.run()['status'] == 'turn_limit' and not model.requests


@pytest.mark.parametrize('policy, expected', [('local-v1', 2), ('shared-v2', 1)])
def test_child_does_not_reset_shared_deadline(tmp_path, monkeypatch, policy, expected):
    now = [0.0]
    monkeypatch.setattr('nano_agent.loop.time.perf_counter', lambda: now[0])
    def slow(messages, tools):
        now[0] = 2.0
        return call('read_file', path='x')
    (tmp_path / 'x').write_text('data')
    child = MockModel([slow, 'child done'])
    model = MockModel([call('spawn_subagent', task='read x'), 'parent done'], child=child)
    result = Agent(tmp_path, model, Config(max_seconds=1, budget_policy=policy), hooks_config={}).run('task')
    assert result['status'] == 'time_limit'
    assert len(child.requests) == expected


def test_child_cancellation_propagates_to_shared_parent(tmp_path):
    def cancel(messages, tools):
        raise KeyboardInterrupt()
    batch = call('spawn_subagent', task='inspect')
    batch['tool_calls'].extend(call('read_file', path='x')['tool_calls'])
    model = MockModel([batch, 'must not run'], child=MockModel([cancel]))
    agent = Agent(tmp_path, model, Config(budget_policy='shared-v2'), hooks_config={})
    result = agent.run('task')
    assert result['status'] == 'cancelled' and len(model.requests) == 1
    assert agent.budget.reserved == 0 and agent.budget.held == 0


def test_frozen_prefix_does_not_read_changed_agents_file(tmp_path):
    rules = tmp_path / 'AGENTS.md'
    rules.write_text('original rules')
    first = Agent(tmp_path, MockModel(), hooks_config={})
    first.session.start_turn('task')
    rules.write_text('changed rules' * 4000)
    model = MockModel(['done'])
    resumed = Agent(tmp_path, model, session_path=first.session.path, hooks_config={})
    assert resumed.run()['status'] == 'success'
    assert 'original rules' in model.requests[0]['messages'][0]['content']


def test_oversize_task_is_rejected_before_turn_or_model(tmp_path):
    model = MockModel()
    agent = Agent(tmp_path, model, Config(input_limit=10), hooks_config={})
    original = copy.deepcopy(agent.session.events)
    with pytest.raises(ValueError, match='input limit'):
        agent.run('too long to accept as a complete task')
    assert not model.requests and agent.session.events == original


def test_complete_response_validation_is_all_or_nothing():
    message = call('write_file', path='x', content='never execute')
    with pytest.raises(IncompleteResponse):
        ModelResponse(message, {}, 'length').checked(64000)
    message['tool_calls'].append(copy.deepcopy(message['tool_calls'][0]))
    with pytest.raises(ValueError, match='duplicate'):
        ModelResponse(message, {}, 'tool_calls').checked(64000)


def test_real_child_crash_does_not_restore_spent_model_slots(tmp_path):
    def crash(messages, tools):
        raise SystemExit('simulated process-level interruption')
    model = MockModel([call('spawn_subagent', task='inspect')], child=MockModel([crash]))
    first = Agent(tmp_path, model, Config(max_turns=2, budget_policy='shared-v2'), hooks_config={})
    with pytest.raises(SystemExit):
        first.run('task')
    resumed_model = MockModel()
    resumed = Agent(tmp_path, resumed_model, Config(max_turns=2), session_path=first.session.path, hooks_config={})
    result = resumed.run()
    assert result['status'] == 'turn_limit' and result['budget_used']['model_calls'] == 2
    assert not resumed_model.requests


def test_budget_choice_is_frozen_and_old_log_cannot_silently_opt_in(tmp_path):
    import json
    first = Agent(tmp_path, MockModel(['done']), Config(budget_policy='shared-v2'), hooks_config={})
    first.run('task')
    with pytest.raises(ValueError, match='frozen'):
        Agent(tmp_path, MockModel(), Config(budget_policy='local-v1'), session_path=first.session.path, hooks_config={})
    events = [json.loads(line) for line in first.session.path.read_text().splitlines()]
    events[0]['data']['components'].pop('budget')
    first.session.path.write_text('\n'.join(json.dumps(e) for e in events) + '\n')
    with pytest.raises(ValueError, match='frozen'):
        Agent(tmp_path, MockModel(), Config(budget_policy='shared-v2'), session_path=first.session.path, hooks_config={})


@pytest.mark.parametrize('model_name,address,expected', [
    ('deepseek-flash', None, 'disabled'), ('deepseek-custom', 'http://127.0.0.1:8000/v1', None),
    ('other-model', 'http://127.0.0.1:8000/v1', None)])
def test_model_factory_routes_provider_options_without_network(model_name, address, expected):
    from contextlib import ExitStack
    from types import SimpleNamespace
    from main import make_model
    args = SimpleNamespace(mock=False, backend='openai', model=model_name, base_url=address,
                           thinking=None, max_output_tokens=128)
    with ExitStack() as stack:
        model = make_model(args, stack)
        assert model.thinking == expected


def test_reasoning_fragments_are_preserved_for_next_tool_turn(sse_server):
    from nano_agent.models import OpenAIModel
    frames = [{'choices': [{'index': 0, 'delta': {'reasoning_content': 'provider reasoning'}, 'finish_reason': None}]},
              {'choices': [{'index': 0, 'delta': {'content': 'answer'}, 'finish_reason': 'stop'}]}]
    with sse_server(frames) as (url, requests):
        model = OpenAIModel('test', url, 'test', thinking='enabled')
        try:
            response = model.complete([{'role': 'user', 'content': 'test'}], [])
            assert requests[0]['thinking'] == {'type': 'enabled'}
            assert response.message['reasoning_content'] == 'provider reasoning'
        finally:
            model.close()


def test_model_factory_does_not_send_project_key_to_another_provider(monkeypatch):
    from contextlib import ExitStack
    from types import SimpleNamespace
    from main import make_model
    monkeypatch.setenv('DEEPSEEK_API_KEY', 'project-test-key')
    monkeypatch.setenv('OPENAI_API_KEY', 'other-test-key')
    args = SimpleNamespace(mock=False, backend='openai', model='deepseek-flash', base_url=None,
                           thinking=None, max_output_tokens=128)
    with ExitStack() as stack:
        assert make_model(args, stack).client.api_key == 'project-test-key'
        args.base_url = 'http://127.0.0.1:8000/v1'
        assert make_model(args, stack).client.api_key == 'other-test-key'


def test_time_budget_is_checked_after_stop_validator(tmp_path, monkeypatch):
    now = [0.0]
    monkeypatch.setattr('nano_agent.loop.time.perf_counter', lambda: now[0])
    agent = Agent(tmp_path, MockModel(['done']), Config(max_seconds=1), hooks_config={})
    def slow_validator(answer):
        now[0] = 2.0
        return {'decision': 'allow'}
    agent.hooks.stop = slow_validator
    assert agent.run('task')['status'] == 'time_limit'


def test_expired_pre_hook_cannot_start_tool_body(tmp_path, monkeypatch):
    now = [0.0]
    monkeypatch.setattr('nano_agent.loop.time.perf_counter', lambda: now[0])
    agent = Agent(tmp_path, MockModel([call('write_file', path='x', content='late')]),
                  Config(max_seconds=1, budget_policy='shared-v2'), hooks_config={})
    original_pre = agent.hooks.pre
    def slow_pre(name, args):
        now[0] = 2.0
        return original_pre(name, args)
    agent.hooks.pre = slow_pre
    assert agent.run('task')['status'] == 'time_limit'
    assert not (tmp_path / 'x').exists() and agent.budget.reserved == 0


def test_finished_log_without_turn_event_is_still_readonly(tmp_path):
    first = Agent(tmp_path, MockModel(), hooks_config={})
    first.session.emit('turn_end', status='success', answer='legacy result', metrics=[])
    original = first.session.path.read_bytes()
    model = MockModel()
    resumed = Agent(tmp_path, model, session_path=first.session.path, hooks_config={})
    assert resumed.run()['answer'] == 'legacy result'
    assert first.session.path.read_bytes() == original and not model.requests


def test_generic_adapter_does_not_fall_back_to_project_key(monkeypatch):
    from nano_agent.models import OpenAIModel
    monkeypatch.setenv('DEEPSEEK_API_KEY', 'project-test-key')
    monkeypatch.delenv('OPENAI_API_KEY', raising=False)
    model = OpenAIModel('local-model', 'http://127.0.0.1:8000/v1')
    try:
        assert model.client.api_key == 'local'
    finally:
        model.close()


def test_complete_reasoning_is_not_silently_truncated(sse_server):
    from nano_agent.models import OpenAIModel
    reasoning = 'r' * 70000
    frames = [{'choices': [{'index': 0, 'delta': {'reasoning_content': reasoning, 'content': 'answer'}, 'finish_reason': 'stop'}]}]
    with sse_server(frames) as (url, requests):
        model = OpenAIModel('test', url, 'test', thinking='enabled')
        try:
            response = model.complete([{'role': 'user', 'content': 'test'}], [])
            assert response.checked(64000)[0]['reasoning_content'] == reasoning
        finally:
            model.close()


def test_provider_error_cannot_write_credential_into_session(tmp_path, monkeypatch):
    from nano_agent.models import OpenAIModel
    key = 'credential-for-local-error-test'
    model = OpenAIModel('test', 'http://127.0.0.1:8000/v1', key)
    def failure(**kwargs):
        raise RuntimeError('provider echoed ' + key)
    monkeypatch.setattr(model.client.chat.completions, 'create', failure)
    try:
        agent = Agent(tmp_path, model, hooks_config={})
        assert agent.run('task')['status'] == 'error'
        assert key not in agent.session.path.read_text()
        assert '[REDACTED]' in agent.session.path.read_text()
    finally:
        model.close()
