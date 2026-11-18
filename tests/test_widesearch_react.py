import asyncio
from unittest.mock import AsyncMock

import pytest

from gyms.widesearch import agents, tools


def test_web_search_and_access_keep_legacy_contract(monkeypatch):
    from gyms.widesearch import web_tools
    request = AsyncMock(side_effect=[{"results": [{"url": "https://example.org", "snippet": "Evidence"}]},
                                    {"content": "123456789"}])
    monkeypatch.setattr(tools, "request", request)
    assert "[Doc 1](https://example.org):\nEvidence" == asyncio.run(web_tools.search.ainvoke({"query": "q"}))
    assert asyncio.run(web_tools.access.ainvoke({"url": "https://example.org", "access_token": 5})) == "12345"
    assert request.call_args_list[0].kwargs == {"endpoint": "search", "arguments": {"query": "q", "max_results": 3, "mode": "pro"}}
    assert request.call_args_list[1].kwargs == {"endpoint": "fetch", "arguments": {"url": "https://example.org"}}


def test_worker_uses_web_limits_without_time_budget(monkeypatch):
    monkeypatch.setattr(agents, "create_model", lambda name: name)
    monkeypatch.setattr(agents, "create_agent", lambda *args, **kwargs: kwargs)
    monkeypatch.setattr(agents, "create_decomposer_agent", lambda **kwargs: kwargs)
    monkeypatch.setenv("BROWSECOMP_AGENT_URL", "http://worker")
    worker = agents.researcher()
    assert [t.name for t in worker["tools"]] == ["search", "access"]
    assert [type(x).__name__ for x in worker["middleware"]][0] == "WebResearchLimits"
    manager = agents.decomposer_sft_2_0_0()
    assert manager["agent_run_budget_seconds"] is None
    assert manager["agent_shutdown_grace_seconds"] is None
    assert "search and access" in manager["agent_types"][0]["description"]
    assert manager["agent_types"][0]["agent_type_id"] == "occ_4b_non_thinking"


@pytest.mark.parametrize("last_tool", [None, "search", "access"])
def test_react_reserves_call_64_for_the_final_answer(monkeypatch, tmp_path, last_tool):
    from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
    from langchain_core.messages import AIMessage
    class Model(FakeMessagesListChatModel):
        model_name: str = "fake"
        def bind_tools(self, tools, **kwargs):
            return self
    monkeypatch.setenv("WIDESEARCH_CONTEXT_TOKENIZER", "test")
    monkeypatch.setattr(agents, "prompt_tokens", lambda *args, **kwargs: 100)
    final = AIMessage(content="Done")
    if last_tool:
        args = {"query": "q"} if last_tool == "search" else {"url": "https://example.org", "access_token": 5}
        final = AIMessage(content="partial", tool_calls=[{"name": last_tool, "args": args, "id": "last"}])
    policy = Model(responses=[AIMessage(content="", tool_calls=[{
        "name": "search", "args": {"query": "q"}, "id": str(i)}]) for i in range(63)] + [final])
    monkeypatch.setattr(agents, "create_model", lambda _: policy)
    monkeypatch.setattr(tools, "request", AsyncMock(return_value={"results": []}))
    monkeypatch.setenv("BROWSECOMP_MODEL_LOG", str(tmp_path / "model_calls.jsonl"))
    state = asyncio.run(agents.researcher().ainvoke({"messages": [{"role": "user", "content": "Research"}]},
        config={"recursion_limit": 300}, context={"directory": str(tmp_path)}))
    assert state["messages"][-1].content == ("" if last_tool else "Done")
    assert not state["messages"][-1].tool_calls
    assert tools.request.await_count == 63
    assert len([m for m in state["messages"] if isinstance(m, AIMessage)]) == 64
    assert "last model call" in state["messages"][-2].content


def test_api_error_returns_feedback_from_new_tools(monkeypatch, tmp_path):
    import httpx
    from gyms.widesearch import web_tools
    monkeypatch.setattr(tools, "request", AsyncMock(side_effect=httpx.ReadTimeout("slow")))
    monkeypatch.setenv("BROWSECOMP_MODEL_LOG", str(tmp_path / "model_calls.jsonl"))
    assert "ERROR: ReadTimeout" in asyncio.run(web_tools.search.ainvoke({"query": "q"}))
    from gyms.infrastructure import failures
    assert failures(tmp_path) == []

def test_generation_limits_preserve_request_settings():
    from types import SimpleNamespace
    from unittest.mock import Mock
    from langchain_core.messages import AIMessage
    limits = agents.WebResearchLimits()
    state = {"run_start": 1, "messages": [AIMessage(content="previous run")]}
    request = SimpleNamespace(state=state, tools=agents.TOOLS, model_settings={"temperature": 0.7},
                              override=Mock())
    for final in (False, True):
        if final:
            state["messages"].extend([AIMessage(content="tool request")] * 63)
        asyncio.run(limits.awrap_model_call(request, AsyncMock()))
        settings = request.override.call_args.kwargs
        assert settings["tools"] == ([] if final else agents.TOOLS)
        assert settings["model_settings"] == {"max_tokens": 16384, "temperature": 0.7}
