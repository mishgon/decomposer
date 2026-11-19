"""Shared episode budget and model/tool logs; no secrets in artifacts."""
import asyncio
import json
from pathlib import Path
from typing import NotRequired
import sqlite3
import time
from uuid import uuid4
from datetime import datetime, timezone

from langchain.agents.middleware import AgentMiddleware
from langchain_core.utils.function_calling import convert_to_openai_tool
from langchain_core.messages import message_to_dict
from langgraph.config import get_config
from gyms.model_logging import append_record, request_delta
from decomposer.models import create_model as model
from decomposer.run_budget import RunBudgetContext


DEFAULT_MODEL = "lmrouter/qwen_3_5_4b_thinking"
DEFAULT_SUBAGENT = "lmrouter/occ_4b_non_thinking"
DEFAULT_TEACHER = "lmrouter/qwen_3_8_flash_next_non_thinking"
MODEL_PROFILES = (DEFAULT_MODEL, DEFAULT_SUBAGENT, DEFAULT_TEACHER)
SESSION_AFFINITY_ENABLED = True


def model_metadata(policy):
    return {name: getattr(policy, name, None) for name in (
        "model_name", "temperature", "top_p", "presence_penalty", "extra_body",
        "max_tokens", "preserve_reasoning", "max_retries")}


async def close_model(policy):
    if client := getattr(policy, "http_client", None):
        client.close()
    if client := getattr(policy, "http_async_client", None):
        await client.aclose()


class Context(RunBudgetContext):
    directory: str
    search_source: NotRequired[str]


class BudgetExceeded(RuntimeError):
    pass


def directory(context):
    # The runner supplies this path through trusted runtime context, not tool arguments.
    return Path(context["directory"]).resolve()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, default=str, indent=2))
    temporary.replace(path)


def init_budget(path, calls=None, tokens=None):
    path.mkdir(parents=True, exist_ok=False)
    with sqlite3.connect(path / "budget.sqlite") as db:
        db.execute("CREATE TABLE budget (calls INTEGER, tokens INTEGER)")
        db.execute("INSERT INTO budget VALUES (?,?)", (calls, tokens))


def reserve(path, per_call_limit=4096):
    with sqlite3.connect(path / "budget.sqlite", timeout=30) as db:
        db.execute("BEGIN IMMEDIATE")
        calls, tokens = db.execute("SELECT calls,tokens FROM budget").fetchone()
        if (calls is not None and calls < 1) or (tokens is not None and tokens < 1):
            raise BudgetExceeded("Shared episode model budget exhausted")
        limit = min(tokens, per_call_limit) if tokens is not None else None
        db.execute("UPDATE budget SET calls=calls-1,tokens=tokens-?", (limit,))
    return limit


def refund(path, amount):
    with sqlite3.connect(path / "budget.sqlite", timeout=30) as db:
        db.execute("UPDATE budget SET tokens=tokens+?", (amount,))


class ModelLog(AgentMiddleware):
    def __init__(self, role):
        self.role = role

    async def awrap_model_call(self, request, handler):
        path = await asyncio.to_thread(directory, request.runtime.context)
        limit = await asyncio.to_thread(reserve, path, request.model_settings.get("max_tokens", 4096))
        log = path / "model_calls.jsonl"
        started = time.monotonic()
        row = {"call_id": uuid4().hex, "role": self.role,
               "thread_id": get_config()["configurable"]["thread_id"],
               "started_at": datetime.now(timezone.utc).isoformat(), "max_tokens": limit,
               "generation": {**model_metadata(request.model), **request.model_settings},
               "request_message_count": len(request.messages),
               "request_delta": [message_to_dict(m) for m in request_delta(request.messages)]}
        if not any(m.type == "ai" for m in request.messages):
            row["tools"] = [convert_to_openai_tool(t) for t in request.tools]
            row["system_message"] = message_to_dict(request.system_message) if request.system_message else None
        await asyncio.to_thread(append_record, log, {**row, "status": "started"})
        try:
            settings = dict(request.model_settings)
            if SESSION_AFFINITY_ENABLED and getattr(request.model, 'openai_api_base', None) == 'https://lmrouter.2a2i.org/v1':
                settings['extra_headers'] = {**settings.get('extra_headers', {}),
                    'x-litellm-session-id': row['thread_id']}
            if limit is not None:
                settings["max_tokens"] = min(limit, settings.get("max_tokens", limit))
            response = await handler(request.override(model_settings=settings))
            outcome = {"status": "success", "response": [message_to_dict(m) for m in response.result]}
            used = sum((getattr(m, "usage_metadata", None) or {}).get("output_tokens", 0)
                       for m in response.result)
            # If provider omits usage, conservatively keep the full reservation.
            if limit is not None and any(getattr(m, "usage_metadata", None) for m in response.result):
                await asyncio.to_thread(refund, path, max(0, limit - used))
            return response
        except BaseException as exc:
            outcome = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
            raise
        finally:
            await asyncio.to_thread(append_record, log, {
                "call_id": row["call_id"], "role": self.role, **outcome,
                "finished_at": datetime.now(timezone.utc).isoformat(),
                "duration_seconds": time.monotonic() - started})
