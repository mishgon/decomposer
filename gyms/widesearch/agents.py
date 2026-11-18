import asyncio
import os
from typing import NotRequired

from langchain.agents import create_agent
from decomposer.core import create_decomposer_agent
from decomposer.models import create_model
from decomposer.prompts import AGENT_SYSTEM_PROMPT
from langchain.agents.middleware import AgentMiddleware, AgentState, hook_config
from langchain_core.messages import AIMessage, HumanMessage
from gyms.browsecomp.agents import session_affinity
from gyms.wideseek.agentic_rag import prompt_tokens
from gyms.widesearch.web_tools import TOOLS
from gyms.wideseek.runtime import Context
from gyms.browsecomp.model_logging import log_model_call

RESEARCHER_MODEL = "lmrouter/occ_4b_non_thinking"
DECOMPOSER_MODEL = "lmrouter/qwen_3_8_flash_next_non_thinking"
WORKER_BUDGET_SECONDS = None
WORKER_GRACE_SECONDS = None
MAX_TURNS = 64
MAX_TOKENS = 16384
CONTEXT_LIMIT = 131072
OUTPUT_LIMIT = 131072


class ResearchState(AgentState):
    run_start: NotRequired[int]


class WebResearchLimits(AgentMiddleware):
    state_schema = ResearchState

    def before_agent(self, state, runtime):
        return {"run_start": len(state["messages"])}

    @hook_config(can_jump_to=["end"])
    async def abefore_model(self, state, runtime):
        messages = state["messages"]
        replies = [m for m in messages[state["run_start"]:] if isinstance(m, AIMessage)]
        if (len(replies) >= MAX_TURNS or
                sum((m.usage_metadata or {}).get("output_tokens", 0) for m in replies) >= OUTPUT_LIMIT):
            return {"messages": [AIMessage(content="")], "jump_to": "end"}
        final = len(replies) == MAX_TURNS - 1
        notice = [HumanMessage("This is your last model call. Return your final answer now.")] if final else []
        tokens = await asyncio.to_thread(prompt_tokens, [*messages, *notice], [] if final else TOOLS,
                                         os.environ["WIDESEARCH_CONTEXT_TOKENIZER"], system_prompt=AGENT_SYSTEM_PROMPT)
        if CONTEXT_LIMIT - tokens - 512 < MAX_TOKENS:
            return {"messages": [AIMessage(content="")], "jump_to": "end"}
        return {"messages": notice} if final else None

    @hook_config(can_jump_to=["end"])
    async def aafter_model(self, state, runtime):
        messages = state["messages"]
        last = messages[-1]
        if last.tool_calls or last.invalid_tool_calls:
            replies = sum(isinstance(m, AIMessage) for m in messages[state["run_start"]:])
            if replies >= MAX_TURNS:
                return {"messages": [AIMessage(id=last.id, content="")], "jump_to": "end"}

    async def awrap_model_call(self, request, handler):
        replies = sum(isinstance(m, AIMessage) for m in request.state["messages"][request.state["run_start"]:])
        return await handler(request.override(
            tools=[] if replies == MAX_TURNS - 1 else request.tools,
            model_settings={**request.model_settings, "max_tokens": MAX_TOKENS},
        ))



def _researcher(model_id):
    return create_agent(
        create_model(model_id), tools=TOOLS,
        context_schema=Context,
        system_prompt=AGENT_SYSTEM_PROMPT,
        middleware=[WebResearchLimits(), session_affinity, log_model_call],
    )


def _decomposer(model_id):
    return create_decomposer_agent(
        decomposer_model=create_model(model_id),
        agent_types=[{
            "agent_type_id": "occ_4b_non_thinking",
            "assistant_id": "researcher",
            "description": "OCC-4B non-thinking agent equipped with search and access tools for live web research via Keenable.",
            "url": os.environ["BROWSECOMP_AGENT_URL"],
        }],
        context_schema=Context, agent_recursion_limit=10000, middleware=[log_model_call],
        agent_run_budget_seconds=WORKER_BUDGET_SECONDS, agent_shutdown_grace_seconds=WORKER_GRACE_SECONDS,
    )


def researcher():
    return _researcher(RESEARCHER_MODEL)


def decomposer():
    return _decomposer(DECOMPOSER_MODEL)


def researcher_occ_non_thinking():
    return _researcher(RESEARCHER_MODEL)


def researcher_4b_thinking():
    return _researcher("vllm/qwen_3_5_4b_thinking")


def researcher_27b_thinking():
    return _researcher("lmrouter/qwen_3_8_27b_medium_thinking")


def decomposer_4b_non_thinking():
    return _decomposer("vllm/qwen_3_5_4b_non_thinking")


def decomposer_sft_1_1_0():
    return _decomposer("vllm/decomposer_manager_qwen35_4b_sft_1_1_0")


def decomposer_sft_1_2_0():
    return _decomposer("vllm/decomposer_manager_qwen35_4b_sft_1_2_0")


def decomposer_sft_1_4_0():
    return _decomposer("vllm/decomposer_manager_qwen35_4b_sft_1_4_0")


def decomposer_sft_1_5_0():
    return _decomposer("vllm/decomposer_manager_qwen35_4b_sft_1_5_0")


def decomposer_sft_2_0_0():
    return _decomposer("vllm/decomposer_manager_qwen35_4b_sft_2_0_0")
