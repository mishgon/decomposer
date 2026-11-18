import os

from langchain.agents import create_agent
from langchain.agents.middleware import wrap_model_call
from langgraph.config import get_config
from decomposer.core import create_decomposer_agent
from decomposer.models import create_model
from gyms.wideseek import agentic_rag
from gyms.wideseek.runtime import Context
from gyms.browsecomp.model_logging import log_model_call

RESEARCHER_MODEL = "lmrouter/occ_4b_non_thinking"
DECOMPOSER_MODEL = "lmrouter/qwen_3_8_flash_next_non_thinking"
RESEARCHER_MAX_TURNS = 64
WORKER_BUDGET_SECONDS = None
WORKER_GRACE_SECONDS = None
JUDGE_MODEL = "lmrouter/qwen_3_8_flash_next_non_thinking"


class BrowseCompResearchProtocol(agentic_rag.ResearchProtocol):
    context_limit = 131072
    output_limit = 131072
    max_tokens = 16384

    def count_prompt_tokens(self, messages):
        return agentic_rag.prompt_tokens(messages, agentic_rag.TOOL_SCHEMAS,
                                         os.environ["BROWSECOMP_CONTEXT_TOKENIZER"])


@wrap_model_call
async def session_affinity(request, handler):
    if getattr(request.model, "openai_api_base", None) == "https://lmrouter.2a2i.org/v1":
        settings = request.model_settings
        headers = {**settings.get("extra_headers", {}),
                   "x-litellm-session-id": get_config()["configurable"]["thread_id"]}
        request = request.override(model_settings={**settings, "extra_headers": headers})
    return await handler(request)


def _researcher(model_id):
    return create_agent(
        create_model(model_id), tools=agentic_rag.TOOLS,
        context_schema=Context,
        system_prompt=agentic_rag.SYSTEM_PROMPT,
        middleware=[BrowseCompResearchProtocol(max_turns=RESEARCHER_MAX_TURNS), session_affinity, log_model_call],
    )


def _decomposer(model_id):
    return create_decomposer_agent(
        decomposer_model=create_model(model_id),
        agent_types=[{
            "agent_type_id": "occ_4b_non_thinking",
            "assistant_id": "researcher",
            "description": "OCC-4B non-thinking agent equipped with search, open, find and finish tools.",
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


def decomposer_sft_1_0_0():
    return _decomposer("vllm/decomposer_manager_qwen35_4b_sft_1_0_0")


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


# Model and harness recorded in traces, indexed by the LangGraph assistant ID.
AGENTS = {
    "researcher": (RESEARCHER_MODEL, "react"),
    "decomposer": (DECOMPOSER_MODEL, "decomposer"),
    "researcher_occ_non_thinking": (RESEARCHER_MODEL, "react"),
    "researcher_4b_thinking": ("vllm/qwen_3_5_4b_thinking", "react"),
    "researcher_27b_thinking": ("lmrouter/qwen_3_8_27b_medium_thinking", "react"),
    "decomposer_4b_non_thinking": ("vllm/qwen_3_5_4b_non_thinking", "decomposer"),
    "decomposer_sft_1_0_0": ("vllm/decomposer_manager_qwen35_4b_sft_1_0_0", "decomposer"),
    "decomposer_sft_1_1_0": ("vllm/decomposer_manager_qwen35_4b_sft_1_1_0", "decomposer"),
    "decomposer_sft_1_2_0": ("vllm/decomposer_manager_qwen35_4b_sft_1_2_0", "decomposer"),
    "decomposer_sft_1_4_0": ("vllm/decomposer_manager_qwen35_4b_sft_1_4_0", "decomposer"),
    "decomposer_sft_1_5_0": ("vllm/decomposer_manager_qwen35_4b_sft_1_5_0", "decomposer"),
    "decomposer_sft_2_0_0": ("vllm/decomposer_manager_qwen35_4b_sft_2_0_0", "decomposer"),
}
