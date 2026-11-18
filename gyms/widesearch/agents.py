import os

from langchain.agents import create_agent
from decomposer.core import create_decomposer_agent
from decomposer.models import create_model
from decomposer.prompts import AGENT_SYSTEM_PROMPT
from decomposer.run_budget import RunBudgetMiddleware
from gyms.widesearch.web_tools import TOOLS
from gyms.wideseek.runtime import Context
from gyms.browsecomp.agents import session_affinity
from gyms.browsecomp.model_logging import log_model_call

RESEARCHER_MODEL = "lmrouter/occ_4b_non_thinking"
DECOMPOSER_MODEL = "lmrouter/qwen_3_8_flash_next_non_thinking"
WORKER_BUDGET_SECONDS = 180
WORKER_GRACE_SECONDS = 180


def _researcher(model_id):
    return create_agent(
        create_model(model_id), tools=TOOLS,
        context_schema=Context,
        system_prompt=AGENT_SYSTEM_PROMPT,
        middleware=[RunBudgetMiddleware(), session_affinity, log_model_call],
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
