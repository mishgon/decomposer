"""Run WideSearch with Keenable web tools and save answers for offline scoring."""
import asyncio
import os
from pathlib import Path

from gyms.browsecomp import run as browsecomp
from gyms.widesearch.dataset import TASKS
from gyms.widesearch import tools
from gyms.widesearch.agents import CONTEXT_LIMIT, MAX_TOKENS, MAX_TURNS, OUTPUT_LIMIT, WORKER_BUDGET_SECONDS, WORKER_GRACE_SECONDS

AGENTS = ["researcher_occ_non_thinking", "decomposer", "researcher_4b_thinking", "researcher_27b_thinking",
          "decomposer_4b_non_thinking", "decomposer_sft_1_1_0", "decomposer_sft_1_2_0", "decomposer_sft_1_4_0", "decomposer_sft_1_5_0", "decomposer_sft_2_0_0"]
FINAL_FORMAT = "\n\nReturn the requested table in one fenced block labeled markdown (```markdown). Preserve the requested column names."
BACKEND = tools.API_URL


async def preflight(url):
    os.environ["KEENABLE_API_URL"] = url
    tools.api_keys()


async def save_answer(task, output, root):
    (root / "answer.md").write_text(output)
    return {"status": "pending", "score": None, "passed": False}


async def main(args):
    if args.agent not in AGENTS:
        raise ValueError(f"Choose one of {AGENTS}")
    await preflight(args.retrieval_url)
    if args.episode:
        await browsecomp.episode(args, server_config=Path(__file__).with_name("langgraph.json"),
                                 final_format=FINAL_FORMAT, evaluator=save_answer,
                                 recursion_limit=10000 if browsecomp.AGENTS[args.agent][1] == "react" else 410)
    else:
        return await browsecomp.main(args, episode_module="gyms.widesearch.run", preflight_check=preflight,
            harness_settings={"source": "web", "researcher_max_turns": MAX_TURNS, "max_tokens": MAX_TOKENS,
                "context_limit": CONTEXT_LIMIT, "output_limit": OUTPUT_LIMIT,
                "researcher_tools": ["search", "access"],
                "worker_budget_seconds": WORKER_BUDGET_SECONDS if browsecomp.AGENTS[args.agent][1] == "decomposer" else None,
                "worker_grace_seconds": WORKER_GRACE_SECONDS if browsecomp.AGENTS[args.agent][1] == "decomposer" else None})


def parser():
    cli = browsecomp.parser()
    cli.description = __doc__
    cli.set_defaults(data=TASKS, output_dir=browsecomp.REPO_ROOT / "artifacts/evals/widesearch",
                     agent="decomposer_sft_1_2_0", retrieval_url=os.environ.get("KEENABLE_API_URL", BACKEND), retrieval_source="web")
    return cli


if __name__ == "__main__":
    asyncio.run(main(parser().parse_args()))
