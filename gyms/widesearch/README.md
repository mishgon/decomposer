# WideSearch With OCC Researchers

Before running or scoring, prepare the pinned upstream checkout:

```bash
bash gyms/widesearch/setup.sh
```

This applies the tracked evaluator fix for tables with no matching rows.
The setup is safe to repeat and fails if the checkout cannot accept the patch.

Single agents and Decomposer workers use OCC-4B non-thinking with live web
search through Keenable. The tools preserve the older WideSeek interface:
`search(query, topk=3)` returns passages and URLs; `access(url, access_token=5000)`
returns page text, with the character limit specified by `access_token`.
No model summarizes the fetched page.

Workers use the shared `AGENT_SYSTEM_PROMPT` and ordinary ReAct, without `finish`
or the 32-call research protocol. Each delegated run has 180 seconds of work and
180 seconds to finish. Single agents have no delegated-run time budget. The
runner's episode timeout and technical graph recursion guards still apply.
OCC-4B requests use lmrouter session affinity per conversation. WideSearch
leaves the per-call output token limit unset.

Load `LLM_PROXY_MASTER_KEY` and `KEENABLE_API_KEY` or numbered keys
`KEENABLE_API_KEY_1`, `_2`, etc. All distinct keys participate in rotation.
The default backend is `https://api.keenable.ai/v1`, configurable through
`KEENABLE_API_URL` or `--retrieval-url`. Search uses Keenable's `pro` mode.
API failures return tool feedback; raw requests and responses are saved in
`web_calls.jsonl` without API keys. Retrieval credentials for BrowseComp are
not required by WideSearch.

Use `--agent researcher_occ_non_thinking` for the OCC single-agent baseline.
For SFT 2.0.0, prepare the model server as described in
[BrowseComp evaluation variants](../browsecomp/README.md#evaluation-variants).

```bash
PYTHONPATH=src:. python -m gyms.widesearch.run \
  --agent decomposer_sft_2_0_0 --tasks ws_en_001 \
  --concurrency 1 -n 1
PYTHONPATH=src:. python -m evals.widesearch.run PATH_TO_RUN
```

Answers are saved verbatim in `answer.md`. The task requests a table in a fenced
`markdown` block, using the requested column names. Offline evaluation retains
the pinned upstream strict success, row F1 and item F1 metrics and records judge
failures explicitly. Model credentials are loaded by the launcher, not the CLI.
Use a fresh output directory when changing the harness or retrieval backend.
