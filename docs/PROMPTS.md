# Prompts used to build this project

The course allows generative AI tools if the prompts can be reproduced. The architecture, shared
contract files (`dsx/schema.py`, `dsx/simulators.py`, `dsx/examples.py`, `dsx/llm.py`, `dsx/config.py`),
`ARCHITECTURE.md`, the pipeline and the UI were written by the lead (Claude Code, Opus 5.5). Each core
module was then built by a separate Claude Code session (Opus 5.5, medium effort) from the brief below.

## Shared background given to every module session
> Course NLP project, Project 1 "Data Structure Explainer", due tonight. Folder
> `C:\Users\Ali Khan\Desktop\Project_NLP`. Read `ARCHITECTURE.md` first — it is the binding contract
> (stack, data flow, scene ids, module interfaces, file ownership). Shared files `dsx/schema.py`,
> `dsx/simulators.py`, `dsx/examples.py`, `dsx/llm.py`, `dsx/config.py` already exist; read them.
> Other engineers work in parallel in the same folder, so edit only the files you own, run no git
> commands, and do not edit `requirements.txt` (pip install into `.venv` and list new packages in
> your report). The LLM is local Ollama `llama3.2:1b` (small, unreliable): every LLM use needs a
> deterministic fallback; code is the source of truth. Course rule: minimal code the student can
> explain in a viva. Python: `.venv/Scripts/python`. Time budget about 60 minutes. Final report:
> files created, public functions, test results, what you could not do, contract changes you need.

## Module briefs
See the sections below (one per session). Each brief is the exact prompt sent.
