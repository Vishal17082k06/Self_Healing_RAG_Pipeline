import os

# Single source of the Gemini model names, shared by main.py, eval.py and
# generate_eval_questions.py. Dependency-free on purpose: importing main.py starts torch/Chroma/Phoenix.
#
# Free-tier request limits are PER MODEL (AI Studio > rate limits). Checked 2026-12-13:
# gemini-3.6-flash allows only 20 requests/day and 5/minute; the lite models allow 500/day and
# 15/minute. App and judge use DIFFERENT models so their quotas are separate and the judge does
# not grade its own model's style. Models get retired (DEBUGGING_LOG.md Case 12): change them
# here, or override with these environment variables (real env vars, e.g. in docker-compose,
# not .env) to avoid an image rebuild.
APP_MODEL = os.getenv("GEMINI_APP_MODEL", "gemini-3.1-flash-lite")
JUDGE_MODEL = os.getenv("GEMINI_JUDGE_MODEL", "gemini-3.5-flash-lite")
