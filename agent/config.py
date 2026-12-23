MODEL = "anthropic/claude-haiku-5.5"
BASE_URL = "https://openrouter.ai/api"

# USD per million tokens.
PRICE_INPUT, PRICE_OUTPUT = 0.10, 0.50
PRICE_CACHE_READ, PRICE_CACHE_WRITE = 0.01, 0.125

# Above 100,000 input tokens the price is 5 times higher, so stay well under it.
MAX_INPUT_TOKENS, MAX_OUTPUT_TOKENS = 60_000, 4_000
CALL_TIMEOUT_SECONDS = 45
TASK_MAX_CALLS, TASK_MAX_COST = 25, 0.05
TASK_SOFT_SECONDS, TASK_HARD_SECONDS = 225, 360
DEV_BUDGET = 3.00
PARALLEL_TASKS = 4
UI_VERSION = 1
