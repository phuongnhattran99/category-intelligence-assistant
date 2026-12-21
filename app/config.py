"""Configuration. Twelve-factor: every value arrives from the environment.

Nothing here hardcodes a region, a model id or an endpoint, so moving the LLM
to another region or swapping provider is a deployment change, not a code change.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    environment: Literal["dev", "prod"] = "dev"
    log_level: str = "INFO"

    # Infrastructure and model regions are separate on purpose: the Bedrock
    # catalogue differs by region, and the project has already been bitten by
    # assuming otherwise.
    aws_region: str = "us-west-2"
    bedrock_region: str = "us-west-2"

    llm_provider: Literal["fake", "bedrock", "openai_compat"] = "fake"
    # gpt-oss is in-Region in us-west-2 and needs no inference profile prefix.
    # The frontier GPT models are not entitled to this account, so they are not
    # the default: a default nobody can call is a trap for the next reader.
    llm_model_id: str = "openai.gpt-oss-120b-1:0"
    llm_base_url: str | None = None  # Ollama / LM Studio during the Bedrock block
    # The intent check beside the planner (app/agent/intent.py), with Bedrock
    # only. Its model and settings are fixed in that module, not here.
    intent_check: bool = True

    # Reasoning effort per step, sent as the flat `reasoning_effort` field
    # (the nested `reasoning.effort` spelling is not used: week3-plan §3.1).
    # "default" sends nothing and leaves the choice to the model. `low` for
    # the plan was chosen by spike v5 (§3.9); for the answer by spike v3.
    plan_reasoning_effort: Literal["low", "medium", "high", "default"] = "low"
    answer_reasoning_effort: Literal["low", "medium", "high", "default"] = "low"

    # Oregon on-demand price of gpt-oss-120b, Price List API, 16/11/2026.
    # USD per million tokens; reasoning tokens are billed as output.
    llm_price_in_per_1m: float = 0.15
    llm_price_out_per_1m: float = 0.60

    # Attempts per model call, counting the first. Retries happen only before
    # the first answer token; botocore's own retries are off so there is one
    # place that decides (week3-plan §4a).
    llm_max_attempts: int = Field(default=3, ge=1, le=5)
    bedrock_read_timeout_seconds: float = 30.0

    # Hard ceilings, enforced in code rather than asked for in a prompt.
    max_output_tokens: int = Field(default=1024, le=4096)
    # Reasoning counts against the limit; a plan cut off by it is unusable.
    plan_max_output_tokens: int = Field(default=2048, le=4096)
    max_turns_per_session: int = 10
    # Whether a visitor's words may reach the logs: the category names not found
    # (for the next synonym batch) and the message of an error that ends a turn.
    # Off on the public function (LOG_USER_TEXT=false): names are counted only,
    # and a failed turn is logged as the error's type and place in the code.
    log_user_text: bool = True
    # Spend cap per UTC day for the whole function, in USD (week5-plan D4).
    # Set only on the demo function (DAILY_COST_CAP_USD); None = no cap, as on
    # the private function the eval uses and on local runs.
    daily_cost_cap_usd: float | None = Field(default=None, gt=0)
    daily_token_budget: int = 2_000_000

    # Where conversation state lives (ADR 0006, week3-plan §6). "memory" keeps
    # it in this process: CI, tests, quick local runs. "dynamodb" uses the two
    # tables Terraform creates, so a thread survives a restart and can move
    # between instances. The table names default to the dev environment's.
    state_backend: Literal["memory", "dynamodb"] = "memory"
    checkpoint_table: str = "ci-dev-checkpoints"
    session_table: str = "ci-dev-sessions"
    # Seven days, for a checkpoint's `ttl` and a session's `expires_at` alike.
    state_ttl_seconds: int = Field(default=604_800, ge=3600)
    # When a turn's state is written (LangGraph durability). "exit" writes once,
    # as the turn ends, also when it fails: 2 DynamoDB items per turn, against
    # 96 with LangGraph's default "async" (counted 17/11, tests/test_checkpointer.py).
    # Nothing reads a checkpoint in the middle of a turn: no interrupts, no
    # resuming a half-finished turn. scripts/check_state_store.py times both.
    checkpoint_durability: Literal["sync", "async", "exit"] = "exit"

    # Retrieval (week2-plan §5.4). Cohere Embed v4 has no in-Region throughput
    # in us-west-2, so the embedding model is the US inference profile. The
    # vector bucket name contains the account number and therefore has no
    # default: it comes from `terraform output vector_bucket_name`.
    embed_model_id: str = "us.cohere.embed-v4:0"
    rerank_model_id: str = "cohere.rerank-v3-5:0"
    vector_bucket: str | None = None
    vector_index: str = "filings-v1"
    # One Rerank call scores up to 100 documents for the price of one query.
    retrieval_candidates: int = Field(default=50, ge=1, le=100)
    retrieval_top_k: int = Field(default=8, ge=1, le=50)
    rerank_timeout_seconds: float = 5.0

    # query_sales on Athena (week3-plan §5.1). Database and workgroup are the
    # names Terraform creates; a deployed function's environment overrides them.
    athena_database: str = "ci_dev_catalog"
    athena_workgroup: str = "ci-dev"
    # Result reuse is keyed by query text and parameter values (measured 16/11).
    athena_result_reuse_minutes: int = Field(default=60, ge=0, le=10080)
    athena_timeout_seconds: float = 30.0
    # Built from dim_product by `python -m ingest.category_list`; None = the
    # copy in app/tools/data.
    category_list_path: str | None = None


@lru_cache
def get_settings() -> Settings:
    return Settings()
