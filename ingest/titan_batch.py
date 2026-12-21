"""Embed texts with Titan Text Embeddings V2: the catalog by batch inference, queries on demand.

Titan V2 takes one text per request and this account may send 60 requests a
minute, so the 42,994 WANDS products would take about 12 hours on demand. One
batch job takes them all, and nothing has to stay awake while it runs. The 480
queries go on demand instead, in about 10 minutes.

Commands, in order:

    prepare   batch records from the JSONL of ingest.wands_text, uploaded to
              s3://<bucket>/batch/input/<run>/input.jsonl
    submit    CreateModelInvocationJob, with the role from infra/batch.tf
    status    the job's state and record counts
    collect   output records -> Parquet parts in the format ingest.embed writes
    queries   embed the WANDS queries on demand, under 60 requests a minute

Facts this relies on (week4-plan section 0.1, checked 18/11):

- A batch record is {"recordId", "modelInput"}, and modelInput is the body of
  an InvokeModel request. Bedrock writes an output file for each input file
  and a manifest.json.out with record and token counts. A failed record
  carries "error" where "modelOutput" would be. Output order is not
  guaranteed, so records are joined back on recordId.
- The account allows 100 to 100,000 records per job and 1 GB per input file.
- A permission problem shows only 10-15 minutes after submit, so run a job of
  100 records first, under a --run of its own.
- Titan V2 has no input type: queries and products are embedded the same way,
  as 1024-dimension normalized vectors.

Each run keeps a local folder, data/interim/wands/titan-batch/<run>/, with the
exact input that was sent and job.json. A second submit for the same run is
refused: two jobs would bill twice and write into one output prefix.

The person running it needs s3:PutObject, GetObject and ListBucket on the batch
prefixes, bedrock:CreateModelInvocationJob and GetModelInvocationJob,
iam:PassRole on the batch role, and bedrock:InvokeModel for the queries.

Usage:
    export BUCKET=$(terraform -chdir=infra output -raw data_bucket_name)
    export ROLE=$(terraform -chdir=infra output -raw batch_role_arn)
    uv run --group ingest python -m ingest.titan_batch prepare \\
        --chunks data/interim/wands/products-c1200.jsonl --bucket "$BUCKET" \\
        --run test100 --limit 100
    uv run --group ingest python -m ingest.titan_batch submit --bucket "$BUCKET" --run test100 \\
        --role-arn "$ROLE"
    uv run --group ingest python -m ingest.titan_batch status --run test100
    uv run --group ingest python -m ingest.titan_batch collect --bucket "$BUCKET" --run test100 \\
        --out data/interim/wands/titan-test100
    uv run --group ingest python -m ingest.titan_batch queries \\
        --chunks data/interim/wands/queries.jsonl --out data/interim/wands/titan-queries
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path

from botocore.exceptions import ClientError

from ingest._aws import (
    NETWORK_ERRORS,
    NO_SDK_RETRIES,
    call_with_backoff,
    exit_on_client_error,
    exit_on_network_error,
)
from ingest.embed import (
    RateWindow,
    RunMismatch,
    _part_paths,
    done_ids,
    ensure_run_record,
    read_chunks,
    write_part,
)

MODEL_ID = "amazon.titan-embed-text-v2:0"
DIMENSION = 1024
# Written in the input_type column of the parts. Titan V2 has no input type.
INPUT_TYPE = "symmetric"
MIN_RECORDS = 100
MAX_RECORDS = 100_000
MAX_INPUT_BYTES = 1 << 30
MAX_TOKENS = 8_192  # Titan V2 context window
INPUT_PREFIX = "batch/input"
OUTPUT_PREFIX = "batch/output"
LOCAL_ROOT = Path("data/interim/wands/titan-batch")
TIMEOUT_HOURS = 72
PART_SIZE = 1_000
QUERY_RPM = 50
QUERY_TPM = 240_000
# Errors the service itself calls transient ("Try your request again"). Each is
# retried with a doubling wait; a record that still fails is skipped and listed
# in failed.json, so one bad request no longer stops a 14-hour run (19/11).
RETRYABLE_MODEL_ERRORS = (
    "ModelErrorException",
    "ModelTimeoutException",
    "ServiceUnavailableException",
    "InternalServerException",
)
MODEL_ERROR_ATTEMPTS = 4
MODEL_ERROR_FIRST_WAIT = 2.0
MAX_CONSECUTIVE_FAILURES = 20
FAILED_FILE = "failed.json"
_RUN_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,30}$")
_JOB_NAME_RE = re.compile(r"^[a-zA-Z0-9]{1,63}(-*[a-zA-Z0-9\+\-\.]){0,63}$")

HINTS = {
    "AccessDeniedException": (
        "Submitting needs bedrock:CreateModelInvocationJob and iam:PassRole on the batch role;\n"
        "embedding queries needs bedrock:InvokeModel on amazon.titan-embed-text-v2:0."
    ),
    "ValidationException": (
        "If the message says the account is not authorized, batch inference is closed for this\n"
        "account (not an IAM problem; seen 18/11): embed on demand with the queries command.\n"
        "Otherwise check the role ARN (terraform -chdir=infra output -raw batch_role_arn), that\n"
        "the input holds at least 100 records, and that the role's trust policy names this Region."
    ),
    "ModelErrorException": (
        "The model kept failing on a request after every retry. Run the same command again:\n"
        "finished vectors are kept, and records that failed are listed in failed.json."
    ),
    "ServiceQuotaExceededException": "A batch quota was reached; see week4-plan section 0.1.",
    "ThrottlingException": "Still throttled after every retry; run the same command again later.",
}


class RunError(ValueError):
    pass


def model_input(text: str) -> dict:
    return {"inputText": text, "dimensions": DIMENSION, "normalize": True}


def check_run(run: str) -> str:
    if not _RUN_RE.match(run):
        raise RunError(f"--run must be lower-case letters, digits and '-', up to 31: {run!r}")
    return run


def batch_records(
    items: Sequence,
    limit: int | None = None,
    *,
    minimum: int = MIN_RECORDS,
    maximum: int = MAX_RECORDS,
) -> list[dict]:
    chosen = list(items[:limit]) if limit else list(items)
    if len(chosen) < minimum:
        raise RunError(f"{len(chosen)} records; a batch job needs at least {minimum}")
    if len(chosen) > maximum:
        raise RunError(f"{len(chosen)} records; one job takes at most {maximum}")
    too_long = [i.chunk_id for i in chosen if i.est_tokens > MAX_TOKENS]
    if too_long:
        raise RunError(f"over the {MAX_TOKENS}-token context: {', '.join(too_long[:5])}")
    return [{"recordId": i.chunk_id, "modelInput": model_input(i.text)} for i in chosen]


def _digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def prepare(
    s3, items: Sequence, bucket: str, run: str, root: Path = LOCAL_ROOT, limit: int | None = None
) -> tuple[str, int]:
    folder = root / check_run(run)
    if (folder / "job.json").exists():
        raise RunError(f"a job was already submitted for run {run!r}; use a new --run")
    records = batch_records(items, limit)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "input.jsonl"
    with path.open("w", encoding="utf-8") as fh:
        for record in records:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    if path.stat().st_size > MAX_INPUT_BYTES:
        raise RunError(f"{path} is over the 1 GB input file limit")
    key = f"{INPUT_PREFIX}/{run}/input.jsonl"
    s3.upload_file(str(path), bucket, key)
    return key, len(records)


def submit(
    bedrock,
    bucket: str,
    run: str,
    role_arn: str,
    root: Path = LOCAL_ROOT,
    now: datetime | None = None,
    timeout_hours: int = TIMEOUT_HOURS,
) -> str:
    folder = root / check_run(run)
    job_file = folder / "job.json"
    if job_file.exists():
        arn = json.loads(job_file.read_text(encoding="utf-8")).get("jobArn")
        raise RunError(f"run {run!r} already has a job ({arn}); use a new --run")
    path = folder / "input.jsonl"
    if not path.exists():
        raise RunError(f"run {run!r} has no prepared input at {path}; run prepare first")
    stamp = (now or datetime.now(UTC)).strftime("%Y%m%d%H%M%S")
    job_name = f"ci-titan-{run}-{stamp}"
    if len(job_name) > 63 or not _JOB_NAME_RE.match(job_name):
        raise RunError(f"job name {job_name!r} is not valid for Bedrock")
    digest = _digest(path)
    response = bedrock.create_model_invocation_job(
        jobName=job_name,
        roleArn=role_arn,
        modelId=MODEL_ID,
        inputDataConfig={
            "s3InputDataConfig": {
                "s3Uri": f"s3://{bucket}/{INPUT_PREFIX}/{run}/",
                "s3InputFormat": "JSONL",
            }
        },
        outputDataConfig={"s3OutputDataConfig": {"s3Uri": f"s3://{bucket}/{OUTPUT_PREFIX}/{run}/"}},
        timeoutDurationInHours=timeout_hours,
        # The same run and input give the same token, so a retried call does
        # not start a second paid job.
        clientRequestToken=f"{run}-{digest[:32]}",
    )
    arn = response["jobArn"]
    job_file.write_text(
        json.dumps(
            {
                "jobArn": arn,
                "jobName": job_name,
                "run": run,
                "bucket": bucket,
                "input_sha256": digest,
                "records": sum(1 for _ in path.open(encoding="utf-8")),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return arn


def job_arn_for(run: str, root: Path = LOCAL_ROOT) -> str:
    job_file = root / check_run(run) / "job.json"
    if not job_file.exists():
        raise RunError(f"no job.json for run {run!r}; submit first or pass --job-arn")
    return json.loads(job_file.read_text(encoding="utf-8"))["jobArn"]


STATUS_FIELDS = (
    "status",
    "message",
    "submitTime",
    "endTime",
    "jobExpirationTime",
    "totalRecordCount",
    "processedRecordCount",
    "successRecordCount",
    "errorRecordCount",
)


def status(bedrock, job_arn: str) -> dict:
    job = bedrock.get_model_invocation_job(jobIdentifier=job_arn)
    return {k: job[k] for k in STATUS_FIELDS if k in job}


class CollectError(ValueError):
    pass


@dataclass
class Collected:
    vectors: dict[str, list[float]] = field(default_factory=dict)
    errors: dict[str, str] = field(default_factory=dict)
    duplicates: int = 0
    unknown: list[str] = field(default_factory=list)
    tokens: int = 0
    manifest: dict[str, int] = field(default_factory=dict)
    files: int = 0


def _keys(s3, bucket: str, prefix: str) -> Iterable[str]:
    token = None
    while True:
        kwargs = {"Bucket": bucket, "Prefix": prefix}
        if token:
            kwargs["ContinuationToken"] = token
        page = s3.list_objects_v2(**kwargs)
        for obj in page.get("Contents", []):
            yield obj["Key"]
        if not page.get("IsTruncated"):
            return
        token = page["NextContinuationToken"]


def _vector_problem(vector) -> str | None:
    if not isinstance(vector, list) or len(vector) != DIMENSION:
        size = len(vector) if isinstance(vector, list) else repr(vector)
        return f"expected {DIMENSION} dimensions, got {size}"
    if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in vector):
        return "contains NaN or infinity"
    if not any(vector):
        return "all zeros"
    return None


def read_output(s3, bucket: str, run: str, expected: Sequence[str]) -> Collected:
    wanted = set(expected)
    got = Collected()
    for key in _keys(s3, bucket, f"{OUTPUT_PREFIX}/{run}/"):
        name = key.rsplit("/", 1)[-1]
        body = s3.get_object(Bucket=bucket, Key=key)["Body"].read().decode("utf-8")
        if name == "manifest.json.out":
            for k, v in json.loads(body).items():
                if isinstance(v, int):
                    got.manifest[k] = got.manifest.get(k, 0) + v
            continue
        if not name.endswith(".out"):
            continue
        got.files += 1
        for line in body.splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            rid = str(record.get("recordId"))
            if rid not in wanted:
                got.unknown.append(rid)
                continue
            if "error" in record:
                error = record["error"]
                got.errors[rid] = (
                    f"{error.get('errorCode')}: {error.get('errorMessage')}"
                    if isinstance(error, dict)
                    else str(error)
                )
                continue
            output = record.get("modelOutput") or {}
            vector = output.get("embedding") or (output.get("embeddingsByType") or {}).get("float")
            problem = _vector_problem(vector)
            if problem:
                got.errors[rid] = problem
                continue
            if rid in got.vectors:
                got.duplicates += 1
                continue
            got.vectors[rid] = vector
            got.errors.pop(rid, None)
            got.tokens += int(output.get("inputTextTokenCount") or 0)
    return got


def collect(
    s3,
    bucket: str,
    run: str,
    out_dir: Path,
    root: Path = LOCAL_ROOT,
    allow_missing: int = 0,
    log: Callable[[str], None] = print,
) -> Collected:
    folder = root / check_run(run)
    path = folder / "input.jsonl"
    if not path.exists():
        raise RunError(f"run {run!r} has no local input at {path}")
    if out_dir.exists() and _part_paths(out_dir):
        raise RunError(f"{out_dir} already holds parts; collect into a new --out")
    expected = [
        json.loads(line)["recordId"] for line in path.open(encoding="utf-8") if line.strip()
    ]
    got = read_output(s3, bucket, run, expected)
    missing = [rid for rid in expected if rid not in got.vectors]
    if not got.files:
        raise CollectError(f"no output files under s3://{bucket}/{OUTPUT_PREFIX}/{run}/ yet")
    if len(missing) > allow_missing:
        shown = "; ".join(f"{rid}: {got.errors.get(rid, 'no record')}" for rid in missing[:10])
        raise CollectError(
            f"{len(missing)} of {len(expected)} records have no vector ({shown}). Nothing was"
            " written; see --allow-missing."
        )
    ensure_run_record(
        out_dir,
        {
            "input": str(path),
            "input_sha256": _digest(path),
            "model_id": MODEL_ID,
            "input_type": INPUT_TYPE,
            "dimension": DIMENSION,
        },
        log=log,
    )
    ids = [rid for rid in expected if rid in got.vectors]
    for start in range(0, len(ids), PART_SIZE):
        chunk = ids[start : start + PART_SIZE]
        write_part(out_dir, chunk, [got.vectors[r] for r in chunk], MODEL_ID, DIMENSION, INPUT_TYPE)
    if missing:
        (out_dir / "missing.json").write_text(
            json.dumps({rid: got.errors.get(rid, "no record") for rid in missing}, indent=2) + "\n",
            encoding="utf-8",
        )
    return got


def embed_one(client, text: str) -> tuple[list[float], int]:
    response = client.invoke_model(
        modelId=MODEL_ID,
        body=json.dumps(model_input(text)),
        contentType="application/json",
        accept="application/json",
    )
    payload = json.loads(response["body"].read())
    vector = payload.get("embedding")
    problem = _vector_problem(vector)
    if problem:
        raise CollectError(f"bad vector from the model: {problem}")
    return vector, int(payload.get("inputTextTokenCount") or 0)


def _code(error: Exception) -> str | None:
    return getattr(error, "response", {}).get("Error", {}).get("Code")


def embed_with_retry(
    client,
    item,
    window: RateWindow,
    sleep: Callable[[float], None] = time.sleep,
    log: Callable[[str], None] = print,
) -> tuple[list[float], int]:
    """embed_one, retried on transient model errors; throttling stays with call_with_backoff."""
    wait = MODEL_ERROR_FIRST_WAIT
    for attempt in range(1, MODEL_ERROR_ATTEMPTS + 1):
        window.acquire(item.est_tokens)
        try:
            return call_with_backoff(lambda: embed_one(client, item.text), sleep=sleep, log=log)
        except ClientError as error:
            if _code(error) not in RETRYABLE_MODEL_ERRORS or attempt == MODEL_ERROR_ATTEMPTS:
                raise
            log(f"  {item.chunk_id}: {_code(error)} (attempt {attempt}), retrying in {wait:.0f} s")
            sleep(wait)
            wait *= 2
    raise AssertionError("unreachable")


def embed_queries(
    client,
    items: Sequence,
    out_dir: Path,
    window: RateWindow,
    sleep: Callable[[float], None] = time.sleep,
    log: Callable[[str], None] = print,
    flush_every: int = 96,
) -> tuple[int, int, dict[str, str]]:
    """Embed on demand; return (embedded, input tokens, failed records and why)."""
    skip = done_ids(out_dir) if out_dir.exists() else set()
    todo = [i for i in items if i.chunk_id not in skip]
    if skip:
        log(f"  resuming: {len(items) - len(todo)} of {len(items)} already embedded")
    ids: list[str] = []
    vectors: list[list[float]] = []
    tokens = 0
    failed: dict[str, str] = {}
    consecutive = 0
    finished = False

    def flush() -> None:
        if ids:
            write_part(out_dir, list(ids), list(vectors), MODEL_ID, DIMENSION, INPUT_TYPE)
            ids.clear()
            vectors.clear()

    try:
        for n, item in enumerate(todo, start=1):
            try:
                vector, used = embed_with_retry(client, item, window, sleep, log)
            except ClientError as error:
                if _code(error) not in RETRYABLE_MODEL_ERRORS:
                    raise
                message = error.response.get("Error", {}).get("Message", "")
                failed[item.chunk_id] = f"{_code(error)}: {message}"
                log(
                    f"  {item.chunk_id}: still {_code(error)} after {MODEL_ERROR_ATTEMPTS}"
                    f" attempts; skipped ({len(item.text)} characters)"
                )
                consecutive += 1
                if consecutive >= MAX_CONSECUTIVE_FAILURES:
                    raise RunError(
                        f"{consecutive} records in a row failed: the service looks down."
                        " Run the same command again later."
                    ) from error
                continue
            consecutive = 0
            ids.append(item.chunk_id)
            vectors.append(vector)
            tokens += used
            if len(ids) >= flush_every:
                flush()
                log(f"  {n}/{len(todo)} done, {len(failed)} failed")
        finished = True
    finally:
        # Whatever stopped the run, vectors already paid for are kept.
        flush()
        path = out_dir / FAILED_FILE
        if failed:
            path.write_text(json.dumps(failed, indent=2) + "\n", encoding="utf-8")
        elif finished and path.exists():
            path.unlink()
    return len(todo) - len(failed), tokens, failed


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--region", default="us-west-2")
    parser.add_argument("--root", type=Path, default=LOCAL_ROOT)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--chunks", type=Path, required=True)
    p.add_argument("--bucket", required=True)
    p.add_argument("--run", required=True)
    p.add_argument("--limit", type=int)
    p = sub.add_parser("submit")
    p.add_argument("--bucket", required=True)
    p.add_argument("--run", required=True)
    p.add_argument("--role-arn", required=True)
    p.add_argument("--timeout-hours", type=int, default=TIMEOUT_HOURS)
    p = sub.add_parser("status")
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--run")
    group.add_argument("--job-arn")
    p = sub.add_parser("collect")
    p.add_argument("--bucket", required=True)
    p.add_argument("--run", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--allow-missing", type=int, default=0)
    p = sub.add_parser("queries")
    p.add_argument("--chunks", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    import boto3

    try:
        if args.command == "prepare":
            items = read_chunks(args.chunks)
            key, n = prepare(
                boto3.client("s3", region_name=args.region),
                items,
                args.bucket,
                args.run,
                args.root,
                args.limit,
            )
            print(f"{n} records -> s3://{args.bucket}/{key}")
            print(f"  local copy: {args.root / args.run / 'input.jsonl'}")
        elif args.command == "submit":
            arn = submit(
                boto3.client("bedrock", region_name=args.region),
                args.bucket,
                args.run,
                args.role_arn,
                args.root,
                timeout_hours=args.timeout_hours,
            )
            print(f"submitted {arn}")
            print("  a permission problem shows within 10-15 minutes: check status then")
        elif args.command == "status":
            arn = args.job_arn or job_arn_for(args.run, args.root)
            for k, v in status(boto3.client("bedrock", region_name=args.region), arn).items():
                print(f"  {k}: {v}")
        elif args.command == "collect":
            got = collect(
                boto3.client("s3", region_name=args.region),
                args.bucket,
                args.run,
                args.out,
                args.root,
                args.allow_missing,
            )
            print(f"{len(got.vectors)} vectors from {got.files} output file(s) -> {args.out}")
            print(f"  input tokens reported per record: {got.tokens:,}")
            if got.manifest:
                print(
                    "  manifest.json.out: "
                    + ", ".join(f"{k} {v:,}" for k, v in got.manifest.items())
                )
            print(
                f"  errors {len(got.errors)}, duplicates {got.duplicates},"
                f" unknown ids {len(got.unknown)}"
            )
        elif args.command == "queries":
            items = read_chunks(args.chunks)
            ensure_run_record(
                args.out,
                {
                    "input": str(args.chunks),
                    "input_sha256": _digest(args.chunks),
                    "model_id": MODEL_ID,
                    "input_type": INPUT_TYPE,
                    "dimension": DIMENSION,
                },
            )
            client = boto3.client("bedrock-runtime", region_name=args.region, config=NO_SDK_RETRIES)
            n, tokens, failed = embed_queries(
                client, items, args.out, RateWindow(QUERY_TPM, QUERY_RPM)
            )
            print(f"{n} embedded, {tokens:,} input tokens reported -> {args.out}")
            if failed:
                sys.exit(
                    f"{len(failed)} records failed after every retry (see"
                    f" {args.out / FAILED_FILE}). Run the same command again to retry only them."
                )
    except (RunError, CollectError, RunMismatch) as error:
        sys.exit(str(error))
    except ClientError as error:
        exit_on_client_error(error, HINTS)
    except NETWORK_ERRORS as error:
        exit_on_network_error(error, "Run the same command again.")


if __name__ == "__main__":
    main()
