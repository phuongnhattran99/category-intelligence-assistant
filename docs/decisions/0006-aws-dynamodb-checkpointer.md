# 0006. Use AWS's DynamoDBSaver for LangGraph checkpoints instead of writing one

- Status: Accepted. Table schema corrected 2026-11-15; wired into the graph
  2026-11-17; checked on the real table and under the application role on
  2026-11-17 and 2026-11-18
- Date: 2026-11 (week 1)

## Context

The first plan made a hand-written DynamoDB `BaseCheckpointSaver` the
project's main differentiator, with two days of week 3 set aside for it. AWS
publishes `langgraph-checkpoint-aws`, which includes `DynamoDBSaver`. Writing a
second one would show that the ecosystem had not been surveyed, not depth.

## Decision

- Use `DynamoDBSaver` from `langgraph-checkpoint-aws` 1.2.7. The project
  upgraded from 1.2.0 on 2026-11-16, before wiring the saver, so the storage
  layout was checked against the table once.
- Construct it with these settings (`app/main.py`):
  - `ttl_seconds=604800`, seven days. **Without it the saver writes no `ttl`
    attribute at all**; its source sets one only `if self.ttl_seconds:`.
  - `consistent_read=True`. Two turns of one thread can reach two Lambda
    instances, and an eventually consistent read could return the turn
    before.
  - A botocore config with a 2 s connect timeout and a 5 s read timeout. The
    saver is on the path of every turn.
- When the state is written is decided in ADR 0014 (`durability="exit"`).
- Terraform owns the table (`infra/main.tf`, `aws_dynamodb_table.checkpoints`):
  - on-demand billing;
  - a composite key of two strings, `PK` and `SK`;
  - TTL on the attribute **`ttl`**;
  - point-in-time recovery in production only.
- On that table the application role's `CheckpointSaver` statement grants
  exactly what the saver calls: `Query`, `GetItem`, `BatchGetItem`, `PutItem`
  and `BatchWriteItem`.
- The two days go to the numeric validator (ADR 0005) and the evaluation
  harness, which no library provides.

## Evidence

- **`ttl` is written, and this is checked without AWS**
  (`tests/test_checkpointer.py`). A recording client, injected through the
  boto3 session, captures every request the saver makes. Every item carries
  `ttl` as a Number about a week ahead, and every read is `ConsistentRead`.
  Dropping `ttl_seconds` turns the test red.
- **On the real table** (`scripts/check_state_store.py`, 2026-11-17), a fresh
  saver read a thread back and continued it, and `ttl` was a Number seven
  days ahead. The milestone thread on 2026-11-18 left three items, each with
  `ttl` as a Number.
- **The role's permissions, as IAM itself evaluates them**
  (`scripts/check_role_policy.py`, IAM Policy Simulator, 2026-11-17). Before
  the change, 8 of 26 checks were wrong, exactly the eight the change fixed.
  Three of them concerned the saver: `BatchGetItem` and `BatchWriteItem` were
  missing, and `UpdateItem` was granted although the saver never calls it.
  After `apply`, 26 of 26 checks passed. On 2026-11-18 the milestone ran on
  Lambda under the role (ADR 0003).

## Consequences

- **The table has to match the package exactly, and a mismatch fails
  silently.** The table first set TTL on `expires_at`. That attribute belongs
  to the same package's `DynamoDBStore`, a different class. `DynamoDBSaver`
  writes `ttl` (`checkpoint/dynamodb/storage_strategy.py` in 1.2.0). Checkpoints
  would never have expired, and nothing would have reported an error. This was
  found while writing this record, by reading the installed package, and fixed
  by recreating the table while it was still empty.
- **The same trap appears a second time in the constructor.** A table with
  TTL on the right attribute is still useless if the saver is built without
  `ttl_seconds`. It then writes no `ttl`, and again nothing reports an error.
  The recording-client test now guards it.
- DynamoDB does not allow a TTL attribute to be renamed in place: TTL has to be
  disabled first, and a second change has to wait up to an hour. An empty table
  is cheaper to recreate.
- Strongly consistent reads use twice the read capacity of eventually
  consistent ones. On demand, at a few hundred turns, that cost is negligible.
- Checkpoints over 350 KB can be offloaded to S3 (`s3_offload_config`), which
  needs extra S3 permissions. It is not enabled.
- A package upgrade can change the storage layout. The lock file holds the
  version. On every upgrade, run the recording-client test and
  `scripts/check_state_store.py` again.

## Revisit when

- The package is upgraded.
- Checkpoints approach 350 KB.
- Interrupts are added and checkpoints are written in the middle of a turn
  (ADR 0014).

The week-3 revisit is done: on 2026-11-17 a round trip on the real table
checked the `ttl` attribute.
