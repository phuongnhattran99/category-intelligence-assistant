"""The session turn cap: the rules in memory, and the DynamoDB requests.

The stubbed client pins the request shapes; DynamoDB itself evaluates the
conditions, which scripts/check_state_store.py exercises on the real table.
"""

import boto3
import pytest
from botocore import UNSIGNED
from botocore.config import Config
from botocore.exceptions import ClientError
from botocore.stub import Stubber

from app.sessions import DynamoDBSessions, MemorySessions, _n

DAY = 86_400
NOW = 1_800_000_000


class Clock:
    def __init__(self, now=NOW):
        self.now = now

    def __call__(self):
        return self.now


@pytest.mark.asyncio
class TestRules:
    async def test_the_cap_counts_turns_and_then_refuses(self):
        sessions = MemorySessions(max_turns=2, ttl_seconds=7 * DAY, clock=Clock())
        grants = [await sessions.begin_turn("s") for _ in range(3)]
        assert [(g.allowed, g.turns) for g in grants] == [(True, 1), (True, 2), (False, 2)]

    async def test_sessions_are_counted_apart(self):
        sessions = MemorySessions(max_turns=1, ttl_seconds=DAY, clock=Clock())
        assert (await sessions.begin_turn("a")).allowed
        assert (await sessions.begin_turn("b")).allowed

    async def test_an_expired_session_starts_over(self):
        clock = Clock()
        sessions = MemorySessions(max_turns=1, ttl_seconds=DAY, clock=clock)
        await sessions.begin_turn("s")
        clock.now += DAY
        grant = await sessions.begin_turn("s")
        assert (grant.allowed, grant.turns) == (True, 1)

    async def test_expiry_slides_with_each_turn_but_not_a_refused_one(self):
        clock = Clock()
        sessions = MemorySessions(max_turns=2, ttl_seconds=DAY, clock=clock)
        await sessions.begin_turn("s")
        clock.now += DAY - 1
        await sessions.begin_turn("s")
        assert sessions.items["s"]["expires_at"] == clock.now + DAY
        clock.now += 10
        await sessions.begin_turn("s")  # refused
        assert sessions.items["s"]["expires_at"] == clock.now - 10 + DAY

    async def test_usage_adds_up(self):
        sessions = MemorySessions(max_turns=5, ttl_seconds=DAY, clock=Clock())
        await sessions.begin_turn("s")
        for _ in range(2):
            await sessions.record_usage(
                "s", {"input_tokens": 10, "output_tokens": 3, "cost_usd": 0.5}
            )
        item = sessions.items["s"]
        assert (item["tokens_in"], item["tokens_out"], item["cost_usd"]) == (20, 6, 1.0)


def stubbed(max_turns=10):
    client = boto3.client(
        "dynamodb", region_name="us-west-2", config=Config(signature_version=UNSIGNED)
    )
    sessions = DynamoDBSessions(client, "ci-dev-sessions", max_turns, 7 * DAY, clock=Clock())
    return sessions, Stubber(client)


BEGIN = {
    "TableName": "ci-dev-sessions",
    "Key": {"session_id": {"S": "s"}},
    "UpdateExpression": (
        "SET #turns = if_not_exists(#turns, :zero) + :one, #expires = :expires, "
        "#created = if_not_exists(#created, :now)"
    ),
    "ConditionExpression": "attribute_not_exists(#id) OR (#turns < :max AND #expires > :now)",
    "ExpressionAttributeNames": {
        "#id": "session_id",
        "#turns": "turns",
        "#expires": "expires_at",
        "#created": "created_at",
    },
    "ExpressionAttributeValues": {
        ":zero": {"N": "0"},
        ":one": {"N": "1"},
        ":max": {"N": "10"},
        ":now": {"N": str(NOW)},
        ":expires": {"N": str(NOW + 7 * DAY)},
    },
    "ReturnValues": "UPDATED_NEW",
    "ReturnValuesOnConditionCheckFailure": "ALL_OLD",
}
RESTART = {
    "TableName": "ci-dev-sessions",
    "Item": {
        "session_id": {"S": "s"},
        "turns": {"N": "1"},
        "tokens_in": {"N": "0"},
        "tokens_out": {"N": "0"},
        "cost_usd": {"N": "0"},
        "created_at": {"N": str(NOW)},
        "expires_at": {"N": str(NOW + 7 * DAY)},
    },
    "ConditionExpression": "attribute_not_exists(#id) OR #expires <= :now",
    "ExpressionAttributeNames": {"#id": "session_id", "#expires": "expires_at"},
    "ExpressionAttributeValues": {":now": {"N": str(NOW)}},
}


def failed(stub, method, item, expected):
    stub.add_client_error(
        method,
        service_error_code="ConditionalCheckFailedException",
        expected_params=expected,
        modeled_fields={"Item": item} if item is not None else None,
    )


@pytest.mark.asyncio
class TestDynamoDBRequests:
    async def test_a_turn_is_one_conditional_update(self):
        sessions, stub = stubbed()
        stub.add_response("update_item", {"Attributes": {"turns": {"N": "3"}}}, BEGIN)
        with stub:
            grant = await sessions.begin_turn("s")
        assert (grant.allowed, grant.turns, grant.max_turns) == (True, 3, 10)
        stub.assert_no_pending_responses()

    async def test_at_the_cap_the_old_item_says_why(self):
        sessions, stub = stubbed()
        live = {"turns": {"N": "10"}, "expires_at": {"N": str(NOW + DAY)}}
        failed(stub, "update_item", live, BEGIN)
        with stub:
            grant = await sessions.begin_turn("s")
        assert (grant.allowed, grant.turns) == (False, 10)
        stub.assert_no_pending_responses()  # no put: a live session is not restarted

    async def test_an_expired_item_is_started_over(self):
        sessions, stub = stubbed()
        expired = {"turns": {"N": "10"}, "expires_at": {"N": str(NOW - 1)}}
        failed(stub, "update_item", expired, BEGIN)
        stub.add_response("put_item", {}, RESTART)
        with stub:
            grant = await sessions.begin_turn("s")
        assert (grant.allowed, grant.turns) == (True, 1)
        stub.assert_no_pending_responses()

    async def test_a_restart_lost_to_another_instance_counts_against_its_session(self):
        sessions, stub = stubbed()
        expired = {"turns": {"N": "10"}, "expires_at": {"N": str(NOW - 1)}}
        failed(stub, "update_item", expired, BEGIN)
        failed(stub, "put_item", None, RESTART)
        stub.add_response("update_item", {"Attributes": {"turns": {"N": "2"}}}, BEGIN)
        with stub:
            grant = await sessions.begin_turn("s")
        assert (grant.allowed, grant.turns) == (True, 2)
        stub.assert_no_pending_responses()

    async def test_other_errors_are_not_swallowed(self):
        sessions, stub = stubbed()
        stub.add_client_error("update_item", service_error_code="ResourceNotFoundException")
        with stub, pytest.raises(ClientError):
            await sessions.begin_turn("s")

    async def test_usage_is_added_only_to_a_session_that_exists(self):
        sessions, stub = stubbed()
        expected = {
            "TableName": "ci-dev-sessions",
            "Key": {"session_id": {"S": "s"}},
            "UpdateExpression": "ADD #in :in, #out :out, #cost :cost",
            "ConditionExpression": "attribute_exists(#id)",
            "ExpressionAttributeNames": {
                "#id": "session_id",
                "#in": "tokens_in",
                "#out": "tokens_out",
                "#cost": "cost_usd",
            },
            "ExpressionAttributeValues": {
                ":in": {"N": "1500"},
                ":out": {"N": "200"},
                ":cost": {"N": "0.00034500"},
            },
        }
        stub.add_response("update_item", {}, expected)
        failed(stub, "update_item", None, expected)
        usage = {"input_tokens": 1500, "output_tokens": 200, "cost_usd": 0.000345}
        with stub:
            await sessions.record_usage("s", usage)
            await sessions.record_usage("s", usage)  # gone: logged, not raised
        stub.assert_no_pending_responses()


def test_numbers_are_never_sent_in_exponent_form():
    assert _n(7e-05) == {"N": "0.00007000"}
    assert _n(12) == {"N": "12"}
