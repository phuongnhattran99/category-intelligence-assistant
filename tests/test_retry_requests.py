"""A client configured "never retry" must send exactly one HTTP request per call.

botocore's `max_attempts` counts retries *after* the first attempt, so
`{"max_attempts": 1}` sends two requests to a throttled service, with a
backoff of about half a second in between. `total_max_attempts` counts every
attempt. These tests count the requests that really reach a local server that
answers every call with ThrottlingException, so they fail if a config says one
thing and botocore does another.
"""

from __future__ import annotations

import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import boto3
import pytest
from botocore.config import Config
from botocore.exceptions import ClientError

from app.retrieval import search
from ingest._aws import NO_SDK_RETRIES


class _Throttling(BaseHTTPRequestHandler):
    hits: list[int]

    def do_POST(self) -> None:
        self.rfile.read(int(self.headers.get("content-length", 0)))
        self.hits.append(1)
        body = b'{"message": "Too many requests"}'
        self.send_response(429)
        self.send_header("x-amzn-errortype", "ThrottlingException")
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args) -> None:
        pass


@pytest.fixture
def throttling_server():
    hits: list[int] = []
    handler = type("Handler", (_Throttling,), {"hits": hits})
    server = HTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}", hits
    server.shutdown()
    server.server_close()


def _requests_sent(endpoint: str, hits: list[int], config: Config) -> int:
    client = boto3.client(
        "bedrock-agent-runtime",
        region_name="us-west-2",
        endpoint_url=endpoint,
        aws_access_key_id="test",
        aws_secret_access_key="test",
        config=config,
    )
    passage = search.Passage(
        key="k",
        text="t",
        section="",
        doc_id="",
        source_url="",
        fiscal_year=None,
        item=None,
        distance=0.0,
    )
    with pytest.raises(ClientError) as raised:
        search.rerank(client, "arn:aws:bedrock:us-west-2::foundation-model/m", "q", [passage], 1)
    assert raised.value.response["Error"]["Code"] == "ThrottlingException"
    return len(hits)


@pytest.mark.parametrize(
    "config",
    [search._rerank_config(5.0), NO_SDK_RETRIES],
    ids=["rerank client", "ingest clients"],
)
def test_never_retry_clients_send_one_request(throttling_server, config):
    endpoint, hits = throttling_server
    assert _requests_sent(endpoint, hits, config) == 1


def test_max_attempts_one_sends_two_requests(throttling_server):
    """Canary for the semantics the tests above rely on; see the module docstring."""
    endpoint, hits = throttling_server
    config = Config(retries={"mode": "standard", "max_attempts": 1})
    assert _requests_sent(endpoint, hits, config) == 2
