"""Browser check of the chat page (week5-plan §6), on the Mac; not in CI.

    uv run python scripts/check_web.py
    uv run python scripts/check_web.py --screenshots data/web-check

Starts the app on the fake provider (uvicorn, state in memory, no AWS) and a
static server for web/, then drives Chromium with Playwright. The page's /chat
and /ready go to the app through a route, which also checks that every POST
carries the SHA-256 of its body in x-amz-content-sha256, as the OAC in front of
the Function URL will require. Five checks:

  1. a sample question streams an answer, and the trace shows its timeline;
  2. the refused sample is refused, and the trace says no model was called;
  3. an answer with sales figures and a 10-K passage (a scripted stream, since
     the fake provider has no tools) shows the category line, a Simulated and
     a Real badge, and its [1] marker opens the passage;
  4. a 403 from CloudFront (the WAF) shows the rate-limit message;
  5. the daily budget limit shows its message, word for word as app/main.py
     sends it (BUDGET_MESSAGE);
  6. the eleventh question of a conversation, asked of the app itself, shows
     the turn-limit message word for word (TURN_LIMIT_MESSAGE, 10 questions);
  7. the demo note at the foot of the page reads word for word as CM approved
     it (tests/test_demo_note.py), at desktop and at phone width;
  8. the Report dialog: it shows what the visitor saw (the answer as in the
     conversation, the mail its exact text), Send waits for a kind
     (and for a 10-character note when the kind is "Other"), the notice reads
     word for word, Send posts the report to /report with its SHA-256, and the
     answers to a sent report, a full day and a failure read as approved; a
     fourth report in one conversation is stopped on the page, and a new
     conversation may report again. The
     /report route is answered here: no mail is sent. With REPORT_ENABLED false
     in web/app.js (the fallback), the check is that no Report button shows.
     A sent report shows "✓ Sent. Thank you. Reference: <first 8 of the
     request ID>" and leaves only Close (no second send), the answer shows
     "✓ Reported"
     and its Report button is dimmed;
  9. "Show your work" changes its label, icon fill and background each time it
     is clicked, and on a desktop the page does not move. At phone width it
     opens from "Work" in the bottom row and covers the screen; ✕ and the
     browser's Back each close it and return to the start of the latest
     question;
 10. the phone layout: the header shows the tagline and the three labels and
     no "Show your work" button; the bottom row is Work, New conversation,
     Ask; the question box starts at one line, grows with the text up to four
     lines, and takes the short placeholder (the desktop keeps the long one);
 11. tables and the design system: Inter and JetBrains Mono load from web/fonts;
     figures are right-aligned in the mono face; a change column carries the
     marks (open circle down, filled up, dash for zero); at phone width a table
     of four columns becomes one card per row. An answer's line breaks stay;
     a block whose every line reads "<name> – <figures>" becomes metric rows
     (name bold, figures mono), and one line that does not fit keeps the whole
     block plain; a dash at the start of a table cell right before a figure
     ("– 4.1 %") reads as a minus, a range ("10 – 20", two dates) stays text;
     marks go only in columns headed Change, Δ, Diff or YoY (a bare figure
     without a sign is up, a cell with words gets none), never under a level
     or "vs 2024".
     The Report dialog opens at its
     top, folds a long answer behind "Show the full answer" / "Show less", and
     keeps Send in view.

Needs Playwright with Chromium (`uv run --with playwright playwright install
chromium` once, if it is not installed).
"""

from __future__ import annotations

import argparse
import contextlib
import functools
import hashlib
import http.server
import json
import os
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web"


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


LABEL = "Category: Sofas"
REQUEST = "3f9c1a2b-6d0e-4c1f-9b7a-2e5d8c4f1a90"
SENT = "✓ Sent. Thank you. Reference: 3f9c1a2b"
SCRIPTED = "".join(
    [
        sse("start", {"thread_id": "t", "request_id": REQUEST}),
        sse("node", {"node": "start_turn", "keys": []}),
        sse("node", {"node": "classify_intent", "keys": []}),
        sse("node", {"node": "plan_tools", "keys": []}),
        sse(
            "plan",
            {
                "kind": "plan",
                "queries": [{"categories": ["Sofas"]}],
                "carried": [],
                "searches": ["tariffs"],
            },
        ),
        sse("node", {"node": "execute_tools", "keys": []}),
        sse(
            "citations",
            {
                "citations": [
                    {
                        "tool": "query_sales",
                        "source_kind": "simulated",
                        "source_name": "Simulated sales data",
                        "category": "Sofas",
                        "level": 3,
                        "analysis": "category_summary",
                        "period": ["2025-10-01", "2025-12-31"],
                        "comparison_period": ["2024-10-01", "2024-12-31"],
                        "templates": ["category_summary.sql"],
                        "query_ids": ["q-1"],
                    },
                    {
                        "tool": "search_documents",
                        "source_kind": "real",
                        "source_name": "Wayfair Form 10-K, FY2025",
                        "n": 1,
                        "section": "Item 1A > Risk Factors",
                        "source_url": "https://www.sec.gov/",
                    },
                ]
            },
        ),
        sse(
            "documents",
            {
                "passages": [
                    {
                        "n": 1,
                        "section": "Item 1A > Risk Factors",
                        "text": "Tariffs could raise our costs.",
                        "source_url": "https://www.sec.gov/",
                    }
                ],
                "trace": [],
            },
        ),
        sse("node", {"node": "generate", "keys": []}),
        sse("node", {"node": "validate", "keys": []}),
        sse(
            "answer",
            {
                "text": f"{LABEL}\n\nSofas net revenue fell **8.6%**. Wayfair names tariffs as a cost risk [1].\n\n| Metric | Q4 2025 |\n|---|---|\n| Units | 804 |",
                "traceability_rate": 1.0,
                "ungrounded_count": 0,
                "ungrounded_claims": [],
                "direction_errors": [],
                "category_label": LABEL,
                "category_name_fixes": [],
                "category_name_unresolved": [],
            },
        ),
        sse("node", {"node": "finalize", "keys": []}),
        sse(
            "usage",
            {"model_calls": 2, "input_tokens": 1200, "output_tokens": 180, "cost_usd": 0.0003},
        ),
        sse("done", {}),
    ]
)


# Mock figures that agree with each other (change = Q4 2025 vs Q4 2024), and
# only metrics the app has (category_summary: net revenue, units, orders,
# gross margin). Not real data: slides and video use real answers.
WIDE_TABLE = "| Metric | Q4 2025 | Q4 2024 | Change |\n|---|---|---|---|\n" + "\n".join(
    f"| {name} | {a} | {b} | {c} |"
    for name, a, b, c in [
        ("Net revenue", "$4,118,240", "$4,506,910", "−8.6%"),
        ("Units", "804", "779", "+3.2%"),
        ("Orders", "731", "731", "0.0%"),
        ("Gross margin", "31.2%", "33.0%", "−1.8 pp"),
    ]
)
# Answers as the live model writes them (report of 14/12): one metric per line,
# no table. A: every line "<name> – …", so the block becomes metric rows. B: one
# line does not fit, so the whole block stays plain lines. C: a sentence with a
# dash stays a sentence. D: a table whose minus is a dash ("– 4.1 %").
ROWS_A = [
    "Net revenue – Q4 2025: $838,616.01 Q4 2024: $917,292.99 change: -$78,676.98 (-8.6%)",
    "Units – Q4 2025: 804 Q4 2024: 904 change: -100 (-11.1%)",
    "Orders — Q4 2025: 802 Q4 2024: 900 change: -98",
    "Gross margin – Q4 2025: 28.3 % Q4 2024: 27.5 % change: +0.8 percentage points",
]  # the model writes "–" and "—" both; each row keeps its own
ROWS_B = [*ROWS_A[:2], "Orders were flat at 802 in both quarters", ROWS_A[3]]
ROWS_C = "Net revenue fell – mainly in Q4: $838,616.01"
LINES_ANSWER = "\n\n".join(
    [
        " \n".join(ROWS_A) + " ",
        "\n".join(ROWS_B),
        ROWS_C,
        "| Metric | 2025 | 2024 | Change | Range | Period |\n|---|---|---|---|---|---|\n"
        "| Units | 3,359 | 3,504 | – 4.1 % | 10 – 20 | 2025-10-01 – 2025-12-31 |\n"
        "| Orders | 91,712 | 85,139 | + 7.7 % | 10–20 | 2024-10-01 – 2024-12-31 |",
        # E: marks only in change columns ("Change", "YoY"), never in a level
        # column with a negative value ("Profit") or under "vs 2024"; a bare
        # figure without a sign is up, a cell with words gets no mark.
        "| Metric | Profit | Change | YoY | vs 2024 |\n|---|---|---|---|---|\n"
        "| Units | -1,200 | 7,337 | -4.1% | -3 |\n"
        "| Orders | 5,000 | down 4.1% | 8.3% | 4 |\n"
        "| Net revenue | 100 | 4.1% lower | 0.0% | -2 |\n"
        "| Gross margin | 10 | $-78.5 | +0.8 pts | 1 |",
    ]
)
LINES = SCRIPTED.replace(
    json.dumps("| Metric | Q4 2025 |\n|---|---|\n| Units | 804 |")[1:-1],
    json.dumps(LINES_ANSWER)[1:-1],
)
assert LINES != SCRIPTED
WIDE = SCRIPTED.replace(
    json.dumps("| Metric | Q4 2025 |\n|---|---|\n| Units | 804 |")[1:-1],
    json.dumps(WIDE_TABLE)[1:-1],
)
assert WIDE != SCRIPTED


REPORT_NOTICE = (
    "This sends the question, the answer and your note to the project owner by email "
    "for review. Please don't include personal or confidential information."
)
SCRIPTED_ANSWER = json.loads(
    next(c for c in SCRIPTED.split("\n\n") if c.startswith("event: answer")).split("data: ", 1)[1]
)["text"]
LIMIT = (
    "You've sent 3 reports in this conversation, the most allowed. "
    "To report another answer, start a new conversation."
)
EMAIL = r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"


def report_enabled() -> bool:
    import re

    (flag,) = re.findall(r"const REPORT_ENABLED = (true|false);", (WEB / "app.js").read_text())
    return flag == "true"


def budget_stream(message: str) -> str:
    return (
        sse("start", {"thread_id": "t"})
        + sse("limit", {"reason": "daily_budget", "message": message})
        + sse("done", {})
    )


@contextlib.contextmanager
def servers():
    api_port, web_port = free_port(), free_port()
    env = {**os.environ, "LLM_PROVIDER": "fake", "STATE_BACKEND": "memory", "ENVIRONMENT": "dev"}
    env.pop("DAILY_COST_CAP_USD", None)
    api = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "app.main:app",
            "--port",
            str(api_port),
            "--log-level",
            "warning",
        ],
        cwd=ROOT,
        env=env,
    )
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(WEB))
    handler.log_message = lambda *a, **k: None
    static = http.server.ThreadingHTTPServer(("127.0.0.1", web_port), handler)
    threading.Thread(target=static.serve_forever, daemon=True).start()
    try:
        import httpx

        for _ in range(100):
            with contextlib.suppress(Exception):
                if httpx.get(f"http://127.0.0.1:{api_port}/health", timeout=0.5).status_code == 200:
                    break
            time.sleep(0.1)
        else:
            raise SystemExit("STOP: the app did not start")
        yield f"http://127.0.0.1:{api_port}", f"http://127.0.0.1:{web_port}"
    finally:
        static.shutdown()
        api.terminate()
        api.wait(timeout=10)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--screenshots", type=Path, help="write screenshots here")
    args = parser.parse_args(argv)
    from playwright.sync_api import expect, sync_playwright

    # The two limit messages as the app sends them, so the page is checked
    # against the text CM approved, not a copy of it. The script runs from
    # scripts/, so the repository root goes on the path first.
    sys.path.insert(0, str(ROOT))
    from app.main import BUDGET_MESSAGE, TURN_LIMIT_MESSAGE
    from tests.test_demo_note import NOTE

    budget_body = budget_stream(BUDGET_MESSAGE)

    failures: list[str] = []
    bodies_checked = 0
    mode = {"chat": "app", "report": "ok"}
    reports: list[dict] = []

    def check(name, fn):
        try:
            fn()
            print(f"ok   {name}")
        except Exception as exc:  # noqa: BLE001 - report every check
            failures.append(name)
            print(f"FAIL {name}: {exc}")

    with servers() as (api, site), sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page(viewport={"width": 1280, "height": 900})

        def route_api(route, request):
            nonlocal bodies_checked
            path = request.url.split("/", 3)[-1]
            if request.method == "POST":
                body = request.post_data_buffer or b""
                wanted = hashlib.sha256(body).hexdigest()
                if request.headers.get("x-amz-content-sha256") != wanted:
                    failures.append("sha256 header")
                bodies_checked += 1
            if path.startswith("chat") and mode["chat"] == "scripted":
                return route.fulfill(
                    status=200, headers={"content-type": "text/event-stream"}, body=SCRIPTED
                )
            if path.startswith("chat") and mode["chat"] == "lines":
                return route.fulfill(
                    status=200, headers={"content-type": "text/event-stream"}, body=LINES
                )
            if path.startswith("chat") and mode["chat"] == "wide":
                return route.fulfill(
                    status=200, headers={"content-type": "text/event-stream"}, body=WIDE
                )
            if path.startswith("chat") and mode["chat"] == "budget":
                return route.fulfill(
                    status=200, headers={"content-type": "text/event-stream"}, body=budget_body
                )
            if path.startswith("chat") and mode["chat"] == "waf":
                return route.fulfill(status=403, body="Forbidden")
            response = route.fetch(url=f"{api}/{path}")
            return route.fulfill(response=response)

        def route_report(route, request):
            body = request.post_data_buffer or b""
            if request.headers.get("x-amz-content-sha256") != hashlib.sha256(body).hexdigest():
                failures.append("sha256 header")
            reports.append(json.loads(body))
            status = {"ok": 200, "cap": 429, "error": 500}[mode["report"]]
            return route.fulfill(
                status=status,
                headers={"content-type": "application/json"},
                body=json.dumps({"ok": status == 200}),
            )

        page.route("**/chat", route_api)
        page.route("**/ready", route_api)
        page.route("**/report", route_report)
        page.goto(site + "/index.html")

        def sample_answer():
            page.get_by_role("button", name="How did Sofas net revenue").click()
            expect(page.locator(".msg.assistant .body").last).to_be_visible(timeout=10_000)
            page.get_by_role("button", name="Show your work").click()
            expect(page.locator("#trace")).to_be_visible()
            expect(page.locator("#trace .timeline")).to_contain_text("figures checked")
            if args.screenshots:
                args.screenshots.mkdir(parents=True, exist_ok=True)
                page.screenshot(path=str(args.screenshots / "1-answer-trace.png"), full_page=True)

        def refused():
            page.get_by_role("button", name="New conversation").click()
            page.get_by_role("button", name="Forecast sofa revenue for next quarter").click()
            expect(page.locator(".msg.assistant").last).to_contain_text(
                "forecast", timeout=10_000, ignore_case=True
            )
            expect(page.locator("#trace")).to_contain_text("no model was called")

        def scripted():
            mode["chat"] = "scripted"
            page.fill("#question", "How did Sofas do and what does the 10-K say about tariffs?")
            page.keyboard.press("Enter")
            last = page.locator(".msg.assistant").last
            expect(last.locator(".category")).to_have_text(LABEL)
            expect(last.locator(".badge.sim")).to_have_text("Simulated")
            expect(last.locator(".badge.real")).to_have_text("Real")
            expect(last.locator("table td").last).to_have_text("804")
            last.locator("a.cite").first.click()
            expect(last.locator("details.passage").first).to_have_attribute("open", "")
            expect(page.locator("#trace")).to_contain_text("category_summary.sql")
            if args.screenshots:
                page.screenshot(path=str(args.screenshots / "3-badges.png"), full_page=True)
                page.set_viewport_size({"width": 390, "height": 844})
                page.screenshot(path=str(args.screenshots / "3-badges-phone.png"), full_page=True)
                page.set_viewport_size({"width": 1280, "height": 900})

        def waf():
            mode["chat"] = "waf"
            page.fill("#question", "Sofas revenue Q4 2025?")
            page.keyboard.press("Enter")
            expect(page.locator(".msg.notice").last).to_contain_text("Too many requests")

        def budget():
            mode["chat"] = "budget"
            page.fill("#question", "Sofas revenue Q4 2025?")
            page.keyboard.press("Enter")
            expect(page.locator(".msg.notice").last).to_have_text(BUDGET_MESSAGE)

        def turn_limit():
            mode["chat"] = "app"
            page.get_by_role("button", name="New conversation").click()
            replies = page.locator(".msg.assistant, .msg.notice")
            for i in range(11):
                before = replies.count()
                page.fill("#question", f"Sofas net revenue in Q{i % 4 + 1} 2025?")
                page.keyboard.press("Enter")
                expect(replies).to_have_count(before + 1, timeout=10_000)
                expect(page.locator("#send")).to_be_enabled(timeout=10_000)
            expect(page.locator(".msg.notice").last).to_have_text(
                TURN_LIMIT_MESSAGE.format(max_turns=10)
            )
            if args.screenshots:
                page.set_viewport_size({"width": 390, "height": 844})
                page.screenshot(
                    path=str(args.screenshots / "6-turn-limit-phone.png"), full_page=True
                )
                page.set_viewport_size({"width": 1280, "height": 900})

        check("1. a sample question streams an answer and its trace", sample_answer)
        check("2. the refused sample never reaches a model", refused)
        check("3. category line, Simulated and Real badges, [1] opens the passage", scripted)
        check("4. a WAF 403 shows the rate-limit message", waf)
        check("5. the daily budget limit shows its message word for word", budget)
        check("6. the eleventh question shows the turn-limit message word for word", turn_limit)

        def demo_note():
            for width, height in ((1280, 900), (390, 844)):
                page.set_viewport_size({"width": width, "height": height})
                note = page.locator("#demo-note")
                note.scroll_into_view_if_needed()
                expect(note).to_be_visible()
                expect(note).to_have_text(NOTE)
            if args.screenshots:
                page.screenshot(
                    path=str(args.screenshots / "7-demo-note-phone.png"), full_page=True
                )
            page.set_viewport_size({"width": 1280, "height": 900})

        check("7. the demo note reads word for word, desktop and phone", demo_note)

        def report_dialog():
            import re

            mode["chat"] = "scripted"
            question = "How did Sofas do in Q4 2025?"
            page.fill("#question", question)
            page.keyboard.press("Enter")
            last = page.locator(".msg.assistant").last
            expect(last.locator(".body")).to_be_visible(timeout=10_000)
            if not report_enabled():
                expect(page.locator(".report-button")).to_have_count(0)
                print("     (REPORT_ENABLED is false: the Report button is hidden)")
                return
            dialog = page.locator("#report-dialog")
            send = page.locator("#report-send")
            last.get_by_role("button", name="Report").click()
            expect(dialog).to_be_visible()
            expect(page.locator("#report-question")).to_have_text(question)
            # Shown as in the conversation: the category line, bold, the table,
            # the [1] marker as text; no Markdown signs, no link.
            shown = page.locator("#report-answer")
            expect(shown.locator(".category")).to_have_text(LABEL)
            expect(shown.locator(".body strong").first).to_have_text("8.6%")
            expect(shown.locator("table td").last).to_have_text("804")
            expect(shown).not_to_contain_text("**")
            expect(shown).not_to_contain_text("|---|")
            expect(shown.locator("a")).to_have_count(0)
            expect(shown.locator("span.cite")).to_have_text("[1]")
            expect(page.locator("#report-request")).to_have_text(REQUEST)
            expect(page.locator("#report-thread")).not_to_be_empty()
            expect(page.locator("#report-time")).to_have_text(
                re.compile(r"^\d{4}-\d\d-\d\d \d\d:\d\d:\d\d UTC \(\d\d:\d\d:\d\d in Vietnam\)$")
            )
            expect(page.locator("#report-notice")).to_have_text(REPORT_NOTICE)
            expect(send).to_be_disabled()  # no kind chosen yet
            page.get_by_label("Other").check()
            expect(page.locator("#report-note-label")).to_have_text("Please describe (required)")
            expect(send).to_be_disabled()
            page.fill("#report-note", "123456789")
            expect(send).to_be_disabled()  # nine characters
            page.fill("#report-note", "1234567890")
            expect(send).to_be_enabled()
            page.get_by_label("Wrong or unclear number").check()
            expect(page.locator("#report-note-label")).to_have_text("Anything else? (optional)")
            page.fill("#report-note", "")
            expect(send).to_be_enabled()  # the note is optional for this kind
            page.fill("#report-note", "The Q4 2024 figure looks off.")
            if args.screenshots:
                page.screenshot(path=str(args.screenshots / "8-report-dialog.png"))
            send.click()
            expect(page.locator("#report-status")).to_have_text(SENT)
            expect(page.locator("#report-cancel")).to_have_text("Close")
            expect(send).to_be_hidden()  # sent: only Close is left, no second send
            sent = reports[-1]
            assert sent["kind"] == "number", sent["kind"]
            assert sent["note"] == "The Q4 2024 figure looks off."
            assert sent["question"] == question and sent["answer"] == SCRIPTED_ANSWER
            assert sent["request"] == REQUEST and sent["thread"] and sent["time"].endswith("Z")
            page.locator("#report-cancel").click()
            expect(dialog).to_be_hidden()
            expect(last.locator(".report-state")).to_have_text("✓ Reported")
            expect(last.locator(".report-button")).to_have_class(re.compile(r"\breported\b"))

            for answer, text in (
                ("cap", "Reports are closed for today."),
                ("error", "Could not send. Please try again later."),
            ):
                mode["report"] = answer
                last.get_by_role("button", name="Report").click()
                expect(send).to_be_disabled()  # the form starts empty again
                page.get_by_label("Looks like a forecast or advice").check()
                send.click()
                expect(page.locator("#report-status")).to_have_text(text)
                expect(send).to_be_enabled()  # the visitor may try again
                page.locator("#report-cancel").click()
                expect(dialog).to_be_hidden()
            mode["report"] = "ok"

            page.set_viewport_size({"width": 390, "height": 844})
            last.get_by_role("button", name="Report").click()
            expect(send).to_be_in_viewport()
            box = dialog.bounding_box()
            assert box and box["x"] >= 0 and box["x"] + box["width"] <= 390, box
            if args.screenshots:
                page.screenshot(path=str(args.screenshots / "8-report-dialog-phone.png"))
            page.locator("#report-cancel").click()
            page.set_viewport_size({"width": 1280, "height": 900})
            found = re.findall(EMAIL, page.content())
            assert found == [], found

            # Three reports per conversation (CM, 09/12): one is sent; two more.
            for _ in range(2):
                last.get_by_role("button", name="Report").click()
                page.get_by_label("Didn't understand my question").check()
                send.click()
                expect(page.locator("#report-status")).to_have_text(SENT)
                page.locator("#report-cancel").click()
            posted = len(reports)
            last.get_by_role("button", name="Report").click()
            status = page.locator("#report-status")
            expect(status).to_have_text(LIMIT)
            expect(status).to_have_class(re.compile(r"\blimit\b"))
            expect(status.locator("strong")).to_have_text(LIMIT.split(". ")[0] + ".")
            expect(send).to_be_disabled()
            expect(page.get_by_label("Other")).to_be_disabled()
            if args.screenshots:
                page.screenshot(path=str(args.screenshots / "8-report-limit.png"))
            page.locator("#report-cancel").click()
            page.set_viewport_size({"width": 390, "height": 844})
            last.get_by_role("button", name="Report").click()
            expect(status).to_have_text(LIMIT)
            box = page.locator("#report-dialog").bounding_box()
            assert box and box["x"] >= 0 and box["x"] + box["width"] <= 390, box
            if args.screenshots:
                page.screenshot(path=str(args.screenshots / "8-report-limit-phone.png"))
            page.locator("#report-cancel").click()
            page.set_viewport_size({"width": 1280, "height": 900})
            assert len(reports) == posted, "a fourth report was posted"
            page.get_by_role("button", name="New conversation").click()
            page.fill("#question", question)
            page.keyboard.press("Enter")
            fresh = page.locator(".msg.assistant").last
            expect(fresh.locator(".body")).to_be_visible(timeout=10_000)
            fresh.get_by_role("button", name="Report").click()
            expect(page.locator("#report-status")).to_have_text("")
            expect(page.locator("#report-status")).not_to_have_class(re.compile(r"\blimit\b"))
            page.get_by_label("Other").check()
            page.fill("#report-note", "A new conversation may report again.")
            expect(send).to_be_enabled()
            page.locator("#report-cancel").click()

        check("8. the Report dialog: kind, note, notice, send and its answers", report_dialog)

        def show_your_work():
            toggle = page.locator("#trace-toggle")
            work = page.locator("#work-button")
            close = page.locator("#trace-close")
            panel = page.locator("#trace")
            if toggle.get_attribute("aria-pressed") == "true":
                toggle.click()

            def closed(button, label=True):
                expect(button).to_have_attribute("aria-pressed", "false")
                if label:
                    expect(button).to_have_text("Show your work")
                expect(button).to_have_css("background-color", "rgba(0, 0, 0, 0)")
                expect(panel).to_be_hidden()

            def opened(button, label=True):
                expect(button).to_have_attribute("aria-pressed", "true")
                if label:
                    expect(button).to_have_text("Hide your work")
                expect(button).not_to_have_css("background-color", "rgba(0, 0, 0, 0)")
                expect(panel).to_be_visible()

            closed(toggle)
            page.evaluate("window.scrollTo(0, 0)")
            toggle.click()
            opened(toggle)
            expect(close).to_be_hidden()  # desktop: the panel sits beside the chat
            assert page.evaluate("window.scrollY") == 0, "the desktop page moved"
            toggle.click()
            closed(toggle)

            page.set_viewport_size({"width": 390, "height": 844})
            expect(toggle).to_be_hidden()
            question = page.locator(".msg.user").last
            for how in ("close", "back"):
                page.evaluate("window.scrollTo(0, 0)")
                work.click()
                opened(work, label=False)
                page.wait_for_function("!document.getElementById('trace').getAnimations().length")
                box = panel.bounding_box()
                assert box == {"x": 0, "y": 0, "width": 390, "height": 844}, box
                expect(close).to_be_visible()
                assert page.evaluate("getComputedStyle(document.body).overflow") == "hidden"
                if args.screenshots and how == "close":
                    page.screenshot(path=str(args.screenshots / "9-trace-phone.png"))
                if how == "close":
                    close.click()
                else:
                    page.go_back()
                closed(work, label=False)
                expect(question).to_be_in_viewport()
                assert page.evaluate("getComputedStyle(document.body).overflow") != "hidden"
            page.set_viewport_size({"width": 1280, "height": 900})

        check(
            "9. Show your work: label and fill change; phone overlay closes with ✕ and Back",
            show_your_work,
        )

        def phone_layout():
            box = page.locator("#question")
            page.set_viewport_size({"width": 1280, "height": 900})
            expect(box).to_have_attribute(
                "placeholder", "Ask about a category, a period, or Wayfair's 10-K…"
            )
            page.set_viewport_size({"width": 390, "height": 844})
            page.evaluate("window.scrollTo(0, 0)")
            expect(page.locator(".tagline")).to_be_visible()
            expect(page.locator(".chips li")).to_have_text(
                ["Simulated sales data", "Wayfair 10-K FY2025", "No forecasts or advice"]
            )
            row = page.locator(".ask-row button:visible")
            expect(row).to_have_text(["▤ Work", "New conversation", "Ask"])
            expect(box).to_have_attribute("placeholder", "Ask about a category or Wayfair's 10-K…")
            line = page.evaluate(
                "parseFloat(getComputedStyle(document.getElementById('question')).lineHeight)"
            )
            box.fill("")
            box.dispatch_event("input")
            one = box.bounding_box()["height"]
            assert one < 2 * line + 24, f"starts taller than one line: {one}"
            box.fill("\n".join(["a line"] * 3))
            box.dispatch_event("input")
            three = box.bounding_box()["height"]
            assert three > one + line, f"did not grow: {one} -> {three}"
            box.fill("\n".join(["a line"] * 9))
            box.dispatch_event("input")
            capped = box.bounding_box()["height"]
            assert capped < one + 3.5 * line + 2, f"grew past four lines: {capped}"
            assert page.evaluate("document.getElementById('question').scrollHeight") > capped
            if args.screenshots:
                page.screenshot(path=str(args.screenshots / "10-phone-layout.png"))
            box.fill("")
            box.dispatch_event("input")
            page.set_viewport_size({"width": 1280, "height": 900})

        check("10. phone layout: header labels, bottom row, one-line box that grows", phone_layout)

        def tables_and_report():
            import re

            page.set_viewport_size({"width": 1280, "height": 900})
            mode["chat"] = "wide"
            page.get_by_role("button", name="New conversation").click()
            page.fill("#question", "How did Sofas do in Q4 2025 vs Q4 2024?")
            page.keyboard.press("Enter")
            last = page.locator(".msg.assistant").last
            table = last.locator("table")
            expect(table).to_have_class(re.compile(r"\bwide\b"))
            page.wait_for_function("document.fonts.status === 'loaded'")
            fonts = page.evaluate(
                "[...document.fonts].filter(f => f.status === 'loaded').map(f => f.family)"
            )
            assert {"Inter", "JetBrains Mono"} <= {f.strip('"') for f in fonts}, fonts
            figure = table.locator("td.num").first
            expect(figure).to_have_css("text-align", "right")
            assert "JetBrains Mono" in figure.evaluate("e => getComputedStyle(e).fontFamily")
            marks = table.locator("td .chg")
            expect(marks).to_have_count(4)
            assert marks.evaluate_all("m => m.map(e => e.className)") == [
                "chg down",
                "chg up",
                "chg flat",
                "chg down",
            ]
            expect(table.locator("td.num .chg")).to_have_count(4)  # the change column only
            if args.screenshots:
                last.screenshot(path=str(args.screenshots / "11-table.png"))
            page.set_viewport_size({"width": 390, "height": 844})
            row = table.locator("tbody tr").first
            expect(row).to_have_css("display", "block")
            expect(row.locator("td").nth(1)).to_have_attribute("data-h", "Q4 2025")
            if report_enabled():
                last.get_by_role("button", name="Report").click()
                dialog = page.locator("#report-dialog")
                more = page.locator("#report-more")
                assert dialog.evaluate("d => d.scrollTop") == 0
                expect(page.locator("#report-title")).to_be_focused()
                expect(more).to_have_text("Show the full answer")
                expect(page.locator("#report-answer")).to_have_class(re.compile(r"\bfolded\b"))
                expect(page.locator("#report-send")).to_be_in_viewport()
                if args.screenshots:
                    page.screenshot(path=str(args.screenshots / "11-report-phone.png"))
                more.click()
                expect(more).to_have_text("Show less")
                expect(more).to_have_attribute("aria-expanded", "true")
                expect(page.locator("#report-answer")).not_to_have_class(re.compile(r"\bfolded\b"))
                expect(page.locator("#report-send")).to_be_in_viewport()
                page.locator("#report-cancel").click()
            # A narrow table keeps its sticky first column on a phone; scrolled
            # under the question box, it must pass beneath it (report of 14/12).
            page.set_viewport_size({"width": 390, "height": 844})
            mode["chat"] = "scripted"
            page.get_by_role("button", name="New conversation").click()
            page.fill("#question", "How did Sofas do in Q4 2025?")
            page.keyboard.press("Enter")
            expect(page.locator(".msg.assistant").last.locator("table")).to_be_visible()
            covered = page.evaluate(
                """() => {
                  const cell = [...document.querySelectorAll('.msg.assistant table:not(.wide) td:first-child')].pop();
                  const ask = document.querySelector('.ask');
                  if (!cell) return 'no narrow table';
                  const room = document.createElement('li');
                  room.style.height = '1200px';
                  document.getElementById('messages').prepend(room);
                  for (let i = 0; i < 6; i++) {
                    const d = cell.getBoundingClientRect().top - ask.getBoundingClientRect().top - 8;
                    if (Math.abs(d) < 2) break;
                    window.scrollTo({ top: window.scrollY + d, behavior: 'instant' });
                  }
                  const c = cell.getBoundingClientRect(), a = ask.getBoundingClientRect();
                  if (c.bottom <= a.top || c.top >= a.bottom) return 'cell not under the box ' + JSON.stringify([scrollY, c.top, c.bottom, a.top, a.bottom, document.documentElement.scrollHeight, cell.textContent]);
                  const hit = document.elementFromPoint(c.left + 6, Math.max(c.top, a.top) + 4);
                  return ask.contains(hit) ? 'ok' : 'covered by ' + hit.tagName + '.' + hit.className;
                }"""
            )
            assert covered == "ok", covered
            page.evaluate("document.getElementById('messages').firstElementChild.remove()")
            page.set_viewport_size({"width": 1280, "height": 900})
            mode["chat"] = "lines"
            page.get_by_role("button", name="New conversation").click()
            page.fill("#question", "how did sofas do in Q4 2025 vs Q4 2024?")
            page.keyboard.press("Enter")
            body = page.locator(".msg.assistant").last.locator(".body")
            rows = body.locator("p.rows")
            expect(rows).to_have_count(1)
            expect(rows.locator("strong")).to_have_text(
                ["Net revenue", "Units", "Orders", "Gross margin"]
            )
            assert rows.inner_text().split("\n") == ROWS_A, rows.inner_text()
            plain = body.locator("p", has_text="Orders were flat")
            expect(plain).not_to_have_class(re.compile(r"\brows\b"))
            expect(plain.locator("strong")).to_have_count(0)
            assert plain.inner_text().split("\n") == ROWS_B, plain.inner_text()
            sentence = body.locator("p", has_text=re.compile(r"^Net revenue fell"))
            expect(sentence.locator("strong")).to_have_count(0)
            expect(sentence).to_have_text(ROWS_C)
            dash = body.locator("td", has_text="– 4.1 %")
            expect(dash).to_have_class(re.compile(r"\bnum\b"))
            expect(dash.locator(".chg.down")).to_have_count(1)
            expect(body.locator("td", has_text="+ 7.7 %").locator(".chg.up")).to_have_count(1)
            marks = page.evaluate(
                """() => {
                  const t = [...document.querySelectorAll('.msg.assistant .body table')].pop();
                  return [...t.querySelectorAll('tbody tr')].map((r) =>
                    [...r.querySelectorAll('td')].map((c) => {
                      const m = c.querySelector('.chg');
                      return m ? m.className.replace('chg ', '') : '-';
                    }).join(' '));
                }"""
            )
            assert marks == [
                "- - up down -",
                "- - - up -",
                "- - - flat -",
                "- - down up -",
            ], marks
            # A dash is a minus only at the start of a cell, right before a
            # figure (CM, 14/12): ranges of numbers or dates stay text.
            for text in ("10 – 20", "10–20", "2025-10-01 – 2025-12-31"):
                cell = body.locator("td", has_text=text)
                expect(cell).not_to_have_class(re.compile(r"\bnum\b"))
                expect(cell.locator(".chg")).to_have_count(0)
                expect(cell).to_have_text(text)
            if args.screenshots:
                body.screenshot(path=str(args.screenshots / "11-rows.png"))
                page.set_viewport_size({"width": 390, "height": 844})
                body.screenshot(path=str(args.screenshots / "11-rows-phone.png"))
                page.set_viewport_size({"width": 1280, "height": 900})
            mode["chat"] = "app"

        check(
            "11. tables, fonts and change marks; line breaks, metric rows and en-dash figures; "
            "a long answer folds in Report",
            tables_and_report,
        )
        browser.close()

    if bodies_checked == 0:
        failures.append("no POST was checked")
    print(
        f"{bodies_checked} POST bodies carried their SHA-256"
        if "sha256 header" not in failures
        else "FAIL sha256 header"
    )
    print("PASSED" if not failures else f"FAILED: {failures}")
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
