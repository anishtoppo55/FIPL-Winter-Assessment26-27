"""Stage 4: large mocked batches (no network). One schema-valid row per input line, in input order,
memory bounded by the in-flight window, and no worker threads left behind."""
import json
import threading
import time
import tracemalloc
from concurrent.futures import ThreadPoolExecutor

import pytest

import solution.llm as llm_mod
from solution import cli
from solution.analyzers.llm import LLMAnalyzer
from solution.config import DEFAULT_TICKETS
from solution.pipeline import Assistant
from solution.retrieval import Retriever, build_index
from solution.schema import prediction_errors

RETRIEVER = Retriever(build_index(DEFAULT_TICKETS))

OUTPUT = {
    "module": "inventory", "solvable": True, "solvable_reason": "Support problem.", "is_clear": True,
    "missing_information": [], "suggested_rewrite": "", "requires_technical_team": False, "answer_found": True,
    "public_summary": "Check the run.", "public_steps": ["Wait for confirmation."], "audience": "client",
    "root_cause_hypothesis": "", "fix_steps": [], "affected_components": [],
    "used_source_ids": ["T-10001"], "best_match_id": "T-10001",
}


class StatelessClient:
    """Fixed valid answer; keeps no per-call state, so memory reflects the pipeline only."""
    model = "fake-model"

    def generate_json(self, system, user, schema):
        return dict(OUTPUT), 1000, 200

    def cost(self, i, o):
        return (i * 0.25 + o * 1.5) / 1e6


TEMPLATES = [
    ("Bill cannot post", "FIN-AP-217 when posting an old bill."),
    ("Value run stuck", "INV-VAL-900 after five hours, stock value run stopped."),
    ("Invoice print", "The sales invoice prints without the customer address."),
    ("Payslip wrong", "Overtime is missing from this month's payslips for the night shift."),
    ("PO approval", "Purchase order is waiting for approval but the approver cannot see it."),
]


def _write_batch(path, n: int) -> list[str]:
    """Write n lines; every 97th is malformed (not JSON / no ticket_id / duplicate of the previous ID)."""
    expected, prev = [], None
    with path.open("w", encoding="utf-8") as f:
        for i in range(n):
            lineno, tid = i + 1, f"T-{600000 + i}"
            subject, desc = TEMPLATES[i % len(TEMPLATES)]
            ticket = {"ticket_id": tid, "created_at": "2026-12-01T10:00:00Z", "client_id": "C-1", "priority": "P3",
                      "module": None, "subject": subject, "description": desc, "attachments_text": None}
            if i % 97 == 96:
                kind = (i // 97) % 3
                if kind == 0:
                    f.write("{not json\n")
                    expected.append(f"UNKNOWN-LINE-{lineno}")
                    prev = expected[-1]
                    continue
                if kind == 1:
                    del ticket["ticket_id"]
                    tid = f"UNKNOWN-LINE-{lineno}"
                else:
                    ticket["ticket_id"] = tid = prev
            f.write(json.dumps(ticket) + "\n")
            expected.append(tid)
            prev = tid
    return expected


@pytest.fixture
def batch_cli(monkeypatch):
    monkeypatch.setattr(cli, "_assistant", lambda: Assistant(RETRIEVER, analyzer=LLMAnalyzer(StatelessClient())))
    monkeypatch.setenv("WORKERS", "8")


def test_batch_one_prediction_per_record(tmp_path, batch_cli, capsys):
    peak, report = {}, []
    for n in (100, 1000, 10000):
        inp, out = tmp_path / f"in_{n}.jsonl", tmp_path / f"out_{n}.jsonl"
        expected = _write_batch(inp, n)
        threads_before = threading.active_count()
        start = time.perf_counter()
        tracemalloc.start()
        assert cli.main(["predict", "--input", str(inp), "--output", str(out)]) == 0
        peak[n] = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        elapsed = time.perf_counter() - start
        threads_after = threading.active_count()

        lines = out.read_text(encoding="utf-8").splitlines()
        rows = [json.loads(line) for line in lines]
        assert len(inp.read_text(encoding="utf-8").splitlines()) == n
        assert len(lines) == n
        assert [r["ticket_id"] for r in rows] == expected
        assert [r for r in rows if prediction_errors(r)] == []
        assert threads_after == threads_before
        report.append(f"N={n}: lines in={n} out={len(lines)} order=ok schema=ok runtime={elapsed:.1f}s "
                      f"peak_traced={peak[n] / 1e6:.2f}MB threads before={threads_before} after={threads_after}")
    with capsys.disabled():
        print("\n" + "\n".join(report))
    assert peak[10000] < 2 * peak[1000] + 2_000_000


def test_llm_pool_bounded_and_cleaned_up(tmp_path, monkeypatch):
    """Provider hangs: tickets still fall back within the deadline, the request pool never grows
    past its size, requests that timed out in the queue are never sent later, and threads are released."""
    threads_before = threading.active_count()
    pool = ThreadPoolExecutor(max_workers=8, thread_name_prefix="llm-test")
    monkeypatch.setattr(llm_mod, "_POOL", pool)
    release, started = threading.Event(), []

    def hang(req, timeout):
        started.append(release.is_set())
        release.wait(5)
        raise llm_mod.urllib.error.URLError("hung")
    monkeypatch.setattr(llm_mod, "_post", hang)

    def make():
        client = llm_mod.GeminiClient(api_key="x", timeout_s=0.6, deadline_s=2.0)
        client.limiter = llm_mod.RateLimiter(0)
        return Assistant(RETRIEVER, analyzer=LLMAnalyzer(client))
    monkeypatch.setattr(cli, "_assistant", make)
    monkeypatch.setenv("WORKERS", "16")

    seen, stop = [0], threading.Event()

    def watch():
        while not stop.is_set():
            seen[0] = max(seen[0], sum(t.name.startswith("llm-test") for t in threading.enumerate()))
            time.sleep(0.005)
    watcher = threading.Thread(target=watch)
    watcher.start()

    inp, out = tmp_path / "in.jsonl", tmp_path / "out.jsonl"
    _write_batch(inp, 40)
    assert cli.main(["predict", "--input", str(inp), "--output", str(out)]) == 0
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]

    release.set()
    pool.shutdown(wait=True)
    stop.set()
    watcher.join()

    assert len(rows) == 40
    assert all(r["telemetry"]["model"].startswith("rules-fallback") for r in rows)
    assert all(r["telemetry"]["latency_ms"] < 2500 for r in rows)
    assert len(started) >= 8  # requests really reached the (hung) provider
    assert seen[0] <= 8
    assert not any(started), "a request that already timed out was sent after its ticket had fallen back"
    assert not any(t.name.startswith("llm-test") for t in threading.enumerate())
    assert threading.active_count() == threads_before
