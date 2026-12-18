"""Command line: index, predict, evaluate, view (see docs/BUILD.md)."""
import argparse
import json
import os
import sys
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from solution import audit, metrics, privacy
from solution.config import INDEX_FILE, RUNS_DIR, candidate_name, load_dotenv
from solution.pipeline import Assistant, fallback_prediction
from solution.retrieval import INDEX_VERSION, Retriever, build_index, load_index, save_index


def _assistant() -> Assistant:
    if not INDEX_FILE.exists():
        print(f"index not found at {INDEX_FILE}; run `python -m solution index` first", file=sys.stderr)
        sys.exit(2)
    index = load_index()
    if index.get("version") != INDEX_VERSION:
        print(f"index at {INDEX_FILE} is from an older version; run `python -m solution index` again", file=sys.stderr)
        sys.exit(2)
    return Assistant(Retriever(index))


def cmd_index(args) -> int:
    index = build_index(Path(args.tickets))
    save_index(index)
    print(f"indexed {index['n_docs']} documents -> {INDEX_FILE}")
    return 0


def _sniff_encoding(path: Path) -> str:
    """UTF-8 (with or without BOM) by default. UTF-16 is detected from its BOM or NUL-byte
    pattern: Windows PowerShell 5.1's `>` redirect writes UTF-16 LE with a BOM."""
    with path.open("rb") as f:
        head = f.read(4)
    if head[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return "utf-16"
    if len(head) >= 2 and head[1:2] == b"\x00" and head[:1] != b"\x00":
        return "utf-16-le"
    if len(head) >= 2 and head[:1] == b"\x00" and head[1:2] != b"\x00":
        return "utf-16-be"
    return "utf-8-sig"


def _read_jsonl(path: Path):
    """Yield (ticket_or_None, raw_id) per non-empty line; bad lines still produce an output row."""
    with path.open(encoding=_sniff_encoding(path), errors="replace") as f:
        for lineno, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
                yield (obj if isinstance(obj, dict) else None), (obj.get("ticket_id") if isinstance(obj, dict) else None) or f"UNKNOWN-LINE-{lineno}"
            except json.JSONDecodeError:
                yield None, f"UNKNOWN-LINE-{lineno}"


def _write_jsonl(path: Path, rows) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


def _manual_row(tid, reason: str) -> dict:
    pred = fallback_prediction(str(tid), reason)
    pred["telemetry"] = {"latency_ms": 0.0, "input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0, "model": "none"}
    return pred


def _iter_predictions(assistant: Assistant, items):
    """Run tickets in parallel (WORKERS env) and yield results in input order. At most
    WORKERS * 4 tickets are in flight, so memory does not grow with the input size."""
    def one(item):
        ticket, tid = item
        if ticket is None:
            return _manual_row(tid, "unreadable input line")
        try:
            return assistant.predict(ticket, fallback_id=str(tid))
        except Exception as exc:  # never skip a ticket
            return _manual_row(tid, type(exc).__name__)
    workers = max(1, int(os.environ.get("WORKERS", "1")))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = deque()
        for item in items:
            pending.append(pool.submit(one, item))
            if len(pending) >= workers * 4:
                yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()


def _predict_all(assistant: Assistant, items) -> list[dict]:
    return list(_iter_predictions(assistant, items))


def cmd_predict(args) -> int:
    assistant = _assistant()
    n = _write_jsonl(Path(args.output), _iter_predictions(assistant, _read_jsonl(Path(args.input))))
    print(f"wrote {n} predictions -> {args.output}")
    return 0


def leaked_gold_tickets(items: list[dict], retriever: Retriever) -> list[str]:
    """Gold tickets present in the knowledge base by ID or by identical description."""
    kb_ids = retriever.valid_ids
    kb_texts = {d["text"].split("\n")[1].strip().lower() for d in retriever.docs
                if d["source_type"] == "ticket" and len(d["text"].split("\n")) > 1}
    out = []
    for it in items:
        t = it["input"]
        if t.get("ticket_id") in kb_ids or (t.get("description") or "").strip().lower() in kb_texts:
            out.append(t.get("ticket_id"))
    return out


def cmd_evaluate(args) -> int:
    assistant = _assistant()
    items = json.loads(Path(args.gold).read_text(encoding="utf-8-sig"))
    leaked = leaked_gold_tickets(items, assistant.retriever)
    if leaked:
        print(f"refusing to evaluate: gold tickets found in the knowledge-base index: {leaked}", file=sys.stderr)
        return 3
    preds = _predict_all(assistant, [(it["input"], it["input"].get("ticket_id")) for it in items])
    golds = [it["gold"] for it in items]
    result = {
        "schema_version": "1.0",
        "candidate_name": candidate_name(),
        "dataset": Path(args.gold).name,
        "n_tickets": len(items),
        "metrics": metrics.compute(preds, golds),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    # Diagnostics for error analysis; kept outside submission/ and named after the gold file.
    stem = Path(args.gold).stem
    latencies = [p["telemetry"]["latency_ms"] for p in preds]
    _write_jsonl(RUNS_DIR / f"{stem}_predictions.jsonl", preds)
    dev_by_id = {d["source_id"]: d.get("developer_steps") or [] for d in assistant.retriever.docs
                 if d["source_type"] == "ticket"}
    details = []
    for p, g in zip(preds, golds):
        cited = [c["id"] for c in p["citations"]]
        details.append({
            "ticket_id": p["ticket_id"],
            "solvable": [p["solvable_by_ai"]["value"], g["solvable_by_ai"]],
            "is_clear": [p["clarity"]["is_clear"], g["is_clear"]],
            "technical": [p["requires_technical_team"], g["requires_technical_team"]],
            "module": [p["classification"]["module"], g["module"]],
            "cited_vs_gold": [cited, g["relevant_source_ids"]],
            "confidence": p["confidence"],
            "model": p["telemetry"]["model"],
            "latency_ms": p["telemetry"]["latency_ms"],
            "privacy_problems": audit.audit(p, [s for r in (p.get("debug") or {}).get("retrieval", [])
                                                for s in dev_by_id.get(r["id"], [])]),
        })
    module_acc = sum(d["module"][0] == d["module"][1] for d in details) / len(details)
    summary = {"metrics": result["metrics"], "module_accuracy": round(module_acc, 4),
               "p95_latency_ms": metrics.percentile(latencies, 95), "max_latency_ms": max(latencies),
               "share_under_15s": round(sum(l < 15000 for l in latencies) / len(latencies), 4),
               "total_queue_wait_s": round(sum((p.get("debug") or {}).get("queue_wait_ms", 0) for p in preds) / 1000, 1),
               "llm_fallbacks": sum(d["model"].startswith("rules-fallback") for d in details),
               "privacy_problems": sum(len(d["privacy_problems"]) for d in details),
               "calibration": metrics.calibration(preds, golds)}
    details_path = RUNS_DIR / f"{stem}_details.json"
    details_path.write_text(json.dumps({"summary": summary, "tickets": details}, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"metrics -> {out}; per-ticket details -> {details_path}")
    if not result["candidate_name"]:
        print("warning: CANDIDATE_NAME is not set (.env)", file=sys.stderr)
    return 0


def cmd_view(args) -> int:
    for line in Path(args.predictions).read_text(encoding="utf-8-sig").splitlines():
        if line.strip():
            pred = json.loads(line)
            if pred.get("ticket_id") == args.ticket_id:
                print(json.dumps(privacy.render_view(pred, args.role, args.user, args.assigned_to), indent=2, ensure_ascii=False))
                return 0
    print(json.dumps({"error": f"ticket {args.ticket_id} not found"}))
    return 1


def main(argv=None) -> int:
    load_dotenv()
    p = argparse.ArgumentParser(prog="python -m solution", description="ERP support ticket assistant")
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("index", help="build the knowledge-base search index")
    s.add_argument("--tickets", required=True)
    s.set_defaults(func=cmd_index)

    s = sub.add_parser("predict", help="analyse tickets from a JSONL file")
    s.add_argument("--input", required=True)
    s.add_argument("--output", required=True)
    s.set_defaults(func=cmd_predict)

    s = sub.add_parser("evaluate", help="run on a gold file and write metrics.json")
    s.add_argument("--gold", required=True)
    s.add_argument("--out", required=True)
    s.set_defaults(func=cmd_evaluate)

    s = sub.add_parser("view", help="show one prediction as a given viewer may see it")
    s.add_argument("--predictions", required=True)
    s.add_argument("--ticket-id", required=True)
    s.add_argument("--role", required=True, choices=privacy.ROLES)
    s.add_argument("--user")
    s.add_argument("--assigned-to")
    s.set_defaults(func=cmd_view)

    args = p.parse_args(argv)
    return args.func(args)
