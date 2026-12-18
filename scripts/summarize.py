"""Print one line per prediction, for checking predict output by eye.

    python scripts/summarize.py predictions.jsonl
"""
import json
import sys


def main(path: str) -> None:
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            p = json.loads(line)
            t = p.get("telemetry", {})
            print(f"{p['ticket_id']:<10} solvable={p['solvable_by_ai']['value']!s:<5} clear={p['clarity']['is_clear']!s:<5} "
                  f"developer={p['requires_technical_team']!s:<5} {p['visibility']:<20} module={p['classification']['module']:<11} "
                  f"conf={p['confidence']:<4} cites={[c['id'] for c in p['citations']]} "
                  f"| {t.get('model')} {t.get('latency_ms')} ms ${t.get('cost_usd')}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python scripts/summarize.py <predictions.jsonl>")
    main(sys.argv[1])
