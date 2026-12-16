#!/usr/bin/env python3
"""Show the refund date calculation with a small bundled example."""
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent / "src"))
from voiceops.dates import parse_date, refund_eta  # noqa: E402


def main():
    path = Path(__file__).parent / "examples" / "sample_refund.json"
    sample = json.loads(path.read_text(encoding="utf-8"))
    holidays = {parse_date(day) for day in sample.get("holidays", [])}
    eta = refund_eta(
        sample["payment_method"],
        parse_date(sample["initiated_on"]),
        holidays,
    )
    if eta is None:
        raise ValueError("Sample refund method or initiation date is invalid")

    expected = (sample["expected_earliest"], sample["expected_latest"])
    actual = (eta["earliest"].isoformat(), eta["latest"].isoformat())
    result = "PASS" if actual == expected else "FAIL"
    print(f"{sample['scenario']}")
    print(f"Refund window: {actual[0]} to {actual[1]}")
    print(f"Expected:      {expected[0]} to {expected[1]}")
    print(f"Sample check:  {result} (1 case)")
    if result == "FAIL":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
