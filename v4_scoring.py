"""Primary completion rule shared by v4 inference and saved-record analysis."""

PRIMARY_SCORE_RULE = "grader_ok AND NOT hit_cap AND thinking_closed"
SCORING_VERSION = "cap_closure_v1"


def completion_eligible(record: dict) -> bool:
    """Fail closed if completion telemetry is absent; do not guess eligibility."""
    return not bool(record["hit_cap"]) and bool(record["thinking_closed"])


def apply_primary_scoring(record: dict) -> dict:
    """Return a scored copy, preserving the original grade and recorded outcome.

    This is also used when loading historical/resumed records. Never rewrite the
    original JSONL or nested grader_result to make an old run appear corrected.
    """
    result = dict(record)
    result["recorded_ok"] = int(record.get("recorded_ok", record["ok"]))
    result["grader_ok"] = int(record.get("grader_result", {}).get(
        "ok", record.get("grader_ok", result["recorded_ok"])))
    result["primary_ok"] = int(result["grader_ok"] and completion_eligible(record))
    result["ok"] = result["primary_ok"]
    result["scoring_version"] = SCORING_VERSION
    return result
