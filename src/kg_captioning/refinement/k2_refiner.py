from time import perf_counter

from .ollama_client import MODEL, OllamaError
from .prompts import VERSION

DURATIONS = ("total_duration", "load_duration", "prompt_eval_duration", "eval_duration")
COUNTS = ("prompt_eval_count", "prompt_eval_cached_count", "eval_count")


def refine(client, image_id, caption):
    row = dict(image_id=image_id, k1_caption=caption, k2_caption=None, raw_response=None,
               status="failed", error=None, model=MODEL, model_digest=client.digest,
               prompt_version=VERSION, generation_config=client.config, done_reason=None,
               wall_clock_duration_ms=None, tokens_per_second=None)
    row.update(dict.fromkeys(COUNTS))
    row.update({key + "_ms": None for key in DURATIONS})
    if not caption or not caption.strip():
        row.update(status="skipped", error="Empty K1 caption")
        return row

    start = perf_counter()
    try:
        result = client.generate(caption)
    except OllamaError as exc:
        row["error"] = str(exc)
        return row
    finally:
        row["wall_clock_duration_ms"] = (perf_counter() - start) * 1000

    for key in COUNTS + DURATIONS:
        value = result.get(key)
        if type(value) is int and value >= 0:
            if key in DURATIONS:
                row[key + "_ms"] = value / 1_000_000
            else:
                row[key] = value
    if row["eval_duration_ms"] and row["eval_count"] is not None:
        row["tokens_per_second"] = row["eval_count"] * 1000 / row["eval_duration_ms"]

    raw = result.get("response")
    reason = result.get("done_reason")
    row.update(raw_response=raw, done_reason=reason)
    if reason == "length":
        row.update(status="truncated", error="Token limit reached")
    elif result.get("done") is not True or reason not in ("stop", None):
        row["error"] = "Incomplete generation"
    elif not isinstance(raw, str) or not raw.strip():
        row["error"] = "Empty or invalid response"
    else:
        row.update(status="success", k2_caption=raw.strip())
    return row
