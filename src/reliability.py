"""Bounded creation retries and validated local inference state."""
import asyncio
import logging
import math
import uuid
from src.prepare_dataset import read_jsonl

log = logging.getLogger(__name__)

async def create_ready(create, config, timeout, attempts, delay):
    if not math.isfinite(timeout) or not math.isfinite(delay) or timeout <= 0 or attempts < 1 or delay < 0:
        raise ValueError("Invalid retry settings")
    key = str(uuid.uuid4())
    for attempt in range(1, attempts + 1):
        log.info("Waiting for GPU allocation: attempt %s/%s key=%s", attempt, attempts, key)
        try:
            return await create(config, key=key, timeout_s=timeout)
        except Exception as error:
            log.warning("Creation failed: %s session=%s resource=%s", type(error).__name__,
                        getattr(error, "session_id", None), getattr(error, "run_id", None))
            if not getattr(error, "retryable", False) or attempt == attempts:
                raise
            await asyncio.sleep(delay * attempt)

def resume_outputs(path, rows, max_tokens):
    outputs = read_jsonl(path) if path.exists() else []
    validate_outputs(outputs, rows, max_tokens)
    return outputs

def validate_outputs(outputs, rows, max_tokens):
    expected = {row["id"]: row for row in rows}
    if len(expected) != len(rows):
        raise ValueError("Duplicate input IDs")
    seen = set()
    for result in outputs:
        identifier = result["id"]
        row = expected.get(identifier)
        if (row is None or identifier in seen or result["group"] != row["group"]
                or result["prompt"] != row["messages"][:-1]
                or result["reference"] != row["messages"][-1]["content"]
                or not isinstance(result["response"], str) or not result["response"].strip()
                or result["finish_reason"] not in ("stop", "length")
                or type(result["generated_tokens"]) is not int
                or not 0 < result["generated_tokens"] <= max_tokens):
            raise ValueError(f"Invalid result: {identifier}")
        seen.add(identifier)
