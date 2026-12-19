"""Offline regression tests for reliability."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock
from src.prepare_dataset import audit_splits, write_jsonl
from src.reliability import create_ready, resume_outputs

class ReliabilityTests(unittest.IsolatedAsyncioTestCase):
    async def test_same_key(self):
        class Timeout(TimeoutError):
            retryable = True
        create = AsyncMock(side_effect=[Timeout(), "ready"])
        self.assertEqual(await create_ready(create, {}, 1, 2, 0), "ready")
        self.assertEqual(create.call_args_list[0].kwargs["key"], create.call_args_list[1].kwargs["key"])

    async def test_terminal_failure(self):
        create = AsyncMock(side_effect=ValueError("invalid"))
        with self.assertRaises(ValueError):
            await create_ready(create, {}, 1, 2, 0)
        self.assertEqual(create.call_count, 1)

    def test_leakage(self):
        row = {"id":"1","group":"a","messages":[{},{"content":"same"},{}]}
        with self.assertRaises(ValueError):
            audit_splits({"train":[row],"test":[dict(row,id="2",group="b")]})

    def test_resume(self):
        row = {"id":"1","group":"a","messages":[{"content":"q"},{"content":"r"}]}
        result = {"id":"1","group":"a","prompt":row["messages"][:-1],"reference":"r","response":"hint","finish_reason":"stop","generated_tokens":1}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"out.jsonl"
            write_jsonl(path,[result])
            self.assertEqual(resume_outputs(path,[row],5),[result])
            write_jsonl(path,[result,result])
            with self.assertRaises(ValueError):
                resume_outputs(path,[row],5)
