"""Offline integration tests exercise the runner with real SDK value types."""
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from looper_sdk.errors import CreationTimeout
from src.experiment import run
from src.prepare_dataset import read_jsonl, write_jsonl


class RunnerTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.rows = [
            {"id": str(i), "group": str(i), "messages": [
                {"role": "system", "content": "Tutor"},
                {"role": "user", "content": f"Question {i}"},
                {"role": "assistant", "content": "Hint"},
            ]} for i in range(2)
        ]
        for split in ("train", "test"):
            write_jsonl(self.root / f"{split}.jsonl", self.rows)
        self.args = SimpleNamespace(
            mode="baseline", execute=True, data_dir=self.root, split="test",
            output=self.root / "output.jsonl", checkpoint="dsa-tutor-v2",
            gpu_timeout=1, creation_attempts=2, retry_delay=0,
        )
        self.cfg = json.loads(Path("configs/hf_experiment.json").read_text())
        self.service = MagicMock()
        self.context = MagicMock()
        self.context.__aenter__ = AsyncMock(return_value=self.service)
        self.context.__aexit__ = AsyncMock(return_value=False)
        self.sampler = MagicMock()
        self.sampler.stop = AsyncMock()
        self.service.create_sampling_client = AsyncMock(return_value=self.sampler)
        self.service.create_training_client = AsyncMock()
        self.service.get_checkpoint_by_name = AsyncMock(return_value=object())
        sequence = SimpleNamespace(token_ids=[1, 2], finish_reason="stop")
        operation = SimpleNamespace(result=AsyncMock(return_value=SimpleNamespace(sequences=[sequence])))
        self.sampler.sample = AsyncMock(return_value=operation)
        tokenizer = MagicMock(eos_token_id=0)
        tokenizer.apply_chat_template.side_effect = lambda *a, **kw: [1, 2] if kw["add_generation_prompt"] else [1, 2, 3]
        tokenizer.decode.return_value = "Guiding hint"
        for patcher in (
            patch.dict(os.environ, {"LOOPER_MODEL": "Qwen/Qwen3.5-4B", "LOOPER_PROJECT": "mock", "LOOPER_API_KEY": "mock"}),
            patch("dotenv.load_dotenv"),
            patch("transformers.AutoTokenizer.from_pretrained", return_value=tokenizer),
            patch("looper_sdk.ServiceClient.Config.build", new_callable=AsyncMock, return_value=self.context),
        ):
            value = patcher.start()
            self.addCleanup(patcher.stop)
        self.build = value

    async def test_timeout_recovery_and_cleanup(self):
        error = CreationTimeout(key="mock", session_id="session", run_id="sampler")
        self.service.create_sampling_client.side_effect = [error, self.sampler]
        await run(self.args, self.cfg)
        calls = self.service.create_sampling_client.call_args_list
        self.assertEqual(calls[0].kwargs["key"], calls[1].kwargs["key"])
        self.assertEqual(len(read_jsonl(self.args.output)), 2)
        self.sampler.stop.assert_awaited_once()
        self.context.__aexit__.assert_awaited_once()

    async def test_interruption_and_resume(self):
        operation = self.sampler.sample.return_value
        self.sampler.sample.side_effect = [operation, RuntimeError("interrupted")]
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            await run(self.args, self.cfg)
        self.sampler.stop.assert_awaited_once()
        self.assertEqual(len(read_jsonl(self.args.output)), 1)
        self.sampler.sample.reset_mock(side_effect=True)
        await run(self.args, self.cfg)
        self.sampler.sample.assert_awaited_once()
        self.assertEqual(len(read_jsonl(self.args.output)), 2)
        self.build.reset_mock()
        await run(self.args, self.cfg)
        self.build.assert_not_awaited()

    async def test_protect_existing_checkpoint(self):
        self.args.mode = "train"
        with self.assertRaisesRegex(ValueError, "already exists"):
            await run(self.args, self.cfg)
        self.service.create_training_client.assert_not_awaited()
        self.context.__aexit__.assert_awaited_once()

    async def test_protect_v1(self):
        self.args.mode = "train"
        self.args.checkpoint = "dsa-tutor-v1"
        with self.assertRaisesRegex(ValueError, "fresh checkpoint"):
            await run(self.args, self.cfg)
        self.build.assert_not_awaited()

    async def test_dry_run(self):
        self.args.execute = False
        await run(self.args, self.cfg)
        self.build.assert_not_awaited()

    async def test_exhausted_timeout_closes_session(self):
        self.service.create_sampling_client.side_effect = CreationTimeout(
            key="mock", session_id="session", run_id="sampler")
        with self.assertRaises(CreationTimeout):
            await run(self.args, self.cfg)
        self.assertEqual(self.service.create_sampling_client.await_count, 2)
        self.context.__aexit__.assert_awaited_once()
