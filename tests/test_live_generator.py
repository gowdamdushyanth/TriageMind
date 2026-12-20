"""Offline tests for the shared Gemini generator (no network, fake client)."""

import os
import sys
import types
import unittest
from unittest import mock

from src.ai import live_generator


def _fake_google(calls: list):
    class Models:
        def generate_content(self, model, contents, config):
            calls.append({"model": model, "contents": contents, "temperature": config.temperature})
            return types.SimpleNamespace(text='{"ok": true}')

    class Client:
        def __init__(self, api_key, http_options=None):
            self.api_key = api_key
            self.http_options = http_options
            self.models = Models()

    class Config:
        def __init__(self, temperature):
            self.temperature = temperature

    genai = types.ModuleType("google.genai")
    genai.Client = Client
    genai.types = types.SimpleNamespace(GenerateContentConfig=Config,
                                        HttpOptions=lambda **kw: kw, HttpRetryOptions=lambda **kw: kw)
    google = types.ModuleType("google")
    google.genai = genai
    return {"google": google, "google.genai": genai, "google.genai.types": genai.types}


class LiveGeneratorTests(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch.object(live_generator, "_load_env_file", lambda: None)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_configured_reports_only_presence(self):
        with mock.patch.dict(os.environ, {"GEMINI_API_KEY": "dummy-test-value"}):
            self.assertIs(live_generator.gemini_configured(), True)
        with mock.patch.dict(os.environ, {"GEMINI_API_KEY": "  "}):
            self.assertIs(live_generator.gemini_configured(), False)

    def test_missing_key_refuses_construction(self):
        env = {k: v for k, v in os.environ.items() if k != "GEMINI_API_KEY"}
        with mock.patch.dict(os.environ, env, clear=True):
            with self.assertRaises(RuntimeError):
                live_generator.make_gemini_generator()

    def test_temperature_zero_and_call_budget(self):
        calls = []
        with mock.patch.dict(os.environ, {"GEMINI_API_KEY": "dummy-test-value"}), \
                mock.patch.dict(sys.modules, _fake_google(calls)):
            generate = live_generator.make_gemini_generator(model="m", max_calls=2)
            self.assertEqual(generate("a"), '{"ok": true}')
            generate("b")
            with self.assertRaises(live_generator.CallBudgetExceeded):
                generate("c")
        self.assertEqual(len(calls), 2)
        self.assertTrue(all(c["temperature"] == 0.0 and c["model"] == "m" for c in calls))

    def test_budget_failure_is_contained_by_pipeline(self):
        """A failing generator must not break triage: the pipeline records GENERATION_FAILED."""
        from src.pipeline.flow_triage import FlowTriagePipeline

        def failing(prompt):
            raise live_generator.CallBudgetExceeded("budget")

        pipeline = FlowTriagePipeline.__new__(FlowTriagePipeline)
        pipeline.retriever = None
        outcome = pipeline._generate(failing, ["LOG line"], [], "f1")
        self.assertEqual(outcome.status, "GENERATION_FAILED:CallBudgetExceeded")
        self.assertIsNone(outcome.response_text)


if __name__ == "__main__":
    unittest.main()
