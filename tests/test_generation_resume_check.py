"""The --resume check of scripts/run_generation_evaluation_v1.py, with a stub pipeline (no models, no API)."""

import hashlib
import unittest

from scripts.run_generation_evaluation_v1 import saved_prompt_mismatches


class StubPipeline:
    """Builds a 'prompt' from the row, the condition and a template version, like the real pipeline does."""

    def __init__(self, template="v1", hashes=None):
        self.template = template
        self.artifact_hashes = hashes or {"classifier": "abc"}
        self.retriever = "retriever"
        self.calls = []

    def triage(self, row, flow_id=None, generator=None, generation_mode="rag", strict_evidence=False):
        self.calls.append((flow_id, generation_mode, self.retriever))
        prompt = f"{self.template}|{generation_mode}|{row['x']}"
        try:
            generator(prompt)
        except RuntimeError:
            pass  # the real pipeline records the failure; the prompt hash is still known
        else:
            raise AssertionError("the resume check must never let a prompt be answered")
        return {"generation": {"prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest()}}


def saved_record(template, mode, x, hashes=None):
    prompt = f"{template}|{mode}|{x}"
    return {"trace": {"artifact_sha256": hashes or {"classifier": "abc"}},
            "generation": {"prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest()}}


class TestResumeCheck(unittest.TestCase):
    def setUp(self):
        self.rows = {"F1": {"x": 1}, "F2": {"x": 2}}
        self.saved = {"llm_only": {"F1": saved_record("v1", "llm_only_baseline", 1)},
                      "rag": {"F1": saved_record("v1", "rag", 1), "F2": saved_record("v1", "rag", 2)}}

    def test_unchanged_pipeline_passes_and_restores_the_retriever(self):
        pipeline = StubPipeline()
        self.assertEqual(saved_prompt_mismatches(pipeline, self.saved, self.rows.__getitem__), [])
        self.assertIn(("F1", "llm_only_baseline", None), pipeline.calls)  # LLM-only rebuilt without candidates
        self.assertIn(("F2", "rag", "retriever"), pipeline.calls)
        self.assertEqual(pipeline.retriever, "retriever")

    def test_changed_prompt_is_reported(self):
        changed = saved_prompt_mismatches(StubPipeline(template="v2"), self.saved, self.rows.__getitem__)
        self.assertEqual(len(changed), 3)
        self.assertTrue(all("prompt differs" in item for item in changed))

    def test_changed_model_file_is_reported(self):
        pipeline = StubPipeline(hashes={"classifier": "different"})
        changed = saved_prompt_mismatches(pipeline, self.saved, self.rows.__getitem__)
        self.assertEqual(len(changed), 3)
        self.assertTrue(all("model or configuration file changed" in item for item in changed))
        self.assertEqual(pipeline.calls, [])


if __name__ == "__main__":
    unittest.main()
