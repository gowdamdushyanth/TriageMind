import unittest

from src.evaluation.generation_protocol import generation_settings, made_with_current_settings

CURRENT = {"prompt_versions": {"llm_only": "llm_v1", "rag": "rag_v2"}, "pipeline_version": "flow_triage_v2",
           "retrieval_method": "semantic"}


class TestGenerationProtocol(unittest.TestCase):
    def test_current_settings_come_from_the_shipped_pipeline(self):
        settings = generation_settings()
        # v3 leaves prompts and candidates unchanged, so it shares v2's generations
        self.assertEqual(settings["pipeline_version"], "flow_triage_v2")
        self.assertEqual(settings["retrieval_method"], "semantic")
        self.assertEqual(set(settings["prompt_versions"]), {"llm_only", "rag"})
        self.assertNotEqual(settings["prompt_versions"]["llm_only"], settings["prompt_versions"]["rag"])

    def test_a_strict_run_is_never_taken_for_the_reported_one(self):
        strict = generation_settings(strict_evidence=True)
        self.assertFalse(made_with_current_settings(strict))
        self.assertTrue(made_with_current_settings(strict, generation_settings(strict_evidence=True)))
        self.assertFalse(set(strict["prompt_versions"].values()) & set(generation_settings()["prompt_versions"].values()))

    def test_a_run_with_the_apps_pipeline_is_never_taken_for_the_reported_one(self):
        from src.pipeline.flow_triage import DEFAULT_CONFIG

        app = generation_settings(config_path=DEFAULT_CONFIG)
        self.assertEqual(app["pipeline_version"], "flow_triage_v6")
        self.assertEqual(app["prompt_versions"], generation_settings()["prompt_versions"])  # same prompts, newer cards
        self.assertFalse(made_with_current_settings(app))

    def test_a_run_recording_the_same_settings_is_accepted(self):
        self.assertTrue(made_with_current_settings({**CURRENT, "flows": 60, "model": "x"}, CURRENT))

    def test_runs_from_before_the_fix_are_refused(self):
        old_summary = {"generator": "gemini", "model": "x", "synthetic": False, "flows": 5, "conditions": {}}
        self.assertFalse(made_with_current_settings(old_summary, CURRENT))

    def test_any_changed_setting_is_refused(self):
        for name, value in (("pipeline_version", "flow_triage_v1"), ("retrieval_method", "hybrid"),
                            ("prompt_versions", {"llm_only": "rag_v2", "rag": "rag_v2"})):
            self.assertFalse(made_with_current_settings({**CURRENT, name: value}, CURRENT), name)


if __name__ == "__main__":
    unittest.main()
