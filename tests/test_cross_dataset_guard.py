import json
import tempfile
import unittest
from pathlib import Path

from scripts.train_cross_dataset_baseline import require_verified_feature_mappings


class TestCrossDatasetTrainingGuard(unittest.TestCase):
    def write_config(self, config):
        temporary = tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False, encoding="utf-8")
        with temporary:
            json.dump(config, temporary)
        self.addCleanup(Path(temporary.name).unlink, missing_ok=True)
        return Path(temporary.name)

    def test_current_candidate_mapping_config_fails_closed(self):
        config_path = Path(__file__).resolve().parents[1] / "configs/cross_dataset_feature_compatibility.json"
        with self.assertRaisesRegex(RuntimeError, "blocked"):
            require_verified_feature_mappings(config_path)

    def test_verified_mapping_requires_sources_and_verified_units(self):
        valid = {
            "transfer_training_authorized": True,
            "mappings": [{
                "unsw_column": "duration", "compatibility_status": "verified",
                "units_verified": True,
                "authoritative_definition_url": "https://example.invalid/authoritative",
            }],
        }
        require_verified_feature_mappings(self.write_config(valid))

        valid["mappings"][0]["units_verified"] = False
        with self.assertRaisesRegex(RuntimeError, "unverified"):
            require_verified_feature_mappings(self.write_config(valid))


if __name__ == "__main__":
    unittest.main()
