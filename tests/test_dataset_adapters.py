import tempfile
import unittest
import zipfile
from pathlib import Path

import pandas as pd

from src.datasets.adapters import (
    DATASET_SPECS,
    iter_bot_iot_ground_truth,
    iter_bot_iot_raw_shards,
    iter_guide_chunks,
    iter_ton_iot_chunks,
    iter_vcdb_incidents,
    load_ton_iot_table,
    load_unsw_table,
    read_witfoo_table,
)


class DatasetAdapterTests(unittest.TestCase):
    def test_dataset_specs_keep_source_label_meanings_separate(self):
        self.assertEqual(set(DATASET_SPECS), {
            "UNSW-NB15", "ToN-IoT", "BoT-IoT", "Microsoft GUIDE", "VCDB", "WitFoo Precinct6"
        })
        self.assertIn("not incident severity", DATASET_SPECS["UNSW-NB15"]["label_semantics"])
        self.assertIn("not severity", DATASET_SPECS["Microsoft GUIDE"]["label_semantics"])

    def test_csv_adapters_read_synthetic_tables_without_relabeling(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "unsw_nb15").mkdir()
            source = pd.DataFrame({"feature": [1, 2], "label": [0, 1], "attack_cat": ["Normal", "Fuzzers"]})
            source.to_csv(root / "unsw_nb15" / "UNSW_NB15_training-set.csv", index=False)
            source.to_csv(root / "unsw_nb15" / "UNSW_NB15_testing-set.csv", index=False)
            self.assertTrue(load_unsw_table("train", root).equals(source))

            ton_path = root / "ton.csv"
            source.assign(type=["Normal", "attack"]).to_csv(ton_path, index=False)
            self.assertEqual(len(load_ton_iot_table(ton_path)), 2)
            self.assertEqual(sum(len(chunk) for chunk in iter_ton_iot_chunks(ton_path, chunksize=1)), 2)

            guide_path = root / "guide.csv"
            source.assign(IncidentGrade=["BenignPositive", "TruePositive"]).to_csv(guide_path, index=False)
            chunks = list(iter_guide_chunks(guide_path, chunksize=1))
            self.assertEqual([row for chunk in chunks for row in chunk["IncidentGrade"]], ["BenignPositive", "TruePositive"])

    def test_bot_iot_archives_are_streamed_as_separate_sources(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            raw_path = root / "raw.zip"
            with zipfile.ZipFile(raw_path, "w") as archive:
                archive.writestr(
                    "features/UNSW_2018_IoT_Botnet_Dataset_Feature_Names.csv",
                    "src_ip,dst_ip,attack\n",
                )
                archive.writestr("Entire Dataset/sample.csv", "10.0.0.1,10.0.0.2,1\n")
            raw = list(iter_bot_iot_raw_shards(raw_path, chunksize=1))
            self.assertEqual(len(raw), 1)
            self.assertEqual(list(raw[0][1].columns), ["src_ip", "dst_ip", "attack"])
            self.assertEqual(raw[0][1].loc[0, "attack"], 1)

            truth_path = root / "truth.zip"
            with zipfile.ZipFile(truth_path, "w") as archive:
                archive.writestr("truth.csv", "record;attack;category\n1;1;DoS\n")
            truth = list(iter_bot_iot_ground_truth(truth_path, chunksize=1))
            self.assertEqual(truth[0][1].loc[0, "category"], "DoS")

    def test_vcdb_and_witfoo_readers_open_local_formats(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            vcdb_path = root / "vcdb.zip"
            with zipfile.ZipFile(vcdb_path, "w") as archive:
                archive.writestr("VCDB-master/data/json/validated/one.json", '{"incident_id":"I-1"}')
            records = list(iter_vcdb_incidents(vcdb_path))
            self.assertEqual(records[0][1]["incident_id"], "I-1")

            dataset_root = root / "witfoo"
            (dataset_root / "signals").mkdir(parents=True)
            parquet_path = dataset_root / "signals" / "signals.parquet"
            pd.DataFrame({"signal_id": ["S-1"], "label_binary": ["benign"]}).to_parquet(parquet_path)
            table = read_witfoo_table("signals", dataset_root, columns=["signal_id"])
            self.assertEqual(table.column("signal_id").to_pylist(), ["S-1"])


if __name__ == "__main__":
    unittest.main()
