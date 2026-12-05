import csv
import json
import sys
import tempfile
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "minecraft_biomas"))

from sweep import completed_runs, sweep_jobs
from sweep_storage import (
    BIOMES, JOURNAL, SUMMARY, csv_rows, legacy_metadata, lock_sweep,
    publish_result, recover_result,
)
from types import SimpleNamespace


class SweepStorageTests(TestCase):
    def test_interrupted_csv_commit_is_replayed_once(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            row = {"run": 1, "x": "A"}
            publish_result(folder, row, [{"run": 1, "bioma": "Taiga"}])
            next_row = {"run": 2, "x": "B"}
            details = [{"run": 2, "bioma": "Bosque"}, {"run": 2, "bioma": "Taiga"}]
            # Simula un cierre después de escribir biomas y media fila del resumen.
            with patch("sweep_storage.recover_result"):
                publish_result(folder, next_row, details)
            with (folder / BIOMES).open("a", encoding="utf-8", newline="") as stream:
                csv.DictWriter(stream, fieldnames=list(details[0])).writerows(details)
            with (folder / SUMMARY).open("a") as stream:
                stream.write("2,")
            recover_result(folder)
            recover_result(folder)
            self.assertFalse((folder / JOURNAL).exists())
            self.assertEqual([r["run"] for r in csv_rows(folder / SUMMARY)], ["1", "2"])
            self.assertEqual([r["run"] for r in csv_rows(folder / BIOMES)], ["1", "2", "2"])

    def test_two_instances_cannot_resume_the_same_folder(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            with lock_sweep(folder):
                with self.assertRaisesRegex(ValueError, "Otra instancia"):
                    with lock_sweep(folder):
                        self.fail("Se concedieron dos bloqueos")
            with lock_sweep(folder):
                pass

    def test_windows_legacy_checkpoint_paths_and_gaps_in_grid(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            run = folder / "red_3"
            run.mkdir()
            (run / "resultados.json").write_text(json.dumps({
                "entries": [{"name": "a", "folder": "a"}], "config": {"epochs": 3},
                "parent_checkpoint": "modelo.pth",
            }))
            row = dict(run="3", x_parameter="epochs", x_value="3",
                       y_parameter="batch_size", y_value="10", checkpoint=r"red_3\biomas_cnn.pth")
            self.assertEqual(legacy_metadata(folder, [row])[2], "modelo.pth")
            axes = {"epochs": (1, 3), "batch_size": (10, 14)}
            self.assertEqual(completed_runs([row], axes), {3})
            with self.assertRaisesRegex(ValueError, "rangos"):
                completed_runs([row], {**axes, "batch_size": (10, 14, 18)})

    def test_only_compatible_epoch_schedules_share_a_series(self):
        for axes in ({"epochs": (1, 3), "batch_size": (10, 14)},
                     {"batch_size": (10, 14), "epochs": (1, 3)}):
            for scheduler in ("none", "plateau", "cosine"):
                jobs = list(sweep_jobs(axes, SimpleNamespace(scheduler=scheduler)))
                self.assertEqual(sorted(n for n, _, _ in jobs), [1, 2, 3, 4])
                if scheduler == "cosine":
                    self.assertEqual(len({series for _, _, series in jobs}), 4)
                else:
                    self.assertEqual([series for _, _, series in jobs],
                                     ["batch_10", "batch_10", "batch_14", "batch_14"])
                    self.assertEqual([s["epochs"] for _, s, _ in jobs], [1, 3, 1, 3])
