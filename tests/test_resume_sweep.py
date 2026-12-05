import csv
import hashlib
import json
import shutil
import sys
import threading
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "minecraft_biomas"))
from architectures import COMPACT
from core import Cancelled, Config, load_checkpoint, train
from sweep import inspect_sweep, resume_sweep, run_sweep
from sweep_storage import BIOMES, PLAN, SUMMARY, csv_rows
from sweep_view import SweepView


@pytest.fixture
def experiment(tmp_path):
    entries = []
    for label in range(5):
        folder = tmp_path / str(label)
        folder.mkdir()
        for i in range(15):
            Image.new("RGB", (32, 32), (label * 40, i, 20)).save(folder / f"{i}.png")
        entries.append(dict(name=str(label), folder=str(folder)))
    cfg = Config(device="cpu", image_size=32, epochs=1, batch_size=10,
                 validation_percent=16, scheduler="plateau", architecture=COMPACT)
    return entries, cfg


def test_resume_mid_epoch_series_uses_original_weights_and_matches_independent_runs(tmp_path, experiment):
    entries, cfg = experiment
    parent = train(entries, cfg, tmp_path / "source")
    axes = {"epochs": (1, 3), "batch_size": (10, 14)}
    cancel = threading.Event()

    second_epoch_finished = False

    def pause(kind, value):
        nonlocal second_epoch_finished
        if kind == "epoch" and value["epoch"] == 2:
            second_epoch_finished = True
        if second_epoch_finished and kind == "sweep_progress":
            cancel.set()  # Durante la época 3, antes de terminar su validación.

    with pytest.raises(Cancelled, match="1/4"):
        run_sweep(entries, cfg, axes, tmp_path, pause, cancel, parent=parent)
    folder, = tmp_path.glob("barrido_*")
    assert [r["run"] for r in csv_rows(folder / SUMMARY)] == ["1"]
    old_path = folder / csv_rows(folder / SUMMARY)[0]["checkpoint"]
    original = hashlib.sha256(old_path.read_bytes()).digest()
    Path(parent["path"]).unlink()  # La copia local del barrido debe bastar tras reiniciar.
    events = []
    path = resume_sweep(folder, lambda k, v: events.append((k, v)), threading.Event())
    assert Path(path) == folder / SUMMARY
    assert hashlib.sha256(old_path.read_bytes()).digest() == original
    assert [v["epoch"] for k, v in events if k == "epoch"] == [3, 1, 2, 3]
    progress = [v[0] for k, v in events if k == "sweep_progress"]
    assert progress == sorted(progress)
    assert (progress[0], progress[-1]) == (25, 100)
    rows = csv_rows(folder / SUMMARY)
    assert sorted(int(r["run"]) for r in rows) == [1, 2, 3, 4]
    assert len({(r["run"], r["bioma"]) for r in csv_rows(folder / BIOMES)}) == 20
    for row in rows:
        snapshot = load_checkpoint(folder / row["checkpoint"])
        expected_cfg = replace(cfg, epochs=int(row["x_value"]), batch_size=int(row["y_value"]))
        reference = train(entries, expected_cfg, tmp_path / "reference", parent=parent)["checkpoint"]
        assert snapshot["parent_checkpoint"] == parent["path"]
        assert snapshot["history"] == reference["history"]
        assert snapshot["metrics"] == reference["metrics"]
        torch.testing.assert_close(snapshot["state_dict"], reference["state_dict"], rtol=0, atol=0)
    assert not (folder / ".epoca_en_curso.pth").exists()
    with patch("core.collect", side_effect=AssertionError), patch("core.train", side_effect=AssertionError):
        assert resume_sweep(folder, Mock(), threading.Event()) == path


def test_migrate_previous_csv_reuses_saved_data_parent_and_rows(tmp_path, experiment):
    entries, cfg = experiment
    parent = train(entries, cfg, tmp_path / "source")
    axes = {"optimizer": ("SGD", "Adam"), "batch_size": (10, 14)}
    cancel = threading.Event()

    def pause(kind, value):
        if kind == "log" and "Red 2/4" in value and "completada en" in value:
            cancel.set()

    with pytest.raises(Cancelled, match="2/4"):
        run_sweep(entries, cfg, axes, tmp_path, pause, cancel, parent=parent)
    folder, = tmp_path.glob("barrido_*")
    for name in (PLAN, "pesos_iniciales.pth", ".epoca_en_curso.pth"):
        (folder / name).unlink()
    original_rows = csv_rows(folder / SUMMARY)
    # La versión anterior confirmaba primero los biomas, después el resumen.
    with (folder / BIOMES).open("a", encoding="utf-8", newline="") as stream:
        row = dict(csv_rows(folder / BIOMES)[0], run="3")
        csv.DictWriter(stream, fieldnames=list(row)).writerow(row)
    plan, rows = inspect_sweep(folder)
    assert not plan["axes"]
    assert plan["entries"] == entries
    assert plan["parent_checkpoint"] == parent["path"]
    with pytest.raises(ValueError, match="rangos"):
        resume_sweep(folder, Mock(), threading.Event(), legacy_axes={**axes, "batch_size": (10, 22)})
    assert not (folder / PLAN).exists()
    assert csv_rows(folder / SUMMARY) == rows
    extra = Path(entries[0]["folder"]) / "extra.png"
    Image.new("RGB", (32, 32), (144, 20, 1)).save(extra)
    with pytest.raises(ValueError, match="particiones"):
        resume_sweep(folder, Mock(), threading.Event(), legacy_axes=axes)
    assert not (folder / PLAN).exists()
    extra.unlink()
    resume_sweep(folder, Mock(), threading.Event(), legacy_axes=axes)
    assert csv_rows(folder / SUMMARY)[:2] == original_rows
    new_rows = csv_rows(folder / SUMMARY)[2:]
    assert [row["run"] for row in new_rows] == ["3", "4"]
    assert len(csv_rows(folder / BIOMES)) == 20
    for row in new_rows:
        assert load_checkpoint(folder / row["checkpoint"])["parent_checkpoint"] == parent["path"]
    assert dict(json.loads((folder / PLAN).read_text())["axes"]) == {k: list(v) for k, v in axes.items()}


def test_pause_before_first_result_and_reject_changed_data(tmp_path, experiment):
    entries, cfg = experiment
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(Cancelled, match="0/2"):
        run_sweep(entries, cfg, {"batch_size": (10,), "epochs": (1, 2)}, tmp_path, Mock(), cancel)
    folder, = tmp_path.glob("barrido_*")
    assert not (folder / SUMMARY).exists()
    assert (folder / PLAN).is_file()
    cancel.clear()

    def pause(kind, value):
        if kind == "log" and "completada en" in value:
            cancel.set()

    with pytest.raises(Cancelled, match="1/2"):
        resume_sweep(folder, pause, cancel)
    Image.new("RGB", (32, 32), (244, 1, 2)).save(Path(entries[0]["folder"]) / "extra.png")
    with pytest.raises(ValueError, match="imágenes"):
        resume_sweep(folder, Mock(), threading.Event())
    assert len(csv_rows(folder / SUMMARY)) == 1


def test_resume_button_uses_selected_folder_without_current_form(tmp_path, experiment):
    entries, cfg = experiment
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(Cancelled):
        run_sweep(entries, cfg, {"epochs": (1,), "batch_size": (10,)}, tmp_path, Mock(), cancel)
    folder, = tmp_path.glob("barrido_*")
    view = object.__new__(SweepView)
    view.output, view.app, view.launch = tmp_path, Mock(), Mock()
    with patch("sweep_view.filedialog.askdirectory", return_value=str(folder)), \
         patch("sweep_view.resume_sweep") as resume:
        view.resume()
        view.launch.call_args.args[0]()
    assert resume.call_args.args[0] == folder
    view.app.training_inputs.assert_not_called()
    view.app.training_parent.assert_not_called()


def test_resume_from_only_the_original_csv_files(tmp_path, experiment):
    entries, cfg = experiment
    axes = {"epochs": (1,), "batch_size": (10, 14)}
    cancel = threading.Event()

    def pause(kind, value):
        if kind == "log" and "completada en" in value:
            cancel.set()

    with pytest.raises(Cancelled):
        run_sweep(entries, cfg, axes, tmp_path, pause, cancel)
    source, = tmp_path.glob("barrido_*")
    folder = tmp_path / "copia_csv"
    folder.mkdir()
    for name in (SUMMARY, BIOMES):
        shutil.copyfile(source / name, folder / name)
    original = csv_rows(folder / SUMMARY)
    with pytest.raises(ValueError, match="selección original"):
        resume_sweep(folder, Mock(), threading.Event(), legacy_axes=axes)
    view = object.__new__(SweepView)
    view.output, view.app, view.launch = tmp_path, Mock(), Mock()
    view.app.entries.return_value = entries
    view.app.training_parent.return_value = None
    view.app.cancel = threading.Event()
    with patch("sweep_view.filedialog.askdirectory", return_value=str(folder)), \
         patch("sweep_view.LegacyRanges", return_value=Mock(result=axes)), \
         patch("sweep_view.messagebox.askokcancel", return_value=True):
        view.resume()
        view.launch.call_args.args[0]()
    rows = csv_rows(folder / SUMMARY)
    assert rows[:1] == original
    assert len(rows) == 2
    assert len(csv_rows(folder / BIOMES)) == 10
    assert load_checkpoint(folder / rows[1]["checkpoint"])["config"]["scheduler"] == "plateau"
