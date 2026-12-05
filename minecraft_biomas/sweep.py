"""Barridos cartesianos y exportación incremental de experimentos."""

import hashlib
import json
from copy import deepcopy
from dataclasses import asdict, fields, replace
from decimal import Decimal, InvalidOperation
from itertools import product
from pathlib import Path, PureWindowsPath
from uuid import uuid4
from time import monotonic

from sweep_storage import (
    PLAN, SUMMARY, clean_legacy_biomes, csv_rows, legacy_metadata, lock_sweep,
    publish_result, read_json, read_summary, recover_result, run_artifact, write_json,
)

OPTIONS = {
    "device": ("cuda", "cpu"),
    "optimizer": ("Adam", "AdamW", "SGD"),
    "scheduler": ("none", "plateau", "cosine"),
    "class_weighting": ("none", "balanced"),
    "selection_metric": ("val_loss", "val_macro_f1"),
}

LAYER_FIELDS = {
    "Conv2d": ("out_channels", "kernel_size", "stride", "padding"),
    "MaxPool2d": ("kernel_size", "stride"),
    "AvgPool2d": ("kernel_size", "stride"),
    "AdaptiveAvgPool2d": ("output_size",),
    "Dropout": ("p",),
    "Linear": ("out_features",),
}


def layer_parameters(spec):
    for index, layer in enumerate(spec["layers"]):
        for field in LAYER_FIELDS.get(layer["type"], ()):
            if layer.get(field) != "classes":
                yield f"layers.{index}.{field}"


def axis_values(key, start, stop, step):
    if key in OPTIONS:
        values = tuple(dict.fromkeys(v.strip() for v in start.split(",")))
        if any(v not in OPTIONS[key] for v in values):
            raise ValueError(f"{key}: elige valores de {', '.join(OPTIONS[key])}.")
        return values
    try:
        a, b, delta = map(Decimal, (start, stop, step))
    except InvalidOperation as exc:
        raise ValueError(f"{key}: introduce inicio, fin y paso numéricos.") from exc
    if not all(v.is_finite() for v in (a, b, delta)) or delta <= 0 or a > b:
        raise ValueError(
            f"{key}: el inicio debe ser ≤ fin y el paso debe ser positivo."
        )
    integer = key not in ("lr", "weight_decay") and not key.endswith(".p")
    if integer and any(v != int(v) for v in (a, b, delta)):
        raise ValueError(f"{key}: se necesitan valores enteros.")
    count = int((b - a) // delta) + 1
    if count > 10000:
        raise ValueError(f"{key}: hay más de 10000 valores. Aumenta el paso.")
    convert = int if integer else float
    return tuple(convert(a + i * delta) for i in range(count))


def configuration(base, settings):
    cfg = replace(base, architecture=deepcopy(base.architecture))
    for key, value in settings.items():
        if key.startswith("layers."):
            _, index, field = key.split(".")
            cfg.architecture["layers"][int(index)][field] = value
        else:
            setattr(cfg, key, value)
    return cfg


def error_rates(matrix):
    """Una clase frente al resto; filas reales y columnas predichas."""
    total = sum(map(sum, matrix))
    for i, row in enumerate(matrix):
        tp = row[i]
        fn = sum(row) - tp
        fp = sum(other[i] for other in matrix) - tp
        tn = total - tp - fn - fp
        yield dict(
            tp=tp,
            tn=tn,
            fp=fp,
            fn=fn,
            fpr_pct=100 * fp / (fp + tn) if fp + tn else None,
            fnr_pct=100 * fn / (fn + tp) if fn + tp else None,
        )


def duration(seconds):
    minutes, seconds = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02}:{minutes:02}:{seconds:02}"


def _plan(entries, config, axes, parent_path):
    return {
        "version": 1,
        "entries": entries,
        "config": config,
        "axes": list(axes.items()),
        "parent_checkpoint": str(parent_path) if parent_path else None,
    }


def _read_sweep(folder):
    rows = read_summary(folder)
    if (folder / PLAN).is_file():
        plan = read_json(folder / PLAN)
        if plan.get("version") != 1:
            raise ValueError("Versión de barrido desconocida.")
        return plan, rows
    if not rows:
        raise ValueError("Esta carpeta no contiene un plan ni un resumen con redes terminadas.")
    metadata = legacy_metadata(folder, rows)
    if metadata is not None:
        config, entries, parent_path = metadata
    else:
        # El CSV conserva los hiperparámetros incluso si se copiaron solo los CSV.
        from core import Config

        config = {}
        for field in fields(Config):
            if field.name in rows[0]:
                value = rows[0][field.name]
                config[field.name] = value if field.name in OPTIONS else json.loads(value)
        entries, parent_path = None, None
    return _plan(entries, config, {}, parent_path), rows


def inspect_sweep(folder):
    folder = Path(folder)
    if not any((folder / name).is_file() for name in (PLAN, SUMMARY)):
        raise ValueError("Elige la carpeta del barrido que contiene barrido.json o resumen.csv.")
    with lock_sweep(folder):
        recover_result(folder)
        return _read_sweep(folder)


def completed_runs(rows, axes):
    if len(axes) != 2 or not all(axes.values()):
        raise ValueError("Indica los dos rangos originales del barrido.")
    (x, xs), (y, ys) = axes.items()
    completed = set()
    for row in rows:
        number = int(row["run"])
        i, j = divmod(number - 1, len(ys))
        if (number in completed or not 0 <= i < len(xs)
                or (row["x_parameter"], row["y_parameter"]) != (x, y)
                or row["x_value"] != str(xs[i]) or row["y_value"] != str(ys[j])):
            raise ValueError(
                f"Los rangos no concuerdan con la red {number} de resumen.csv "
                f"({row['x_parameter']}={row['x_value']}, {row['y_parameter']}={row['y_value']})."
            )
        completed.add(number)
    return completed


def sweep_jobs(axes, base):
    (x, xs), (y, ys) = axes.items()
    share = {x, y} == {"epochs", "batch_size"} and base.scheduler in ("none", "plateau")
    if share and x == "epochs":
        positions = ((i, j) for j in range(len(ys)) for i in range(len(xs)))
    else:
        positions = product(range(len(xs)), range(len(ys)))
    for i, j in positions:
        number = i * len(ys) + j + 1
        settings = {x: xs[i], y: ys[j]}
        series = f"batch_{settings['batch_size']}" if share else f"red_{number}"
        yield number, settings, series


def save_result(folder, number, settings, cfg, result):
    (x, xv), (y, yv) = settings.items()
    common = dict(run=number, x_parameter=x, x_value=xv, y_parameter=y, y_value=yv)
    cp = result["checkpoint"]
    metrics = cp["metrics"]
    epoch = cp["history"][metrics["selected_epoch"] - 1]
    rates = list(error_rates(metrics["confusion_matrix"]))
    biomes = [
        {**common, "bioma": name, **rate, **metrics["report"][f"class_{i}"]}
        for i, (name, rate) in enumerate(zip(cp["classes"], rates))
    ]
    config = asdict(cfg)
    config["architecture"] = json.dumps(config["architecture"], ensure_ascii=False)
    row = {
        **common, **config,
        "checkpoint": Path(result["path"]).relative_to(folder).as_posix(),
        "selected_epoch": metrics["selected_epoch"],
    }
    for metric in ("loss", "accuracy", "macro_f1", "balanced_accuracy"):
        row["test_" + metric] = metrics[metric]
        row["val_" + metric] = epoch.get("val_" + metric)
    for metric in ("fpr_pct", "fnr_pct"):
        row["macro_" + metric] = sum(r[metric] for r in rates) / len(rates)
    publish_result(folder, row, biomes)


def verify_previous_split(folder, rows, axes, base, collected):
    """Contrasta las imágenes con una partición histórica, incluso tras mover el dataset."""
    from core import cap_samples, split_samples

    names, samples = collected
    (x, xs), (y, ys) = axes.items()
    for row in rows:
        path = run_artifact(folder, row, "particiones.csv")
        if path.is_file():
            i, j = divmod(int(row["run"]) - 1, len(ys))
            cfg = configuration(base, {x: xs[i], y: ys[j]})
            selected = cap_samples(samples, cfg.max_images_per_class, cfg.seed)
            current = [
                (names[selected[k][1]], selected[k][2], part)
                for part, indices in split_samples(selected, cfg).items() for k in indices
            ]
            saved = [(r["bioma"], r["sha256_rgb"], r["particion"]) for r in csv_rows(path)]
            if current != saved:
                raise ValueError("Las imágenes o sus particiones no coinciden con el barrido antiguo.")
            return


def _source_weights(folder, plan, parent, parent_file):
    import torch
    from core import load_checkpoint

    source = plan["parent_checkpoint"]
    if not source:
        return None
    local = folder / "pesos_iniciales.pth"
    if local.is_file():
        return {"path": source, "checkpoint": load_checkpoint(local)}
    if parent is None:
        parent = {"path": source, "checkpoint": load_checkpoint(parent_file or source)}
    temp = local.with_suffix(".tmp")
    try:
        torch.save(parent["checkpoint"], temp)
        temp.replace(local)
    finally:
        temp.unlink(missing_ok=True)
    return parent


def run_sweep(entries, base, axes, output, emit, cancel, *, parent=None):
    folder = Path(output) / ("barrido_" + uuid4().hex[:12])
    folder.mkdir(parents=True)
    plan = _plan(entries, asdict(base), axes, parent["path"] if parent else None)
    with lock_sweep(folder):
        write_json(folder / PLAN, plan)
        return _execute(folder, plan, [], emit, cancel, parent=parent)


def resume_sweep(folder, emit, cancel, *, legacy_axes=None, entries=None,
                 parent=None, dataset_root=None, parent_file=None):
    folder = Path(folder)
    if not any((folder / name).is_file() for name in (PLAN, SUMMARY)):
        raise ValueError("La carpeta no contiene un barrido guardado.")
    with lock_sweep(folder):
        recover_result(folder)
        plan, rows = _read_sweep(folder)
        if not plan["axes"]:
            axes = legacy_axes or {}
            done = completed_runs(rows, axes)
            xs, ys = axes.values()
            if plan["entries"] is None:
                if not entries and len(done) < len(xs) * len(ys):
                    raise ValueError("Falta la selección original de biomas para este CSV.")
                plan["entries"] = entries
                plan["parent_checkpoint"] = str(parent["path"]) if parent else None
            else:
                parent = None  # Prevalece el origen registrado por el barrido antiguo.
            plan["axes"] = list(axes.items())
        else:
            parent = None
        return _execute(folder, plan, rows, emit, cancel, parent=parent,
                        dataset_root=dataset_root, parent_file=parent_file)


def _execute(folder, plan, rows, emit, cancel, *, parent=None, dataset_root=None,
             parent_file=None):
    from core import Cancelled, Config, collect

    axes = dict(plan["axes"])
    done = completed_runs(rows, axes)
    xs, ys = axes.values()
    total = len(xs) * len(ys)
    summary = folder / SUMMARY
    state_path = folder / ".epoca_en_curso.pth"
    migrating = not (folder / PLAN).exists()
    if len(done) == total:
        if migrating:
            clean_legacy_biomes(folder, {row["run"] for row in rows})
            write_json(folder / PLAN, plan)
        state_path.unlink(missing_ok=True)
        emit("sweep_progress", (100, f"Barrido completado · {total}/{total} combinaciones"))
        return str(summary)
    entries = plan["entries"]
    if dataset_root:
        entries = [
            {**e, "folder": str(Path(dataset_root) / PureWindowsPath(e["folder"]).name)}
            for e in entries
        ]
    started = monotonic()
    emit("sweep_progress", (int(1000 * len(done) / total) / 10,
                            f"Preparando datos · {len(done)}/{total} combinaciones guardadas"))
    emit("log", f"Barrido de {total} redes: {folder} · {len(done)} ya guardadas.")
    try:
        collected = collect(entries, cancel, lambda msg: emit("log", msg))
        fingerprint = hashlib.sha256()
        for _, label, image_hash in collected[1]:
            fingerprint.update(f"{label}:{image_hash}\n".encode())
        digest = fingerprint.hexdigest()
        if plan.get("data_sha256", digest) != digest:
            raise ValueError("Las imágenes o su orden han cambiado desde el inicio del barrido.")
        base = Config(**plan["config"])
        if migrating:
            verify_previous_split(folder, rows, axes, base, collected)
        parent = _source_weights(folder, plan, parent, parent_file)
        if migrating:
            clean_legacy_biomes(folder, {row["run"] for row in rows})
        if dataset_root or plan.get("data_sha256") is None:
            plan.update(entries=entries, data_sha256=digest)
            write_json(folder / PLAN, plan)
        _train_pending(folder, base, entries, axes, collected,
                       parent, done, total, emit, cancel, started, state_path)
    except Cancelled as exc:
        headline = f"Barrido pausado con {len(done)}/{total} combinaciones guardadas"
        emit("sweep_progress", (100 * len(done) / total, headline))
        raise Cancelled(
            f"{headline}. Para continuar, elige «Reanudar barrido…» y selecciona {folder}."
        ) from exc
    state_path.unlink(missing_ok=True)
    elapsed = duration(monotonic() - started)
    emit("sweep_progress", (100, f"Barrido completado · {total}/{total} combinaciones · 100 %"))
    emit("log", f"Tiempo de esta sesión del barrido: {elapsed}.")
    return str(summary)


def _train_pending(folder, base, entries, axes, collected, parent, done, total,
                   emit, cancel, started, state_path):
    from architectures import validate_architecture
    from core import check_cancel, train
    from epoch_state import EpochState

    training_started = monotonic()
    previous = len(done)
    for number, settings, series in sweep_jobs(axes, base):
        if number in done:
            continue
        check_cancel(cancel)
        cfg = configuration(base, settings)
        label = f"Red {number}/{total} · {settings}"
        run_started = monotonic()
        last_update = None

        def report(kind, value):
            nonlocal last_update
            if kind != "progress":
                emit(kind, value)
                return
            now = monotonic()
            if last_update is not None and now - last_update < 0.25 and value < 100:
                return
            last_update = now
            finished = len(done) + min(value / 100, 0.999)
            percent = min(99.9, int(1000 * finished / total) / 10)
            remaining = "calculando…"
            if finished > previous:
                remaining = duration((now - training_started) * (total - finished)
                                     / (finished - previous))
            emit("sweep_progress", (
                percent, f"Red {number} · {len(done)}/{total} guardadas · {percent:.1f} % · "
                f"Transcurrido {duration(now - started)} · Restante estimado {remaining}",
            ))

        report("progress", 0)
        emit("log", label)
        try:
            cfg.validate()
            validate_architecture(cfg.architecture, cfg.image_size, len(entries))
            result = train(entries, cfg, folder, report, cancel, collected=collected,
                           parent=parent, epoch_state=EpochState(state_path, series))
        except ValueError as exc:
            raise ValueError(f"{label}: {exc}. Resultados completados: {folder}") from exc
        save_result(folder, number, settings, cfg, result)
        done.add(number)
        elapsed = monotonic() - run_started
        emit("log", f"{label} completada en {duration(elapsed)} ({elapsed:.1f} s).")
        del result
