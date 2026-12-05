"""Plan de un barrido y publicación recuperable de sus dos CSV."""

import csv
import json
import os
from contextlib import contextmanager
from pathlib import PureWindowsPath

PLAN = "barrido.json"
JOURNAL = ".resultado-pendiente.json"
SUMMARY = "resumen.csv"
BIOMES = "biomas.csv"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path, value):
    temp = path.with_suffix(".tmp")
    try:
        temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


@contextmanager
def lock_sweep(folder):
    # El sistema operativo libera el bloqueo también si se cierra el proceso.
    with (folder / ".barrido.lock").open("a+b") as lock:
        try:
            if os.name == "nt":
                import msvcrt

                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise ValueError("Otra instancia está trabajando en este barrido.") from exc
        yield


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream, strict=True))


def read_summary(folder):
    path = folder / SUMMARY
    if not path.exists():
        return []
    required = {"run", "x_parameter", "x_value", "y_parameter", "y_value",
                "checkpoint", "selected_epoch", "test_accuracy"}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        if not required.issubset(reader.fieldnames or ()):
            raise ValueError("La cabecera de resumen.csv está incompleta.")
        rows = list(reader)
    for row in rows:
        if None in row or None in row.values() or any(not row[key] for key in required):
            raise ValueError("Hay una fila incompleta en resumen.csv.")
    return rows


def run_artifact(folder, row, name):
    path = PureWindowsPath(row["checkpoint"])
    if path.anchor or ".." in path.parts or not path.name:
        raise ValueError("La ruta de checkpoint debe ser relativa al barrido.")
    return folder.joinpath(*path.parts).with_name(name)


def legacy_metadata(folder, rows):
    """Los primeros barridos guardaban los datos y pesos de origen por red."""
    for row in rows:
        sidecar = run_artifact(folder, row, "resultados.json")
        if sidecar.is_file():
            try:
                data = read_json(sidecar)
                return data["config"], data["entries"], data.get("parent_checkpoint")
            except (ValueError, KeyError, TypeError):
                continue
    return None


def clean_legacy_biomes(folder, completed):
    path = folder / BIOMES
    if not path.exists():
        return
    rows = csv_rows(path)
    kept = [row for row in rows if row["run"] in completed]
    if len(kept) != len(rows):
        # La versión anterior escribía biomas.csv antes de confirmar resumen.csv.
        temp = path.with_suffix(".tmp")
        try:
            with temp.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(kept)
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def publish_result(folder, summary, biomes):
    pending = {}
    for name, rows in ((BIOMES, biomes), (SUMMARY, [summary])):
        path = folder / name
        pending[name] = {"offset": path.stat().st_size if path.exists() else 0, "rows": rows}
    write_json(folder / JOURNAL, pending)
    recover_result(folder)


def recover_result(folder):
    journal = folder / JOURNAL
    if not journal.exists():
        return
    pending = read_json(journal)
    for name in (BIOMES, SUMMARY):
        path = folder / name
        offset, rows = pending[name]["offset"], pending[name]["rows"]
        with path.open("a+b") as stream:
            if not 0 <= offset <= stream.tell():
                raise ValueError(f"{name} ha cambiado desde la última escritura.")
            stream.truncate(offset)
        fields = list(rows[0])
        if offset:
            with path.open(encoding="utf-8-sig", newline="") as stream:
                fields = next(csv.reader(stream))
        with path.open("a", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            if not offset:
                writer.writeheader()
            writer.writerows(rows)
    journal.unlink()
