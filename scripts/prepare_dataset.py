"""Prepara los biomas originales y las clases Null y snowy sin modificar datos del usuario."""
from __future__ import annotations

from collections import defaultdict
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import tempfile
import urllib.error
import urllib.request
import zipfile

MANIFEST = Path(__file__).with_name('dataset_manifest.json')
MAX_ARCHIVE_BYTES = 512 * 1024 * 1024
MAX_EXTRACTED_BYTES = 1024 * 1024 * 1024
IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
CALTECH_IMAGE = re.compile(
    r'Caltech256/(?P<category>(?P<id>[0-9]{3})\.[a-z0-9-]+)/'
    r'(?P<filename>(?P=id)_(?P<number>[0-9]{4}\.jpg))'
)


class DatasetError(Exception):
    """El dataset no se pudo preparar sin riesgo de perder datos."""


def load_manifest():
    return json.loads(MANIFEST.read_text(encoding='utf-8'))


def fingerprint(folder):
    files = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
    digest = hashlib.sha256()
    for path in files:
        if path.is_symlink() or not path.is_file():
            raise DatasetError(f'Imagen inválida o enlace: {path}')
        with path.open('rb') as stream:
            content_hash = hashlib.file_digest(stream, 'sha256').digest()
        digest.update(path.name.encode('utf-8') + b'\0' + content_hash)
    return len(files), digest.hexdigest()


def resize_receipt(spec):
    width, height = spec['image_size']
    return f'.resize-v1-{width}x{height}-{spec["sha256"]}.sha256'


def validate_class(folder, item):
    """Devuelve False para una muestra Null original pendiente de escalar."""
    if folder.is_symlink() or not folder.is_dir() or any(p.is_dir() for p in folder.iterdir()):
        raise DatasetError(f'Carpeta inesperada o enlace: {folder}')
    count, digest = fingerprint(folder)
    if 'image_size' in item:
        receipt = folder / resize_receipt(item)
        if receipt.is_symlink():
            raise DatasetError(f'Enlace inesperado: {receipt}')
        if receipt.is_file():
            if count == item['files'] and receipt.read_bytes() == digest.encode('ascii'):
                return True
        elif (count, digest) == (item['files'], item['sha256']):
            return False
    elif (count, digest) == (item['files'], item['sha256']):
        return True
    raise DatasetError(f'Imágenes ausentes, añadidas o modificadas en {folder.name}.')


def snowy_names(manifest):
    """Solo agrupa los biomas nevados del manifiesto, no los biomas frozen."""
    return sorted(item['name'] for item in manifest['classes'].values()
                  if item['name'].startswith('snowy_'))


def snowy_files(folders, manifest):
    """Nombres planos y deterministas, con prefijo para evitar colisiones."""
    expected = {}
    seen = set()
    for name in snowy_names(manifest):
        folder = folders[name]
        for path in sorted(folder.iterdir()):
            if path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            if path.is_symlink() or not path.is_file():
                raise DatasetError(f'Imagen inválida o enlace: {path}')
            filename = f'{name}__{path.name}'
            if filename.casefold() in seen:
                raise DatasetError(f'Nombre duplicado para snowy: {filename}')
            seen.add(filename.casefold())
            expected[filename] = path
    return expected


def validate_snowy(folder, expected):
    if folder.is_symlink() or not folder.is_dir():
        raise DatasetError(f'Carpeta snowy inválida: {folder}')
    actual = {}
    for path in folder.iterdir():
        if path.is_symlink() or not path.is_file():
            raise DatasetError(f'Contenido inesperado en snowy: {path}')
        if path.suffix.lower() in IMAGE_EXTENSIONS:
            actual[path.name] = path
    if actual.keys() != expected.keys():
        raise DatasetError('Imágenes ausentes o añadidas en snowy.')
    for name, source in expected.items():
        with source.open('rb') as original, actual[name].open('rb') as copy:
            if hashlib.file_digest(original, 'sha256').digest() != hashlib.file_digest(copy, 'sha256').digest():
                raise DatasetError(f'Imagen modificada en snowy: {name}')


def ensure_snowy(root, manifest, temp, report):
    names = snowy_names(manifest)
    if not names:
        return
    target = root / 'snowy'
    expected = snowy_files({name: root / name for name in names}, manifest)
    if target.exists() or target.is_symlink():
        validate_snowy(target, expected)
        return
    staged = temp / 'snowy-ready'
    staged.mkdir()
    for name, source in expected.items():
        shutil.copy2(source, staged / name)
    validate_snowy(staged, expected)
    if target.exists() or target.is_symlink():
        raise DatasetError('La carpeta snowy apareció durante la preparación.')
    staged.rename(target)
    report(f'[Dataset] snowy preparada: {len(expected)} imágenes de {len(names)} biomas.')


def validate_dataset(root, manifest):
    """Acepta también una instalación anterior que solo contiene los biomas."""
    classes = list(manifest['classes'].values())
    null = manifest.get('null_class')
    if null and ((root / null['name']).exists() or (root / null['name']).is_symlink()):
        classes.append(null)
    expected = {item['name'] for item in classes}
    snowy = root / 'snowy'
    names = snowy_names(manifest)
    if names and (snowy.exists() or snowy.is_symlink()):
        validate_snowy(snowy, snowy_files({name: root / name for name in names}, manifest))
        expected.add('snowy')
    actual = {p.name for p in root.iterdir() if p.is_dir()}
    if actual != expected:
        raise DatasetError('Las carpetas no coinciden con las clases del dataset.')
    ready = True
    for item in classes:
        if not validate_class(root / item['name'], item):
            ready = False
    return ready


def download_archive(destination, manifest, report, *, source_option='--dataset-source'):
    report(f"[Dataset] Descargando {manifest['dataset']} v{manifest['version']} de Kaggle...")
    request = urllib.request.Request(manifest['url'], headers={'User-Agent': 'MinecraftNeural/1.0'})
    try:
        with urllib.request.urlopen(request, timeout=45) as response, destination.open('wb') as out:
            total = 0
            next_report = 20 * 1024 * 1024
            while chunk := response.read(1024 * 1024):
                total += len(chunk)
                if total > manifest.get('archive_bytes', MAX_ARCHIVE_BYTES):
                    raise DatasetError('La descarga supera el tamaño esperado.')
                out.write(chunk)
                if total >= next_report:
                    report(f'[Dataset] Descargados {total // (1024 * 1024)} MiB...')
                    next_report += 20 * 1024 * 1024
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise DatasetError(
            'No se pudo descargar Kaggle. Descarga el ZIP desde '
            f"{manifest['source_page']} y usa {source_option} RUTA_AL_ZIP, "
            'o --skip-dataset para usar tus propios datos. No se ha modificado el destino.'
        ) from exc


def extract_archive(archive, destination):
    """Extrae solo rutas relativas normales; valida antes de escribir."""
    try:
        with zipfile.ZipFile(archive) as zipped:
            members = zipped.infolist()
            if sum(info.file_size for info in members) > MAX_EXTRACTED_BYTES:
                raise DatasetError('El ZIP descomprimido supera 1 GiB.')
            seen = set()
            for info in members:
                # ZipInfo normaliza separadores en Windows y trunca en NUL.
                # Validar el nombre original evita diferencias entre plataformas.
                original = info.orig_filename
                path = PurePosixPath(original)
                mode = info.external_attr >> 16
                if (path.is_absolute() or '..' in path.parts or '\\' in original
                        or ':' in original or '\x00' in original or not path.parts
                        or stat.S_ISLNK(mode)):
                    raise DatasetError(f'Ruta insegura en ZIP: {original!r}')
                key = str(path).casefold()
                if key in seen:
                    raise DatasetError(f'Ruta duplicada en ZIP: {info.filename}')
                seen.add(key)
            for info in members:
                target = destination.joinpath(*PurePosixPath(info.filename).parts)
                if info.is_dir():
                    target.mkdir(parents=True, exist_ok=True)
                else:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with zipped.open(info) as src, target.open('xb') as dst:
                        shutil.copyfileobj(src, dst)
    except (zipfile.BadZipFile, RuntimeError) as exc:
        raise DatasetError('El archivo no es un ZIP válido y completo del dataset.') from exc


def source_folders(source, manifest):
    """Acepta preprocessed_data, su carpeta exterior o nombres ya convertidos."""
    candidates = [source, source / 'preprocessed_data', source / 'minecraft_biomas']
    matches = []
    for root in candidates:
        if not root.is_dir() or root.is_symlink():
            continue
        folders = {}
        valid = True
        for ident, item in manifest['classes'].items():
            aliases = {f'biome_{ident}', ident, item['name'], item['name'].lower()}
            found = [p for p in root.iterdir() if p.name in aliases and p.is_dir()]
            if len(found) != 1 or found[0].is_symlink():
                valid = False
                break
            folders[item['name']] = found[0]
        if valid:
            null = manifest.get('null_class')
            if null and (root / null['name']).is_dir():
                folders[null['name']] = root / null['name']
            extra = {p for p in root.iterdir() if p.is_dir()} - set(folders.values())
            snowy = root / 'snowy'
            if snowy_names(manifest) and (snowy.exists() or snowy.is_symlink()):
                validate_snowy(snowy, snowy_files(folders, manifest))
                extra.discard(snowy)
            if extra:
                raise DatasetError(f'Carpetas adicionales o biomas duplicados en {root}.')
            matches.append(folders)
    if len(matches) != 1:
        raise DatasetError('No se encuentra un único dataset completo con los biomas esperados.')
    return matches[0]


def copy_images(folder, target):
    if folder.is_symlink() or not folder.is_dir():
        raise DatasetError(f'Carpeta de imágenes inválida: {folder}')
    for path in folder.iterdir():
        if path.is_symlink() or path.is_dir():
            raise DatasetError(f'Contenido inesperado: {path}')
        if path.suffix.lower() in IMAGE_EXTENSIONS:
            shutil.copy2(path, target / path.name)


def read_biome_source(source, manifest, temp):
    source = Path(source).resolve()
    if source.is_file():
        extracted = temp / 'extracted'
        extracted.mkdir()
        extract_archive(source, extracted)
        source = extracted
    if not source.is_dir():
        raise DatasetError(f'No existe el origen: {source}')
    return source_folders(source, manifest)


def stage_biomes(staged, source, manifest, temp, report):
    if shutil.disk_usage(temp).free < 1024**3:
        raise DatasetError('Se necesita al menos 1 GiB libre para preparar los biomas.')
    if source is None:
        source = temp / 'biomas.zip'
        download_archive(source, manifest, report)
    folders = read_biome_source(source, manifest, temp)
    bundled_null = folders.pop('Null', None)
    staged.mkdir()
    for name, folder in folders.items():
        (staged / name).mkdir()
        copy_images(folder, staged / name)
    report('[Dataset] Verificando nombres, recuentos y SHA-256 de los biomas...')
    validate_dataset(staged, manifest)
    return bundled_null


def extract_null_sample(archive, staged, spec):
    """Elige por hash de nombre en cada categoría, independientemente del orden del ZIP."""
    try:
        with zipfile.ZipFile(archive) as zipped:
            groups = defaultdict(list)
            for entry in zipped.infolist():
                match = CALTECH_IMAGE.fullmatch(entry.orig_filename)
                if match and 1 <= int(match['id']) <= spec['categories']:
                    rank = hashlib.sha256(match['filename'].encode('ascii')).digest()
                    name = f"{match['category']}_{match['number']}"
                    groups[int(match['id'])].append((rank, name, entry))
            if len(groups) != spec['categories']:
                raise DatasetError('Faltan categorías en el ZIP de Caltech-256.')
            remaining = spec['sample_bytes']
            for candidates in groups.values():
                if len(candidates) < spec['per_category']:
                    raise DatasetError('Una categoría de Caltech-256 tiene muy pocas imágenes.')
                sample = sorted(candidates, key=lambda row: row[0])[:spec['per_category']]
                for _, name, entry in sample:
                    remaining -= entry.file_size
                    if remaining < 0 or stat.S_ISLNK(entry.external_attr >> 16):
                        raise DatasetError(f'Imagen inesperada en el ZIP de Caltech-256: {name}')
                    with zipped.open(entry) as src, (staged / name).open('xb') as dst:
                        shutil.copyfileobj(src, dst)
    except (zipfile.BadZipFile, RuntimeError, FileExistsError) as exc:
        raise DatasetError('El ZIP de Caltech-256 es inválido, incompleto o tiene duplicados.') from exc


def stage_null(staged, source, spec, temp, report):
    staged.mkdir()
    if source is None:
        if shutil.disk_usage(temp).free < spec['archive_bytes'] + spec['sample_bytes']:
            raise DatasetError('Espacio insuficiente para el ZIP de Caltech-256 y la muestra Null.')
        source = temp / 'caltech256.zip'
        download_archive(source, spec, report, source_option='--null-source')
    source = Path(source)
    if source.is_file():
        extract_null_sample(source, staged, spec)
    elif source.is_dir():
        copy_images(source, staged)
        if 'image_size' in spec:
            receipt = source / resize_receipt(spec)
            if receipt.is_symlink():
                raise DatasetError(f'Enlace inesperado: {receipt}')
            if receipt.is_file():
                shutil.copy2(receipt, staged / receipt.name)
    else:
        raise DatasetError(f'No existe el origen de Null: {source}')
    if not validate_class(staged, spec):
        from PIL import Image, ImageOps

        size = tuple(spec['image_size'])
        for path in staged.glob('*.jpg'):
            with Image.open(path) as image:
                rgb = ImageOps.exif_transpose(image).convert('RGB')
                resized = ImageOps.fit(rgb, size, method=Image.Resampling.LANCZOS)
            resized.save(path, format='JPEG', quality=90)
        _, digest = fingerprint(staged)
        (staged / resize_receipt(spec)).write_text(digest, encoding='ascii')
    report(f"[Dataset] Null verificada: {spec['files']} imágenes de {spec['categories']} categorías.")


def prepare_dataset(destination, source=None, *, null_source=None, manifest=None, report=print):
    """Publica el dataset solo tras validarlo; conserva el origen y destinos existentes."""
    manifest = manifest or load_manifest()
    destination = Path(destination).absolute()
    if destination.is_symlink():
        raise DatasetError('El destino del dataset no puede ser un enlace.')
    backup = destination.parent / '.dataset-null-backup'
    installed = destination.exists()
    null = manifest.get('null_class')
    upgrade = False
    installed_ready = False
    if installed:
        try:
            upgrade = not validate_dataset(destination, manifest)
        except (DatasetError, OSError) as exc:
            raise DatasetError(
                f'El dataset existente en {destination} está incompleto o es distinto: {exc} '
                'Se conserva sin cambios. Muévelo a otra carpeta antes de repetir, '
                'o usa --skip-dataset para seguir trabajando con él.'
            ) from exc
        installed_ready = not upgrade and (not null or (destination / null['name']).is_dir())
        if installed_ready and (not snowy_names(manifest) or (destination / 'snowy').is_dir()):
            report(f'[Dataset] Verificado y reutilizado: {destination}')
            return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    lock = destination.parent / '.dataset-install.lock'
    try:
        lock.mkdir()
    except FileExistsError as exc:
        raise DatasetError(
            f'Otra preparación puede estar en curso. Si terminó inesperadamente, '
            f'comprueba que no queda ningún setup ejecutándose y retira {lock}.'
        ) from exc
    try:
        with tempfile.TemporaryDirectory(prefix='.dataset-tmp-', dir=destination.parent) as temporary:
            temp = Path(temporary)
            staged = temp / 'ready'
            if installed_ready:
                ensure_snowy(destination, manifest, temp, report)
                report(f'[Dataset] Listo: {destination}')
                return destination
            if installed:
                # Actualizar solo la nueva clase de una instalación con los 41 biomas.
                target = destination / null['name']
                if backup.exists() and not target.exists():
                    # Tras un corte entre los dos renombrados se recupera la muestra original.
                    if validate_class(backup, null):
                        raise DatasetError(f'Copia de recuperación inesperada: {backup}')
                    backup.rename(target)
                    upgrade = True
                if upgrade:
                    null_source = target
                elif null_source is None and source is not None:
                    null_source = read_biome_source(source, manifest, temp).get(null['name'])
                stage_null(staged, null_source, null, temp, report)
            else:
                target = destination
                bundled_null = stage_biomes(staged, source, manifest, temp, report)
                if null:
                    stage_null(staged / null['name'], null_source or bundled_null, null, temp, report)
                ensure_snowy(staged, manifest, temp, report)
            if upgrade:
                # Conservar también los archivos auxiliares que el usuario haya guardado.
                for path in target.iterdir():
                    if path.suffix.lower() not in IMAGE_EXTENSIONS:
                        shutil.copy2(path, staged / path.name, follow_symlinks=False)
                if backup.exists() or backup.is_symlink():
                    raise DatasetError(f'Ya existe la copia de recuperación {backup}.')
                target.rename(backup)
                try:
                    staged.rename(target)
                except BaseException:
                    backup.rename(target)
                    raise
                shutil.rmtree(backup)
            elif target.exists() or target.is_symlink():
                raise DatasetError('El destino apareció durante la preparación; no se sobrescribe.')
            else:
                staged.rename(target)
            if installed:
                ensure_snowy(destination, manifest, temp, report)
        report(f'[Dataset] Listo: {destination}')
        return destination
    finally:
        lock.rmdir()
