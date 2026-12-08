"""Pruebas offline de importación, integridad y conservación de datos."""
import json
from pathlib import Path
import shutil
import stat
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.prepare_dataset import (
    DatasetError, extract_archive, fingerprint, prepare_dataset,
)


class DatasetTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.source = self.root / 'original' / 'preprocessed_data'
        self.manifest = {'files': 2, 'classes': {}}
        for ident, name in [('1', 'Plains'), ('2', 'desert')]:
            folder = self.source / f'biome_{ident}'
            folder.mkdir(parents=True)
            (folder / f'biome_{ident}_0.jpg').write_bytes(b'image-' + ident.encode())
            count, digest = fingerprint(folder)
            self.manifest['classes'][ident] = {'name': name, 'files': count, 'sha256': digest}
        self.dest = self.root / 'installed'

    def prepare(self, source=None, **options):
        return prepare_dataset(self.dest, source or self.source.parent,
                               manifest=self.manifest, report=lambda _: None, **options)

    def caltech_source(self):
        archive = self.root / 'caltech.zip'
        with zipfile.ZipFile(archive, 'w') as z:
            for category in ['002.dog', '001.bonsai-101']:
                ident = category[:3]
                for number in ['0002', '0001']:
                    name = f'{ident}_{number}.jpg'
                    z.writestr(f'Caltech256/{category}/{name}', name.encode())
            z.writestr('Caltech256/257.clutter/257_0001.jpg', b'background')
        # El menor hash de nombre corresponde a 0001 en bonsáis y a 0002 en perros.
        expected = self.root / 'expected'
        expected.mkdir()
        (expected / '001.bonsai-101_0001.jpg').write_bytes(b'001_0001.jpg')
        (expected / '002.dog_0002.jpg').write_bytes(b'002_0002.jpg')
        count, digest = fingerprint(expected)
        self.manifest['null_class'] = {
            'name': 'Null', 'categories': 2, 'per_category': 1,
            'archive_bytes': archive.stat().st_size, 'files': count, 'sha256': digest,
            'sample_bytes': sum(p.stat().st_size for p in expected.iterdir()),
        }
        return archive, expected

    def test_fresh_install_and_offline_import_of_the_combined_dataset(self):
        archive, expected = self.caltech_source()
        with patch('scripts.prepare_dataset.download_archive', side_effect=AssertionError):
            self.prepare(null_source=archive)
            self.assertEqual({p.name for p in self.dest.iterdir()}, {'Plains', 'desert', 'Null'})
            self.assertEqual(fingerprint(self.dest / 'Null'), fingerprint(expected))
            second = self.root / 'copy'
            prepare_dataset(second, self.dest, manifest=self.manifest, report=lambda _: None)
            self.assertEqual(fingerprint(second / 'Null'), fingerprint(expected))
            legacy = self.root / 'legacy'
            prepare_dataset(legacy, self.source, manifest={'classes': self.manifest['classes']},
                            report=lambda _: None)
            prepare_dataset(legacy, self.dest, manifest=self.manifest, report=lambda _: None)
            self.assertEqual(fingerprint(legacy / 'Null'), fingerprint(expected))

    def test_upgrade_downloads_only_null_once_and_preserves_existing_images(self):
        self.prepare()
        original = self.dest / 'Plains/biome_1_0.jpg'
        before = original.stat().st_mtime_ns
        archive, expected = self.caltech_source()

        def download(target, spec, report, *, source_option):
            self.assertEqual(source_option, '--null-source')
            self.assertEqual(spec, self.manifest['null_class'])
            shutil.copyfile(archive, target)

        with patch('scripts.prepare_dataset.download_archive', side_effect=download) as fetch:
            self.prepare()
            self.prepare()
            fetch.assert_called_once()
        self.assertEqual(original.stat().st_mtime_ns, before)
        self.assertEqual(fingerprint(self.dest / 'Null'), fingerprint(expected))

    def test_incomplete_null_zip_can_be_retried_on_fresh_or_existing_install(self):
        archive, expected = self.caltech_source()
        broken = self.root / 'incomplete.zip'
        with zipfile.ZipFile(broken, 'w') as z:
            z.writestr('Caltech256/001.bonsai-101/001_0001.jpg', b'001_0001.jpg')
        with self.assertRaises(DatasetError):
            self.prepare(null_source=broken)
        self.assertFalse(self.dest.exists())
        prepare_dataset(self.dest, self.source, manifest={'classes': self.manifest['classes']},
                        report=lambda _: None)
        with self.assertRaises(DatasetError):
            self.prepare(null_source=broken)
        self.assertFalse((self.dest / 'Null').exists())
        self.assertEqual((self.dest / 'Plains/biome_1_0.jpg').read_bytes(), b'image-1')
        self.assertFalse(list(self.root.glob('.dataset-*')))
        self.prepare(null_source=archive)
        self.assertEqual(fingerprint(self.dest / 'Null'), fingerprint(expected))

    def test_resize_zip_upgrade_and_reuse(self):
        from PIL import Image

        archive, expected = self.caltech_source()
        spec = self.manifest['null_class']
        with zipfile.ZipFile(archive, 'w') as zipped:
            for path, size in zip(sorted(expected.iterdir()), [(110, 30), (20, 70)]):
                Image.new('L', size, 127).save(path)
                category, number = path.name.rsplit('_', 1)
                zipped.write(path, f'Caltech256/{category}/{category[:3]}_{number}')
        spec['files'], spec['sha256'] = fingerprint(expected)
        spec['sample_bytes'] = sum(p.stat().st_size for p in expected.iterdir())
        self.prepare(null_source=archive)  # Instalación de la versión anterior.
        target = self.dest / 'Null'
        (target / 'notas.txt').write_text('personal')
        spec['image_size'] = [320, 180]
        with patch('scripts.prepare_dataset.download_archive', side_effect=AssertionError):
            with patch('PIL.ImageOps.fit', side_effect=OSError('interrumpido')):
                with self.assertRaises(OSError):
                    self.prepare()
            self.assertEqual(fingerprint(target)[1], spec['sha256'])
            self.prepare()
            self.assertEqual((target / 'notas.txt').read_text(), 'personal')
            photos = sorted(target.glob('*.jpg'))
            timestamps = [p.stat().st_mtime_ns for p in photos]
            for photo in photos:
                with Image.open(photo) as image:
                    self.assertEqual((image.size, image.mode, image.format), ((320, 180), 'RGB', 'JPEG'))
            self.prepare()
            self.assertEqual([p.stat().st_mtime_ns for p in photos], timestamps)
            for name, source in [('zip', archive), ('prepared', target)]:
                other = self.root / name
                prepare_dataset(other, self.source, null_source=source, manifest=self.manifest,
                                report=lambda _: None)
                self.assertEqual(fingerprint(other / 'Null'), fingerprint(target))
            photos[0].write_bytes(b'personal')
            with self.assertRaisesRegex(DatasetError, 'Null'):
                self.prepare()

    def test_existing_modified_null_is_preserved(self):
        archive, _ = self.caltech_source()
        self.prepare(null_source=archive)
        photo = self.dest / 'Null/002.dog_0002.jpg'
        photo.write_bytes(b'personal')
        with self.assertRaisesRegex(DatasetError, 'Null'):
            self.prepare(null_source=archive)
        self.assertEqual(photo.read_bytes(), b'personal')

    def test_local_import_preserves_source_and_exact_case(self):
        self.prepare()
        self.assertEqual({p.name for p in self.dest.iterdir()}, {'Plains', 'desert'})
        self.assertTrue((self.source / 'biome_1/biome_1_0.jpg').exists())
        self.assertEqual((self.dest / 'Plains/biome_1_0.jpg').read_bytes(), b'image-1')

    def test_second_run_never_downloads_or_replaces(self):
        self.prepare()
        image = self.dest / 'Plains/biome_1_0.jpg'
        before = image.stat().st_mtime_ns
        with patch('scripts.prepare_dataset.download_archive', side_effect=AssertionError):
            prepare_dataset(self.dest, manifest=self.manifest, report=lambda _: None)
        self.assertEqual(image.stat().st_mtime_ns, before)

    def test_existing_modified_dataset_is_preserved(self):
        self.prepare()
        image = self.dest / 'Plains/biome_1_0.jpg'
        image.write_bytes(b'personal data')
        with self.assertRaisesRegex(DatasetError, 'conserva sin cambios'):
            self.prepare()
        self.assertEqual(image.read_bytes(), b'personal data')

    def test_incomplete_source_leaves_no_destination(self):
        (self.source / 'biome_2/biome_2_0.jpg').unlink()
        with self.assertRaises(DatasetError):
            self.prepare()
        self.assertFalse(self.dest.exists())
        self.assertFalse((self.root / '.dataset-install.lock').exists())

    def test_unknown_biome_and_alias_collision_are_rejected(self):
        for name in ['biome_999', 'Plains']:
            extra = self.source / name
            extra.mkdir()
            with self.assertRaises(DatasetError):
                self.prepare()
            extra.rmdir()

    def test_zip_import(self):
        archive = self.root / 'download.zip'
        with zipfile.ZipFile(archive, 'w') as z:
            for p in self.source.rglob('*.jpg'):
                z.write(p, p.relative_to(self.source.parent))
        self.prepare(archive)
        self.assertTrue((self.dest / 'Plains/biome_1_0.jpg').exists())
        self.assertTrue(archive.exists())

    def test_zip_traversal_absolute_windows_and_symlink_rejected(self):
        archive = self.root / 'bad.zip'
        for name in ['../escape', '/absolute', 'C:/escape', 'folder\\escape', 'safe\x00hidden']:
            with self.subTest(name=name):
                # Pasar un string a writestr normaliza las barras en Windows.
                # Asignar filename después del constructor conserva el ZIP hostil.
                info = zipfile.ZipInfo('placeholder')
                info.filename = name
                with zipfile.ZipFile(archive, 'w') as z:
                    z.writestr(info, b'bad')
                with zipfile.ZipFile(archive) as z:
                    self.assertEqual(z.infolist()[0].orig_filename, name)
                with self.assertRaises(DatasetError):
                    extract_archive(archive, self.root / 'extract')
                self.assertFalse((self.root / 'extract').exists())
        with zipfile.ZipFile(archive, 'w') as z:
            info = zipfile.ZipInfo('link')
            info.external_attr = (stat.S_IFLNK | 0o777) << 16
            z.writestr(info, '../escape')
        with self.assertRaises(DatasetError):
            extract_archive(archive, self.root / 'extract')
        self.assertFalse((self.root / 'extract').exists())

    def test_raw_backslash_is_rejected_after_windows_normalization(self):
        archive = self.root / 'windows.zip'
        info = zipfile.ZipInfo('placeholder')
        info.filename = 'folder\\escape'
        with zipfile.ZipFile(archive, 'w') as z:
            z.writestr(info, b'bad')
        # Reproduce el comportamiento de ZipInfo en Windows también en Linux.
        with patch.object(zipfile.os, 'sep', '\\'):
            with zipfile.ZipFile(archive) as z:
                entry = z.infolist()[0]
                self.assertEqual(entry.filename, 'folder/escape')
                self.assertEqual(entry.orig_filename, 'folder\\escape')
            with self.assertRaises(DatasetError):
                extract_archive(archive, self.root / 'extract')
        self.assertFalse((self.root / 'extract').exists())

    def test_download_failure_cleans_staging(self):
        with patch('scripts.prepare_dataset.download_archive', side_effect=DatasetError('offline')):
            with self.assertRaises(DatasetError):
                prepare_dataset(self.dest, manifest=self.manifest, report=lambda _: None)
        self.assertFalse(self.dest.exists())
        self.assertFalse(list(self.root.glob('.dataset-*')))

    def test_interrupt_cleans_staging(self):
        with patch('scripts.prepare_dataset.shutil.copy2', side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                self.prepare()
        self.assertFalse(self.dest.exists())
        self.assertTrue((self.source / 'biome_1/biome_1_0.jpg').exists())
        self.assertFalse(list(self.root.glob('.dataset-*')))

    def test_existing_lock_does_not_get_removed(self):
        lock = self.root / '.dataset-install.lock'
        lock.mkdir()
        with self.assertRaises(DatasetError):
            self.prepare()
        self.assertTrue(lock.exists())

    def add_snowy_sources(self):
        for ident, name in [('12', 'snowy_tundra'), ('13', 'snowy_mountains'),
                            ('10', 'frozen_ocean')]:
            folder = self.source / f'biome_{ident}'
            folder.mkdir()
            (folder / 'same.jpg').write_bytes(name.encode())
            count, digest = fingerprint(folder)
            self.manifest['classes'][ident] = {
                'name': name, 'files': count, 'sha256': digest,
            }

    def assert_snowy(self, destination):
        snowy = destination / 'snowy'
        expected = {'snowy_tundra__same.jpg': b'snowy_tundra',
                    'snowy_mountains__same.jpg': b'snowy_mountains'}
        self.assertEqual({p.name: p.read_bytes() for p in snowy.iterdir()}, expected)
        for name in ('snowy_tundra', 'snowy_mountains', 'frozen_ocean'):
            self.assertEqual((destination / name / 'same.jpg').read_bytes(), name.encode())

    def test_snowy_fresh_reuse_and_import(self):
        self.add_snowy_sources()
        archive, _ = self.caltech_source()
        with patch('scripts.prepare_dataset.download_archive', side_effect=AssertionError):
            self.prepare(null_source=archive)
            self.assert_snowy(self.dest)
            before = fingerprint(self.dest / 'snowy')
            timestamps = {p.name: p.stat().st_mtime_ns for p in (self.dest / 'snowy').iterdir()}
            self.prepare()
            self.assertEqual(fingerprint(self.dest / 'snowy'), before)
            self.assertEqual({p.name: p.stat().st_mtime_ns for p in (self.dest / 'snowy').iterdir()},
                             timestamps)
            other = self.root / 'copy'
            prepare_dataset(other, self.dest, manifest=self.manifest, report=lambda _: None)
            self.assert_snowy(other)

    def test_snowy_upgrade_existing_dataset_without_download(self):
        self.add_snowy_sources()
        self.prepare()
        shutil.rmtree(self.dest / 'snowy')  # Simula una instalación anterior.
        with patch('scripts.prepare_dataset.download_archive', side_effect=AssertionError):
            prepare_dataset(self.dest, manifest=self.manifest, report=lambda _: None)
        self.assert_snowy(self.dest)
        changed = self.dest / 'snowy' / 'snowy_tundra__same.jpg'
        changed.write_bytes(b'personal')
        with self.assertRaisesRegex(DatasetError, 'snowy'):
            self.prepare()
        self.assertEqual(changed.read_bytes(), b'personal')

    def test_snowy_interrupted_upgrade_is_retryable(self):
        self.add_snowy_sources()
        self.prepare()
        shutil.rmtree(self.dest / 'snowy')
        with patch('scripts.prepare_dataset.shutil.copy2', side_effect=OSError('interrumpido')):
            with self.assertRaises(OSError):
                self.prepare()
        self.assertFalse((self.dest / 'snowy').exists())
        self.assertFalse(list(self.root.glob('.dataset-*')))
        self.prepare()
        self.assert_snowy(self.dest)

    def test_manifest_matches_original_repository_names(self):
        manifest = json.loads((Path(__file__).resolve().parents[1] /
                               'scripts/dataset_manifest.json').read_text())
        self.assertEqual(len(manifest['classes']), 41)
        self.assertEqual(sum(c['files'] for c in manifest['classes'].values()), 22169)
        self.assertEqual(manifest['classes']['1']['name'], 'Plains')
        snowy = [c for c in manifest['classes'].values() if c['name'].startswith('snowy_')]
        self.assertEqual(len(snowy), 6)
        self.assertEqual(sum(c['files'] for c in snowy), 2262)


if __name__ == '__main__':
    unittest.main()
