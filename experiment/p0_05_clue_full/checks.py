"""Check result retention and private resources for the school handoff."""
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from . import run as launcher


class LauncherChecks(unittest.TestCase):
    def test_failure_stops_following_models_and_keeps_uncompressed_logs(self):
        with tempfile.TemporaryDirectory(prefix='cc-p005-launcher-') as temporary:
            here = Path(temporary)
            model = here / 'model'
            model.mkdir()
            args = ['--official-model', str(model), '--base-model', str(model), '--shared-model', str(model)]
            with patch.object(launcher, 'HERE', here), \
                 patch.dict(os.environ, {'NLTK_DATA': '/fixture/prepared'}), \
                 patch.object(launcher.subprocess, 'run', return_value=SimpleNamespace(returncode=17)) as execute:
                self.assertEqual(launcher.main(args), 17)
            self.assertEqual(execute.call_count, 1)
            run = here / 'runs/v0'
            summary = json.loads((run / 'summary.json').read_text())
            self.assertFalse(summary['complete'])
            self.assertEqual(summary['stages'][0]['name'], 'metric-check')
            self.assertTrue((run / 'metric-check.log').is_file())
            self.assertFalse(run.with_suffix('.tar.gz').exists())

    @unittest.skipUnless(os.name == 'posix', 'school resource permission regression is POSIX-specific')
    def test_shared_writable_source_is_refused_but_verified_private_copy_loads(self):
        with tempfile.TemporaryDirectory(prefix='cc-p005-permissions-') as temporary:
            here = Path(temporary)
            shutil.copytree(launcher.HERE / 'resources', here / 'resources')
            source = here / 'resources/nltk_data'
            for path in (source, *source.rglob('*')):
                path.chmod(0o777 if path.is_dir() else 0o666)
            run = here / 'run'
            run.mkdir()
            script = ('import os, nltk\n'
                      'nltk.data.path[:] = [os.environ["NLTK_DATA"]]\n'
                      'from scripts.evaluation.lmeh.tasks.clue_core.cmrc import check_resources\n'
                      'print(check_resources())\n')
            def check(path):
                return subprocess.run([sys.executable, '-B', '-c', script], cwd=launcher.ROOT,
                    env={**os.environ, 'PYTHONDONTWRITEBYTECODE': '1', 'NLTK_DATA': str(path)},
                    capture_output=True, text=True)
            failed = check(source)
            self.assertNotEqual(failed.returncode, 0)
            self.assertIn('Refused, writable by other accounts', failed.stderr)
            with patch.object(launcher, 'HERE', here):
                private = launcher.prepare_private_nltk(run)
            for path in (private, *private.rglob('*')):
                self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o700 if path.is_dir() else 0o600)
            self.assertEqual(stat.S_IMODE(source.stat().st_mode), 0o777)
            passed = check(private)
            self.assertEqual(passed.returncode, 0, passed.stderr)
            self.assertIn('resource_sha256', passed.stdout)

    def test_changed_resource_is_rejected_and_error_is_retained_without_archive(self):
        with tempfile.TemporaryDirectory(prefix='cc-p005-resource-digest-') as temporary:
            here = Path(temporary)
            shutil.copytree(launcher.HERE / 'resources', here / 'resources')
            (here / 'resources/nltk_data/tokenizers/punkt_tab/english/abbrev_types.txt').write_text('changed')
            model = here / 'model'
            model.mkdir()
            args = ['--official-model', str(model), '--base-model', str(model), '--shared-model', str(model)]
            with patch.object(launcher, 'HERE', here), patch.dict(os.environ, {'NLTK_DATA': ''}), \
                 patch.object(launcher.subprocess, 'run', side_effect=AssertionError('must fail before subprocesses')):
                with self.assertRaisesRegex(ValueError, 'digest mismatch'):
                    launcher.main(args)
            run = here / 'runs/v0'
            self.assertFalse(json.loads((run / 'summary.json').read_text())['complete'])
            self.assertIn('digest mismatch', json.loads((run / 'summary.json').read_text())['error'])
            self.assertFalse(run.with_suffix('.tar.gz').exists())


if __name__ == '__main__':
    unittest.main(verbosity=2)
