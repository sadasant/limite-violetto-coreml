"""Exercise release validation CLIs without weights or a model runtime."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


SCRIPTS = Path(__file__).resolve().parent


class ReleaseValidationTests(unittest.TestCase):
    def test_score_report_requires_a_comparison_for_each_series(self):
        one = {'name': 'prefill', 'chunks': [[1]]}
        empty = {'name': 'decode', 'chunks': []}
        for series, expected in [([], False), ([one, empty], False), ([one], True)]:
            with self.subTest(series=series), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                (root/'inputs.json').write_text(json.dumps(series))
                for name in ('prefill_s0', 'prefill_s0.4'):
                    (root/name).write_bytes(bytes(1280 * 4))  # one matching float32 hidden vector
                report = root/'report.json'
                run = subprocess.run([sys.executable, SCRIPTS/'check_release_pipeline.py',
                                      'compare', root, root, '4', report], capture_output=True, text=True)
                self.assertEqual(run.returncode, 0 if expected else 1, run.stderr)
                self.assertIs(json.loads(report.read_text())['passed'], expected)

    def test_missing_requested_answer_is_not_a_pass(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'scripts').mkdir()
            script = shutil.copy(SCRIPTS/'check_release_answers.py', root/'scripts')
            fixture = root/'evidence/09-generation-reference/greedy-primary.json'
            fixture.parent.mkdir(parents=True)
            fixture.write_text(json.dumps({'cases': [{'case': 'prompt0'}]}))
            run = subprocess.run([sys.executable, script, 'unused-cli', 'unused-model', root/'out',
                                  '--cases', 'prompt2'], capture_output=True, text=True)
            self.assertNotEqual(run.returncode, 0)
            self.assertIn('prompt2', run.stderr)


if __name__ == '__main__':
    unittest.main()
