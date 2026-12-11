import json
import tempfile
import unittest
from pathlib import Path

from quality import agreement, compare, score, tasks


class QualityTests(unittest.TestCase):
    def test_archive(self):
        self.assertEqual(
            agreement(),
            dict(pairs=48, identical=48, unique_prompts=8, distinct_completions=1),
        )

    def test_scoring(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "a", Path(tmp) / "b"

            def write(path, rows):
                path.write_text("".join(json.dumps(row) + "\n" for row in rows))

            rows = [dict(label="first", prompt=p, output=" " + v) for p, v in tasks()]
            write(a, rows)
            for row in rows:
                row["label"] = "second"
            rows[0]["output"] += " extra"
            rows[1]["output"] = "000"
            write(b, rows)
            result = compare(a, b)
            self.assertEqual(result["paired"], {"both": 30, "left_only": 2})
            for bad in (rows[:-1], rows[::-1], rows + [rows[0]]):
                write(b, bad)
                with self.assertRaises(ValueError):
                    score(b)
