from .protocol import advance, exact_ten, family
from . import report
import unittest
import json


class Protocol(unittest.TestCase):
    def test_counts(self):
        valid = "0, 1, 2, 3, 4, 5, 6, 7, 8, 999"
        self.assertTrue(exact_ten(valid))
        for bad in (
            valid[3:],
            valid + ", 1",
            "Sure! " + valid,
            valid.replace("999", "1000"),
            valid.replace("999", "-1"),
        ):
            self.assertFalse(exact_ten(bad))

    def test_plateau(self):
        best, count = 1.0, 0
        for v in (0.995, 0.994, 1.1):
            best, count = advance(best, v, count)
        self.assertEqual((best, count), (0.994, 3))
        self.assertEqual(advance(0.994, 0.98, 2), (0.98, 0))

    def test_routing(self):
        self.assertEqual(family("lora"), family("base"))
        self.assertEqual(family("soft"), "standard_salve")
        self.assertEqual(family("base"), "lora_tuned")
        self.assertEqual(
            len(json.loads((report.HERE / "lora_elicitors.json").read_text())), 4
        )
        dag = json.loads((report.HERE / "tasks.json").read_text())
        self.assertEqual(len(dag), 18)
        self.assertEqual(len(dag[-1]["deps"]), 16)
        self.assertTrue(all(x["deps"] == ["teacher"] for x in dag[1:-1]))

    def test_charts(self):
        point = dict(
            nll=2,
            metrics={
                k: dict(
                    mean_tokens=4,
                    mean_words=3,
                    correct_pct=55,
                    answer_only_pct=60,
                    empty_pct=0,
                    truncated_pct=0,
                    concise_10_pct=88,
                    concise_25_pct=95,
                )
                for k in ("math", "transfer")
            },
        )
        rows = [
            dict(
                method="soft",
                seed=42,
                history=[dict(step=100, training=1, selection=2, lr=0.003, grad=0.5)],
                evaluation={"soft": point},
                best={"text": "<sample>"},
            )
        ]
        for live in (True, False):
            page = report.body(rows, live)
            self.assertIn("&lt;sample&gt;", page)
            self.assertIn("curve-selection", page)
            self.assertEqual("curve-grad" in page, live)


class SparseStartup(unittest.TestCase):
    def test_module_and_report_dependencies(self):
        config = json.loads((report.HERE / "launch.template.json").read_text())
        self.assertIn("fork_experiments/__init__.py", config["checkout"]["code_paths"])
        self.assertTrue(config["env"]["RESEARCH_INFRA_DIR"].startswith("/workspace/"))
        for task in json.loads((report.HERE / "tasks.json").read_text()):
            self.assertEqual(task["command"][3:5], ["-m", __package__ + ".worker"])
