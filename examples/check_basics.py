"""Run with python3 -m examples.check_basics from the source directory."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from bbsolver import Machine, run


def command(*args: str, exit_code: int = 0) -> dict:
    """Capture one JSON object and require the expected CLI exit code."""
    process = subprocess.run(
        [sys.executable, "-m", "bbsolver", *args],
        capture_output=True,
        text=True,
        timeout=30,
    )
    if process.returncode != exit_code:
        raise RuntimeError(f"{args} exited {process.returncode}\n{process.stdout}\n{process.stderr}")
    return json.loads(process.stdout)


class Examples(unittest.TestCase):
    def test_literal(self) -> None:
        machine = Machine([[[1, "R", 1], None], [[1, "L", "Z"], None]])
        self.assertEqual(machine.to_text(), "1RB---_1LZ---")
        self.assertEqual(Machine.from_text(machine.to_text(compact=False)), machine)
        result = run(machine, steps=2)
        self.assertEqual((result.status, result.steps, result.ones, result.head), ("HALT", 2, 2, 0))
        observed = command("run", machine.to_text(), "--steps", "2", "--no-fast")
        for key in ("status", "steps", "ones", "head", "nonblank", "state"):
            self.assertEqual(observed[key], result.to_dict()[key])

        self.assertEqual(run(machine, steps=0, tape="1").status, "UNDEFINED")
        self.assertEqual(run(machine, 0, tape="1", undefined="1RZ").status, "STEP_LIMIT")
        self.assertEqual(run(machine, 1, tape="1", undefined="1RZ").halt_kind, "normalized")
        other = run("2RB------_1LZ------", 2, tape="01", head=-1)
        self.assertEqual((other.ones, other.nonblank, other.head), (2, 3, -1))

    def test_drift(self) -> None:
        found = command("frontier", "detect", "1RA---")
        self.assertEqual(found["verdict"], "NH_FRONTIER")
        with TemporaryDirectory() as folder:
            path = Path(folder) / "drift.json"
            path.write_text(json.dumps(found), encoding="ascii")
            checked = command("frontier", "check", "1RA---", "--certificate", str(path))
            self.assertEqual(checked["verdict"], "NH_FRONTIER")
            self.assertEqual(checked["certificate"]["period"], 1)
            altered = command("frontier", "check", "1LA---", "--certificate", str(path), exit_code=1)
            self.assertEqual(altered["verdict"], "REJECTED")

    def test_terminal_read(self) -> None:
        table = "1RB---_1LZ---"
        with TemporaryDirectory() as folder:
            path = str(Path(folder) / "before.json")
            command("paired", "discover", table, "--out", path)
            read = command("paired", "check", table, path)
            self.assertEqual((read["verdict"], read["slot"], read["steps"]), ("EXPLICIT", "B0", "1"))
            self.assertEqual(run(table, 2).steps, int(read["steps"]) + 1)

    def test_growth(self) -> None:
        table = "1LB1RA_0RA1LB"
        with TemporaryDirectory() as folder:
            path = str(Path(folder) / "grow.json")
            command("crossing", "prove", table, "--goal", "grow", "--begin", "6",
                    "--end", "12", "--cut", "1,2", "--out", path)
            proof = command("crossing", "check", table, path, "--goal", "grow", "--iterations", "10")
            self.assertEqual(proof["status"], "NH_CROSSING")
            endpoint = proof["milestone"]
            self.assertEqual((endpoint["time"], endpoint["ones"]), (156, 12))
            literal = run(table, endpoint["time"])
            for key in ("state", "head", "ones"):
                self.assertEqual(endpoint[key], literal.to_dict()[key])


if __name__ == "__main__":
    unittest.main()
