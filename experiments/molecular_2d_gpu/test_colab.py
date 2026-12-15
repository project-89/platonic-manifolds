"""Offline notebook and session lifecycle checks. No credentials or GPU requests."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from . import colab


class Colab(unittest.TestCase):
    def test_archive(self):
        self.assertEqual(hashlib.sha256(colab.BUNDLE.read_bytes()).hexdigest(),colab.SHA)
        with zipfile.ZipFile(colab.BUNDLE) as z:
            lock = json.loads(z.read("bundle.json"))
            self.assertEqual(set(z.namelist()),set(lock["files"])|{"bundle.json"})
            for name,pin in lock["files"].items():
                self.assertEqual(hashlib.sha256(z.read(name)).hexdigest(),pin)
                if name not in ("inputs.npz","numerics.py"):
                    self.assertEqual(z.read(name),Path(__file__).with_name(name).read_bytes())

    def test_notebook(self):
        book = json.loads(colab.NOTEBOOK.read_text())
        self.assertEqual(book,colab.notebook())
        for cell in book["cells"]:
            if cell["cell_type"]=="code":
                compile("".join(cell["source"]),cell["id"],"exec")
                self.assertEqual(cell["outputs"],[])

    def test_session(self):
        for fail in (False,True):
            calls = []
            def simulate(cmd,**kwargs):
                self.assertGreater(kwargs["timeout"],0)
                calls.append(cmd)
                if cmd[2]=="exec":
                    compile(Path(cmd[6]).read_text(),"remote","exec")
                    if fail:
                        raise TimeoutError("simulated")
                if cmd[2]=="download":
                    Path(cmd[-1]).write_bytes(b"simulated receipt")
            with tempfile.TemporaryDirectory() as root, patch.object(colab.subprocess,"run",simulate):
                out = Path(root)/"outputs"
                if fail:
                    with self.assertRaises(TimeoutError):
                        colab.run_session("7","L4",30,out)
                else:
                    colab.run_session("7","L4",30,out)
                self.assertEqual([c[2] for c in calls].count("download"),0 if fail else 4)
                self.assertEqual(calls[0][2],"new")
                self.assertEqual(calls[-1][2],"stop")
                self.assertEqual(len({c[4] for c in calls}),1)
                self.assertTrue(calls[0][4].startswith("m2d-"))
