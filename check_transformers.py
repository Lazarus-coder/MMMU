"""Offline MMMU-Pro smoke test. From the repository root run python check_transformers.py.

Requires the Transformers example dependencies and pandas. All data, images,
inference and preprocessing are local stand-ins. Test files stay in a temp dir.
"""

import contextlib
import io
import json
import runpy
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from transformers import AutoModelForImageTextToText, AutoProcessor, BatchFeature

PRO = Path("mmmu-pro").resolve()
MODEL = SimpleNamespace(device="cpu", generate=lambda **kwargs: torch.tensor([[1, 2]]))


class Processor:
    def apply_chat_template(self, conversation, **kwargs):
        text, *images = conversation[0]["content"]
        if images[0]["image"] == "broken":
            raise ValueError("synthetic preprocessing failure")
        if "Question" in text["text"]:
            assert text["text"].count("[image]") == 2
            assert [x["image"] for x in images] == ["two", "one"]
        else:
            assert [x["image"] for x in images] == ["screen"]
        return BatchFeature({"input_ids": torch.tensor([[1]])})

    def decode(self, ids, **kwargs):
        assert ids.tolist() == [2]
        return "Answer: B"


class Rows(list):
    def __init__(self, variant, size):
        self.info = SimpleNamespace(dataset_name="MMMU_Pro", config_name=variant)
        for i in range(3):
            first = "broken" if i == 1 else "two"
            options = ["<image 1>", "correct"] + ["other"] * (size - 2)
            if variant == "vision":
                images = {"image": "broken" if i == 1 else "screen"}
            else:
                images = {"image_1": "one", "image_2": first, "question": "Question <image 2>"}
            self.append(dict(id=str(i), options=str(options), answer="B", **images))


def check(variant, size, mode):
    rows = Rows(variant, size)
    runner = PRO / "infer/infer_transformers.py"
    args = [str(runner), "--model", "offline", "--dataset_variant", variant, "--mode", mode]
    with (
        patch("datasets.load_dataset", return_value=rows),
        patch.object(AutoProcessor, "from_pretrained", return_value=Processor()),
        patch.object(AutoModelForImageTextToText, "from_pretrained", return_value=MODEL),
        patch.object(sys, "argv", args),
    ):
        runpy.run_path(str(runner), run_name="__main__")
    folder = Path("output/MMMU_Pro")
    path = folder / f"offline_{variant}_{mode}.jsonl"
    output = [json.loads(line) for line in path.read_text().splitlines()]
    assert [r["response"] for r in output] == ["Answer: B", "", "Answer: B"]
    assert output == [
        dict({k: v for k, v in row.items() if not k.startswith("image")}, response=o["response"])
        for row, o in zip(rows, output, strict=True)
    ]

    # Exercise the evaluator's real 1,730-row requirement, with a backup next to the input.
    data = "".join(json.dumps(dict(output[i % 3], id=str(i))) + "\n" for i in range(1730))
    path.write_text(data)
    backup = path.with_suffix(".jsonl.bak")
    backup.write_text(data)
    evaluator = PRO / "evaluate.py"
    with (
        patch.object(sys, "argv", [str(evaluator), "--input-dir", str(folder)]),
        contextlib.redirect_stdout(io.StringIO()) as log,
    ):
        runpy.run_path(str(evaluator), run_name="__main__")
    assert "577 empty responses" in log.getvalue()
    scored = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(scored) == 1730 and all(r["if_right"] for r in scored if r["response"])
    for i, row in enumerate(scored):
        assert row["if_right"] == (row["pred_indexs"] == row["answer"])
        assert row["response"] == output[i % 3]["response"]
    assert backup.read_text() == data
    path.unlink()


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    for variant, size in (
        ("standard (4 options)", 4),
        ("standard (10 options)", 10),
        ("vision", 10),
    ):
        for mode in ("direct", "cot"):
            with (
                tempfile.TemporaryDirectory() as tmp,
                contextlib.chdir(tmp),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                check(variant, size, mode)
            print("passed", variant, mode)
