"""Run the published HII-CHI-mistry v6.3 script, unchanged, for one prepared task.

Run as: python -I -X utf8 -u src/hcm_wrapper_v424.py TASK_JSON

HCm asks for its options through input() and draws its Monte Carlo errors from numpy's
legacy global generator. This wrapper answers each prompt from the task file and stops if
HCm asks anything else, seeds that generator, and runs the script with runpy from the
task's working folder. Isolated mode (-I) keeps the working folder and the script folder
off sys.path, so nothing in them is imported. The script and every input file are checked
against their SHA-256 before HCm starts, so the run uses the byte-identical published code.
"""

from __future__ import annotations

import builtins
import hashlib
import json
import os
import runpy
import sys
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class ScriptedAnswers:
    """A stand-in for input() that gives the planned answers in order and checks each prompt."""

    def __init__(self, answers: list[list[str]]):
        self.pending = [(str(expected), str(answer)) for expected, answer in answers]
        self.given: list[tuple[str, str]] = []

    def __call__(self, prompt: str = "") -> str:
        if not self.pending:
            raise RuntimeError(f"HCm asked a question that was not planned: {prompt!r}")
        expected, answer = self.pending.pop(0)
        if expected not in prompt:
            raise RuntimeError(f"HCm asked {prompt!r}; the plan expected a prompt containing {expected!r}")
        print(f"[wrapper] {prompt}{answer}", flush=True)
        self.given.append((prompt, answer))
        return answer


def run_task(task_path: Path) -> None:
    task = json.loads(task_path.read_text(encoding="utf-8"))
    script = Path(task["hcm_script"])
    if sha256(script) != task["hcm_script_sha256"].lower():
        raise RuntimeError(f"{script} does not match the recorded SHA-256.")
    workdir = Path(task["workdir"])
    for relative, digest in sorted(task["workdir_files_sha256"].items()):
        if sha256(workdir / relative) != digest.lower():
            raise RuntimeError(f"{relative} in {workdir} does not match the recorded SHA-256.")
    for name in (task["output_file"], "error_log.txt"):
        if (workdir / name).exists():
            raise RuntimeError(f"{workdir / name} already exists; this task is not fresh.")

    import numpy as np

    np.random.seed(int(task["seed"]))
    answers = ScriptedAnswers(task["answers"])
    builtins.input = answers
    os.chdir(workdir)
    sys.argv = [str(script), task["input_file"], str(int(task["iterations"]))]
    print(f"[wrapper] task {task['task_id']} seed {task['seed']} numpy {np.__version__}", flush=True)
    try:
        runpy.run_path(str(script), run_name="__main__")
    except SystemExit as stop:
        # HCm calls sys.exit() only when it rejects its input file, so this is a failure.
        raise RuntimeError(f"HCm stopped with sys.exit({stop.code!r}); it rejected its input.") from None
    if answers.pending:
        raise RuntimeError(f"HCm finished without asking the planned questions {answers.pending}.")
    print("[wrapper] HCm finished", flush=True)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: python -I -X utf8 -u src/hcm_wrapper_v424.py TASK_JSON")
    run_task(Path(sys.argv[1]))
