
import json
import sys

from pathlib import Path
from unittest.mock import patch
from contextlib import ExitStack

import pytest
import pymc
import nutpie


mode = sys.argv[1]
directory = Path(sys.argv[2])

assert mode in ("collect", "execute")

counters = {
    "pymc_sample": 0,
    "nutpie_compile": 0,
    "nutpie_sample": 0,
}


def forbidden(name):

    def fail(*args, **kwargs):

        counters[name] += 1

        raise AssertionError(
            f"Forbidden sampling or compilation: {name}"
        )

    return fail


class RegressionRecorder:

    def __init__(self):

        self.collected = []
        self.reports = []
        self.deselected = []

    def pytest_collection_finish(self, session):

        self.collected = [
            item.nodeid
            for item in session.items
        ]

    def pytest_deselected(self, items):

        self.deselected.extend(
            item.nodeid
            for item in items
        )

    def pytest_runtest_logreport(self, report):

        self.reports.append({
            "nodeid": report.nodeid,
            "when": report.when,
            "outcome": report.outcome,
            "wasxfail": getattr(report, "wasxfail", None),
        })


recorder = RegressionRecorder()

arguments = [
    "tests/test_inference_snapshot.py",
    "tests/test_inference_checkpoint.py",
    "--rootdir",
    str(Path.cwd()),
    "-p",
    "no:cacheprovider",
]

if mode == "collect":

    arguments += ["--collect-only", "-q"]

else:

    arguments += [
        "-v",
        "--tb=long",
        "-ra",
        "--junitxml",
        str(directory / "inference_regression.xml"),
    ]

exit_code = None

try:

    with ExitStack() as stack:

        stack.enter_context(
            patch.object(
                pymc,
                "sample",
                forbidden("pymc_sample"),
            )
        )

        stack.enter_context(
            patch.object(
                nutpie,
                "compile_pymc_model",
                forbidden("nutpie_compile"),
            )
        )

        stack.enter_context(
            patch.object(
                nutpie,
                "sample",
                forbidden("nutpie_sample"),
            )
        )

        exit_code = int(
            pytest.main(
                arguments,
                plugins=[recorder],
            )
        )

finally:

    result = {
        "mode": mode,
        "exit_code": exit_code,
        "collected": recorder.collected,
        "reports": recorder.reports,
        "deselected": recorder.deselected,
        "forbidden_call_counters": counters,
    }

    (
        directory / f"{mode}_result.json"
    ).write_text(
        json.dumps(
            result,
            indent=2,
            sort_keys=True,
        ) + "\n",
        encoding="utf-8",
    )

sys.exit(exit_code)
