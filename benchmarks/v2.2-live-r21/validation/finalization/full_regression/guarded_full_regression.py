import importlib.metadata
import json
import sys
import time
import traceback

from pathlib import Path


started = time.perf_counter()

root = Path(sys.argv[1]).resolve()
result_path = Path(sys.argv[2]).resolve()
junit_path = Path(sys.argv[3]).resolve()
collection_path = Path(sys.argv[4]).resolve()
acceptance_path = Path(sys.argv[5]).resolve()

sys.path.insert(0, str(root))

expected = json.loads(
    collection_path.read_text(encoding="utf-8")
)

accepted = json.loads(
    acceptance_path.read_text(encoding="utf-8")
)

counters = {
    "pymc.sample": 0,
    "nutpie.compile_pymc_model": 0,
    "nutpie.sample": 0,
}

collected = []
collection_errors = []
collection_skips = []
deselected = []

reports = []
started_tests = []
finished_tests = []
warnings = []

versions = {}

exit_code = 1

result = {
    "phase": "5.8H.2b",
    "recovery_attempt": "R1",
    "collection_only": False,
    "forbidden_execution_counters": counters,
}


def blocked(name):
    def reject(*args, **kwargs):
        counters[name] += 1

        raise RuntimeError(
            "Forbidden sampling or compilation call: "
            + name
        )

    return reject


try:
    import pymc as pm
    import nutpie
    import pytest

    pm.sample = blocked("pymc.sample")

    nutpie.compile_pymc_model = blocked(
        "nutpie.compile_pymc_model"
    )

    nutpie.sample = blocked("nutpie.sample")

    for package in accepted["package_versions"]:
        versions[package] = (
            importlib.metadata.version(package)
        )

    if versions != accepted["package_versions"]:
        raise RuntimeError(
            "Package versions changed since H.2a"
        )

    if sys.version != accepted["python_version"]:
        raise RuntimeError(
            "Python version changed since H.2a"
        )

    if sys.executable != accepted["python_executable"]:
        raise RuntimeError(
            "Python executable changed since H.2a"
        )

    class ExecutionAudit:

        def pytest_collection_finish(self, session):
            for item in session.items:
                collected.append({
                    "nodeid": item.nodeid,
                    "path": (
                        Path(item.path)
                        .resolve()
                        .relative_to(root)
                        .as_posix()
                    ),
                })

        def pytest_collectreport(self, report):
            if report.failed:
                collection_errors.append({
                    "nodeid": report.nodeid,
                    "longrepr": str(report.longrepr),
                })

            if report.skipped:
                collection_skips.append({
                    "nodeid": report.nodeid,
                    "longrepr": str(report.longrepr),
                })

        def pytest_deselected(self, items):
            deselected.extend(
                item.nodeid for item in items
            )

        @pytest.hookimpl(tryfirst=True)
        def pytest_runtestloop(self, session):
            actual_nodeids = [
                item.nodeid
                for item in session.items
            ]

            if actual_nodeids != expected["ordered_nodeids"]:
                pytest.exit(
                    "Execution collection differs from "
                    "accepted H.2a node IDs",
                    returncode=1,
                )

            if (
                collection_errors
                or collection_skips
                or deselected
                or any(counters.values())
            ):
                pytest.exit(
                    "Pre-execution collection gate failed",
                    returncode=1,
                )

            result["pre_execution_population_verified"] = True

            print()
            print(
                "PRE-EXECUTION POPULATION GATE: PASS",
                flush=True,
            )

            print(
                "Exact accepted node IDs:",
                len(actual_nodeids),
                flush=True,
            )

        def pytest_runtest_logstart(
            self,
            nodeid,
            location,
        ):
            started_tests.append(nodeid)

        def pytest_runtest_logfinish(
            self,
            nodeid,
            location,
        ):
            finished_tests.append(nodeid)

        def pytest_runtest_logreport(self, report):
            entry = {
                "nodeid": report.nodeid,
                "when": report.when,
                "outcome": report.outcome,
                "duration": report.duration,
                "wasxfail": (
                    str(report.wasxfail)
                    if hasattr(report, "wasxfail")
                    else None
                ),
            }

            if not report.passed:
                entry["longrepr"] = str(
                    report.longrepr
                )

            reports.append(entry)

        def pytest_warning_recorded(
            self,
            warning_message,
            when,
            nodeid,
            location,
        ):
            warnings.append({
                "category": (
                    warning_message.category.__name__
                ),
                "message": str(warning_message.message),
                "filename": warning_message.filename,
                "lineno": warning_message.lineno,
                "when": when,
                "nodeid": nodeid,
            })

    args = [
        "tests",
        "-q",
        "-ra",
        "--color=no",
        "-p",
        "no:cacheprovider",
        "--junitxml=" + str(junit_path),
    ]

    result["pytest_arguments"] = args

    print("Sampling guards installed: 3/3")
    print("Environment equivalence: PASS")
    print("Pytest arguments:", args)

    exit_code = int(
        pytest.main(
            args,
            plugins=[ExecutionAudit()],
        )
    )

except BaseException:
    result["runner_exception"] = traceback.format_exc()
    traceback.print_exc()

finally:
    result.update({
        "pytest_exit_code": exit_code,
        "collected": collected,
        "collected_count": len(collected),
        "collection_errors": collection_errors,
        "collection_skips": collection_skips,
        "deselected": deselected,
        "started_tests": started_tests,
        "finished_tests": finished_tests,
        "reports": reports,
        "warnings": warnings,
        "package_versions": versions,
        "python_version": sys.version,
        "python_executable": sys.executable,
        "elapsed_seconds": time.perf_counter() - started,
    })

    result_path.write_bytes(
        (
            json.dumps(
                result,
                indent=2,
                sort_keys=True,
            )
            + "\n"
        ).encode("utf-8")
    )

sys.exit(exit_code)
