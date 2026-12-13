
from copy import deepcopy
from pathlib import Path

import hashlib
import json
import sys
import time

import numpy as np
import pytest
import xarray as xr


ROOT = Path.cwd().resolve()

sys.path.insert(0, str(ROOT / "tests"))

# Reuse the existing accepted synthetic fixtures.
from test_inference_checkpoint import (
    snapshot,
    config,
    manifest,
    posterior,
)

from pantheon.inference.checkpoint import (
    CHECKPOINT_SCHEMA_VERSION,
    CHECKPOINT_ENGINE,
    CheckpointError,
    CheckpointPaths,
    save_checkpoint,
    load_checkpoint,
    validate_posterior,
)


SCHEMA_ATTR = "__pantheon_checkpoint_schema"
ENCODING_ATTR = "__pantheon_text_encoding"
ENCODING_FIELD = "text_statistic_encoding"
MASK_PREFIX = "__pantheon_text_missing_"


def sha(path):

    return hashlib.sha256(path.read_bytes()).hexdigest()


def paths_for(directory):

    return CheckpointPaths(
        trace=directory / "synthetic.nc",
        manifest=directory / "synthetic_manifest.json",
    )


def stats_dataset(tree):

    return tree["sample_stats"].to_dataset()


def replace_stats(tree, stats):

    result = tree.copy(deep=True)

    result["sample_stats"].dataset = stats

    return result


def with_text_statistics(tree, count):

    assert count in (0, 1, 2)

    stats = stats_dataset(tree).copy(deep=True)

    shape = (
        stats.sizes["chain"],
        stats.sizes["draw"],
    )

    assert shape == (2, 3), shape

    stats.attrs["smoke_test_attribute"] = "preserve this"

    if count >= 1:

        values = np.array(
            [
                [None, "", "message"],
                ["", None, "Unicode: \u03b1"],
            ],
            dtype=object,
        )

        stats["message_a"] = (
            ("chain", "draw"),
            values,
        )

        stats["message_a"].attrs["description"] = (
            "First textual statistic"
        )

    if count >= 2:

        # Both messages contain empty strings at each other's
        # missing positions. Swapping their masks would therefore
        # remain structurally plausible without bound metadata.
        values = np.array(
            [
                ["", None, "second"],
                [None, "", "Unicode: \u03b2"],
            ],
            dtype=object,
        )

        stats["message_b"] = (
            ("chain", "draw"),
            values,
        )

        stats["message_b"].attrs["description"] = (
            "Second textual statistic"
        )

    return replace_stats(tree, stats)


def assert_tree_exact(actual, expected):

    assert actual.groups == expected.groups

    arrays = 0
    numeric_values = 0
    text_values = 0

    for group in expected.groups:

        actual_ds = actual[group].to_dataset()
        expected_ds = expected[group].to_dataset()

        xr.testing.assert_identical(
            actual_ds,
            expected_ds,
        )

        assert set(actual_ds.variables) == set(
            expected_ds.variables
        )

        for name in expected_ds.variables:

            a = np.asarray(actual_ds[name].values)
            b = np.asarray(expected_ds[name].values)

            assert a.dtype == b.dtype, (
                group,
                name,
                a.dtype,
                b.dtype,
            )

            assert a.shape == b.shape

            if b.dtype.kind in "biufc":

                assert a.tobytes(order="C") == b.tobytes(
                    order="C"
                ), (group, name)

                numeric_values += b.size

            elif b.dtype.kind == "O":

                assert list(a.flat) == list(b.flat), (
                    group,
                    name,
                )

                for left, right in zip(a.flat, b.flat):

                    assert type(left) is type(right)

                text_values += b.size

            else:

                np.testing.assert_array_equal(a, b)

            arrays += 1

    return {
        "groups": len(expected.groups),
        "arrays": arrays,
        "numeric_values": numeric_values,
        "object_text_values": text_values,
    }


def assert_no_storage_metadata(tree):

    stats = stats_dataset(tree)

    assert SCHEMA_ATTR not in stats.attrs
    assert ENCODING_ATTR not in stats.attrs

    assert not any(
        name.startswith(MASK_PREFIX)
        for name in stats.variables
    )


def write_manifest(path, metadata):

    path.write_text(
        json.dumps(
            metadata,
            indent=2,
            sort_keys=True,
        ) + "\n",
        encoding="utf-8",
    )


def inspect_raw_storage(paths, saved, original, count):

    mapping = saved[ENCODING_FIELD]

    assert isinstance(mapping, dict)
    assert len(mapping) == count

    expected_names = {
        name
        for name in ("message_a", "message_b")
        if name in stats_dataset(original)
    }

    assert set(mapping) == expected_names

    with xr.open_datatree(
        paths.trace,
        engine=CHECKPOINT_ENGINE,
    ) as raw:

        raw.load()

        stats = stats_dataset(raw)

        marker = stats.attrs[SCHEMA_ATTR]

        assert not isinstance(marker, (bool, np.bool_))
        assert isinstance(marker, (int, np.integer))
        assert int(marker) == 3

        embedded = stats.attrs[ENCODING_ATTR]

        assert isinstance(embedded, str)
        assert json.loads(embedded) == mapping

        masks = {
            name
            for name in stats.variables
            if name.startswith(MASK_PREFIX)
        }

        assert masks == set(mapping.values())

        for name, mask_name in mapping.items():

            source = stats_dataset(original)[name].values

            expected_missing = np.array(
                [
                    value is None
                    for value in source.flat
                ],
                dtype=bool,
            ).reshape(source.shape)

            expected_payload = np.array(
                [
                    "" if value is None else value
                    for value in source.flat
                ],
                dtype=str,
            ).reshape(source.shape)

            mask = stats[mask_name]

            assert mask.dtype == np.dtype(bool)
            assert mask.dims == stats[name].dims

            np.testing.assert_array_equal(
                mask.values,
                expected_missing,
            )

            np.testing.assert_array_equal(
                stats[name].values,
                expected_payload,
            )

        assert stats.attrs["smoke_test_attribute"] == (
            "preserve this"
        )

        print(
            "Raw embedded schema:",
            marker,
            type(marker).__name__,
        )

        print("Raw embedded mapping:", repr(embedded))
        print("Raw missing masks:", sorted(masks))

    return mapping


def test_schema3_runtime_smoke(
    posterior,
    manifest,
    tmp_path,
    monkeypatch,
):

    import pymc as pm
    import nutpie

    started = time.perf_counter()

    forbidden_calls = {
        "pymc_sample": 0,
        "nutpie_compile": 0,
        "nutpie_sample": 0,
    }

    def forbidden(name):

        def fail(*args, **kwargs):

            forbidden_calls[name] += 1

            raise AssertionError(
                f"Forbidden execution: {name}"
            )

        return fail

    monkeypatch.setattr(
        pm,
        "sample",
        forbidden("pymc_sample"),
    )

    monkeypatch.setattr(
        nutpie,
        "compile_pymc_model",
        forbidden("nutpie_compile"),
    )

    monkeypatch.setattr(
        nutpie,
        "sample",
        forbidden("nutpie_sample"),
    )

    assert CHECKPOINT_SCHEMA_VERSION == 3

    # Preserve the accepted fixture contract. The only
    # explicit fixture adjustment is the current schema.
    expected_manifest = deepcopy(manifest)
    expected_manifest["schema_version"] = 3

    assert ENCODING_FIELD not in expected_manifest

    completed = []
    comparisons = {}
    negative_checks = []
    saved_cases = {}

    print()
    print("Current write schema:", CHECKPOINT_SCHEMA_VERSION)
    print("Checkpoint engine:", CHECKPOINT_ENGINE)

    for count, gate, label in (
        (0, "R1", "numeric_only"),
        (1, "R2", "single_text"),
        (2, "R3", "multiple_text"),
    ):

        print()
        print("-" * 70)
        print(gate, label)
        print("-" * 70)

        source = with_text_statistics(
            posterior,
            count,
        )

        source_before = source.copy(deep=True)

        caller_manifest = deepcopy(expected_manifest)
        manifest_before = deepcopy(caller_manifest)

        paths = paths_for(tmp_path / label)

        validate_posterior(
            source,
            manifest=caller_manifest,
        )

        saved = save_checkpoint(
            source,
            paths,
            manifest=caller_manifest,
        )

        assert saved["schema_version"] == 3
        assert caller_manifest == manifest_before

        assert_tree_exact(
            source,
            source_before,
        )

        assert_no_storage_metadata(source)

        trace_metadata = saved["posterior_file"]

        assert trace_metadata["name"] == paths.trace.name

        assert trace_metadata["bytes"] == (
            paths.trace.stat().st_size
        )

        assert trace_metadata["sha256"] == sha(paths.trace)

        mapping = inspect_raw_storage(
            paths,
            saved,
            source,
            count,
        )

        restored, loaded_manifest = load_checkpoint(
            paths,
            expected_manifest=caller_manifest,
        )

        assert loaded_manifest == saved

        result = assert_tree_exact(
            restored,
            source_before,
        )

        assert_no_storage_metadata(restored)

        assert_tree_exact(
            source,
            source_before,
        )

        assert caller_manifest == manifest_before

        comparisons[label] = result

        saved_cases[label] = (
            paths,
            deepcopy(saved),
            sha(paths.trace),
        )

        completed.append(gate)

        print("Exact roundtrip:", result)
        print("Caller posterior unchanged: PASS")
        print("Caller manifest unchanged: PASS")
        print("Storage metadata removed: PASS")
        print(gate, "PASS")

    completed.extend(["R4", "R5", "R6"])

    print()
    print("R4 caller ownership: PASS")
    print("R5 raw storage metadata: PASS")
    print("R6 restored representation: PASS")

    def reject_manifest(
        label,
        paths,
        revised,
        match,
        allow_legacy=False,
    ):

        original_bytes = paths.manifest.read_bytes()
        original_trace_sha = sha(paths.trace)

        try:

            write_manifest(
                paths.manifest,
                revised,
            )

            with pytest.raises(
                CheckpointError,
                match=match,
            ) as caught:

                load_checkpoint(
                    paths,
                    expected_manifest=expected_manifest,
                    allow_legacy=allow_legacy,
                )

            print(label, "REJECTED:", str(caught.value))

            negative_checks.append({
                "case": label,
                "exception": type(caught.value).__name__,
                "message": str(caught.value),
            })

        finally:

            paths.manifest.write_bytes(original_bytes)

            assert sha(paths.trace) == original_trace_sha

        assert paths.manifest.read_bytes() == original_bytes

        # Confirm that the original valid pair remains readable.
        restored, _ = load_checkpoint(
            paths,
            expected_manifest=expected_manifest,
        )

        assert_no_storage_metadata(restored)

    print()
    print("-" * 70)
    print("R7-R9: schema downgrade protection")
    print("-" * 70)

    # Test both numeric-only and text-bearing checkpoints.
    # The numeric-only case is essential because it has no masks.
    for label in ("numeric_only", "multiple_text"):

        paths, saved, trace_sha = saved_cases[label]

        for version, gate in (
            (2, "R7"),
            (1, "R8"),
            (None, "R9"),
        ):

            revised = deepcopy(saved)

            if version is None:

                revised.pop("schema_version")
                revised.pop(ENCODING_FIELD, None)

            else:

                revised["schema_version"] = version

                if version == 1:

                    revised.pop(ENCODING_FIELD, None)

            reject_manifest(
                f"{gate}:{label}:schema={version}",
                paths,
                revised,
                match="Checkpoint storage schema mismatch",
                allow_legacy=(version is None),
            )

        assert sha(paths.trace) == trace_sha

    completed.extend(["R7", "R8", "R9"])

    print()
    print("-" * 70)
    print("R10: external text-mask reassignment")
    print("-" * 70)

    paths, saved, trace_sha = saved_cases["multiple_text"]

    revised = deepcopy(saved)

    mapping = revised[ENCODING_FIELD]

    assert set(mapping) == {"message_a", "message_b"}

    mapping["message_a"], mapping["message_b"] = (
        mapping["message_b"],
        mapping["message_a"],
    )

    assert mapping != saved[ENCODING_FIELD]

    reject_manifest(
        "R10:swapped_external_masks",
        paths,
        revised,
        match=(
            "Embedded and manifest textual "
            "encoding metadata disagree"
        ),
    )

    assert sha(paths.trace) == trace_sha

    completed.append("R10")

    print()
    print("-" * 70)
    print("R11: reserved caller-owned attributes")
    print("-" * 70)

    for attr, value in (
        (SCHEMA_ATTR, 3),
        (ENCODING_ATTR, "{}"),
    ):

        source = with_text_statistics(posterior, 0)

        stats = stats_dataset(source).copy(deep=True)

        stats.attrs[attr] = value

        source = replace_stats(source, stats)

        source_before = source.copy(deep=True)

        caller_manifest = deepcopy(expected_manifest)
        manifest_before = deepcopy(caller_manifest)

        paths = paths_for(
            tmp_path / ("reserved_" + attr)
        )

        with pytest.raises(
            CheckpointError,
            match="Reserved checkpoint storage attribute",
        ) as caught:

            save_checkpoint(
                source,
                paths,
                manifest=caller_manifest,
            )

        assert not paths.trace.exists()
        assert not paths.manifest.exists()

        if paths.trace.parent.exists():

            assert not list(paths.trace.parent.iterdir())

        assert_tree_exact(source, source_before)
        assert caller_manifest == manifest_before

        negative_checks.append({
            "case": f"R11:{attr}",
            "exception": type(caught.value).__name__,
            "message": str(caught.value),
        })

        print(attr, "REJECTED:", str(caught.value))

    completed.append("R11")

    assert set(completed) == {
        f"R{i}"
        for i in range(1, 12)
    }

    assert len(completed) == 11
    assert len(negative_checks) == 9

    assert all(
        count == 0
        for count in forbidden_calls.values()
    )

    print()
    print("=" * 70)
    print("RUNTIME SMOKE VALIDATION SUMMARY")
    print("=" * 70)

    for gate in sorted(
        completed,
        key=lambda name: int(name[1:]),
    ):

        print(gate, "PASS")

    print("Roundtrip cases:", len(comparisons))
    print("Negative rejection cases:", len(negative_checks))
    print("Forbidden execution counters:", forbidden_calls)

    report = {
        "phase": "5.8G.2b",
        "runtime_smoke_validation": "PASS",
        "schema_version": CHECKPOINT_SCHEMA_VERSION,
        "checkpoint_engine": CHECKPOINT_ENGINE,
        "passed_gates": sorted(
            completed,
            key=lambda name: int(name[1:]),
        ),
        "roundtrip_comparisons": comparisons,
        "negative_checks": negative_checks,
        "forbidden_execution_counters": forbidden_calls,
        "elapsed_seconds": time.perf_counter() - started,
    }

    report_path = (
        Path(__file__).parent
        / "runtime_smoke_report.json"
    )

    report_path.write_text(
        json.dumps(
            report,
            indent=2,
            sort_keys=True,
        ) + "\n",
        encoding="utf-8",
    )

    print("Diagnostic body elapsed seconds:",
          report["elapsed_seconds"])

    print("SCHEMA-3 RUNTIME SMOKE TEST: PASS")
