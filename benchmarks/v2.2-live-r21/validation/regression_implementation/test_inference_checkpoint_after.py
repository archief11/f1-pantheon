"""Synthetic regression tests for checkpoint management."""

from copy import deepcopy
from dataclasses import replace
import json
import os
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from pantheon.inference.checkpoint import (
    CHECKPOINT_SCHEMA_VERSION,
    CheckpointError,
    CheckpointPaths,
    REQUIRED_POSTERIOR_VARIABLES,
    SCALAR_POSTERIOR_VARIABLES,
    VECTOR_STATE_COUNTS,
    build_checkpoint_manifest,
    build_checkpoint_paths,
    load_checkpoint,
    save_checkpoint,
    validate_checkpoint_manifest,
    validate_posterior,
)
from pantheon.inference.settings import SamplingConfig
from pantheon.inference.snapshot import LiveSnapshot, build_live_snapshot

from test_model_builder_regression import (
    frozen_config,
    frozen_features,
    frozen_index,
    frozen_observations,
    reference_features,
)
from test_inference_snapshot import snapshot_races


@pytest.fixture
def snapshot():
    return LiveSnapshot(
        2026,
        (1169, 1170),
        2,
        "0123456789ab",
    )


@pytest.fixture
def config():
    return SamplingConfig(
        draws=3,
        tune=2,
        chains=2,
        random_seed=123,
        progressbar=False,
    )


@pytest.fixture
def paths(tmp_path, snapshot, config):
    return build_checkpoint_paths(
        snapshot,
        config=config,
        directory=tmp_path / "checkpoints",
    )


@pytest.fixture
def manifest(snapshot, config):
    return {
        "schema_version": CHECKPOINT_SCHEMA_VERSION,
        "model": "joint_driver_car_v2_1_1982_2026_LIVE",
        "status": "live_partial_2026",
        "historical_start_year": 1982,
        "modern_start_year": 1996,
        "ceiling_year": 2026,
        "completed_2026_races": 2,
        "modelled_2026_race_ids": [1169, 1170],
        "latest_completed_round": 2,
        "snapshot_hash": snapshot.snapshot_hash,
        "snapshot_tag": snapshot.snapshot_tag,
        "familiarity_definition": "organisational_memory",
        "familiarity_half_life_missed_gp": 20,
        "sampling": {
            "draws": config.draws,
            "tune": config.tune,
            "chains": config.chains,
            "target_accept": config.target_accept,
            "seed": config.random_seed,
            "sampler": config.sampler,
            "backend": config.backend,
        },
        "sampling_configuration": {
            "draws": config.draws,
            "tune": config.tune,
            "chains": config.chains,
            "random_seed": config.random_seed,
            "target_accept": config.target_accept,
            "sampler": config.sampler,
            "backend": config.backend,
            "gradient_backend": config.gradient_backend,
            "cores": config.cores,
            "progressbar": config.progressbar,
        },
        "statistical_configuration": {
            "student_t_nu": 4,
            "rho_driver": 0.85,
        },
        "likelihood_rows": {
            "pace_contrast": 5,
            "pace_level": 5,
            "q_contrast": 6,
            "q1_level": 4,
            "historical_qualifying": 3,
            "historical_race": 2,
        },
        "state_counts": {
            "drivers": 2,
            "driver_seasons": 5,
            "constructor_seasons": 3,
        },
        "driver_transitions": 3,
        "dependency_versions": {"xarray": xr.__version__},
        "checkpoint_engine": "h5netcdf",
    }


@pytest.fixture
def posterior(manifest):
    rng = np.random.default_rng(42)

    chains = manifest["sampling"]["chains"]
    draws = manifest["sampling"]["draws"]

    counts = {
        **manifest["state_counts"],
        "driver_transitions": manifest["driver_transitions"],
    }

    variables = {}

    for name in SCALAR_POSTERIOR_VARIABLES:
        variables[name] = (
            ("chain", "draw"),
            rng.uniform(0.1, 1.0, size=(chains, draws)),
        )

    for name, count in VECTOR_STATE_COUNTS.items():
        variables[name] = (
            ("chain", "draw", f"{name}_dim_0"),
            rng.normal(size=(chains, draws, counts[count])),
        )

    samples = xr.Dataset(
        variables,
        coords={
            "chain": np.arange(chains),
            "draw": np.arange(draws),
        },
    )

    stats = xr.Dataset(
        {
            "diverging": (
                ("chain", "draw"),
                np.zeros((chains, draws), dtype=bool),
            ),
            "energy": (
                ("chain", "draw"),
                rng.normal(size=(chains, draws)),
            ),
            "divergence_energy_error": (
                ("chain", "draw"),
                np.full((chains, draws), np.nan),
            ),
        },
        coords={
            "chain": np.arange(chains),
            "draw": np.arange(draws),
        },
    )

    return xr.DataTree.from_dict({
        "/posterior": samples,
        "/sample_stats": stats,
        "/constant_data": xr.Dataset(),
        "/observed_data": xr.Dataset({
            "example": ("observation", np.arange(5.0)),
        }),
    })


def replace_group(tree, group, dataset):
    return xr.DataTree.from_dict({
        f"/{name}": (
            dataset if name == group else node.to_dataset()
        )
        for name, node in tree.children.items()
    })


def test_production_checkpoint_names(tmp_path):
    snapshot = LiveSnapshot(
        2026,
        tuple(range(1169, 1190)),
        21,
        "eadad3c999d3",
    )

    paths = build_checkpoint_paths(
        snapshot,
        config=SamplingConfig(),
        directory=tmp_path,
    )

    stem = (
        "joint_driver_car_v2_1_1982_2026_LIVE_"
        "through_r21_21gp_eadad3c999d3"
    )

    assert paths.trace.name == (
        stem + "_nutpie_jax_1000x1000_4chain.nc"
    )

    assert paths.manifest.name == stem + "_manifest.json"


def test_path_construction_has_no_io(paths):
    assert not paths.trace.parent.exists()


@pytest.mark.parametrize(
    "change",
    [
        {"draws": 4},
        {"tune": 3},
        {"chains": 3},
        {"random_seed": 124},
        {"target_accept": 0.95},
        {"cores": 1},
    ],
)
def test_sampling_run_paths_distinct(
    tmp_path, snapshot, config, change
):
    first = build_checkpoint_paths(
        snapshot, config=config, directory=tmp_path
    )

    second = build_checkpoint_paths(
        snapshot,
        config=replace(config, **change),
        directory=tmp_path,
    )

    assert first.trace != second.trace
    assert first.manifest != second.manifest


def test_progress_display_does_not_change_identity(
    tmp_path, snapshot, config
):
    first = build_checkpoint_paths(
        snapshot, config=config, directory=tmp_path
    )

    second = build_checkpoint_paths(
        snapshot,
        config=replace(config, progressbar=True),
        directory=tmp_path,
    )

    assert first == second


def test_frozen_manifest_construction(
    frozen_observations,
    frozen_index,
    frozen_config,
    snapshot_races,
):
    snapshot = build_live_snapshot(
        frozen_observations,
        frozen_index,
        snapshot_races,
        cfg=frozen_config,
    )

    actual = build_checkpoint_manifest(
        snapshot,
        frozen_observations,
        frozen_index,
        cfg=frozen_config,
        config=SamplingConfig(),
    )

    root = Path.cwd()
    reference = (
        root / "benchmarks" / "v2.2-live-r21"
        / (
            "joint_driver_car_v2_1_1982_2026_LIVE_"
            "through_r21_21gp_eadad3c999d3_manifest.json"
        )
    )

    legacy = json.loads(reference.read_text(encoding="utf-8"))

    validate_checkpoint_manifest(
        legacy,
        actual,
        allow_legacy=True,
    )

    assert actual["driver_transitions"] == 985
    assert actual["state_counts"]["drivers"] == 259
    assert actual["state_counts"]["driver_seasons"] == 1244
    assert actual["state_counts"]["constructor_seasons"] == 555

    assert actual["snapshot_hash"] == "eadad3c999d3"
    assert actual["sampling_configuration"]["gradient_backend"] == "pytensor"

    print("Frozen R21 manifest core fields: exact match")


def test_manifest_rejects_incorrect_snapshot(
    frozen_observations,
    frozen_index,
    frozen_config,
    snapshot_races,
):
    snapshot = build_live_snapshot(
        frozen_observations,
        frozen_index,
        snapshot_races,
        cfg=frozen_config,
    )

    revised = replace(snapshot, snapshot_hash="000000000000")

    with pytest.raises(ValueError, match="model inputs"):
        build_checkpoint_manifest(
            revised,
            frozen_observations,
            frozen_index,
            cfg=frozen_config,
            config=SamplingConfig(),
        )


def test_valid_posterior(posterior, manifest):
    assert validate_posterior(
        posterior,
        manifest=manifest,
    ) is None


@pytest.mark.parametrize("name", REQUIRED_POSTERIOR_VARIABLES)
def test_missing_posterior_variable(posterior, manifest, name):
    samples = posterior["posterior"].to_dataset().drop_vars(name)
    revised = replace_group(posterior, "posterior", samples)

    with pytest.raises(CheckpointError, match="Missing posterior"):
        validate_posterior(revised, manifest=manifest)


@pytest.mark.parametrize("name", REQUIRED_POSTERIOR_VARIABLES)
def test_nonfinite_posterior_variable(posterior, manifest, name):
    samples = posterior["posterior"].to_dataset().copy(deep=True)

    samples[name].values.flat[0] = np.nan

    revised = replace_group(posterior, "posterior", samples)

    with pytest.raises(CheckpointError, match="non-finite"):
        validate_posterior(revised, manifest=manifest)


@pytest.mark.parametrize("name", tuple(VECTOR_STATE_COUNTS))
def test_incorrect_vector_size(posterior, manifest, name):
    samples = posterior["posterior"].to_dataset()
    dim = f"{name}_dim_0"

    samples = samples.isel({dim: slice(0, -1)})
    revised = replace_group(posterior, "posterior", samples)

    with pytest.raises(CheckpointError, match="state count"):
        validate_posterior(revised, manifest=manifest)


@pytest.mark.parametrize("group", ["posterior", "sample_stats"])
def test_missing_required_group(posterior, manifest, group):
    revised = xr.DataTree.from_dict({
        f"/{name}": node.to_dataset()
        for name, node in posterior.children.items()
        if name != group
    })

    with pytest.raises(CheckpointError, match="Missing"):
        validate_posterior(revised, manifest=manifest)


@pytest.mark.parametrize("dimension", ["chain", "draw"])
def test_wrong_sample_count(posterior, manifest, dimension):
    samples = posterior["posterior"].to_dataset()
    samples = samples.isel({dimension: slice(0, -1)})

    revised = replace_group(posterior, "posterior", samples)

    with pytest.raises(CheckpointError, match="count mismatch"):
        validate_posterior(revised, manifest=manifest)


def test_missing_divergence_statistic(posterior, manifest):
    stats = posterior["sample_stats"].to_dataset()
    stats = stats.drop_vars("diverging")

    revised = replace_group(posterior, "sample_stats", stats)

    with pytest.raises(CheckpointError, match="diverging"):
        validate_posterior(revised, manifest=manifest)


def test_invalid_divergence_statistic(posterior, manifest):
    stats = posterior["sample_stats"].to_dataset().copy(deep=True)

    stats["diverging"] = (
        ("chain", "draw"),
        np.full((2, 3), 2),
    )

    revised = replace_group(posterior, "sample_stats", stats)

    with pytest.raises(CheckpointError, match="diverging"):
        validate_posterior(revised, manifest=manifest)


def test_divergences_do_not_invalidate_structure(posterior, manifest):
    stats = posterior["sample_stats"].to_dataset().copy(deep=True)
    stats["diverging"].values[0, 0] = True

    revised = replace_group(posterior, "sample_stats", stats)

    validate_posterior(revised, manifest=manifest)


def test_extra_posterior_variable_allowed(posterior, manifest):
    samples = posterior["posterior"].to_dataset()

    samples = samples.assign(
        extra=(("chain", "draw"), np.ones((2, 3)))
    )

    revised = replace_group(posterior, "posterior", samples)

    validate_posterior(revised, manifest=manifest)


def test_sample_coordinate_mismatch(posterior, manifest):
    stats = posterior["sample_stats"].to_dataset()
    stats = stats.assign_coords(chain=[10, 11])

    revised = replace_group(posterior, "sample_stats", stats)

    with pytest.raises(CheckpointError, match="coordinates disagree"):
        validate_posterior(revised, manifest=manifest)


@pytest.mark.parametrize(
    "field,value",
    [
        ("snapshot_hash", "000000000000"),
        ("snapshot_tag", "different"),
        ("ceiling_year", 2027),
        ("completed_2026_races", 3),
        ("latest_completed_round", 3),
        ("modelled_2026_race_ids", [1169, 1171]),
        ("driver_transitions", 4),
        ("schema_version", 999),
        ("checkpoint_engine", "other"),
    ],
)
def test_manifest_incompatibility(manifest, field, value):
    revised = deepcopy(manifest)
    revised[field] = value

    with pytest.raises(CheckpointError, match="mismatch"):
        validate_checkpoint_manifest(revised, manifest)


@pytest.mark.parametrize(
    "field,key,value",
    [
        ("sampling", "seed", 999),
        ("sampling", "draws", 99),
        ("sampling", "target_accept", 0.95),
        ("sampling_configuration", "cores", 1),
        ("sampling_configuration", "gradient_backend", "other"),
        ("statistical_configuration", "rho_driver", 0.9),
        ("likelihood_rows", "pace_contrast", 999),
        ("state_counts", "drivers", 999),
    ],
)
def test_nested_manifest_incompatibility(
    manifest, field, key, value
):
    revised = deepcopy(manifest)
    revised[field][key] = value

    with pytest.raises(CheckpointError, match="mismatch"):
        validate_checkpoint_manifest(revised, manifest)


def test_manifest_progress_display_ignored(manifest):
    revised = deepcopy(manifest)
    revised["sampling_configuration"]["progressbar"] = True

    validate_checkpoint_manifest(revised, manifest)


def test_roundtrip(posterior, paths, manifest):
    before = deepcopy(manifest)

    saved = save_checkpoint(
        posterior,
        paths,
        manifest=manifest,
        sampling_wall_minutes=0.25,
    )

    assert manifest == before
    assert saved["sampling_wall_minutes"] == 0.25
    assert saved["posterior_file"]["bytes"] == paths.trace.stat().st_size
    assert len(saved["posterior_file"]["sha256"]) == 64

    loaded, recovered = load_checkpoint(
        paths,
        expected_manifest=manifest,
    )

    assert recovered == saved

    assert set(loaded.children) == set(posterior.children)

    for name in posterior.children:
        xr.testing.assert_identical(
            loaded[name].to_dataset(),
            posterior[name].to_dataset(),
        )

    assert set(paths.trace.parent.iterdir()) == {
        paths.trace,
        paths.manifest,
    }

    # On Windows this also checks that the loader released file handles.
    paths.trace.unlink()
    paths.manifest.unlink()

    assert not paths.trace.exists()

    # Returned arrays remain accessible after the file is removed.
    xr.testing.assert_identical(
        loaded["posterior"].to_dataset(),
        posterior["posterior"].to_dataset(),
    )

    print("Synthetic NetCDF roundtrip: exact dataset equality")


def test_no_overwrite(posterior, paths, manifest):
    save_checkpoint(posterior, paths, manifest=manifest)

    trace_before = paths.trace.read_bytes()
    manifest_before = paths.manifest.read_bytes()

    with pytest.raises(FileExistsError):
        save_checkpoint(posterior, paths, manifest=manifest)

    assert paths.trace.read_bytes() == trace_before
    assert paths.manifest.read_bytes() == manifest_before


@pytest.mark.parametrize("member", ["trace", "manifest"])
def test_incomplete_checkpoint(paths, manifest, member):
    paths.trace.parent.mkdir(parents=True)
    getattr(paths, member).write_bytes(b"existing")

    with pytest.raises(CheckpointError, match="Incomplete"):
        load_checkpoint(paths, expected_manifest=manifest)


@pytest.mark.parametrize("member", ["trace", "manifest"])
def test_save_refuses_incomplete_pair(
    posterior, paths, manifest, member
):
    paths.trace.parent.mkdir(parents=True)

    existing = getattr(paths, member)
    existing.write_bytes(b"existing")

    with pytest.raises(FileExistsError):
        save_checkpoint(posterior, paths, manifest=manifest)

    assert existing.read_bytes() == b"existing"


def test_missing_checkpoint(paths, manifest):
    with pytest.raises(FileNotFoundError):
        load_checkpoint(paths, expected_manifest=manifest)

    assert not paths.trace.parent.exists()


def test_corrupted_manifest(posterior, paths, manifest):
    save_checkpoint(posterior, paths, manifest=manifest)

    paths.manifest.write_text("{invalid", encoding="utf-8")

    with pytest.raises(CheckpointError, match="Cannot read manifest"):
        load_checkpoint(paths, expected_manifest=manifest)


def test_corrupted_trace_size(posterior, paths, manifest):
    save_checkpoint(posterior, paths, manifest=manifest)

    with paths.trace.open("ab") as handle:
        handle.write(b"corruption")

    with pytest.raises(CheckpointError, match="size mismatch"):
        load_checkpoint(paths, expected_manifest=manifest)


def test_corrupted_trace_checksum(posterior, paths, manifest):
    save_checkpoint(posterior, paths, manifest=manifest)

    with paths.trace.open("rb+") as handle:
        handle.seek(0)
        original = handle.read(1)
        handle.seek(0)
        handle.write(bytes([original[0] ^ 1]))

    with pytest.raises(CheckpointError, match="checksum mismatch"):
        load_checkpoint(paths, expected_manifest=manifest)


def test_incompatible_load(posterior, paths, manifest):
    save_checkpoint(posterior, paths, manifest=manifest)

    expected = deepcopy(manifest)
    expected["sampling"]["seed"] = 999

    with pytest.raises(CheckpointError, match="sampling"):
        load_checkpoint(paths, expected_manifest=expected)


def test_serialization_failure_cleanup(
    posterior, paths, manifest, monkeypatch
):
    def fail(self, *args, **kwargs):
        raise OSError("synthetic serialization failure")

    monkeypatch.setattr(xr.DataTree, "to_netcdf", fail)

    with pytest.raises(OSError, match="synthetic"):
        save_checkpoint(posterior, paths, manifest=manifest)

    assert not paths.trace.exists()
    assert not paths.manifest.exists()
    assert not list(paths.trace.parent.iterdir())


def test_manifest_publication_failure_cleanup(
    posterior, paths, manifest, monkeypatch
):
    original_link = os.link

    def fail_second(source, destination, *args, **kwargs):
        if Path(destination) == paths.manifest:
            raise OSError("synthetic publication failure")

        return original_link(source, destination, *args, **kwargs)

    monkeypatch.setattr(os, "link", fail_second)

    with pytest.raises(OSError, match="synthetic"):
        save_checkpoint(posterior, paths, manifest=manifest)

    assert not paths.trace.exists()
    assert not paths.manifest.exists()
    assert not list(paths.trace.parent.iterdir())


def test_publication_collision_does_not_overwrite(
    posterior, paths, manifest, monkeypatch
):
    original_link = os.link

    def collide(source, destination, *args, **kwargs):
        if Path(destination) == paths.manifest:
            paths.manifest.write_bytes(b"other writer")

        return original_link(source, destination, *args, **kwargs)

    monkeypatch.setattr(os, "link", collide)

    with pytest.raises(FileExistsError):
        save_checkpoint(posterior, paths, manifest=manifest)

    assert not paths.trace.exists()
    assert paths.manifest.read_bytes() == b"other writer"


def test_invalid_posterior_not_written(posterior, paths, manifest):
    samples = posterior["posterior"].to_dataset().drop_vars("theta_z")
    revised = replace_group(posterior, "posterior", samples)

    with pytest.raises(CheckpointError):
        save_checkpoint(revised, paths, manifest=manifest)

    assert not paths.trace.parent.exists()


@pytest.mark.parametrize(
    "value",
    [-1, float("nan"), float("inf"), True, "1.0"],
)
def test_invalid_wall_time(posterior, paths, manifest, value):
    with pytest.raises(ValueError, match="wall time"):
        save_checkpoint(
            posterior,
            paths,
            manifest=manifest,
            sampling_wall_minutes=value,
        )

    assert not paths.trace.parent.exists()


def test_legacy_checkpoint_requires_permission(
    posterior, paths, manifest
):
    paths.trace.parent.mkdir(parents=True)
    posterior.to_netcdf(paths.trace, engine="h5netcdf")

    legacy = deepcopy(manifest)

    for name in (
        "schema_version",
        "snapshot_tag",
        "sampling_configuration",
        "statistical_configuration",
        "driver_transitions",
        "dependency_versions",
        "checkpoint_engine",
        "posterior_file",
        "text_statistic_encoding",
    ):
        legacy.pop(name, None)

    paths.manifest.write_text(
        json.dumps(legacy),
        encoding="utf-8",
    )

    with pytest.raises(CheckpointError, match="explicit permission"):
        load_checkpoint(paths, expected_manifest=manifest)

    loaded, recovered = load_checkpoint(
        paths,
        expected_manifest=manifest,
        allow_legacy=True,
    )

    assert recovered == legacy

    xr.testing.assert_identical(
        loaded["posterior"].to_dataset(),
        posterior["posterior"].to_dataset(),
    )


def test_legacy_permission_does_not_bypass_identity(manifest):
    legacy = deepcopy(manifest)
    legacy.pop("schema_version")
    legacy["snapshot_hash"] = "000000000000"

    with pytest.raises(CheckpointError, match="snapshot_hash"):
        validate_checkpoint_manifest(
            legacy,
            manifest,
            allow_legacy=True,
        )


# -------------------------------------------------------------------
# Schema-3 textual sampler-statistic persistence.
# -------------------------------------------------------------------


def with_text_statistic(posterior, values, name="divergence_message"):
    stats = posterior["sample_stats"].to_dataset()

    stats = stats.assign({
        name: xr.Variable(
            ("chain", "draw"),
            np.asarray(values, dtype=object).reshape(2, 3),
            attrs={"description": "Synthetic textual statistic"},
        )
    })

    return replace_group(posterior, "sample_stats", stats)


def assert_numeric_tree_exact(original, restored):
    assert original.groups == restored.groups

    for group in original.groups:
        left = original[group].to_dataset()
        right = restored[group].to_dataset()

        assert set(left.variables) == set(right.variables)

        for name in left.variables:
            a = left[name]
            b = right[name]

            assert a.dims == b.dims, (group, name)
            assert a.shape == b.shape, (group, name)
            assert a.dtype == b.dtype, (group, name)
            assert a.attrs == b.attrs, (group, name)

            if a.dtype.kind in "biufc":
                assert (
                    a.values.tobytes() == b.values.tobytes()
                ), (group, name)


@pytest.mark.parametrize(
    "values,expected",
    [
        (
            [None] * 6,
            [None] * 6,
        ),
        (
            [float("nan")] * 6,
            [None] * 6,
        ),
        (
            ["message A", None, "", None, "message B", ""],
            ["message A", None, "", None, "message B", ""],
        ),
        (
            ["message A", float("nan"), "", None, "message B", ""],
            ["message A", None, "", None, "message B", ""],
        ),
        (
            ["", "", None, "", None, ""],
            ["", "", None, "", None, ""],
        ),
        (
            ["A", "B", "C", "D", "E", "F"],
            ["A", "B", "C", "D", "E", "F"],
        ),
        (
            ["", "", "", "", "", ""],
            ["", "", "", "", "", ""],
        ),
        (
            ["\u03a3", "\u03bb", None, "\u65e5\u672c", "", "\U0001f3ce"],
            ["\u03a3", "\u03bb", None, "\u65e5\u672c", "", "\U0001f3ce"],
        ),
        (
            ["line 1\nline 2", "  spaces  ", None, "", "\t", "A"],
            ["line 1\nline 2", "  spaces  ", None, "", "\t", "A"],
        ),
    ],
)
def test_schema3_text_roundtrip(
    posterior, paths, manifest, values, expected
):
    revised = with_text_statistic(posterior, values)
    before = revised.copy(deep=True)
    manifest_before = deepcopy(manifest)

    saved = save_checkpoint(
        revised,
        paths,
        manifest=manifest,
    )

    assert saved["schema_version"] == 3
    assert manifest == manifest_before

    mapping = saved["text_statistic_encoding"]

    assert set(mapping) == {"divergence_message"}

    mask_name = mapping["divergence_message"]

    with xr.open_datatree(
        paths.trace,
        engine="h5netcdf",
    ) as raw:

        raw.load()

        stats = raw["sample_stats"].to_dataset()

        assert mask_name in stats.data_vars
        assert stats[mask_name].dtype == np.dtype(bool)

        np.testing.assert_array_equal(
            stats[mask_name].values,
            np.asarray(
                [value is None for value in expected],
                dtype=bool,
            ).reshape(2, 3),
        )

    loaded, recovered = load_checkpoint(
        paths,
        expected_manifest=manifest,
    )

    assert recovered == saved

    restored = loaded["sample_stats"].to_dataset()
    original = revised["sample_stats"].to_dataset()

    assert mask_name not in restored.variables

    actual = restored["divergence_message"]

    assert actual.dtype == np.dtype(object)
    assert actual.dims == ("chain", "draw")
    assert actual.attrs == original["divergence_message"].attrs

    assert actual.values.ravel().tolist() == expected

    assert_numeric_tree_exact(revised, loaded)

    for group in revised.groups:
        xr.testing.assert_identical(
            revised[group].to_dataset(),
            before[group].to_dataset(),
        )

    # assert_identical regards None and NaN as equivalent.
    # Verify the original missing-value representations separately.
    for actual_value, original_value in zip(
        original["divergence_message"].values.flat,
        values,
        strict=True,
    ):
        if original_value is None:
            assert actual_value is None

        elif isinstance(original_value, float) and np.isnan(original_value):
            assert isinstance(actual_value, float)
            assert np.isnan(actual_value)

        else:
            assert actual_value == original_value

    paths.trace.unlink()
    paths.manifest.unlink()

    assert actual.values.ravel().tolist() == expected


def test_schema3_multiple_text_statistics(
    posterior, paths, manifest
):
    revised = with_text_statistic(
        posterior,
        ["A", None, "", "B", None, ""],
    )

    revised = with_text_statistic(
        revised,
        [None, "C", "", None, "D", ""],
        name="other_message",
    )

    saved = save_checkpoint(
        revised,
        paths,
        manifest=manifest,
    )

    mapping = saved["text_statistic_encoding"]

    assert len(mapping) == 2
    assert len(set(mapping.values())) == 2

    loaded, _ = load_checkpoint(
        paths,
        expected_manifest=manifest,
    )

    for group in revised.groups:
        xr.testing.assert_identical(
            revised[group].to_dataset(),
            loaded[group].to_dataset(),
        )

    assert_numeric_tree_exact(revised, loaded)


@pytest.mark.parametrize(
    "value",
    [
        42,
        1.5,
        True,
        b"bytes",
        {"unsupported": 1},
        float("inf"),
        "embedded\x00nul",
        "\ud800",
    ],
)
def test_schema3_unsupported_text_content(
    posterior, paths, manifest, value
):
    revised = with_text_statistic(
        posterior,
        ["A", None, "", "B", None, value],
    )

    with pytest.raises(CheckpointError):
        save_checkpoint(
            revised,
            paths,
            manifest=manifest,
        )

    assert not paths.trace.parent.exists()


def test_schema3_reserved_mask_collision(
    posterior, paths, manifest
):
    stats = posterior["sample_stats"].to_dataset()

    stats = stats.assign({
        "__pantheon_text_missing_0": (
            ("chain", "draw"),
            np.zeros((2, 3), dtype=bool),
        )
    })

    revised = replace_group(
        posterior,
        "sample_stats",
        stats,
    )

    with pytest.raises(
        CheckpointError,
        match="Reserved textual encoding",
    ):
        save_checkpoint(
            revised,
            paths,
            manifest=manifest,
        )

    assert not paths.trace.parent.exists()


def test_schema3_reserved_manifest_metadata(
    posterior, paths, manifest
):
    revised = deepcopy(manifest)
    revised["text_statistic_encoding"] = {}

    with pytest.raises(
        CheckpointError,
        match="reserved",
    ):
        save_checkpoint(
            posterior,
            paths,
            manifest=revised,
        )

    assert not paths.trace.parent.exists()


@pytest.mark.parametrize(
    "metadata",
    [
        None,
        [],
        "invalid",
        {},
        {"divergence_message": "missing_mask"},
        {"divergence_message": "__pantheon_text_missing_999"},
        {"unknown": "__pantheon_text_missing_0"},
        {"divergence_message": 123},
        {
            "divergence_message": "__pantheon_text_missing_0",
            "energy": "__pantheon_text_missing_0",
        },
    ],
)
def test_schema3_malformed_encoding_metadata(
    posterior, paths, manifest, metadata
):
    revised = with_text_statistic(
        posterior,
        ["A", None, "", "B", None, ""],
    )

    saved = save_checkpoint(
        revised,
        paths,
        manifest=manifest,
    )

    saved["text_statistic_encoding"] = metadata

    paths.manifest.write_text(
        json.dumps(saved),
        encoding="utf-8",
    )

    with pytest.raises(CheckpointError):
        load_checkpoint(
            paths,
            expected_manifest=manifest,
        )


def test_schema3_missing_encoding_metadata(
    posterior, paths, manifest
):
    saved = save_checkpoint(
        posterior,
        paths,
        manifest=manifest,
    )

    saved.pop("text_statistic_encoding")

    paths.manifest.write_text(
        json.dumps(saved),
        encoding="utf-8",
    )

    with pytest.raises(
        CheckpointError,
        match="encoding metadata",
    ):
        load_checkpoint(
            paths,
            expected_manifest=manifest,
        )


@pytest.mark.parametrize(
    "corruption",
    [
        "missing_mask",
        "integer_mask",
        "wrong_dimensions",
        "unexpected_mask",
        "invalid_text_dtype",
        "nonempty_missing_payload",
    ],
)
def test_schema3_corrupted_encoded_tree(
    posterior, paths, manifest, corruption
):
    import hashlib

    revised = with_text_statistic(
        posterior,
        ["A", None, "", "B", None, ""],
    )

    saved = save_checkpoint(
        revised,
        paths,
        manifest=manifest,
    )

    mask_name = saved[
        "text_statistic_encoding"
    ]["divergence_message"]

    with xr.open_datatree(
        paths.trace,
        engine="h5netcdf",
    ) as encoded:

        encoded.load()
        tree = encoded.copy(deep=True)

    stats = tree["sample_stats"].to_dataset()

    if corruption == "missing_mask":
        stats = stats.drop_vars(mask_name)

    elif corruption == "integer_mask":
        stats[mask_name] = (
            ("chain", "draw"),
            np.zeros((2, 3), dtype=np.int64),
        )

    elif corruption == "wrong_dimensions":
        stats[mask_name] = (
            ("draw", "chain"),
            np.zeros((3, 2), dtype=bool),
        )

    elif corruption == "unexpected_mask":
        stats["__pantheon_text_missing_extra"] = (
            ("chain", "draw"),
            np.zeros((2, 3), dtype=bool),
        )

    elif corruption == "invalid_text_dtype":
        stats["divergence_message"] = (
            ("chain", "draw"),
            np.ones((2, 3), dtype=np.float64),
        )

    elif corruption == "nonempty_missing_payload":
        stats["divergence_message"] = (
            ("chain", "draw"),
            np.full((2, 3), "not missing"),
        )

    tree["sample_stats"].dataset = stats

    paths.trace.unlink()

    tree.to_netcdf(
        paths.trace,
        engine="h5netcdf",
    )

    # Refresh file metadata deliberately, so the test exercises
    # decoding validation rather than the earlier checksum gate.
    saved["posterior_file"]["bytes"] = paths.trace.stat().st_size

    saved["posterior_file"]["sha256"] = hashlib.sha256(
        paths.trace.read_bytes()
    ).hexdigest()

    paths.manifest.write_text(
        json.dumps(saved),
        encoding="utf-8",
    )

    messages = {
        "missing_mask": "Missing textual encoding mask",
        "integer_mask": "Invalid textual encoding mask dtype",
        "wrong_dimensions": "Invalid textual encoding mask dimensions",
        "unexpected_mask": "Unreferenced or undeclared",
        "invalid_text_dtype": "Invalid encoded textual statistic dtype",
        "nonempty_missing_payload": "Invalid missing textual payload",
    }

    with pytest.raises(CheckpointError, match=messages[corruption]):
        load_checkpoint(
            paths,
            expected_manifest=manifest,
        )


def test_schema1_backward_compatibility(
    posterior, paths, manifest
):
    import hashlib

    paths.trace.parent.mkdir(parents=True)

    # Produce a genuine old-format representation directly,
    # without the schema-2 encoder.
    posterior.to_netcdf(
        paths.trace,
        engine="h5netcdf",
    )

    old = deepcopy(manifest)
    old["schema_version"] = 1

    old["posterior_file"] = {
        "name": paths.trace.name,
        "bytes": paths.trace.stat().st_size,
        "sha256": hashlib.sha256(
            paths.trace.read_bytes()
        ).hexdigest(),
    }

    paths.manifest.write_text(
        json.dumps(old),
        encoding="utf-8",
    )

    loaded, recovered = load_checkpoint(
        paths,
        expected_manifest=manifest,
    )

    assert recovered == old

    for group in posterior.groups:
        xr.testing.assert_identical(
            posterior[group].to_dataset(),
            loaded[group].to_dataset(),
        )

    assert_numeric_tree_exact(posterior, loaded)


@pytest.mark.parametrize("version", [1, 2])
def test_schema1_save_rejected(
    posterior, paths, manifest, version
):
    old = deepcopy(manifest)
    old["schema_version"] = version

    with pytest.raises(
        CheckpointError,
        match="current manifest schema",
    ):
        save_checkpoint(
            posterior,
            paths,
            manifest=old,
        )

    assert not paths.trace.parent.exists()


@pytest.mark.parametrize(
    "version",
    [0, 4, 999, True, False, 2.0, "2", None, 3.0, "3"],
)
def test_schema_version_strictly_validated(
    manifest, version
):
    revised = deepcopy(manifest)
    revised["schema_version"] = version

    with pytest.raises(
        CheckpointError,
        match="schema_version",
    ):
        validate_checkpoint_manifest(
            revised,
            manifest,
        )


def test_schema3_numeric_bitwise_roundtrip(
    posterior, paths, manifest
):
    stats = posterior["sample_stats"].to_dataset()

    stats = stats.assign({
        "signed_zero": (
            ("chain", "draw"),
            np.array([
                [0.0, -0.0, 1.0],
                [-1.0, -0.0, 0.0],
            ]),
        ),
        "float32_stat": (
            ("chain", "draw"),
            np.arange(6, dtype=np.float32).reshape(2, 3),
        ),
        "integer_stat": (
            ("chain", "draw"),
            np.arange(6, dtype=np.int32).reshape(2, 3),
        ),
    })

    revised = replace_group(
        posterior,
        "sample_stats",
        stats,
    )

    revised = with_text_statistic(
        revised,
        ["A", None, "", "B", None, ""],
    )

    save_checkpoint(
        revised,
        paths,
        manifest=manifest,
    )

    loaded, _ = load_checkpoint(
        paths,
        expected_manifest=manifest,
    )

    assert_numeric_tree_exact(revised, loaded)


# Schema-3 storage binding and independent schema-2 fixtures.


def _write_raw_checkpoint(tree, paths, metadata):
    import hashlib

    paths.trace.parent.mkdir(parents=True, exist_ok=True)
    tree.to_netcdf(paths.trace, engine="h5netcdf", mode="w")
    metadata["posterior_file"] = {
        "name": paths.trace.name,
        "bytes": paths.trace.stat().st_size,
        "sha256": hashlib.sha256(paths.trace.read_bytes()).hexdigest(),
    }
    paths.manifest.write_text(json.dumps(metadata), encoding="utf-8")


def _read_raw_checkpoint(paths):
    with xr.open_datatree(paths.trace, engine="h5netcdf") as raw:
        raw.load()
        return raw.copy(deep=True)


def _schema2_fixture(posterior, paths, manifest):
    # Independent historical representation: no current writer or encoder.
    stats = posterior["sample_stats"].to_dataset().copy(deep=True)
    stats["divergence_message"] = xr.Variable(
        ("chain", "draw"), np.array([["A", "", ""], ["B", "", ""]]),
        attrs={"description": "Synthetic textual statistic"},
    )
    stats["__pantheon_text_missing_0"] = (
        ("chain", "draw"), np.array([[False, True, False], [False, True, False]])
    )
    old = deepcopy(manifest)
    old["schema_version"] = 2
    old["text_statistic_encoding"] = {
        "divergence_message": "__pantheon_text_missing_0"
    }
    _write_raw_checkpoint(replace_group(posterior, "sample_stats", stats), paths, old)
    return old


def test_schema2_backward_compatibility(posterior, paths, manifest):
    old = _schema2_fixture(posterior, paths, manifest)
    loaded, recovered = load_checkpoint(paths, expected_manifest=manifest)
    expected = with_text_statistic(posterior, ["A", None, "", "B", None, ""])
    assert recovered == old
    assert loaded["sample_stats"]["divergence_message"].values.ravel().tolist() == [
        "A", None, "", "B", None, ""
    ]
    for group in expected.groups:
        xr.testing.assert_identical(expected[group].to_dataset(), loaded[group].to_dataset())
    assert_numeric_tree_exact(expected, loaded)


@pytest.mark.parametrize("metadata,match", [
    (None, "Invalid textual encoding metadata"),
    ([], "Invalid textual encoding metadata"),
    ("invalid", "Invalid textual encoding metadata"),
    ({}, "Unreferenced or undeclared"),
    ({"divergence_message": "missing_mask"}, "Invalid textual encoding mapping"),
    ({"divergence_message": "__pantheon_text_missing_999"}, "Missing textual encoding mask"),
    ({"unknown": "__pantheon_text_missing_0"}, "Missing encoded textual statistic"),
    ({"divergence_message": 123}, "Invalid textual encoding mapping"),
    ({"divergence_message": "__pantheon_text_missing_0", "energy": "__pantheon_text_missing_0"}, "Invalid textual encoding mapping"),
])
def test_schema2_decoder_metadata_rejection(posterior, paths, manifest, metadata, match):
    old = _schema2_fixture(posterior, paths, manifest)
    old["text_statistic_encoding"] = metadata
    paths.manifest.write_text(json.dumps(old), encoding="utf-8")
    with pytest.raises(CheckpointError, match=match):
        load_checkpoint(paths, expected_manifest=manifest)


@pytest.mark.parametrize("text", [False, True])
def test_schema3_storage_attributes(posterior, paths, manifest, text):
    if text:
        posterior = with_text_statistic(posterior, ["A", None, "", "B", None, ""])
    stats = posterior["sample_stats"].to_dataset().assign_attrs(description="preserve me")
    posterior = replace_group(posterior, "sample_stats", stats)
    before = posterior.copy(deep=True)
    manifest_before = deepcopy(manifest)
    saved = save_checkpoint(posterior, paths, manifest=manifest)
    raw = _read_raw_checkpoint(paths)["sample_stats"].to_dataset()
    assert raw.attrs["__pantheon_checkpoint_schema"] == 3
    mapping = saved["text_statistic_encoding"]
    assert bool(mapping) == text
    assert raw.attrs["__pantheon_text_encoding"] == json.dumps(mapping, sort_keys=True, separators=(",", ":"))
    loaded, recovered = load_checkpoint(paths, expected_manifest=manifest)
    assert recovered == saved
    assert manifest == manifest_before
    for group in before.groups:
        xr.testing.assert_identical(before[group].to_dataset(), posterior[group].to_dataset())
        xr.testing.assert_identical(before[group].to_dataset(), loaded[group].to_dataset())
    assert_numeric_tree_exact(before, loaded)


@pytest.mark.parametrize("version", [None, 1, 2])
@pytest.mark.parametrize("text", [False, True])
def test_schema3_downgrade_rejected(posterior, paths, manifest, version, text):
    if text:
        posterior = with_text_statistic(posterior, ["A", None, "", "B", None, ""])
    saved = save_checkpoint(posterior, paths, manifest=manifest)
    if version is None:
        saved.pop("schema_version")
        saved.pop("posterior_file")
    else:
        saved["schema_version"] = version
    if version != 2:
        saved.pop("text_statistic_encoding")
    paths.manifest.write_text(json.dumps(saved), encoding="utf-8")
    with pytest.raises(CheckpointError, match="storage schema mismatch"):
        load_checkpoint(paths, expected_manifest=manifest, allow_legacy=True)


@pytest.mark.parametrize("version", [None, 1])
def test_schema2_text_downgrade_rejected(posterior, paths, manifest, version):
    old = _schema2_fixture(posterior, paths, manifest)
    old.pop("text_statistic_encoding")
    if version is None:
        old.pop("schema_version")
        old.pop("posterior_file")
    else:
        old["schema_version"] = version
    paths.manifest.write_text(json.dumps(old), encoding="utf-8")
    with pytest.raises(CheckpointError, match="text encoding masks"):
        load_checkpoint(paths, expected_manifest=manifest, allow_legacy=True)


def test_schema3_mask_reassignment_rejected(posterior, paths, manifest):
    posterior = with_text_statistic(posterior, [None, "", "", "", "", ""])
    posterior = with_text_statistic(posterior, ["", None, "", "", "", ""], name="other_message")
    saved = save_checkpoint(posterior, paths, manifest=manifest)
    mapping = saved["text_statistic_encoding"]
    mapping["divergence_message"], mapping["other_message"] = mapping["other_message"], mapping["divergence_message"]
    paths.manifest.write_text(json.dumps(saved), encoding="utf-8")
    with pytest.raises(CheckpointError, match="metadata disagree"):
        load_checkpoint(paths, expected_manifest=manifest)


@pytest.mark.parametrize("attribute", ["__pantheon_checkpoint_schema", "__pantheon_text_encoding"])
def test_schema3_reserved_storage_attribute(posterior, paths, manifest, attribute):
    stats = posterior["sample_stats"].to_dataset().assign_attrs({attribute: "reserved"})
    revised = replace_group(posterior, "sample_stats", stats)
    with pytest.raises(CheckpointError, match="Reserved checkpoint storage attribute"):
        save_checkpoint(revised, paths, manifest=manifest)
    assert not paths.trace.parent.exists()


@pytest.mark.parametrize("attribute,value,match", [
    ("__pantheon_checkpoint_schema", None, "Missing schema-3"),
    ("__pantheon_text_encoding", None, "Missing schema-3"),
    ("__pantheon_checkpoint_schema", 2, "Invalid embedded checkpoint storage schema"),
    ("__pantheon_checkpoint_schema", 3.0, "Invalid embedded checkpoint storage schema"),
    ("__pantheon_checkpoint_schema", "3", "Invalid embedded checkpoint storage schema"),
    ("__pantheon_text_encoding", 123, "Invalid embedded textual encoding metadata"),
    ("__pantheon_text_encoding", "{", "Invalid embedded textual encoding metadata"),
    ("__pantheon_text_encoding", "[]", "Invalid embedded textual encoding metadata"),
    ("__pantheon_text_encoding", "{ }", "Noncanonical embedded textual encoding metadata"),
    ("__pantheon_text_encoding", '{"a":"b","a":"b"}', "Noncanonical embedded textual encoding metadata"),
])
def test_schema3_invalid_embedded_metadata(posterior, paths, manifest, attribute, value, match):
    saved = save_checkpoint(posterior, paths, manifest=manifest)
    tree = _read_raw_checkpoint(paths)
    stats = tree["sample_stats"].to_dataset().copy(deep=True)
    if value is None:
        del stats.attrs[attribute]
    else:
        stats.attrs[attribute] = value
    tree["sample_stats"].dataset = stats
    _write_raw_checkpoint(tree, paths, saved)
    with pytest.raises(CheckpointError, match=match):
        load_checkpoint(paths, expected_manifest=manifest)
