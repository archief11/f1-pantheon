"""Explicit persistence of live Pantheon posterior checkpoints.

Snapshot identity preserves the original notebook convention.
New manifests additionally record statistical and sampling provenance
and a checksum of the serialized posterior.

Saving and loading never initiate sampling.
"""

from copy import deepcopy
from dataclasses import asdict, dataclass, fields
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import tempfile

import numpy as np
import xarray as xr

from pantheon.config import Config
from pantheon.inference.settings import SamplingConfig
from pantheon.inference.snapshot import (
    LiveSnapshot,
    compute_snapshot_hash,
)
from pantheon.model.indexing import IndexedObservations, StateIndex


CHECKPOINT_SCHEMA_VERSION = 3
_SUPPORTED_CHECKPOINT_SCHEMAS = (1, 2, 3)
_TEXT_MASK_PREFIX = "__pantheon_text_missing_"
_TEXT_ENCODING_FIELD = "text_statistic_encoding"
_STORAGE_SCHEMA_ATTR = "__pantheon_checkpoint_schema"
_STORAGE_ENCODING_ATTR = "__pantheon_text_encoding"
CHECKPOINT_ENGINE = "h5netcdf"

SCALAR_POSTERIOR_VARIABLES = (
    "sigma_driver_base",
    "sigma_driver_drift",
    "sigma_car",
    "gamma_tenure",
    "sigma_pace_contrast",
    "sigma_pace_level",
    "sigma_q_contrast",
    "sigma_q_level",
    "tau_hist_quali",
    "tau_hist_race",
)

VECTOR_STATE_COUNTS = {
    "theta_z": "drivers",
    "drift_z": "driver_transitions",
    "alpha_dy": "driver_seasons",
    "car_z": "constructor_seasons",
    "car_csy": "constructor_seasons",
}

REQUIRED_POSTERIOR_VARIABLES = (
    *SCALAR_POSTERIOR_VARIABLES,
    *VECTOR_STATE_COUNTS,
)

LIKELIHOOD_TABLES = {
    "pace_contrast": "pace_contrast",
    "pace_level": "pace_level",
    "q_contrast": "q_contrast",
    "q1_level": "q1_level",
    "historical_qualifying": "hist_quali",
    "historical_race": "hist_race",
}


class CheckpointError(RuntimeError):
    """Invalid, incompatible or incomplete posterior checkpoint."""


@dataclass(frozen=True)
class CheckpointPaths:
    """Paths belonging to one checkpoint pair."""

    trace: Path
    manifest: Path

    def __post_init__(self) -> None:
        if not isinstance(self.trace, Path):
            raise TypeError("trace must be a Path.")

        if not isinstance(self.manifest, Path):
            raise TypeError("manifest must be a Path.")

        if self.trace.suffix != ".nc":
            raise ValueError("trace must have a .nc suffix.")

        if self.manifest.suffix != ".json":
            raise ValueError("manifest must have a .json suffix.")

        if self.trace.parent != self.manifest.parent:
            raise ValueError("Checkpoint files must share a directory.")


def _canonical_json(value) -> str:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def _model_name(year: int) -> str:
    return f"joint_driver_car_v2_1_1982_{year}_LIVE"


def _sampling_metadata(config: SamplingConfig) -> dict:
    return {
        "draws": config.draws,
        "tune": config.tune,
        "chains": config.chains,
        "target_accept": config.target_accept,
        "seed": config.random_seed,
        "sampler": config.sampler,
        "backend": config.backend,
    }


def _sampling_identity(config: SamplingConfig) -> dict:
    """Exclude progress display from the sampling-run identity."""

    return {
        **_sampling_metadata(config),
        "gradient_backend": config.gradient_backend,
        "cores": config.cores,
    }


def _run_suffix(config: SamplingConfig) -> str:
    identity = _sampling_identity(config)

    if identity == _sampling_identity(SamplingConfig()):
        return ""

    digest = hashlib.sha256(
        _canonical_json(identity).encode("utf-8")
    ).hexdigest()[:16]

    return f"_run_{digest}"


def build_checkpoint_paths(
    snapshot: LiveSnapshot,
    *,
    config: SamplingConfig,
    directory: Path,
) -> CheckpointPaths:
    """Resolve paths without creating directories or files."""

    if not isinstance(snapshot, LiveSnapshot):
        raise TypeError("snapshot must be a LiveSnapshot.")

    if not isinstance(config, SamplingConfig):
        raise TypeError("config must be a SamplingConfig.")

    if not isinstance(directory, Path):
        raise TypeError("directory must be a Path.")

    stem = (
        f"{_model_name(snapshot.year)}_"
        f"{snapshot.snapshot_tag}"
    )

    run_suffix = _run_suffix(config)

    trace_name = (
        f"{stem}_{config.sampler}_{config.backend}_"
        f"{config.draws}x{config.tune}_{config.chains}chain"
        f"{run_suffix}.nc"
    )

    manifest_name = f"{stem}{run_suffix}_manifest.json"

    return CheckpointPaths(
        trace=directory / trace_name,
        manifest=directory / manifest_name,
    )


def _statistical_configuration(cfg: Config) -> dict:
    """Record configuration fields other than filesystem paths.

    Fail explicitly if a new configuration field cannot be represented
    as JSON rather than silently omitting it.
    """

    result = {}

    for field in fields(cfg):
        value = getattr(cfg, field.name)

        if field.name == "paths" or isinstance(value, Path):
            continue

        result[field.name] = value

    return json.loads(_canonical_json(result))


def _dependency_versions() -> dict:
    names = (
        "numpy",
        "pandas",
        "scipy",
        "pymc",
        "pytensor",
        "nutpie",
        "jax",
        "jaxlib",
        "arviz",
        "xarray",
        "h5netcdf",
        "h5py",
    )

    versions = {}

    for name in names:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None

    return versions


def build_checkpoint_manifest(
    snapshot: LiveSnapshot,
    observations: IndexedObservations,
    index: StateIndex,
    *,
    cfg: Config,
    config: SamplingConfig,
) -> dict:
    """Construct a new manifest with legacy-compatible core fields."""

    if not isinstance(snapshot, LiveSnapshot):
        raise TypeError("snapshot must be a LiveSnapshot.")

    if not isinstance(observations, IndexedObservations):
        raise TypeError("observations must be IndexedObservations.")

    if not isinstance(index, StateIndex):
        raise TypeError("index must be a StateIndex.")

    if not isinstance(cfg, Config):
        raise TypeError("cfg must be a Config.")

    if not isinstance(config, SamplingConfig):
        raise TypeError("config must be a SamplingConfig.")

    if snapshot.year != cfg.ceiling_year:
        raise ValueError("Snapshot and configuration years disagree.")

    if compute_snapshot_hash(observations, index) != snapshot.snapshot_hash:
        raise ValueError("Snapshot does not match the supplied model inputs.")

    year = snapshot.year

    return {
        "schema_version": CHECKPOINT_SCHEMA_VERSION,
        "model": _model_name(year),
        "status": f"live_partial_{year}",
        "historical_start_year": 1982,
        "modern_start_year": 1996,
        "ceiling_year": year,
        f"completed_{year}_races": snapshot.completed_races,
        f"modelled_{year}_race_ids": list(snapshot.race_ids),
        "latest_completed_round": snapshot.latest_round,
        "snapshot_hash": snapshot.snapshot_hash,
        "snapshot_tag": snapshot.snapshot_tag,
        "familiarity_definition": "organisational_memory",
        "familiarity_half_life_missed_gp": 20,
        "sampling": _sampling_metadata(config),
        "sampling_configuration": asdict(config),
        "statistical_configuration": _statistical_configuration(cfg),
        "likelihood_rows": {
            label: len(getattr(observations, name))
            for label, name in LIKELIHOOD_TABLES.items()
        },
        "state_counts": {
            "drivers": index.n_drivers,
            "driver_seasons": index.n_driver_years,
            "constructor_seasons": index.n_constructor_years,
        },
        "driver_transitions": index.n_driver_transitions,
        "dependency_versions": _dependency_versions(),
        "checkpoint_engine": CHECKPOINT_ENGINE,
    }


def _positive_integer(value, label: str) -> int:
    if type(value) is not int or value <= 0:
        raise CheckpointError(f"{label} must be a positive integer.")

    return value


def _posterior_contract(manifest: dict) -> tuple[int, int, dict]:
    try:
        sampling = manifest["sampling"]
        counts = dict(manifest["state_counts"])

        chains = _positive_integer(sampling["chains"], "chains")
        draws = _positive_integer(sampling["draws"], "draws")

        counts["driver_transitions"] = manifest.get(
            "driver_transitions",
            counts["driver_seasons"] - counts["drivers"],
        )

        for name in VECTOR_STATE_COUNTS.values():
            counts[name] = _positive_integer(counts[name], name)

    except (KeyError, TypeError) as exc:
        raise CheckpointError("Invalid posterior manifest contract.") from exc

    return chains, draws, counts


def validate_posterior(
    posterior: xr.DataTree,
    *,
    manifest: dict,
) -> None:
    """Validate structural integrity, not convergence.

    Required posterior variables must be finite floating-point arrays.
    Optional sampler statistics are not subjected to a blanket finite
    check because some are legitimately undefined without divergences.
    """

    if not isinstance(posterior, xr.DataTree):
        raise TypeError("posterior must be an xarray.DataTree.")

    if not isinstance(manifest, dict):
        raise TypeError("manifest must be a dictionary.")

    chains, draws, counts = _posterior_contract(manifest)

    for group in ("posterior", "sample_stats"):
        if group not in posterior.children:
            raise CheckpointError(f"Missing {group} group.")

        dataset = posterior[group].to_dataset()

        if dataset.sizes.get("chain") != chains:
            raise CheckpointError(f"{group} chain count mismatch.")

        if dataset.sizes.get("draw") != draws:
            raise CheckpointError(f"{group} draw count mismatch.")

        for dim in ("chain", "draw"):
            if dim in dataset.coords:
                values = np.asarray(dataset.coords[dim].values)

                if len(np.unique(values)) != len(values):
                    raise CheckpointError(
                        f"{group} contains duplicate {dim} coordinates."
                    )

    samples = posterior["posterior"].to_dataset()
    stats = posterior["sample_stats"].to_dataset()

    missing = set(REQUIRED_POSTERIOR_VARIABLES) - set(samples.data_vars)

    if missing:
        raise CheckpointError(
            f"Missing posterior variables: {sorted(missing)}"
        )

    for name in REQUIRED_POSTERIOR_VARIABLES:
        variable = samples[name]

        if not {"chain", "draw"}.issubset(variable.dims):
            raise CheckpointError(f"{name} is missing sample dimensions.")

        state_dims = [
            dim for dim in variable.dims
            if dim not in ("chain", "draw")
        ]

        if name in SCALAR_POSTERIOR_VARIABLES:
            if state_dims:
                raise CheckpointError(
                    f"{name} must be scalar per posterior draw."
                )

        else:
            expected = counts[VECTOR_STATE_COUNTS[name]]

            if len(state_dims) != 1:
                raise CheckpointError(
                    f"{name} must have one state dimension."
                )

            if variable.sizes[state_dims[0]] != expected:
                raise CheckpointError(f"{name} state count mismatch.")

        if not np.issubdtype(variable.dtype, np.floating):
            raise CheckpointError(f"{name} must be floating point.")

        if not np.isfinite(variable.values).all():
            raise CheckpointError(f"{name} contains non-finite values.")

    if "diverging" not in stats.data_vars:
        raise CheckpointError("Missing diverging sampler statistic.")

    diverging = stats["diverging"]

    if set(diverging.dims) != {"chain", "draw"}:
        raise CheckpointError("Invalid diverging dimensions.")

    if not np.isin(diverging.values, (0, 1)).all():
        raise CheckpointError("Invalid diverging values.")

    for dim in ("chain", "draw"):
        if dim in samples.coords and dim in stats.coords:
            if not np.array_equal(
                samples.coords[dim].values,
                stats.coords[dim].values,
            ):
                raise CheckpointError(
                    f"Posterior and sampler {dim} coordinates disagree."
                )


def _compare_manifest_value(actual, expected, label: str) -> None:
    if _canonical_json(actual) != _canonical_json(expected):
        raise CheckpointError(f"Manifest mismatch: {label}")


def validate_checkpoint_manifest(
    actual: dict,
    expected: dict,
    *,
    allow_legacy: bool = False,
) -> None:
    """Compare a stored manifest with the requested model and run.

    Legacy compatibility must be explicitly enabled because the old
    format does not encode all modern provenance fields.
    """

    if not isinstance(actual, dict) or not isinstance(expected, dict):
        raise TypeError("Manifests must be dictionaries.")

    if type(allow_legacy) is not bool:
        raise TypeError("allow_legacy must be Boolean.")

    legacy = "schema_version" not in actual

    if legacy and not allow_legacy:
        raise CheckpointError("Legacy checkpoint requires explicit permission.")

    if not legacy:
        version = actual["schema_version"]

        if (
            type(version) is not int
            or version not in _SUPPORTED_CHECKPOINT_SCHEMAS
        ):
            raise CheckpointError("Manifest mismatch: schema_version")

    if "schema_version" in expected:
        version = expected["schema_version"]

        if (
            type(version) is not int
            or version not in _SUPPORTED_CHECKPOINT_SCHEMAS
        ):
            raise CheckpointError(
                "Manifest mismatch: expected schema_version"
            )

    year = expected["ceiling_year"]

    core_fields = (
        "model",
        "status",
        "historical_start_year",
        "modern_start_year",
        "ceiling_year",
        f"completed_{year}_races",
        f"modelled_{year}_race_ids",
        "latest_completed_round",
        "snapshot_hash",
        "familiarity_definition",
        "familiarity_half_life_missed_gp",
        "sampling",
        "likelihood_rows",
        "state_counts",
    )

    required = core_fields

    if not legacy:
        required += (
            "snapshot_tag",
            "statistical_configuration",
            "driver_transitions",
            "checkpoint_engine",
        )

    for name in required:
        if name not in actual or name not in expected:
            raise CheckpointError(f"Missing manifest field: {name}")

        _compare_manifest_value(actual[name], expected[name], name)

    if legacy:
        requested = expected["sampling_configuration"]

        if requested["gradient_backend"] != "pytensor":
            raise CheckpointError(
                "Legacy gradient backend cannot be established."
            )

        if requested["cores"] is not None:
            raise CheckpointError(
                "Legacy explicit core count cannot be established."
            )

    else:
        if "sampling_configuration" not in actual:
            raise CheckpointError("Missing sampling configuration.")

        actual_config = dict(actual["sampling_configuration"])
        expected_config = dict(expected["sampling_configuration"])

        actual_config.pop("progressbar", None)
        expected_config.pop("progressbar", None)

        _compare_manifest_value(
            actual_config,
            expected_config,
            "sampling_configuration",
        )

        if not isinstance(actual.get("dependency_versions"), dict):
            raise CheckpointError("Missing dependency provenance.")


def _encode_text_statistics(
    posterior: xr.DataTree,
) -> tuple[xr.DataTree, dict]:
    """Encode object-valued textual sampler statistics losslessly.

    Missing None and floating-point NaN entries share the canonical
    decoded representation None. Empty strings remain genuine strings.

    Reserved mask names cannot be supplied by the caller. Unsupported
    object contents are rejected rather than silently coerced.
    """

    stats = posterior["sample_stats"].to_dataset()

    for name in stats.variables:
        if isinstance(name, str) and name.startswith(_TEXT_MASK_PREFIX):
            raise CheckpointError(
                f"Reserved textual encoding variable: {name}"
            )

    replacements = {}
    masks = {}
    metadata = {}

    for name, variable in stats.data_vars.items():
        if variable.dtype.kind != "O":
            continue

        if not isinstance(name, str):
            raise CheckpointError(
                "Textual sampler statistic names must be strings."
            )

        values = np.asarray(variable.values)

        missing = np.zeros(values.shape, dtype=bool)
        strings = []

        for position, value in enumerate(values.flat):
            if value is None or (
                isinstance(value, (float, np.floating))
                and np.isnan(value)
            ):
                missing.flat[position] = True
                strings.append("")

            elif isinstance(value, str):
                if "\x00" in value:
                    raise CheckpointError(
                        f"Unsupported NUL in textual statistic: {name}"
                    )

                try:
                    value.encode("utf-8")
                except UnicodeError as exc:
                    raise CheckpointError(
                        f"Invalid Unicode textual statistic: {name}"
                    ) from exc

                strings.append(value)

            else:
                raise CheckpointError(
                    f"Unsupported object content in sampler statistic: "
                    f"{name}"
                )

        text = np.asarray(
            strings,
            dtype=str,
        ).reshape(values.shape)

        mask_name = f"{_TEXT_MASK_PREFIX}{len(metadata)}"

        replacements[name] = xr.Variable(
            variable.dims,
            text,
            attrs=deepcopy(variable.attrs),
        )

        masks[mask_name] = xr.Variable(
            variable.dims,
            missing,
        )

        metadata[name] = mask_name

    if not metadata:
        return posterior, {}

    encoded = posterior.copy(deep=False)

    encoded["sample_stats"].dataset = stats.assign(
        {**replacements, **masks}
    )

    return encoded, metadata


def _decode_text_statistics(
    posterior: xr.DataTree,
    metadata,
) -> xr.DataTree:
    """Validate explicit missing masks and restore textual statistics."""

    if not isinstance(metadata, dict):
        raise CheckpointError("Invalid textual encoding metadata.")

    stats = posterior["sample_stats"].to_dataset()

    reserved = {
        name
        for name in stats.variables
        if isinstance(name, str)
        and name.startswith(_TEXT_MASK_PREFIX)
    }

    declared = set()
    replacements = {}

    for name, mask_name in metadata.items():
        if (
            not isinstance(name, str)
            or not name
            or name.startswith(_TEXT_MASK_PREFIX)
            or not isinstance(mask_name, str)
            or not mask_name.startswith(_TEXT_MASK_PREFIX)
            or mask_name in declared
        ):
            raise CheckpointError(
                "Invalid textual encoding mapping."
            )

        declared.add(mask_name)

        if name not in stats.data_vars:
            raise CheckpointError(
                f"Missing encoded textual statistic: {name}"
            )

        if mask_name not in stats.data_vars:
            raise CheckpointError(
                f"Missing textual encoding mask: {mask_name}"
            )

        variable = stats[name]
        mask = stats[mask_name]

        if (
            variable.dims != mask.dims
            or variable.shape != mask.shape
        ):
            raise CheckpointError(
                f"Invalid textual encoding mask dimensions: {name}"
            )

        if mask.dtype != np.dtype(bool):
            raise CheckpointError(
                f"Invalid textual encoding mask dtype: {name}"
            )

        if variable.dtype.kind not in ("U", "O"):
            raise CheckpointError(
                f"Invalid encoded textual statistic dtype: {name}"
            )

        values = np.asarray(variable.values)
        missing = np.asarray(mask.values)

        if not all(
            isinstance(value, str)
            for value in values.flat
        ):
            raise CheckpointError(
                f"Invalid encoded textual statistic values: {name}"
            )

        if np.any(values[missing] != ""):
            raise CheckpointError(
                f"Invalid missing textual payload: {name}"
            )

        restored = values.astype(object)
        restored[missing] = None

        replacements[name] = xr.Variable(
            variable.dims,
            restored,
            attrs=deepcopy(variable.attrs),
        )

    if declared != reserved:
        raise CheckpointError(
            "Unreferenced or undeclared textual encoding mask."
        )

    if metadata:
        posterior["sample_stats"].dataset = (
            stats.drop_vars(list(declared))
            .assign(replacements)
        )

    return posterior


def _storage_group(posterior: xr.DataTree) -> xr.Dataset:
    """Return the sampler-statistics dataset required by storage formats."""

    if "sample_stats" not in posterior.children:
        raise CheckpointError("Missing sample_stats group.")

    return posterior["sample_stats"].to_dataset()


def _reserved_text_masks(stats: xr.Dataset) -> set:
    """Identify variables reserved for explicit text missing masks."""

    return {
        name
        for name in stats.variables
        if isinstance(name, str)
        and name.startswith(_TEXT_MASK_PREFIX)
    }


def _encode_checkpoint_storage(
    posterior: xr.DataTree,
) -> tuple[xr.DataTree, dict]:
    """Construct schema-3 storage without mutating caller-owned data."""

    stats = _storage_group(posterior)

    for name in (_STORAGE_SCHEMA_ATTR, _STORAGE_ENCODING_ATTR):
        if name in stats.attrs:
            raise CheckpointError(
                f"Reserved checkpoint storage attribute: {name}"
            )

    encoded, metadata = _encode_text_statistics(posterior)

    # The existing text encoder returns the original tree when there
    # are no object-valued textual statistics. Always copy before
    # adding storage attributes, including in the numeric-only case.
    encoded = encoded.copy(deep=False)

    stats = _storage_group(encoded)

    attrs = deepcopy(dict(stats.attrs))
    attrs[_STORAGE_SCHEMA_ATTR] = CHECKPOINT_SCHEMA_VERSION
    attrs[_STORAGE_ENCODING_ATTR] = _canonical_json(metadata)

    encoded["sample_stats"].dataset = stats.assign_attrs(attrs)

    return encoded, metadata


def _validate_storage_schema(
    posterior: xr.DataTree,
    manifest: dict,
) -> None:
    """Reject detectable inconsistencies between trace and manifest."""

    stats = _storage_group(posterior)

    version = manifest.get("schema_version")

    has_schema = _STORAGE_SCHEMA_ATTR in stats.attrs
    has_encoding = _STORAGE_ENCODING_ATTR in stats.attrs

    masks = _reserved_text_masks(stats)

    if version != 3:
        if has_schema or has_encoding:
            raise CheckpointError(
                "Checkpoint storage schema mismatch: "
                "schema-3 attributes in an older checkpoint."
            )

        if version in (None, 1):
            if masks:
                raise CheckpointError(
                    "Checkpoint storage schema mismatch: "
                    "text encoding masks in an older checkpoint."
                )

            if _TEXT_ENCODING_FIELD in manifest:
                raise CheckpointError(
                    "Checkpoint storage schema mismatch: "
                    "text encoding metadata in an older manifest."
                )

        return

    if not has_schema or not has_encoding:
        raise CheckpointError(
            "Missing schema-3 checkpoint storage attributes."
        )

    stored_version = stats.attrs[_STORAGE_SCHEMA_ATTR]

    # NetCDF integer attributes may be returned as NumPy integers.
    if (
        isinstance(stored_version, (bool, np.bool_))
        or not isinstance(stored_version, (int, np.integer))
        or int(stored_version) != 3
    ):
        raise CheckpointError(
            "Invalid embedded checkpoint storage schema."
        )

    stored_encoding = stats.attrs[_STORAGE_ENCODING_ATTR]

    if not isinstance(stored_encoding, str):
        raise CheckpointError(
            "Invalid embedded textual encoding metadata."
        )

    try:
        embedded = json.loads(stored_encoding)

        if not isinstance(embedded, dict):
            raise ValueError("Expected a JSON object.")

        canonical = _canonical_json(embedded)

    except (TypeError, ValueError) as exc:
        raise CheckpointError(
            "Invalid embedded textual encoding metadata."
        ) from exc

    # The writer always produces canonical JSON. This also rejects
    # duplicate JSON keys and noncanonical embedded representations.
    if stored_encoding != canonical:
        raise CheckpointError(
            "Noncanonical embedded textual encoding metadata."
        )

    external = manifest.get(_TEXT_ENCODING_FIELD)

    if not isinstance(external, dict):
        raise CheckpointError(
            "Invalid textual encoding metadata."
        )

    try:
        external_canonical = _canonical_json(external)

    except (TypeError, ValueError) as exc:
        raise CheckpointError(
            "Invalid textual encoding metadata."
        ) from exc

    if canonical != external_canonical:
        raise CheckpointError(
            "Embedded and manifest textual encoding metadata disagree."
        )


def _decode_checkpoint_storage(
    posterior: xr.DataTree,
    manifest: dict,
) -> xr.DataTree:
    """Validate storage and restore the caller-facing representation."""

    _validate_storage_schema(posterior, manifest)

    version = manifest.get("schema_version")

    if version in (2, 3):
        _decode_text_statistics(
            posterior,
            manifest.get(_TEXT_ENCODING_FIELD),
        )

    if version == 3:
        stats = _storage_group(posterior)

        attrs = deepcopy(dict(stats.attrs))

        del attrs[_STORAGE_SCHEMA_ATTR]
        del attrs[_STORAGE_ENCODING_ATTR]

        # assign_attrs merges attributes rather than removing them.
        # Assign a replacement attribute dictionary to a separate
        # dataset instead.
        restored = stats.copy(deep=False)
        restored.attrs = attrs

        posterior["sample_stats"].dataset = restored

    return posterior


def _require_absent(paths: CheckpointPaths) -> None:
    for path in (paths.trace, paths.manifest):
        if os.path.lexists(path):
            raise FileExistsError(f"Checkpoint path already exists: {path}")


def _read_manifest(path: Path) -> dict:
    try:
        with path.open(encoding="utf-8") as handle:
            manifest = json.load(handle)

    except (OSError, ValueError) as exc:
        raise CheckpointError(f"Cannot read manifest: {path}") from exc

    if not isinstance(manifest, dict):
        raise CheckpointError("Manifest must contain a JSON object.")

    return manifest


def save_checkpoint(
    posterior: xr.DataTree,
    paths: CheckpointPaths,
    *,
    manifest: dict,
    sampling_wall_minutes: float | None = None,
) -> dict:
    """Persist a validated posterior without replacing existing files.

    Schema-3 storage binds the schema and textual encoding mapping
    to the checksummed trace. Object-valued textual sampler statistics
    use explicit missing masks. The caller-owned posterior is not modified.

    Temporary files are created in the destination directory. Hard-link
    publication provides no-clobber semantics on supported filesystems.

    The manifest is published last. A crash between publication steps
    may leave an incomplete pair, which the loader rejects.
    """

    if not isinstance(paths, CheckpointPaths):
        raise TypeError("paths must be CheckpointPaths.")

    if not isinstance(manifest, dict):
        raise TypeError("manifest must be a dictionary.")

    version = manifest.get("schema_version")

    if (
        type(version) is not int
        or version != CHECKPOINT_SCHEMA_VERSION
    ):
        raise CheckpointError("Saving requires the current manifest schema.")

    validate_checkpoint_manifest(manifest, manifest)
    validate_posterior(posterior, manifest=manifest)

    if sampling_wall_minutes is not None:
        if (
            type(sampling_wall_minutes) not in (int, float)
            or not math.isfinite(sampling_wall_minutes)
            or sampling_wall_minutes < 0
        ):
            raise ValueError("Invalid sampling wall time.")

    _require_absent(paths)

    if _TEXT_ENCODING_FIELD in manifest:
        raise CheckpointError(
            "Textual encoding metadata is reserved for checkpoint saving."
        )

    encoded, text_metadata = _encode_checkpoint_storage(posterior)

    saved = deepcopy(manifest)
    saved[_TEXT_ENCODING_FIELD] = text_metadata

    if sampling_wall_minutes is not None:
        saved["sampling_wall_minutes"] = float(sampling_wall_minutes)

    paths.trace.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(
        prefix=".pantheon-checkpoint-",
        dir=paths.trace.parent,
    ) as directory:
        temporary = Path(directory)
        trace = temporary / "posterior.nc"
        manifest_path = temporary / "manifest.json"

        encoded.to_netcdf(
            trace,
            engine=CHECKPOINT_ENGINE,
            mode="w",
        )

        with trace.open("rb+") as handle:
            os.fsync(handle.fileno())

        saved["posterior_file"] = {
            "name": paths.trace.name,
            "bytes": trace.stat().st_size,
            "sha256": _sha256(trace),
        }

        with manifest_path.open(
            "x", encoding="utf-8", newline="\n"
        ) as handle:
            json.dump(
                saved,
                handle,
                indent=2,
                ensure_ascii=False,
                allow_nan=False,
            )
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())

        _require_absent(paths)

        trace_published = False

        try:
            os.link(trace, paths.trace)
            trace_published = True

            os.link(manifest_path, paths.manifest)

        except BaseException:
            if trace_published:
                paths.trace.unlink()

            raise

    return saved


def load_checkpoint(
    paths: CheckpointPaths,
    *,
    expected_manifest: dict,
    allow_legacy: bool = False,
) -> tuple[xr.DataTree, dict]:
    """Load a complete compatible checkpoint into memory.

    File handles are closed before returning. Schema-2 and schema-3
    textual statistics are restored to object arrays with canonical None
    entries. Schema-3 embedded storage metadata is validated and removed.
    Schema-1 checkpoints retain their stored representation.

    Legacy checkpoints require explicit permission and have weaker
    provenance guarantees.
    """

    if not isinstance(paths, CheckpointPaths):
        raise TypeError("paths must be CheckpointPaths.")

    trace_exists = paths.trace.is_file()
    manifest_exists = paths.manifest.is_file()

    if not trace_exists and not manifest_exists:
        raise FileNotFoundError(f"No checkpoint found: {paths.trace}")

    if trace_exists != manifest_exists:
        raise CheckpointError("Incomplete checkpoint pair.")

    manifest = _read_manifest(paths.manifest)

    validate_checkpoint_manifest(
        manifest,
        expected_manifest,
        allow_legacy=allow_legacy,
    )

    legacy = "schema_version" not in manifest

    if not legacy:
        metadata = manifest.get("posterior_file")

        if not isinstance(metadata, dict):
            raise CheckpointError("Missing posterior file metadata.")

        if metadata.get("name") != paths.trace.name:
            raise CheckpointError("Posterior filename mismatch.")

        if metadata.get("bytes") != paths.trace.stat().st_size:
            raise CheckpointError("Posterior file size mismatch.")

        if metadata.get("sha256") != _sha256(paths.trace):
            raise CheckpointError("Posterior checksum mismatch.")

    with xr.open_datatree(
        paths.trace,
        engine=CHECKPOINT_ENGINE,
    ) as posterior:
        posterior.load()

        _decode_checkpoint_storage(posterior, manifest)

        validate_posterior(
            posterior,
            manifest=expected_manifest,
        )

    return posterior, manifest
