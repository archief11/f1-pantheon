# Modular inference

## Scope

The `pantheon.inference` package separates sampling configuration,
live-snapshot identity, posterior sampling and checkpoint management.

These modules have been independently validated against the
`v2.2-live-r21` production benchmark. The existing production notebook
has not yet been migrated to this interface.

The inference layer does not change the statistical model, likelihoods,
priors, state indexing or deterministic model-input preparation.

## Module responsibilities

| Module | Responsibility |
| --- | --- |
| `settings.py` | Immutable, validated sampling settings |
| `snapshot.py` | Legacy-compatible live model-input identity |
| `sampling.py` | Explicit PyMC/Nutpie posterior sampling |
| `checkpoint.py` | Checkpoint paths, manifests, validation and persistence |

Model construction remains the responsibility of the model layer.
Convergence assessment and scientific interpretation remain separate
from posterior sampling and checkpoint validation.

## Sampling configuration

Import the configuration directly from its defining module:

```python
from pantheon.inference.settings import SamplingConfig

sampling = SamplingConfig(
    draws=1000,
    tune=1000,
    chains=4,
    random_seed=42,
    target_accept=0.92,
    sampler="nutpie",
    backend="jax",
    gradient_backend="pytensor",
    cores=None,
    progressbar=True,
)
```

These are the default settings, not a reproduction prescription for
the frozen production benchmark. Benchmark-specific settings are
recorded in its production checkpoint manifest.

Draws, tuning iterations and chains must be positive integers.
The seed must be an integer between zero and `2**32 - 1`.
The target acceptance probability must be finite and strictly between
zero and one. An explicit core count must be a positive integer.

The supported sampler/backend/gradient combination is Nutpie/JAX/PyTensor.
There is no automatic fallback to a different inference backend.

`SamplingConfig.to_sample_kwargs()` returns fresh keyword dictionaries.
Compiler options are placed in `compile_kwargs`; target acceptance is
placed in `nuts`. Warmup draws are excluded from the returned posterior.

Constructing the configuration does not construct or sample a model.

## Live snapshot identity

```python
from pantheon.inference.snapshot import (
    build_live_snapshot,
    compute_snapshot_hash,
)

snapshot = build_live_snapshot(
    observations,
    index,
    races,
    cfg=cfg,
)
```

The caller supplies prepared `IndexedObservations`, a `StateIndex`,
race metadata as a pandas DataFrame and a live-season `Config`.

`LiveSnapshot` contains:

- `year`
- `race_ids`: sorted, unique modelled race IDs
- `latest_round`
- `snapshot_hash`: a 12-character lowercase hexadecimal digest
- `completed_races`: the number of modelled races
- `snapshot_tag`: the round, race count and digest

Coverage is derived from the four modern likelihood tables rather
than from the scheduled calendar. Their live-season race coverage
must agree and resolve consistently to the supplied race metadata.

The snapshot digest preserves the legacy Stage 32H-B representation
of the six indexed likelihood tables, selected state counts and
familiarity metadata. Table column ordering and row ordering are
normalised for hashing.

The digest is not a complete fingerprint of the statistical model,
sampling settings, source implementation or dependency environment.
Checkpoint compatibility supplies additional checks.

Snapshot construction does not modify the supplied inputs or perform I/O.
Full statistical input validation belongs to the model builder.

## Explicit sampling

The following example assumes that `model` is an already constructed
PyMC model and that `sampling` is a validated `SamplingConfig`.

```python
from pantheon.inference.sampling import sample_posterior

posterior = sample_posterior(
    model,
    config=sampling,
)
```

**Executing this call performs posterior sampling.**

The model is passed explicitly to PyMC. No ambient model context is
required. The model must contain free random variables.

The return value is an `xarray.DataTree`. Backend errors propagate
to the caller. The wrapper does not retry sampling, choose another
backend, manage checkpoint files or assess convergence.

## Checkpoint workflow

Given a prepared snapshot, observations, state index and configuration:

```python
from pathlib import Path

from pantheon.inference.checkpoint import (
    build_checkpoint_manifest,
    build_checkpoint_paths,
    load_checkpoint,
    save_checkpoint,
)

paths = build_checkpoint_paths(
    snapshot,
    config=sampling,
    directory=Path("model_outputs"),
)

expected = build_checkpoint_manifest(
    snapshot,
    observations,
    index,
    cfg=cfg,
    config=sampling,
)
```

To load an existing compatible checkpoint without sampling:

```python
posterior, stored_manifest = load_checkpoint(
    paths,
    expected_manifest=expected,
)
```

To save an already obtained posterior to a new checkpoint pair:

```python
stored_manifest = save_checkpoint(
    posterior,
    paths,
    manifest=expected,
)
```

These are alternative operations. Saving does not overwrite an
existing checkpoint pair. Loading a missing or incompatible checkpoint
does not automatically trigger sampling.

See [Checkpoint storage and compatibility](checkpoints.md) for
storage guarantees and [Validation](validation.md) for the accepted
benchmark results.
