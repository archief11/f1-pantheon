# Checkpoint storage and compatibility

## Public interface

The checkpoint API is defined in `pantheon.inference.checkpoint`.

| API | Purpose |
| --- | --- |
| `CheckpointPaths` | Trace and manifest paths |
| `CheckpointError` | Checkpoint-specific validation errors |
| `build_checkpoint_paths` | Resolve checkpoint filenames |
| `build_checkpoint_manifest` | Construct expected run metadata |
| `validate_checkpoint_manifest` | Compare stored and requested metadata |
| `validate_posterior` | Validate structural posterior integrity |
| `save_checkpoint` | Publish a new checkpoint pair |
| `load_checkpoint` | Load and validate a complete checkpoint pair |

The checkpoint consists of a NetCDF trace and a JSON manifest.
The NetCDF engine is `h5netcdf`.

Path construction does not create directories or files. Use the
path builder rather than reconstructing filenames manually.

## Storage versions

| Format | Read | Write | Notes |
| --- | --- | --- | --- |
| Unversioned legacy | Explicit opt-in | No | Weaker provenance |
| Schema 1 | Yes | No | Stored representation retained |
| Schema 2 | Yes | No | Textual missing-mask decoding |
| Schema 3 | Yes | Yes | Trace-bound storage metadata |

New saves require a current schema-3 manifest. Loading a compatible
older version does not rewrite or migrate the original files.

For an unversioned legacy checkpoint, explicitly request permission:

```python
posterior, stored_manifest = load_checkpoint(
    paths,
    expected_manifest=expected,
    allow_legacy=True,
)
```

Legacy permission does not disable compatibility checks. In particular,
the requested gradient backend must be PyTensor and the requested
core count must be unspecified because legacy provenance cannot
establish an explicit core count.

Versioned checkpoints do not require legacy permission.

## Manifest compatibility

The expected manifest is built from the supplied snapshot, indexed
observations, state index, statistical configuration and sampling
configuration.

The builder checks that the snapshot year agrees with the configuration
and that the snapshot digest agrees with the supplied model inputs.

The compatibility contract includes model identity, season coverage,
snapshot identity, familiarity settings, sampling metadata, likelihood
row counts and state counts.

Versioned checkpoints additionally check snapshot tags, statistical
configuration, driver transitions, checkpoint engine and sampling
configuration. Progress-bar preference is excluded from the sampling
configuration comparison.

Dependency versions are recorded as provenance. Their exact equality
is not enforced by the compatibility validator.

The manifest is not a complete fingerprint of the model source code
or execution environment.

## Structural posterior validation

`validate_posterior(posterior, manifest=expected)` checks:

- Required posterior and sampler-statistics groups.
- Expected chain and draw counts.
- Unique chain and draw coordinates where present.
- Required posterior variables.
- Scalar and vector state-dimension contracts.
- Floating-point and finite required posterior values.
- Valid divergence-statistic dimensions and values.
- Agreement of posterior and sampler chain/draw coordinates.

Optional sampler statistics are not subject to a blanket finite-value
requirement. Some diagnostics are legitimately undefined when no
divergences occur.

Structural validation does not establish convergence, effective sample
size, scientific equivalence or correctness of every semantic label.
Those properties require separate analysis.

## Schema-3 textual statistics

Textual sampler statistics may contain both genuine empty strings and
missing values. These must remain distinguishable after persistence.

The writer encodes textual missingness using explicit Boolean masks.
The manifest records the variable-to-mask mapping.

Schema 3 also embeds the storage schema and canonical encoding mapping
in the stored `sample_stats` group using reserved attributes:

- `__pantheon_checkpoint_schema`
- `__pantheon_text_encoding`

The loader checks the embedded metadata against the manifest and
rejects inconsistent storage schemas, malformed mappings and detectable
schema downgrades.

Schema-2 and schema-3 decoding restores canonical `None` values in
object-valued textual statistics. Schema-3 storage attributes and
encoding masks are removed from the restored scientific representation.

The caller-owned posterior and input manifest are not modified by saving.

## Integrity and publication

For versioned checkpoints, loading checks the stored trace filename,
byte count and SHA-256 digest before deserializing the trace.

Saving validates the posterior and manifest, writes temporary files
in the destination filesystem, flushes the files and publishes them
using hard links. Existing destination files are not replaced.

The manifest is published last. If ordinary publication fails after
publishing the trace, the writer attempts to remove that trace.

This requires a filesystem supporting hard links. It is not a fully
atomic two-file transaction: interruption between publication steps
can leave an incomplete checkpoint pair. The loader rejects incomplete
pairs.

A missing pair raises `FileNotFoundError`; an incomplete or incompatible
pair raises `CheckpointError`. Other input, filesystem and backend
errors may propagate.

The loader returns the complete in-memory DataTree and stored manifest
with the underlying NetCDF file handles closed.

Checksums and embedded metadata detect integrity and consistency
failures. They do not authenticate the files against a malicious
party capable of rewriting both trace and manifest.

Unversioned legacy checkpoints have weaker guarantees. Historical
formats lacking modern storage markers cannot establish all modern
provenance or detect every possible metadata downgrade.

## Operational policy

- Keep each checkpoint trace and manifest together.
- Do not overwrite accepted benchmark checkpoints.
- Use a new destination for schema migration or another run.
- Preserve original checkpoint manifests and checksums.
- Do not treat successful loading as convergence acceptance.
- Maintain an independent backup of irreplaceable production traces.

See [Validation](validation.md) for the accepted production
compatibility tests.
