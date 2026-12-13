# Phase 5.8 validation evidence

Benchmark: `v2.2-live-r21`.

This directory preserves the accepted scientific and checkpoint
engineering evidence generated during the modular inference refactor.

## Acceptance status

- Scientific gates A-E: PASS.
- Permanent inference regressions: 242/242 PASS.
- Production checkpoint compatibility: 11/11 PASS.
- Checkpoint storage schema: 3.
- Independent durable evidence verification: pending.
- Full repository regression suite: pending.
- Final Phase 5.8 acceptance: pending.

## Evidence retention

The original historical artifacts and manifests are preserved
byte-for-byte under their original evidence category names.

Two production NetCDF traces are retained outside Git in the
sibling archive:

    ../pantheon-validation-archive/v2.2-live-r21/

The archive also contains their corresponding checkpoint manifests.
Archive paths are relative to the repository root.

See `external_artifacts.json` for the archive inventory and SHA-256
fingerprints. Historical manifest payloads absent from this directory
must be resolved using `artifact_provenance.json`.

The sibling archive is persistent local storage, not an independent
backup.

## Integrity and provenance

- `validation_manifest.json`: repository payload fingerprints.
- `artifact_provenance.json`: historical retention decisions and
  manifest payload resolutions.
- `external_artifacts.json`: external checkpoint archive inventory.
- `acceptance_summary.json`: consolidated acceptance status.
- `evidence_inventory/`: original G.5a inventory and audit evidence.

Two retained artifacts were fingerprinted during the G.5a inventory
rather than independently anchored by earlier acceptance records:
`production/sampling_completed.json` and
`checkpoint_implementation/checkpoint_schema3.diff`.

Generated Python caches are excluded. Duplicate historical evidence
is intentionally preserved to maintain the original manifest structure.

Historical Python source copies are evidence, not active package
modules or permanent regression tests.

## Interpretation

The accepted results establish exact reproduction and checkpoint
preservation for the tested production snapshot and environment.
They do not establish equivalence for every possible input or
posterior representation.

SHA-256 fingerprints establish content integrity against the recorded
reference values, not cryptographic authentication against coordinated
modification of the evidence and its manifests.

No additional production sampling was performed during consolidation.
