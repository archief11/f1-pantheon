# Phase 5.8 validation

## Scope and status

The modular inference implementation was validated against the frozen
`v2.2-live-r21` benchmark, using baseline commit:

`6a0977432674b5df560b7451118fff9197c2afd3`

Scientific acceptance, checkpoint engineering and independent durable
evidence verification have passed.

At the documentation implementation stage, the final full-repository
regression and Phase 5.8 closure remain pending. Consult the current
acceptance records for subsequent status updates.

The production notebook remains unchanged. These results establish
acceptance of the modular implementation, not notebook migration.

## Scientific equivalence

All five scientific acceptance gates passed under the frozen acceptance
specification, without post-hoc threshold relaxation.

| Measure | Accepted result |
| --- | ---: |
| Scientific gates | 5/5 |
| Posterior variables | 15 |
| Parameter coordinates | 3,608 |
| Posterior numerical values | 14,432,000 |
| Marginal statistic comparisons | 39,688 |
| Scientific contrasts | 22,192 |
| Contrast statistic comparisons | 244,112 |
| Contrast draw-level comparisons | 88,768,000 |
| Final scientific statistic comparisons | 1,218 |
| Rank draw comparisons | 144,000 |
| Superiority draw comparisons | 1,420,000 |
| Combined hard checks for Gates C, D and E | 208/208 |

The original and modular posterior numerical values were bitwise
identical. Tested marginal, contrast, ranking, superiority and
correlation statistics had zero numerical differences.

The scientific equivalence claim concerns the accepted benchmark
and tested execution environment. It is not a guarantee of universal
bitwise reproducibility across platforms, dependency versions,
random seeds or arbitrary datasets.

The original and modular NetCDF files are not byte-identical.
Scientific payload equality is distinct from file equality,
storage representation and execution metadata.

## Checkpoint engineering

| Measure | Accepted result |
| --- | ---: |
| Runtime smoke gates | 11/11 |
| Snapshot regression cases | 63/63 |
| Checkpoint regression cases | 179/179 |
| Combined permanent inference regressions | 242/242 |
| Production compatibility gates | 11/11 |

The production compatibility exercise checked historical legacy and
schema-2 loading, schema-3 roundtrip preservation, embedded metadata,
legacy permission and detectable schema downgrade rejection.

It did not require additional posterior sampling.

The accepted schema-3 production roundtrip preserved the tested
numerical and textual scientific payload.

## Durable evidence

The accepted evidence is located under:

[benchmarks/v2.2-live-r21/validation](../benchmarks/v2.2-live-r21/validation/README.md)

The Phase 5.8G evidence publication contains 152 repository validation
files, with 151 payloads covered by its validation manifest.

The retention inventory covers 133 historical artifacts:

- 129 retained historical repository artifacts.
- Two externally archived production traces.
- Two excluded generated caches.

The external archive also contains copies of the two corresponding
trace manifests.

The archive is located relative to the repository root at:

`../pantheon-validation-archive/v2.2-live-r21`

It contains four files totalling 233,256,132 bytes.

This adjacent archive is not an independent backup and is not
included in a normal Git clone. Its contents must be retained and
transferred separately.

## Evidence navigation

The following links identify the principal accepted records.

- [Acceptance summary](../benchmarks/v2.2-live-r21/validation/acceptance_summary.json)
- [Durable evidence acceptance](../benchmarks/v2.2-live-r21/validation/durable_evidence_acceptance.json)
- [Validation manifest](../benchmarks/v2.2-live-r21/validation/validation_manifest.json)
- [External artifacts](../benchmarks/v2.2-live-r21/validation/external_artifacts.json)
- [Artifact provenance](../benchmarks/v2.2-live-r21/validation/artifact_provenance.json)
- [Frozen scientific acceptance specification](../benchmarks/v2.2-live-r21/validation/scientific_reference/acceptance_specification.json)
- [Scientific equivalence acceptance](../benchmarks/v2.2-live-r21/validation/scientific_equivalence/scientific_equivalence_acceptance.json)
- [Permanent inference regression acceptance](../benchmarks/v2.2-live-r21/validation/regression_acceptance/regression_acceptance.json)
- [Production compatibility acceptance](../benchmarks/v2.2-live-r21/validation/production_compatibility/production_compatibility_acceptance.json)
- [Independent verification](../benchmarks/v2.2-live-r21/validation/independent_verification/independent_verification_acceptance.json)

Historical acceptance records describe their respective execution
stages. Earlier pending fields are retained as historical evidence;
they must be interpreted alongside the subsequent acceptance chain.

Independent durable verification established artifact integrity,
retention completeness, provenance and historical acceptance-chain
consistency. It did not recompute the scientific statistics.

## Regression execution

Run active inference regressions from the repository root:

```console
python -m pytest tests/test_inference_snapshot.py tests/test_inference_checkpoint.py
```

Run the active repository test suite with:

```console
python -m pytest tests
```

The explicit `tests` scope excludes historical test-like Python
files retained as benchmark evidence.

Historical scripts under the validation directory are evidence,
not additional active regression modules. Some historical scripts
perform production sampling and must not be executed casually.

No further production sampling is required for Phase 5.8 closure.
