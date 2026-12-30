# Evidence-Aware Scope and Abstention (EASA)

Muhammad Abdullah Ahmad · 30 December 2026

## [Read the full EASA paper](./EASA-Preprint.md)

**When the manual and sample disagree, which default can you trust?** Across 7,398 matched records from six projects, 38 provisional conflicts survived contextual review. Count each release separately and the sample matches the code more often, 21 to 16. Count each setting once and the manual leads, 7 to 5. A single setting, `pids_limit`, accounts for 11 sample matches.

A second experiment asks when a system should decline to answer. On 1,156 generated questions, checking whether a setting existed in the requested release recovered 105 of the 133 additional correct decisions EASA made over a metadata filter. Direct lookup still led EASA by five decisions.

[Author preprint](./EASA-Preprint.md) · [Conflict register](./EASA-Preprint.md#a-conflict-register-and-validation-protocol) · [Replication details](./EASA-Preprint.md#b-replication-details)

## Findings

| Unit | Matches sample | Matches manual | Matches neither |
|---|---:|---:|---:|
| Release-specific conflicts | 21 | 16 | 1 |
| Distinct settings | 5 | 7 | 1 |

The [pids_limit documentation report](https://github.com/podman-container-tools/container-libs/issues/1494) gives a traceable example. The counts concern initial values. Effective behaviour may depend on platform, overrides and runtime conditions. Of 42 original flags, three depended on cgroup version and one reflected an unset sentinel. The remaining 38 flags are provisional. One volunteer matched the study key on 122 of 165 items, close to chance given the label frequencies (κ = −0.0078). These ratings do not validate the conflict labels.

| Method on 1,156 generated requests | Correct decisions |
|---|---:|
| Metadata filter | 907 |
| Filter with catalogue check | 1,012 |
| EASA | 1,040 |
| Corrected question parser | 1,043 |
| Direct lookup | 1,045 |

The generator and lookup index share an inventory. The lookup parser could not parse any of 20 independently posted titles selected for an input-format check. That check measures coverage only. It does not establish comparative natural-language accuracy.

A second experiment used the same original requests to test neural acceptance of Jelinek–Mercer name candidates. SmolLM2-135M-Instruct accepted 578 candidates and achieved 724 correct decisions overall. SmolLM2-360M-Instruct rejected all candidates and obtained 175 correct refusals. These counts reflect one constrained yes/no format. They do not measure free-form generation.

## Reproduction

The source bundle in this repository is a plain-text collection of Python files and manifests. Save the following as unpack.py beside EASA-source.md, inspect the source and run `python unpack.py` in a new folder. The script writes only new files to that folder and executes none of their contents.

```python
from pathlib import Path
import re
bundle = Path("EASA-source.md").read_text(encoding="utf-8")
for name, body in re.findall(r"^## ([A-Za-z0-9_.-]+)\n\n```\w*\n(.*?)^\x60{3}$", bundle, re.M | re.S):
    if name in {".", ".."}:
        raise ValueError(name)
    with Path(name).open("x", encoding="utf-8", newline="") as f:
        f.write(body)
    print(name)
```

Use Python 3.12 in a fresh virtual environment. The first phase retrieves public software files. No model API or subscription is required. The main reconstruction probes 466 paths including alternative systemd locations. Compare the 337 original digests before relying on the results. PostgreSQL stable branches can move. Preserve any differences.

```sh
python -m pip install -r replay_requirements.txt
python rebuild.py --download
python verify.py
```

Use a second virtual environment in the same directory for analysis.

```sh
python -m pip install -r requirements.txt
python audit.py
python lookup.py
python extension.py
python fetch_trace.py
python register.py
python check.py
python title_test.py
```

The reconstruction uses the historical scoring rules. corrections.py separately applies four source-based revisions to the descriptive audit. The original request set is held fixed. register.py uses explicit source interpretations and checks file digests and line anchors. It does not execute the six upstream projects. Inspect source_checks.csv to assess each interpretation. The historical experiments contain some differences in non-EASA comparison outputs under reconstruction. Dense, hybrid and masking experiments are outside this release.

Optional CPU-based model runs require additional downloads. The model digests are in models.txt. To repeat the separate 90-case scikit-learn pilot, use the scikit scripts below in the same analysis environment. Results from each task are distinct.

```sh
python -m pip install -r neural_requirements.txt
python fetch.py
python gate.py SmolLM2-135M-Instruct SmolLM2-360M-Instruct
python scikit.py --external-only
python modern.py SmolLM2-135M-Instruct SmolLM2-360M-Instruct
```

The release excludes downloaded manuals, model weights, volunteer files and individual human responses. The question index links to the original posts with screening paraphrases. Third-party terms remain applicable. No additional reuse license has been granted. AI tools assisted with implementation, analysis and editorial work.
