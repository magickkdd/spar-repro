# Upstream Source and Attribution

## SPAR Source Snapshot

- Source: https://github.com/manyuan97/spar
- Snapshot: `spar-main/` is a fixed source snapshot without `.git` metadata; the upstream commit cannot be confirmed from this snapshot. It is included as a fixed snapshot for provenance.
- Snapshot tree SHA256: `76ebca450389bb7b28e3f8d31689da87abb65e9b2412763a7bb98a1347fb7a12` (see `spar-main_snapshot.sha256`).
- Upstream license: Apache-2.0; `LICENSE` and `NOTICE` are preserved in `spar-main/` and at the repository root.

## Models and Data

- Official CPT base: https://huggingface.co/manyuan97/SPAR-9B-CPT; SHA256 `09bc6e6a66617a4a388daca0f9fe354b0a5824d22b6f088d81750e4c74f98493`. The CPT weights are not re-uploaded; only the merged derivative is in the HF Model repo.
- Official CoSFT dataset: https://huggingface.co/datasets/manyuan97/SPAR-CoSFT-Sim. Raw SPAR-CoSFT-Sim data are not re-uploaded; only user-level derived adapters/metrics/evaluation artifacts are included.
- Official RL checkpoint (L0 results only): official SPAR-9B-RL-LIBERO-Fast; L0 metrics are preserved under `eval_outputs/`.
