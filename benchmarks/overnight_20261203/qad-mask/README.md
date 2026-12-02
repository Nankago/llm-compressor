# QAD teacher-cache token masking on CPU

Tested on source base `a44971474b08ce54095ab4661ebe3ea267226973`. The implementation and tests are in a separate code-only commit. Their Git blob IDs are `6e2f1a3c0c033b4b1fb8f15641ab58a3b609fd97` and `e473e17e29027654789536f406f412a1e4130ebd`.

| CPU check | Result |
| --- | --- |
| Two-layer sequential QAD with four distinct token masks | The backward passes used exactly the training set. Evaluation saw both the training and validation sets. |
| Perturb excluded teacher positions in each training and validation batch | Selected-token MSE stayed at 1 and gradients were identical. The two-target chain retained each original mask after the source masks were mutated. |
| Same perturbation with masking disabled | Full-output MSE matched the analytic value and the gradients changed. |
| Empty masks | Empty batches were removed before splitting. With only one contributing batch the modifier raised a clear error. |
| Complete QAD suite | 67 passed, 6 skipped. Two AWQ cases require pinned accelerator memory and four save/reload cases require CUDA. |

The per-batch reduction averages squared errors over selected tokens and hidden dimensions in FP32. The train and validation loops retain QAD's batch averaging. The prototype and regression are suitable for a standalone review.

## Reproduce

Use an editable installation of this checkout, Python 3.12.3, torch `2.14.0a0+4fdf77b940.nv26.8.63802676`, compressed-tensors `0.20.2a20261103`, transformers `5.24.0` and pytest `7.4.4`. Run from the repository root with a dedicated temporary directory.

```bash
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 PYTHONPATH="$PWD/src"
export TMPDIR="$(mktemp -d)"
python -m pytest -rA tests/llmcompressor/modifiers/qad/test_loss_mask.py
python -m pytest -ra tests/llmcompressor/modifiers/qad
```

The first collection attempt lacked the generated `llmcompressor/version.py`. Using the build-generated module from the identical source SHA fixed collection. During one suite run, a concurrent formatter created its cache file in the checkout and triggered the session teardown file-count assertion after 67 tests passed. A rerun with the checkout reserved for pytest passed. The logs include both failures and both final commands.
