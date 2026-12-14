# Attention Sinks

When should a causal attention head put weight on BOS? We reproduce the single-layer Softmax and ReLU comparison for Ran-Milo's trigger-conditional averaging task. We also test how sink strength changes with sequence length and training budget, and measure the direct BOS contribution at the trigger. [ACL paper](https://aclanthology.org/2026.acl-short.8/), [author code](https://github.com/YuvMilo/sinks-are-provably-necessary/tree/257d214ee5492f252b147f0bd27bf7c5bcf1a119)

[The notebook](experiment.ipynb) presents the mathematical argument, analytical ReLU construction, experiments, and conclusions in order.

## Method

The target is a prefix average at the trigger and zero elsewhere. We use the paper's token coordinate order and include trigger position 2, which the author script excludes. Both variants use one causal head, matched initialization and training batches, and separate validation and test streams. ReLU uses the paper's position-dependent scaling.

We follow the script's MSE training loss and batch coordinate-error threshold of 0.005. The study uses a 3,000-update early-stopping cap and a separate budget of exactly 1,500 updates. Each variant is retrained at lengths 8, 16, 32, and 64 with seeds 0, 1, and 2. The length-16 reproduction evaluates 1,000 sequences with the trigger fixed at paper position 8. All lengths also use 1,000 random-trigger test sequences.

## Results

- **Adapted reproduction.** At length 16 with the fixed trigger, mean trigger MSE was 1.35e−6 for Softmax, 8.74e−7 for ReLU, and 0.0862 for zero output. On ordinary queries, Softmax assigned BOS mean probability 0.9983. ReLU assigned BOS zero weight.
- **Analytical ReLU.** Appendix F gives the exact task output with zero attention to BOS. The numerical check measured a maximum output error of 1.67e−15 and a maximum weight error of zero.
- **Length and budget.** The Softmax BOS deficit fell from 4.06e−3 to 8.68e−5 from length 8 to 64 under early stopping. At equal budget it stayed between 3.78e−5 and 6.13e−5. All 24 early runs met the stopping criterion. All 24 fixed runs completed, and three ReLU final batches were above the threshold after crossing it earlier.
- **Learned BOS contribution.** At length 16 with the fixed trigger, the ReLU BOS term averaged 4.94% of the target norm under both budgets. The decomposition measures the contribution with the learned weights. Removing BOS could also change the other terms.

[Attention heatmaps](results/figures/attention.png) · [Learning curves](results/figures/learning.png) · [Length, budget, and BOS](results/figures/length_and_bos.png)

[Early results](results/early/evaluation.csv) · [Fixed-budget results](results/fixed_1500/evaluation.csv) · [Verification record](results/verification.json)

The experiment covers a synthetic task, one attention head, and three seeds. The length comparison measures separate retraining. Sampled maximum error cannot certify the theorem's worst-case loss bound.

## Reproduce

Use Python with PyTorch and Matplotlib, then open the notebook and choose **Run All**. The notebook runs all 48 models on CPU, checks the construction, and writes the CSVs and figures. Notebook execution needs no external source files or downloads.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt jupyterlab
python -m jupyterlab experiment.ipynb
```

Tested with Python 3.14.10, PyTorch 2.15.0, Matplotlib 3.11.2, and NumPy 2.5.5 on an AMD Ryzen 5 5600X. JupyterLab was unavailable and PyPI DNS resolution failed. Clean sequential Python execution passed. The same notebook can run without JupyterLab:

```sh
MPLBACKEND=Agg python - <<'PY'
import json
from pathlib import Path

scope = {"__name__": "__main__"}
for cell in json.loads(Path("experiment.ipynb").read_text())["cells"]:
    if cell["cell_type"] == "code":
        exec(compile("".join(cell["source"]), cell["id"], "exec"), scope)
PY
```