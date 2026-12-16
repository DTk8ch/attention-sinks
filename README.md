# Attention Sinks

This notebook adapts Yuval Ran-Milo's single-layer Softmax and ReLU comparison on a trigger-conditional averaging task. It also studies training budget, attention depth, BOS ablation, and length generalization. [Notebook](experiment.ipynb) · [Paper (arXiv v1)](https://arxiv.org/html/2603.11487v1) · [ACL paper](https://aclanthology.org/2026.acl-short.8/) · [Author code](https://github.com/YuvMilo/sinks-are-provably-necessary/tree/257d214ee5492f252b147f0bd27bf7c5bcf1a119)

## Reproduced results

The current CSVs and figures are under [results/reproduced/](results/reproduced/). The notebook explains the task, controls, metrics, and limits. The figures summarize the single-layer sweep and all three extensions.

- With a fixed trigger at position 8, early-stopped trigger MSE was 1.35e−6 for Softmax and 8.74e−7 for ReLU. The analytical ReLU solution gives zero BOS weight.
- Both two-layer Softmax initializations reached 100% sink coverage at the reported thresholds. All six runs finished the fixed budget above the batch stopping threshold.
- Blocking the BOS key raised mean single-layer Softmax no-op output L2 from 1.11e−4 to 1.233. This intervention measures dependence on BOS in the trained checkpoints.
- At test length 128, mean Softmax no-op output L2 after position 16 was 4.47e−4. The largest observed value was 8.50e−4. ReLU gave zero on those queries.

[Early sweep](results/reproduced/early/evaluation.csv) · [Fixed-budget sweep](results/reproduced/fixed_1500/evaluation.csv) · [Extension tables](results/reproduced/extension/) · [Figures](results/reproduced/figures/) · [Verification](results/reproduced/verification.json)

## Historical results

The original single-layer sweep and its figures remain in their original paths. For fixed-budget ReLU at length 8 and seed 1, the historical final batch error was 0.00393. The reproduced error is 0.00579. The previous review obtained the same reproduced value with the pre-refactor code in the review environment. The historical sweep had three fixed-budget runs end above the threshold. The reproduced sweep has four.

[Historical early sweep](results/early/evaluation.csv) · [Historical fixed-budget sweep](results/fixed_1500/evaluation.csv) · [Historical figures](results/figures/) · [Historical verification](results/verification.json)

ChatGPT generated and executed the extension prototype. Independently review the code and results. Disclose AI assistance in accordance with the course requirements and do not present the prototype as independently authored code.

## Reproduce

Install the dependencies, open the notebook, and select **Run All**. It trains 54 models on CPU, reuses six length-16 checkpoints for the extensions, and writes only under `results/reproduced/`. Ablation CSV rows with `mode=baseline` have a blank `layer` because the intact model is shared across intervention layers.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt jupyterlab
python -m jupyterlab experiment.ipynb
```

For a run without JupyterLab, execute the code cells in a fresh Python process.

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
