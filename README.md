# 🧠 EFNN-Act — Online Active Learning with Fuzzy Neurons

**Data density · Gaussian specificity · Selective labeling · Interpretable evolving knowledge**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB)](https://www.python.org/) [![Paper](https://img.shields.io/badge/Neurocomputing-2022-00629B)](https://doi.org/10.1016/j.neucom.2022.09.133) [![Version](https://img.shields.io/badge/version-0.1.0-007f83)](#) [![Streamlit](https://img.shields.io/badge/Playground-Streamlit-FF4B4B)](#interactive-playground)

An educational Python reconstruction of the evolving fuzzy neural classifier with online active learning proposed by **Paulo Vitor de Campos Souza and Edwin Lughofer**. EFNN-Act asks for a label when a new observation changes the specificity of a Gaussian premise significantly, or indicates a new cloud. Unlike standard uncertainty sampling, the query is rooted in the evolving fuzzy rule structure itself.

> This repository is a didactic implementation based on the published equations and historical MATLAB architecture. It is not the original experimental code or an exact reproduction of the published benchmarks.

## 📄 Published paper

**Online active learning for an evolving fuzzy neural classifier based on data density and specificity**. *Neurocomputing*, 512, 269–286 (2022). [Read the paper](https://doi.org/10.1016/j.neucom.2022.09.133).

## 🧩 How EFNN-Act works

```mermaid
flowchart TD
  A[Unlabeled incoming sample] --> B[Predict with current fuzzy rules]
  B --> C[ADPA: propose cloud update]
  C --> D{Novel cloud?}
  D -- Yes --> Q[Request label]
  D -- No --> E[Evaluate Gaussian specificity before and after]
  E --> F{Absolute change >= Theta?}
  F -- Yes --> Q
  F -- No --> S[Skip supervised update]
  Q --> L[Update LOFO feature weights and fuzzy premises]
  L --> M[Indicator-based RLS consequents]
  M --> R[Readable IF-THEN rules]
  S --> N[Continue stream]
  R --> N
```

The specificity gate (Equations 36–37) is implemented separately in [`specificity.py`](specificity.py). A query is decided without revealing the target. An observation that is not selected never calls the oracle or performs a supervised update. See [`docs/METHOD.md`](docs/METHOD.md) for precise differences between the printed alpha-cut expression and its analytic integral, and between shadow cloud statistics and deployed rules.

![Actual change of a Gaussian premise and its specificity](example_output/specificity_geometry.png)

## 🚀 Quick start

```bash
python -m pip install -r requirements.txt
python demo.py
python compare.py
python -m unittest discover -s tests -v
```

The scripts generate synthetic data locally (no downloads). Python 3.10+ recommended. The core uses NumPy; plotting uses Matplotlib.

```python
from efnn_act import EFNNAct
import numpy as np

# X_initial has shape (n, 3), scaled to [0,1]; y_initial has labels 0 or 1.
model = EFNNAct(n_features=3, n_classes=2, theta=0.003,
                domain_width=np.ones(3), seed=42, max_rules=16)
model.fit(X_initial, y_initial)

for x in incoming_stream:
    # oracle(x) is a callable that asks an expert for the current label.
    # It is invoked only when the query condition holds.
    result = model.step(x, oracle)
    print(result['prediction'], result['queried'], result['reason'])

print('\n'.join(model.rules(['Sensor A', 'Sensor B', 'Noise'], min_impact=0.20)))
```

## 📊 Educational example: accuracy versus annotation effort

Synthetic drifting binary stream: 180 initial labeled examples, followed by 720 online examples. Default seed 42, Θ=0.003, alpha=0.5, 16-rule demonstration budget. Results below exclude warm-up from the label count.

| Learning policy | Online labels | Accuracy | Last 100 accuracy |
|---|---:|---:|---:|
| Full supervision | 720 (100%) | 97.08% | 99% |
| EFNN-Act | **281 (39.03%)** | **95.97%** | 98% |
| Random selection (matched count) | 281 (39.03%) | 94.44% | 97% |

![Accuracy and cumulative label requests](example_output/accuracy_and_labels.png)

### Why did the model request a label?

Of the 281 online queries, 185 were prompted by cloud novelty and 96 by a specificity change. The remaining 439 observations did not require a supervised update. Every decision is recorded in [`query_log.csv`](example_output/query_log.csv).

![Query triggers through time](example_output/query_reasons.png)

![Selected observations versus the entire stream](example_output/selected_samples.png)

### Three paired seeds and a threshold sweep

| Θ | Active labels (%) | Active accuracy (%) | Random accuracy (%) | Full accuracy (%) |
|---:|---:|---:|---:|---:|
| 0.000001 | 99.91 | 96.16 | 96.20 | 96.20 |
| 0.001 | 68.01 | 96.16 | 96.02 | 96.20 |
| 0.003 | 45.23 | 95.69 | 95.60 | 96.20 |
| 0.008 | 35.05 | 88.80 | 96.06 | 96.20 |
| 0.020 | 32.36 | 87.04 | 94.26 | 96.20 |

At Θ=0.003 the mean online label savings were 54.77%, at a mean accuracy loss of about 0.51 percentage points against full supervision. The advantage over random selection was only 0.09 points; this is not evidence of statistical superiority. More aggressive thresholds harmed performance. All results, including the unfavorable cases, are retained.

![Label-efficiency trade-off](example_output/label_efficiency.png)

## 🔎 Fuzzy-rule interpretability

Every trained neuron can be inspected as a rule containing the Gaussian center and width, feature impact, active fuzzy connective/aggregation, and consequent score vector. Low-impact terms can be hidden from the display without changing inference.

Example from the default run (rounded):

> R005: IF Sensor A is Gaussian(center=0.734, sigma=0.041, impact=1.000) **OR** Sensor B is Gaussian(center=0.563, sigma=0.052, impact=0.486) THEN class scores = [-0.927, 0.927].

Noise is hidden at impact < 0.20. Scores are not calibrated probabilities. See the [complete rules](example_output/rules_full.txt) and [compact rules](example_output/rules_compact.txt).

![Extracted rule](example_output/rule_card.png)

![Evolving feature impacts and rule count](example_output/knowledge_evolution.png)

![Persistent rule trajectory](example_output/persistent_rule.png)

![Exact local score contributions](example_output/local_explanation.png)

## 🖥️ Interactive playground

```bash
python -m pip install -r requirements-playground.txt
python -m streamlit run app.py
```

Explore threshold, alpha, six fuzzy neuron families, drift, query audit, fuzzy rules, rule evolution, feature relevance and local score contributions. Core and plots tested; Streamlit UI syntax checked but not runtime-tested here.

## 📁 Repository structure

```text
EFNN-Act/
├── efnn_act.py                 # evolving learner and oracle interface
├── specificity.py              # Equations 36–37 and optional integral
├── partitioning.py             # ADPA-style initialization and LOFO
├── operators.py                # six fuzzy neuron families
├── demo.py                     # online active/full/random comparisons
├── compare.py                  # paired seeds and threshold sweep
├── plots.py                    # real query and interpretability plots
├── app.py                      # interactive Streamlit playground
├── docs/METHOD.md              # equations, assumptions and limitations
├── tests/test_core.py          # 15 unit/integration tests
├── example_output/            # generated figures, rules and audit logs
├── requirements.txt
├── requirements-playground.txt
├── CITATION.cff
└── README.md
```

## ⚙️ Other experiments

```bash
python demo.py --theta 0.008 --drift abrupt --output output_abrupt
python demo.py --method integral --theta 0.003 --output output_integral
python demo.py --neuron AND --geometry selected --output output_and
python compare.py --seeds 42 0 1 --thresholds 0.001 0.003 0.008
```

## 🧪 Validation and scientific scope

15 tests cover the published specificity expression, analytic integral, Welford updates, query gating, novelty override, absence of label access for rejected samples, operator bounds, RLS state resizing, prequential order and exact score decomposition. The toy uses ADPA-like initialization, vector dispersions, fixed alpha and explicit fuzzy-operator conventions. The original paper's threshold scale, stochastic initialization, and complete experiments have not been reproduced. The random baseline has a retrospective matched label budget. The model's rule budget is a teaching convenience and the audit log can grow. See [METHOD.md](docs/METHOD.md) before scientific use. No license has been assigned pending author approval.

## 📚 Citation

```bibtex
@article{souza2022efnnact,
  title = {Online active learning for an evolving fuzzy neural classifier based on data density and specificity},
  author = {de Campos Souza, Paulo Vitor and Lughofer, Edwin},
  journal = {Neurocomputing},
  volume = {512},
  pages = {269--286},
  year = {2022},
  doi = {10.1016/j.neucom.2022.09.133}
}
```

**Learn selectively. Explain why knowledge must evolve.**
