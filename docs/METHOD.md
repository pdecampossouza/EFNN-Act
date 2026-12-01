# Mathematical reconstruction and implementation decisions

Reference: P. V. de Campos Souza and E. Lughofer, *Online active learning for an evolving fuzzy neural classifier based on data density and specificity*, Neurocomputing 512 (2022), 269–286. https://doi.org/10.1016/j.neucom.2022.09.133.

## What was recovered

Historical MATLAB archive `EvolvingFuzzyNeuralNetwork.rar` contains `AutonomousDataPartitioning.m`, `primeiraCamadaAdpaEvolving.m`, `IncLeaveOneOutSeparability.m`, `segundaCamadaBolassoEvolving.m`, fuzzy operators, and `uncertain_sample.m`. The last is uncertainty sampling, not Gaussian specificity. No implementation of the Gaussian-specificity gate was found in the inspected model scripts; the word specificity there denotes ROC true-negative-rate statistics. The new implementation reconstructs the published criterion rather than claiming to recover the original active-learning script. No historical MATLAB or third-party library code is distributed here.

## Equations and choices

| Source | Implementation |
|---|---|
| Eq. 7 | Per-dimension Gaussian memberships. |
| Eqs. 15–19 | Streaming Euclidean density via Welford moments, density-extreme novelty. ADPA nearest-cloud radius uses sqrt(global variance / 2), as in historical code. Distance novelty also requests a label (the text says newly formed clouds should be labeled). |
| Sec. 3.2 | Offline ADPA-like density ranking, nearest-neighbor chain, local peaks and mode filtering; simplified, not an exact ADPA reference port. |
| Eq. 22 | LOFO Dy–Brodley scatter criterion with ridge stabilization; updated only using queried labels. |
| Table 3 | Six neuron families; product/probabilistic sum, explicit interior cross-region conventions, fixed interior parameters; the UNINULL case is a restricted ordinal-sum construction, not a proof of all interior cases. |
| Algorithm 1 | Candidate neuron families evaluated on initial training data, in a seeded randomized order; default enumerates all six, with training accuracy selecting the winner. This is a compact alternative to the original stochastic sampling procedure. No post-warm-up label is used for architecture selection. |
| Eq. 23–26 | Indicator pseudo-inverse initialization and common-design RLS with a column per known class. Bias included. No Bolasso in the default EFNN-Act path, following Algorithm 1. |
| Eq. 36–37 | Exact printed fixed-alpha normalized-width expression and absolute change gate; query forced on a novel cloud. |

## Specificity

With width `D_j = d_j - t_j` and alpha in (0,1), Eq. 36 is

`SPE = 1 - 2*sqrt(-2*log(alpha))*mean(sigma_j / D_j)`.

The publication first writes an integral in Eq. 34 and then an alpha-dependent expression in Eqs. 35–36 without resolving the distinction. The default implements the printed Eq. 36 at explicitly chosen alpha=0.5. A second mode `integral` analytically integrates the *unclipped* Eq. 34, yielding `1 - sqrt(2*pi)*mean(sigma_j / D_j)`, since integral_0^1 sqrt(-log(alpha)) d alpha = sqrt(pi)/2. These conventions are not numerically interchangeable at a fixed threshold. Neither raw formula clips the alpha cut at domain boundaries; raw scores can be negative for broad Gaussians, and clipping would change the gate. The displayed alpha mode is independent of the center; translating a Gaussian without changing its width is invisible to specificity. Density novelty addresses some but not all such changes. A strictly bounded specificity would require defining truncated alpha cuts and is not the formula tested here.

Eq. 37: request a label if an affected cloud's absolute raw specificity change is >= Theta, or a new cloud is required. If no birth, only the closest cloud is provisionally updated. The proposal does not access the label. Gaussian widths come from per-feature population Welford moments with a .025 floor on normalized data; a singleton uses a global prior width until the second observation. Large specificity changes can therefore also reflect transition away from that prior.

## Distinction between cloud statistics and deployed model

Algorithm 1 places unsupervised cloud adaptation before the query decision and supervised learning inside the conditional branch. In default `shadow` mode, all incoming x update the global moments and non-birth cloud statistics, but the deployed Gaussian center/width of the affected neuron is committed only on a queried sample. In `selected` mode, the local cloud update is also discarded when no query occurs. Either way a skipped observation never calls the oracle, changes LOFO using its label, changes RLS, or changes the deployed premises. The active policy always requests a label for novel clouds; a random policy may reject the proposed new cloud. This explicit choice is necessary because the original text does not fully resolve how tentative cloud updates are persisted. No replay buffer or historical stream samples are stored by the learner; the toy audit history and snapshot collection are evaluation/visualization facilities (and may grow with the stream). A production caller can clear `history` after consuming logs.

## Evaluation and limitations

Synthetic binary stream: 900 observations, first 180 labeled for initialization; 720 online observations. Each online prediction precedes the query and any update. Evaluation truth is held outside the model. The same warm-up and stream are used for each policy. Full supervision learns on every online sample. Random reference uses an independently seeded uniform subset of identical total size to the active policy, selected retrospectively from the active run's realized label count; this is a label-matched offline reference, not a causal budget controller. Rates exclude warm-up labels. The toy uses a 16-rule cap with least-supported old cloud eviction (not required by the original paper), fixed [0,1] domains, explicit alpha=.5, and lambda=.99. These settings are demonstration choices. Original paper thresholds were 1e-6 through 1.3e-5; the toy sweep includes 1e-6 and larger values because domain, dispersion and alpha convention determine scale. No tuning on evaluation labels is used in the default demo. The initial candidate scores are training scores. No claim of numerical equivalence, reproduction of original results, general superiority, or statistical significance is made. Larger thresholds actually reduce accuracy below random selection in this toy. The six operator conventions and cloud lifecycle would require deeper validation before a scientific reproduction or library integration. The Streamlit dependency is optional; the UI has not been runtime-tested in this environment.
