# Graph Attention Transformer in IVF Outcome Prediction:  
# A Patient-Similarity Approach within the IVF Digital Twin Pipeline

---

> **Scope.** This file describes the graph model of releases 7.0 and 7.1 (16,056 development cycles, 18 features). Earlier versions of this file, and the PDF *Technical Description* in `docs/technical`, refer to a previous research graph of 1,172 protocols with other settings and results.

---

## Why Graphs? The Clinical Intuition Behind the Method

Every reproductive endocrinologist carries, consciously or not, a mental library of cases. When evaluating a new patient, the thought process is rarely purely algorithmic — it involves pattern recognition: *"I've seen patients like this before. Let me think about how those cycles turned out."* This is, in essence, what a graph-based model does — but systematically, at scale, and without the limitations of human memory.

The Graph Attention Transformer (GAT) layer within IVF Digital Twin formalises this intuition into a mathematically rigorous framework. Rather than treating each patient as an isolated data point, it constructs a network of clinical similarity across an entire cohort, allowing the model to propagate information between patients who share comparable biological and laboratory profiles. The result is a prediction that is not only informed by the individual's own parameters, but also contextualised by the observed outcomes of genuinely similar patients.

---

## The Structure of a Patient Graph

At the heart of the method lies a **clinical similarity graph**. Each treatment cycle in the development cohort is represented as a node — a point in an 18-dimensional space defined by clinical and embryological features: patient age, antral follicle count, number of oocytes retrieved, fertilisation outcomes, blastocyst counts, blastocyst quality rates, embryo cryopreservation figures, and laboratory efficiency indices including the KPI Score.

Crucially, the graph topology — that is, which patients are connected to which — is determined exclusively by these clinical parameters. The KAT neural network score (PRAI) is deliberately excluded from the similarity calculation. This design choice is intentional: the graph must reflect biological and laboratory resemblance, not the prior beliefs of another model. It is not a node feature either: nodes and edges use the same 18 predictors as KAT. Edges are weighted by the cosine similarity of the standardized profiles. For each node 30 candidates are retrieved, and up to six neighbours are selected by maximal marginal relevance (λ = 0.5). A candidate is accepted when its similarity is at least 0.72, or while the node has fewer than two edges.

The result is a structured representation of the cohort in which proximity carries real clinical meaning: two nodes connected by a thick edge represent two patients who arrived at their IVF cycles with similar ovarian reserve, responded similarly to stimulation, and produced comparable embryological outcomes in the laboratory — regardless of whether their final transfer results were the same.

---

## How the Model Learns

The Graph Attention Transformer architecture processes this network through a mechanism of **message passing with learned attention**. In each computational layer, every node aggregates information from its neighbours, weighting their contributions according to an attention score that the model learns during training. Neighbours who share stronger clinical resemblance and whose features are more informative for the prediction task receive higher attention weights.

This is distinct from conventional neural networks, which process each patient independently. Here, the representation of a patient is iteratively refined by what is known about similar patients — their features, their relationships within the cohort, and ultimately their outcomes. After three such layers of message passing, the model produces an embedding for each patient that encodes both individual characteristics and neighbourhood context.

An output head (64–64–16–1) with a sigmoid function gives the probability of clinical pregnancy. The module also keeps a second output (PRAI) of the earlier version; it does not enter the training loss or the Digital Twin estimate.

| Setting | Value |
|---|---|
| Input | 18 features, projected to 64 dimensions |
| Blocks | 3 pre-normalization residual blocks: TransformerConv with 4 heads and a feed-forward part (64–128–64) |
| Dropout | 0.12 on attention, 0.25 on residual and feed-forward paths |
| Trainable parameters | 107,890 |
| Loss | binary cross-entropy on labelled nodes, label smoothing ε = 0.08, positive-class weight |
| Optimizer | AdamW, learning rate 2 × 10⁻⁴, weight decay 2 × 10⁻⁴, gradient clipping at 1.0 |
| Schedule | 30 epochs of linear warm-up, then cosine decay |

---

## Training on Real Clinical Cycles

The graph holds the **16,056 development cycles** that were also used for KAT. Outcome labels of the 1,606 held-out cycles were not used in training, but these cycles remained in the graph as unlabelled nodes. Cycles without a recorded transfer outcome also stay in the graph and take part in message passing; they do not contribute to the loss.

Internal performance was estimated by **stratified three-fold transductive cross-validation** over labelled nodes. The graph and the scaling were built once, and the labels of the validation nodes were masked. Each fold was trained for 150 epochs; the final model was trained for 300 epochs on all labelled nodes outside the held-out partition. Hyperparameters were fixed in advance, without early stopping or tuning by cross-validation.

This design resembles practice, where a new cycle joins a network of known cases. It is not the same as a fully separate test set, because the validation nodes are present in the graph.

---

## Validation Metrics

| Data | AUC (95% CI) | Brier score |
|---|---|---|
| Development data, 200 held-out cycles (transductive) | 0.786 (0.723–0.850) | 0.187 |
| 451 cycles of centers A and D at retrieval, within-center AUC (release 7.0) | 0.527 (0.471–0.581) | 0.294 |
| 59 transfers of center D (release 7.1) | 0.727 (0.591–0.850) | 0.263 |

Discrimination fell markedly outside the development data. In the same four-center evaluation the within-center AUC of KAT was 0.562, so the graph is used as one of three sources and not as a separate predictor. In the 451 cycles the graph and KAT probabilities correlated at r = 0.64 on the logit scale. The sources are therefore not independent, and their agreement does not confirm a prediction.

---

## Use in the Final Estimate

The module still reports an auxiliary mixture `w · GNN + (1 − w) · KAT`, with the weight stored in the model file. The final probability does not use it. The graph and KAT enter Layer 7 (BEFE) as separate sources, together with the biological simulation, and the weight of the graph depends on how well the cycle is supported by similar cycles.

---

## The Unique Clinical Value: Real Patients, Real Context

Perhaps the most clinically distinctive feature of the GAT layer is its interpretability through patient similarity. When the model produces a prediction, it can identify — and display — the ten cycles from the development cohort whose clinical profiles most closely resemble the current patient, ranked by cosine similarity.

These are not synthetic cases, statistical averages, or model constructs. They are real patients, from real IVF cycles, with real documented outcomes. The clinician can observe not only the predicted probability but also the distribution of GNN-estimated probabilities among these neighbours — a direct, intuitive answer to the question: *"Among the patients most similar to this one, what did the model predict for them, and how variable was that prediction?"*

A patient whose nearest neighbours cluster tightly around high predicted probabilities provides a different kind of clinical confidence than one whose neighbours span the full range of outcomes. This contextualisation is something that no scalar probability score — however well-calibrated — can offer on its own.

---

## Practical Considerations and Current Limitations

The model operates entirely on CPU and requires no specialised hardware. Inference for a single new patient, including graph construction and forward pass across the full training cohort, completes in under two seconds on a standard clinical workstation. The trained model is saved as a portable checkpoint file and integrates directly into the IVF Digital Twin application at startup.

The graph has the same limits as the other learned layers. It was developed on data from other centers and periods, and its probabilities need a local calibration check. When few similar cycles are found, the support falls and the contribution of the graph to the final estimate is reduced.

---

## Position Within the IVF Digital Twin Architecture

The GAT Graph Transformer constitutes Layer 6 (L6) of the IVF Digital Twin pipeline. It uses the same 18 predictors as the KAT ensemble (L3) but not its probability, neither for the edges nor as a node feature.

Together, the six layers of IVF Digital Twin provide a multi-perspective, multi-methodology assessment of IVF outcome probability — Monte Carlo stochastic simulation, ensemble pregnancy scoring, neural network prediction, cluster-based profiling, diffusion-based laboratory forecasting, and patient similarity graph analysis — each contributing its own signal, and each capable of flagging cases where the consensus is strong or where uncertainty warrants closer clinical attention. Layer 7 (BEFE) fuses them: the GAT probability enters as evidence, and its trust is set by the effective number of neighbours (N_eff), attention entropy and neighbour outcome variance.

---

## Changes in version 7.1

The trained model is unchanged. What changed is how a new patient is presented to it.

**Feature contract.** Features are now built with the definitions of the training data, checked row by row against the training cohort:

| Feature | 7.0 | 7.1 (training definition) |
|---|---|---|
| `afc` | antral follicle count | follicles at puncture — entered value, else round(OCC / 0.846) |
| `transferred` | median warmed embryos | 1 (prediction for one transfer, as for KAT) |
| `frozen` | Bl − transferred | max(Good Bl − 1, 0) |
| `emb_d5` | Bl | round((Bl + 2PN) / 2) |
| `good_blast_rate` | Good Bl / Bl | Good Bl / 2PN |
| `KPIScore` | taken from the pipeline if present | follicle-based formula of the training data |

An entered count of 0 is now used as 0; previously it was replaced by the simulated median.

**Profile.** Counts come from the Monte Carlo scenarios in which a transfer is possible (the transfer view), because the final probability is per transfer.

**Graph.** Neighbours are the exact top-k by cosine similarity, computed in float64 with a deterministic order for ties, so identical profiles get identical graphs regardless of batch. Training neighbourhoods are cached and each new patient is linked only to the training nodes, never to other queries.

---

*IVF Digital Twin v7.1 · Sergeev et al., 2026 · Research prototype — not for standalone clinical use*
