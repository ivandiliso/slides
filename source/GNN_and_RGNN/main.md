---
marp: true
theme: navis
paginate: true
math: mathjax
size: 16:9
footer: 'Semantic Technologies and Knowledge Graphs · GNNs and Message Passing for KGs'
---

<!-- _class: cover -->
<!-- _paginate: false -->
<!-- _footer: '' -->

# Graph Neural Networks and Message Passing for Knowledge Graphs

### From shallow embeddings to relational GNN encoders

Semantic Technologies and Knowledge Graphs
Ivan Diliso · Università degli Studi di Bari Aldo Moro

<!--
60 minutes total. Timings are in the notes of each block.
-->


---

<!-- _class: chapter -->
<!-- _paginate: skip -->

###### 1 
# Recap: shallow KG embeddings

<!-- Block 1: 4 minutes. They know this from two courses: go fast. -->

---

# Anatomy of a KGE model

A KG is a set of triples $\mathcal{T} \subseteq \mathcal{E} \times \mathcal{R} \times \mathcal{E}$. A KGE model has three parts:

1. **Embeddings**: a lookup table $\mathbf{E} \in \mathbb{R}^{|\mathcal{E}| \times d}$, so $\mathbf{e}_s = \mathbf{E}[s]$; same for relations, $\mathbf{r} = \mathbf{R}[r]$
2. **Scoring function** $f(s, r, o)$, the plausibility of a triple
   - TransE: $f = -\lVert \mathbf{e}_s + \mathbf{r} - \mathbf{e}_o \rVert$  · DistMult: $f = \langle \mathbf{e}_s, \mathbf{r}, \mathbf{e}_o \rangle$
   - ComplEx, RotatE, ConvE, …
3. **Loss with negatives**: corrupt $s$ or $o$, then a margin, BCE or cross-entropy loss over $f$

Embeddings and relation parameters are learned **jointly**, only from the triples.



---

# Why shallow KGE is transductive

- $\mathbf{E}$ is **randomly initialised** and every row is a **free parameter**
  - there is no *function* from "what we know about $v$" to $\mathbf{e}_v$
  - $\mathbf{e}_v$ moves only when gradients flow through triples that contain $v$
- Consequences
  - **unseen entity → no row → no prediction**: you must retrain
  - parameters grow as $O(|\mathcal{E}|\, d)$
  - rare entities get poor embeddings, because nothing is shared across nodes
  - the graph structure is used only **one triple at a time**: the neighbourhood is never read explicitly

**Question:** can we *compute* $\mathbf{e}_v$ from the graph instead of *storing* it?

---

<!-- _class: chapter -->
<!-- _paginate: skip -->


###### 2 
# GNNs as encoders, scoring functions as decoders


---

# Replace the lookup table with a function

$$
\mathbf{h}_v = \textsf{ENC}_\Theta(v, \mathcal{G}) \qquad\qquad \hat{y}_{(s,r,o)} = \textsf{DEC}(\mathbf{h}_s, \mathbf{z}_r, \mathbf{h}_o)
$$

![w:860](figures/encoder-decoder.svg)

- **Encoder** = a GNN: $\mathbf{h}_v$ is a function of $v$'s neighbourhood, with parameters $\Theta$ **shared by all nodes**
- **Decoder** = the scoring function, the "classifier on top"



---

# Transductive, semi-inductive, fully inductive

| Setting | At test time | What the model needs |
|---|---|---|
| Transductive | same entities as in training | anything, including shallow KGE |
| Semi-inductive | **new entities** attached to the known KG | to build $\mathbf{h}^{(0)}_v$ for new nodes, e.g. from known neighbours |
| Fully inductive | **a new graph** (new entities, possibly new relations) | input features that **do not depend on IDs** |

**Caveat:** a GNN is inductive **only if its inputs are**.
- If $\mathbf{h}^{(0)}_v$ is a learnable vector per entity (common in R-GCN and CompGCN), the model is **still transductive**
- Inductive options: textual or type features, or **structure only** (GraIL, NBFNet), and even unseen relations (ULTRA)



---

<!-- _class: chapter -->
<!-- _paginate: skip -->


###### 3
# Message passing

<!-- Block 3: 12 minutes. This is the core of the lesson. -->

---

# Setting and running example


- Graph $\mathcal{G} = (\mathcal{V}, \mathcal{E})$, adjacency $\mathbf{A}$, degree matrix $\mathbf{D}$
- Input features $\mathbf{x}_v$, stacked in $\mathbf{X} \in \mathbb{R}^{n \times d}$
- Neighbourhood $\mathcal{N}(v) = \lbrace u : (u, v) \in \mathcal{E} \rbrace$
- **Goal:** learn $\mathbf{h}_v$ from $\mathbf{x}_v$ **and** the neighbours of $v$

For now we ignore edge labels


---


# Idea: a node is defined by its neighbourhood


- At each layer every node **sends** a message, **collects** its neighbours' messages and **updates** its state
- Information **diffuses one hop per layer**, and the unrolled layers form a computation tree
- Gradients from a loss on a few nodes or edges flow through this tree: **supervised graph embedding**

---

# Two constraints on any GNN layer

**1. No node ordering.** Node IDs are arbitrary, so
- the aggregator must be **permutation invariant**: $\bigoplus(\pi(M)) = \bigoplus(M)$ for any multiset $M$ of messages
- the layer must be **permutation equivariant**: $F(\mathbf{P}\mathbf{X}, \mathbf{P}\mathbf{A}\mathbf{P}^\top) = \mathbf{P}\,F(\mathbf{X}, \mathbf{A})$

**2. Weight sharing.** All nodes use the same functions in a layer, so
- variable degree is handled naturally
- the number of parameters is **independent of graph size**, which is what makes induction possible

So: sum, mean and max are valid aggregators, while concatenating the neighbours is not.

---

# The general message passing formula

$$
\underbrace{\mathbf{m}^{(l)}_{u \to v} = \phi^{(l)}\big(\mathbf{h}^{(l)}_v, \mathbf{h}^{(l)}_u, \mathbf{e}_{uv}\big)}_{\textbf{message}}
\qquad
\underbrace{\mathbf{a}^{(l)}_v = \bigoplus_{u \in \mathcal{N}(v)} \mathbf{m}^{(l)}_{u \to v}}_{\textbf{aggregation}}
\qquad
\underbrace{\mathbf{h}^{(l+1)}_v = \gamma^{(l)}\big(\mathbf{h}^{(l)}_v, \mathbf{a}^{(l)}_v\big)}_{\textbf{update}}
$$

In compact form:

$$
\mathbf{h}^{(l+1)}_v = \gamma^{(l)}\Big(\mathbf{h}^{(l)}_v,\; \bigoplus_{u \in \mathcal{N}(v)} \phi^{(l)}\big(\mathbf{h}^{(l)}_v, \mathbf{h}^{(l)}_u, \mathbf{e}_{uv}\big)\Big), \qquad \mathbf{h}^{(0)}_v = \mathbf{x}_v
$$

- $\phi$, $\gamma$: learnable functions (linear maps, MLPs, GRUs)
- $\bigoplus$: a permutation-invariant operator (sum, mean, max, attention-weighted sum)
- **Choosing $\phi$, $\bigoplus$ and $\gamma$ gives a specific model**



---

# Message ≠ aggregation ≠ update

| Component | Question it answers | Typical choices |
|---|---|---|
| Message $\phi$ | *What does $u$ tell $v$?* | $\mathbf{W}\mathbf{h}_u$ · normalised $c_{vu}\mathbf{W}\mathbf{h}_u$ · edge-conditioned · dependent on $\mathbf{h}_v$ (attention) |
| Aggregation $\bigoplus$ | *How are the messages combined?* | **sum** (keeps the multiset and the degree) · **mean** (degree-normalised) · **max** (salient features) · weighted sum |
| Update $\gamma$ | *How does $v$ combine itself with its neighbours?* | self-loop inside the sum · $\mathbf{W}[\mathbf{h}_v \,\Vert\, \mathbf{a}_v]$ · GRU · residual connection |




---


# Depth: more layers aggregate deeper into the neighbourhood

- One layer = one hop. After $L$ layers, $\mathbf{h}^{(L)}_v$ depends on the **$L$-hop neighbourhood** of $v$
- **Stacking layers makes the aggregation go deeper** into the graph
- **This also limits depth:**
  - the receptive field grows roughly as $\bar{d}^{\,L}$, and real graphs and KGs have a **small diameter**
  - after a few layers **every node aggregates (almost) the whole graph**, so all nodes see the same information
  - **over-smoothing**: repeated neighbourhood averaging makes representations converge and become indistinguishable
  - **over-squashing**: exponentially many nodes are compressed into one fixed-size vector
  - **cost**: the neighbourhood explodes, which motivates sampling (GraphSAGE)



---

<!-- _class: chapter -->
<!-- _paginate: skip -->

###### 4 
# The spectral view
Where does the GCN formula come from?



---

# Signals on graphs and the graph Fourier transform

Undirected graph, normalised Laplacian (symmetric, with a real orthonormal eigenbasis):

$$
\mathbf{L} = \mathbf{I} - \mathbf{D}^{-1/2}\mathbf{A}\mathbf{D}^{-1/2} = \mathbf{U}\boldsymbol{\Lambda}\mathbf{U}^\top
$$

- A node feature $\mathbf{x} \in \mathbb{R}^n$ is a **signal** on the graph
- Eigenvectors $\mathbf{U}$ are the **Fourier modes** and eigenvalues $\lambda_i$ are the **frequencies**: small $\lambda$ means a smooth signal
- Graph Fourier transform: $\hat{\mathbf{x}} = \mathbf{U}^\top \mathbf{x}$, inverse $\mathbf{x} = \mathbf{U}\hat{\mathbf{x}}$
- Convolution theorem, so convolution is multiplication in the spectral domain:

$$
\mathbf{g}_\theta \star \mathbf{x} = \mathbf{U}\, g_\theta(\boldsymbol{\Lambda})\, \mathbf{U}^\top \mathbf{x}
$$


---

# Spectral convolution: elegant but impractical

$\mathbf{g}_\theta \star \mathbf{x} = \mathbf{U}\, g_\theta(\boldsymbol{\Lambda})\, \mathbf{U}^\top \mathbf{x}$ with a free filter $g_\theta(\boldsymbol{\Lambda}) = \mathrm{diag}(\theta_1, \dots, \theta_n)$ has these problems:

- **Cost:** eigendecomposition is $O(n^3)$, and every filtering step is $O(n^2)$
- **Parameters:** $n$ per filter, so they depend on the graph size
- **Not localised:** one output node depends on **all** nodes
- **Not transferable:** $\mathbf{U}$ belongs to *this* graph, so the model is **transductive**
- **Undirected only:** it needs a symmetric $\mathbf{L}$, which **directed, multi-relational KGs** do not have

Fix: make $g_\theta$ a **polynomial** of $\boldsymbol{\Lambda}$.

---


# GCN: a first-order approximation

Take $K = 1$, $\lambda_{\max} \approx 2$, and tie the parameters $\theta = \theta_0 = -\theta_1$:

$$
\mathbf{g}_\theta \star \mathbf{x} \approx \theta_0\mathbf{x} + \theta_1(\mathbf{L} - \mathbf{I})\mathbf{x}
= \theta\big(\mathbf{I} + \mathbf{D}^{-1/2}\mathbf{A}\mathbf{D}^{-1/2}\big)\mathbf{x}
$$

**Renormalisation trick** for numerical stability: $\tilde{\mathbf{A}} = \mathbf{A} + \mathbf{I}$, $\tilde{D}_{ii} = \sum_j \tilde{A}_{ij}$:

$$
\mathbf{H}^{(l+1)} = \sigma\big(\tilde{\mathbf{D}}^{-1/2}\tilde{\mathbf{A}}\tilde{\mathbf{D}}^{-1/2}\,\mathbf{H}^{(l)}\mathbf{W}^{(l)}\big)
\qquad\Longleftrightarrow\qquad
\mathbf{h}^{(l+1)}_v = \sigma\Big(\sum_{u \in \mathcal{N}(v)\cup\lbrace v\rbrace} \frac{1}{\sqrt{\tilde d_u \tilde d_v}}\,\mathbf{W}^{(l)}\mathbf{h}^{(l)}_u\Big)
$$

- Each layer is a 1-hop filter, so **depth replaces the polynomial order $K$**
- The filter is a **low-pass** (smoothing) filter, which is the spectral explanation of **over-smoothing**


---

# Take-away: spectral convolution ⊂ message passing

- GCN **is** message passing with
  $\phi = \frac{1}{\sqrt{\tilde d_u \tilde d_v}}\mathbf{W}\mathbf{h}_u$, $\;\bigoplus = \sum$ over $\mathcal{N}(v) \cup \lbrace v \rbrace$, $\;\gamma = \sigma$
- Every polynomial spectral filter can be written as message passing…
- …but **not vice versa**: nonlinear messages, max aggregation and attention are not spectral filters
- The spectral view explains *why* GCN works (smoothing) and *where* it breaks (over-smoothing)
- It also shows *why it does not fit KGs directly*: it needs an **undirected, single-relation** graph

**For KGs we therefore define models in the spatial (message passing) view.**

---

<!-- _class: chapter -->
<!-- _paginate: false -->

###### 5 
# Instances: GraphSAGE and GAT

<!-- Block 5: 9 minutes -->

---

# GraphSAGE: sample, aggregate, concatenate

$$
\mathbf{a}^{(l)}_v = \textsf{AGG}^{(l)}\big(\lbrace \mathbf{h}^{(l)}_u : u \in \mathcal{S}(v) \rbrace\big), \qquad
\mathbf{h}^{(l+1)}_v = \sigma\big(\mathbf{W}^{(l)}\,[\,\mathbf{h}^{(l)}_v \,\Vert\, \mathbf{a}^{(l)}_v\,]\big), \qquad
\mathbf{h}_v \leftarrow \mathbf{h}_v / \lVert \mathbf{h}_v \rVert_2
$$

- $\mathcal{S}(v) \subseteq \mathcal{N}(v)$: a **fixed-size uniform sample**, so the cost per node is bounded and mini-batch training is possible
- Aggregators: **mean**, **pooling** $\max_u \sigma(\mathbf{W}_{p}\mathbf{h}_u + \mathbf{b})$, or **LSTM** (not permutation invariant, so it runs on a random permutation)
- The node itself is **kept separate** through concatenation, not mixed into the neighbour sum as in GCN
- It learns **a function of features**, not one embedding per node: **inductive** on new nodes and new graphs


---

# Adding attention: GAT

GCN weighs neighbours with **fixed, structure-based** coefficients $1/\sqrt{\tilde d_u \tilde d_v}$. GAT **learns** them from the features:

$$
e_{vu} = \mathrm{LeakyReLU}\big(\mathbf{a}^\top[\mathbf{W}\mathbf{h}_v \,\Vert\, \mathbf{W}\mathbf{h}_u]\big),
\qquad
\alpha_{vu} = \frac{\exp(e_{vu})}{\sum_{k \in \mathcal{N}(v)\cup\lbrace v\rbrace}\exp(e_{vk})},
\qquad
\mathbf{h}'_v = \sigma\Big(\sum_{u \in \mathcal{N}(v)\cup\lbrace v\rbrace}\alpha_{vu}\,\mathbf{W}\mathbf{h}_u\Big)
$$

- **Multi-head**: $\mathbf{h}'_v = \big\Vert_{k=1}^{K}\, \sigma\big(\sum_u \alpha^{k}_{vu}\mathbf{W}^{k}\mathbf{h}_u\big)$, with the heads averaged in the last layer
- In message passing terms, attention makes the **message depend on the receiver**: $\phi(\mathbf{h}_v, \mathbf{h}_u) = \alpha_{vu}\mathbf{W}\mathbf{h}_u$
- GATv2: GAT's ranking of neighbours is the same for every query node ("static" attention), which is fixed by $e_{vu} = \mathbf{a}^\top \mathrm{LeakyReLU}(\mathbf{W}[\mathbf{h}_v \,\Vert\, \mathbf{h}_u])$



---

# One formula, many models

$$
\mathbf{h}^{(l+1)}_v = \gamma\Big(\mathbf{h}^{(l)}_v,\; \textstyle\bigoplus_{u} \phi(\mathbf{h}^{(l)}_v, \mathbf{h}^{(l)}_u)\Big)
$$

| Model | Message $\phi$ | Aggregation $\bigoplus$ | Update $\gamma$ |
|---|---|---|---|
| GCN | $\mathbf{W}\mathbf{h}_u / \sqrt{\tilde d_u \tilde d_v}$ | sum over $\mathcal{N}(v)\cup\lbrace v\rbrace$ | $\sigma(\mathbf{a}_v)$ |
| GraphSAGE-mean | $\mathbf{h}_u$ | mean over $\mathcal{S}(v)$ | $\sigma(\mathbf{W}[\mathbf{h}_v \,\Vert\, \mathbf{a}_v])$ |
| GraphSAGE-pool | $\sigma(\mathbf{W}_p\mathbf{h}_u + \mathbf{b})$ | max over $\mathcal{S}(v)$ | $\sigma(\mathbf{W}[\mathbf{h}_v \,\Vert\, \mathbf{a}_v])$ |
| GAT | $\alpha_{vu}\mathbf{W}\mathbf{h}_u$ | sum over $\mathcal{N}(v)\cup\lbrace v\rbrace$ | $\sigma(\mathbf{a}_v)$ |
| GIN | $\mathbf{h}_u$ | sum over $\mathcal{N}(v)$ | $\mathrm{MLP}\big((1+\epsilon)\mathbf{h}_v + \mathbf{a}_v\big)$ |



---


<!-- _class: chapter -->
<!-- _paginate: false -->

###### 6

# Relational GNNs
Message passing on knowledge graphs

<!-- Block 6: 9 minutes -->

---

# From graphs to KGs: relational message passing

A KG is **directed and multi-relational**: $\mathcal{G} = (\mathcal{V}, \mathcal{R}, \mathcal{T})$, with neighbourhoods split by relation, $\mathcal{N}_r(v) = \lbrace u : (u, r, v) \in \mathcal{T} \rbrace$
- add **inverse relations** $r^{-1}$, so that information flows both ways, and a **self-loop** relation $r_0$

$$
\mathbf{h}^{(l+1)}_v = \gamma\Big(\mathbf{h}^{(l)}_v,\;
\underbrace{\bigoplus_{r \in \mathcal{R}}}_{\text{across relations}}\;
\underbrace{\bigoplus_{u \in \mathcal{N}_r(v)}}_{\text{within a relation}}\;
\underbrace{\phi_r\big(\mathbf{h}^{(l)}_v, \mathbf{h}^{(l)}_u, \mathbf{z}^{(l)}_r\big)}_{\text{relation-aware message}}\Big),
\qquad
\mathbf{z}^{(l+1)}_r = \psi\big(\mathbf{z}^{(l)}_r\big)
$$

- **Message**: depends on the relation, either through a relation-specific **matrix** $\mathbf{W}_r$ or a relation **embedding** $\mathbf{z}_r$
- **Aggregation**: has **two levels**, first over neighbours within a relation, then over relations
- **Relations** can also be updated layer by layer, in the same space as the entities

---

# R-GCN

$$
\mathbf{h}^{(l+1)}_v = \sigma\Big(\mathbf{W}^{(l)}_0\mathbf{h}^{(l)}_v + \sum_{r \in \mathcal{R}}\sum_{u \in \mathcal{N}_r(v)} \frac{1}{c_{v,r}}\,\mathbf{W}^{(l)}_r\mathbf{h}^{(l)}_u\Big)
$$

- **Message**: $\phi_r = \frac{1}{c_{v,r}}\mathbf{W}_r\mathbf{h}_u$. Here a relation is a **linear map**, **not an embedding**
- **Within a relation**: normalised sum, with $c_{v,r} = |\mathcal{N}_r(v)|$ (a mean)
- **Across relations**: sum. **Self**: $\mathbf{W}_0\mathbf{h}_v$
- **Parameter explosion**: there are $|\mathcal{R}| \cdot d^2$ parameters per layer, and rare relations overfit
  - **basis decomposition**: $\mathbf{W}_r = \sum_{b=1}^{B} a_{rb}\,\mathbf{V}_b$ (shared bases with per-relation coefficients)
  - **block-diagonal**: $\mathbf{W}_r = \mathrm{diag}(\mathbf{Q}_{1r}, \dots, \mathbf{Q}_{Br})$
- For link prediction: R-GCN encoder + **DistMult decoder**, $f(s,r,o) = \mathbf{h}_s^\top \mathbf{R}_r \mathbf{h}_o$


---

# CompGCN: relation embeddings inside the message

$$
\mathbf{h}^{(l+1)}_v = f\Big(\sum_{(u, r) \in \mathcal{N}(v)} \mathbf{W}^{(l)}_{\lambda(r)}\; \phi\big(\mathbf{h}^{(l)}_u, \mathbf{z}^{(l)}_r\big)\Big),
\qquad
\mathbf{z}^{(l+1)}_r = \mathbf{W}^{(l)}_{\text{rel}}\,\mathbf{z}^{(l)}_r
$$

- $\lambda(r) \in \lbrace \text{original}, \text{inverse}, \text{self} \rbrace$: weights depend on **direction**, not on each relation
- **Relations are embedded jointly** with the entities and updated at every layer
- **Composition operator $\phi$ = a KGE scoring function used as a message:**

| $\phi(\mathbf{h}_u, \mathbf{z}_r)$ | Operator | Inspired by |
|---|---|---|
| $\mathbf{h}_u - \mathbf{z}_r$ | subtraction | TransE |
| $\mathbf{h}_u \circ \mathbf{z}_r$ | element-wise product | DistMult |
| $\mathbf{h}_u \star \mathbf{z}_r$ | circular correlation | HolE |

- **Relation basis**: $\mathbf{z}_r = \sum_{b=1}^{B}\alpha_{br}\mathbf{v}_b$, so the parameters scale with $B$, not with $|\mathcal{R}|$


---

# CompGCN as a general framework

With the generalised form $\mathbf{h}'_v = f\big(\sum_{(u,r)} \mathbf{W}_{\ast}\,\phi(\mathbf{h}_u, \mathbf{z}_r)\big)$, earlier models are **special cases**:

| Model | Weight $\mathbf{W}_{\ast}$ | Message $\phi(\mathbf{h}_u, \mathbf{z}_r)$ |
|---|---|---|
| GCN | $\mathbf{W}$ | $\mathbf{h}_u$ |
| Directed-GCN | $\mathbf{W}_{\mathrm{dir}(r)}$ | $\mathbf{h}_u$ |
| Weighted-GCN | $\mathbf{W}$ | $\alpha_r\,\mathbf{h}_u$ |
| R-GCN | $\mathbf{W}_r$ | $\mathbf{h}_u$ |
| **CompGCN** | $\mathbf{W}_{\lambda(r)}$ | $\mathbf{h}_u \ast \mathbf{z}_r$ |

- CompGCN unifies the **convolutional** relational GNNs


---


<!-- _class: chapter -->
<!-- _paginate: false -->

###### 7

# Attention in relational GNNs
Where can we place it?

<!-- Block 7: 5 minutes -->

---

# Attention at different levels

Attention replaces the fixed aggregators $\bigoplus_{u \in \mathcal{N}_r(v)}$ and $\bigoplus_{r \in \mathcal{R}}$ with **learned, input-dependent weights**:

| Level | Attends over | Question it answers | Examples |
|---|---|---|---|
| **Neighbour / triple** | facts $(u, r, v)$ around $v$ | *which facts about $v$ matter?* | KBGAT, RGAT |
| **Relation** | relation types incident to $v$ | *which kinds of relation matter?* | RGHAT, HAN (meta-paths) |
| **Hierarchical** | relations first, then neighbours within each | *both* | RGHAT, HAN |
| **Path / query** | multi-hop paths, conditioned on the query $(s, q, ?)$ | *which reasoning paths support the answer?* | NBFNet, PathCon |



---

<!-- _class: dense -->

# Neighbour-level and relation-level attention

**Triple-level (KBGAT):** the message is the whole triple
$\mathbf{c}_{vru} = \mathbf{W}_1[\mathbf{h}_v \,\Vert\, \mathbf{h}_u \,\Vert\, \mathbf{z}_r]$, $\;\alpha_{vru} = \mathrm{softmax}_{(r,u)}\big(\mathrm{LeakyReLU}(\mathbf{w}_2^\top \mathbf{c}_{vru})\big)$, $\;\mathbf{h}'_v = \sigma\big(\sum_{(r,u)} \alpha_{vru}\,\mathbf{c}_{vru}\big)$

**Relational GAT (RGAT):** relation-specific queries and keys, normalised either
- *within* each relation (WIRGAT): softmax over $u \in \mathcal{N}_r(v)$, or
- *across* relations (ARGAT): softmax over all pairs $(r, u)$
- Empirically **no consistent gain over R-GCN**, so attention is not free

**Hierarchical (RGHAT):** two softmaxes, which mirror the two-level aggregation
- relation level: $\alpha_{v,r} = \mathrm{softmax}_{r}\big(\mathbf{a}_1^\top \sigma(\mathbf{W}_1[\mathbf{h}_v \,\Vert\, \mathbf{z}_r])\big)$
- entity level: $\beta_{u \mid v,r} = \mathrm{softmax}_{u \in \mathcal{N}_r(v)}\big(\mathbf{a}_2^\top \sigma(\mathbf{W}_2[\mathbf{h}_u \,\Vert\, \mathbf{z}_r])\big)$
- message weight: $\mu_{vru} = \alpha_{v,r}\cdot\beta_{u \mid v,r}$ (shown schematically)



---



<!-- _class: chapter -->
<!-- _paginate: false -->

###### 8

# Decoders, training, and a critical look


---

# Any head on top: the decoder

The encoder outputs $\mathbf{h}_v$ (and $\mathbf{z}_r$, as in CompGCN). Any scoring function can be the decoder:

| Decoder | $f(s, r, o)$ |
|---|---|
| DistMult | $\langle \mathbf{h}_s, \mathbf{z}_r, \mathbf{h}_o \rangle$ |
| ComplEx | $\mathrm{Re}\,\langle \mathbf{h}_s, \mathbf{z}_r, \overline{\mathbf{h}}_o \rangle$ |
| RotatE | $-\lVert \mathbf{h}_s \circ \mathbf{z}_r - \mathbf{h}_o \rVert$ |
| ConvE | $\sigma\big(\mathrm{vec}(\sigma([\bar{\mathbf{h}}_s; \bar{\mathbf{z}}_r] \ast \omega))\,\mathbf{W}\big)\,\mathbf{h}_o$ |
| MLP | $\mathbf{w}^\top \mathrm{MLP}([\mathbf{h}_s \,\Vert\, \mathbf{z}_r \,\Vert\, \mathbf{h}_o])$ |

The encoder's composition and the decoder are **independent design choices**: CompGCN's best results pair circular correlation with a ConvE decoder.


---

# Training, and other heads

**Link prediction (self-supervised)**
- negatives: corrupt $s$ or $o$, or score against **all** entities (1-N scoring, as in ConvE)
- loss, e.g. BCE: $\;\mathcal{L} = -\frac{1}{N}\sum_{i}\big[y_i\log\sigma(f_i) + (1-y_i)\log(1-\sigma(f_i))\big]$
- the encoder computes all $\mathbf{h}_v$ **once** per step, and the decoder scores many triples with them

**The same encoder works with other heads**
- **Node classification** (e.g. entity typing, as in R-GCN): $\hat{\mathbf{y}}_v = \mathrm{softmax}(\mathbf{W}\mathbf{h}^{(L)}_v)$
- **Graph classification**: $\hat{\mathbf{y}}_{\mathcal{G}} = \mathrm{MLP}\big(\textsf{READOUT}\lbrace \mathbf{h}^{(L)}_v : v \in \mathcal{V} \rbrace\big)$, with a sum or mean readout


---

# A critical look: do GNN encoders actually help?

- **Evaluation pitfalls**: several KGC results, including KBGAT, were inflated by how score **ties** were handled and by **test leakage**
- **Ablations**: replacing the message passing layers with **simple MLPs** (no neighbour information) gives **comparable** performance. Most of the gain comes from the **scoring function and the loss**
- **Training setup** (loss, negatives, regularisation) affects KGE results as much as the architecture does

**Lesson for your projects:** compare models with the *same* decoder, loss and training budget, and **ablate the encoder**.


---

# Take-aways

1. A **GNN is a learned encoder**; the **KGE scoring function is the decoder**
2. Every layer = **message + aggregation + update**; fixing $\phi$, $\bigoplus$, $\gamma$ gives GCN, GraphSAGE, GAT, GIN
3. **$L$ layers = $L$-hop receptive field**: deeper aggregation, but too many layers aggregate the whole graph (**over-smoothing**)
4. **GCN = first-order approximation of a spectral filter**; spectral filtering is contained in message passing
5. **Relational GNNs**: relation-aware messages + **two-level aggregation**; **CompGCN** unifies them and turns KGE operators into messages
6. **Attention** can be placed at the neighbour, relation or path level
7. **Inductive only if the inputs are**: entity-ID embeddings keep you transductive

---

<!-- _class: refs -->
<!-- _footer: '' -->
<!-- _paginate: false -->

# References (1/5)

- Alon, U., Yahav, E. On the Bottleneck of Graph Neural Networks and its Practical Implications. ICLR 2021.
- Bordes, A., Usunier, N., García-Durán, A., Weston, J., Yakhnenko, O. Translating Embeddings for Modeling Multi-relational Data. NeurIPS 2013.
- Brody, S., Alon, U., Yahav, E. How Attentive are Graph Attention Networks? ICLR 2022.
- Bruna, J., Zaremba, W., Szlam, A., LeCun, Y. Spectral Networks and Locally Connected Networks on Graphs. ICLR 2014.
- Busbridge, D., Sherburn, D., Cavallo, P., Hammerla, N. Y. Relational Graph Attention Networks. arXiv:1904.05811, 2019.
- Defferrard, M., Bresson, X., Vandergheynst, P. Convolutional Neural Networks on Graphs with Fast Localized Spectral Filtering. NeurIPS 2016.
- Dettmers, T., Minervini, P., Stenetorp, P., Riedel, S. Convolutional 2D Knowledge Graph Embeddings. AAAI 2018.
- Galkin, M., Yuan, X., Mostafa, H., Tang, J., Zhu, Z. Towards Foundation Models for Knowledge Graph Reasoning. ICLR 2024.


---

<!-- _class: refs -->
<!-- _footer: '' -->
<!-- _paginate: false -->

# References (2/5)


- Gilmer, J., Schoenholz, S. S., Riley, P. F., Vinyals, O., Dahl, G. E. Neural Message Passing for Quantum Chemistry. ICML 2017.
- Hamaguchi, T., Oiwa, H., Shimbo, M., Matsumoto, Y. Knowledge Transfer for Out-of-Knowledge-Base Entities: A Graph Neural Network Approach. IJCAI 2017.
- Hamilton, W. L., Ying, R., Leskovec, J. Inductive Representation Learning on Large Graphs. NeurIPS 2017.
- Hamilton, W. L., Ying, R., Leskovec, J. Representation Learning on Graphs: Methods and Applications. IEEE Data Engineering Bulletin, 2017.
- Hammond, D. K., Vandergheynst, P., Gribonval, R. Wavelets on Graphs via Spectral Graph Theory. Applied and Computational Harmonic Analysis, 2011.
- Kipf, T. N., Welling, M. Semi-Supervised Classification with Graph Convolutional Networks. ICLR 2017.
- Li, J., Shomer, H., Ding, J., Wang, Y., Ma, Y., Shah, N., Tang, J., Yin, D. Are Message Passing Neural Networks Really Helpful for Knowledge Graph Completion? ACL 2023.

---

<!-- _class: refs -->
<!-- _footer: '' -->


# References (3/5)


- Kipf, T. N., Welling, M. Semi-Supervised Classification with Graph Convolutional Networks. ICLR 2017.
- Li, J., Shomer, H., Ding, J., Wang, Y., Ma, Y., Shah, N., Tang, J., Yin, D. Are Message Passing Neural Networks Really Helpful for Knowledge Graph Completion? ACL 2023.
- Li, Q., Han, Z., Wu, X.-M. Deeper Insights into Graph Convolutional Networks for Semi-Supervised Learning. AAAI 2018.
- Marcheggiani, D., Titov, I. Encoding Sentences with Graph Convolutional Networks for Semantic Role Labeling. EMNLP 2017.
- Nathani, D., Chauhan, J., Sharma, C., Kaul, M. Learning Attention-based Embeddings for Relation Prediction in Knowledge Graphs. ACL 2019.
- Nickel, M., Rosasco, L., Poggio, T. Holographic Embeddings of Knowledge Graphs. AAAI 2016.
- Ruffinelli, D., Broscheit, S., Gemulla, R. You CAN Teach an Old Dog New Tricks! On Training Knowledge Graph Embeddings. ICLR 2020.





---

<!-- _class: refs -->
<!-- _footer: '' -->

# References (4/5)


- Scarselli, F., Gori, M., Tsoi, A. C., Hagenbuchner, M., Monfardini, G. The Graph Neural Network Model. IEEE Transactions on Neural Networks, 2009.
- Schlichtkrull, M., Kipf, T. N., Bloem, P., van den Berg, R., Titov, I., Welling, M. Modeling Relational Data with Graph Convolutional Networks. ESWC 2018.
- Shang, C., Tang, Y., Huang, J., Bi, J., He, X., Zhou, B. End-to-End Structure-Aware Convolutional Networks for Knowledge Base Completion. AAAI 2019.
- Shuman, D. I., Narang, S. K., Frossard, P., Ortega, A., Vandergheynst, P. The Emerging Field of Signal Processing on Graphs. IEEE Signal Processing Magazine, 2013.
- Sun, Z., Deng, Z.-H., Nie, J.-Y., Tang, J. RotatE: Knowledge Graph Embedding by Relational Rotation in Complex Space. ICLR 2019.
- Sun, Z., Vashishth, S., Sanyal, S., Talukdar, P., Yang, Y. A Re-evaluation of Knowledge Graph Completion Methods. ACL 2020.
- Teru, K. K., Denis, E., Hamilton, W. L. Inductive Relation Prediction by Subgraph Reasoning. ICML 2020.

---

<!-- _class: refs -->
<!-- _footer: '' -->

# References (5/5)



- Trouillon, T., Welbl, J., Riedel, S., Gaussier, É., Bouchard, G. Complex Embeddings for Simple Link Prediction. ICML 2016.
- Vashishth, S., Sanyal, S., Nitin, V., Talukdar, P. Composition-based Multi-Relational Graph Convolutional Networks. ICLR 2020.
- Veličković, P., Cucurull, G., Casanova, A., Romero, A., Liò, P., Bengio, Y. Graph Attention Networks. ICLR 2018.
- Wang, H., Ren, H., Leskovec, J. Relational Message Passing for Knowledge Graph Completion. KDD 2021.
- Wang, X., Ji, H., Shi, C., Wang, B., Ye, Y., Cui, P., Yu, P. S. Heterogeneous Graph Attention Network. WWW 2019.
- Xu, K., Hu, W., Leskovec, J., Jegelka, S. How Powerful are Graph Neural Networks? ICLR 2019.
- Yang, B., Yih, W., He, X., Gao, J., Deng, L. Embedding Entities and Relations for Learning and Inference in Knowledge Bases. ICLR 2015.