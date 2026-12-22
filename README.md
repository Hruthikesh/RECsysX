# RecSysX · Movie recommendation with graph learning

**+8.3% relative Recall@20 over hybrid retrieval** on 881 MovieLens-1M test users.
The hybrid model scored **0.1224** and the final pipeline scored **0.1325**.
The absolute gain was **0.0101** (paired 95% CI **[0.0060, 0.0145]**).

[Try the demo](#interactive-demo) · [Architecture](#architecture) · [Temporal leakage](#temporal-leakage-investigation) · [Latency](#latency-benchmark) · [Research report](REPORT.md)

| Stage | Recall@20 | NDCG@10 | Genre diversity@10 |
|---|---:|---:|---:|
| Hybrid retrieval (three-seed mean) | 0.1224 | 0.3191 | 0.647 |
| Hybrid + temporal XGBoost (seed 42) | 0.1329 | 0.3296 | 0.670 |
| Hybrid + temporal XGBoost + MMR (seed 42) | **0.1325** | **0.3283** | **0.701** |

The relative gain is `(0.132486 / 0.122378 − 1) × 100`. The comparison uses the
[reported model averages](results/tables/final_results.csv) and
[paired user results](results/tables/significance_tests.csv). The interval captures
user variation. Repeating the entire ranking pipeline across seeds remains future work.
Warm users gained the most (+0.0160). For the 73 sparse users the difference was
−0.0020 and the interval included zero.

## Interactive demo

[Download demo.html](https://github.com/Hruthikesh/RECsysX/raw/refs/heads/main/demo.html)
and open the saved file in a browser, or open [demo.html](demo.html) from a clone.
It replays predictions from trained checkpoints offline. No installation or account is needed.

1. Select sparse user **663**. Compare the top ten across Hybrid, XGBoost and MMR.
   Hits rise from **4 → 5 → 6**. The arrows show each movie’s previous and current rank.
2. Switch to cold user **3**. Hits fall from **4 → 3 → 3**. The average gain does
   not guarantee a better list for every viewer.

With [trained artifacts](#evaluation), run `python scripts/recommend.py --user 663 --k 10`
for live inference. Add `--no-mmr` to isolate the ranker. To regenerate the browser
snapshot, run `python scripts/build_demo.py` after reranking. The script also accepts
`--users` followed by internal test user indices and replaces the embedded predictions.

## Architecture

```mermaid
flowchart TD
  A["MovieLens-1M · ratings and metadata"] --> B["Time split and Parquet snapshot"]
  B --> C["Hybrid LightGCN · IDs and content"]
  B --> D["Historical features and model scores"]
  B --> E["Earlier window for ranker training"]
  C --> F["FAISS IndexFlatIP · 64 dimensions"]
  U["Viewer ID"] --> H["History from memory or PostgreSQL"]
  H -->|Filter rated movies| F
  F -->|200 unseen candidates| G["Build 32 features per movie"]
  D --> G
  G --> X["XGBoost LambdaMART"]
  E -->|Fitted ranker| X
  X --> M["MMR · genre similarity · λ = 0.9"]
  M --> L["Top 10 for demo · Top 20 for evaluation"]
```

## Why LightGCN, XGBoost and MMR?

- **LightGCN finds plausible movies.** It propagates preferences through shared likes.
  LightGCN alone beat MF-BPR by 0.0066 Recall@20. The selected hybrid adds content
  to ID embeddings before propagation. Its small lead over plain LightGCN was
  statistically inconclusive. Exact FAISS search works well for just 3,706 movies.
- **XGBoost orders the shortlist.** LambdaMART learns which combinations of retrieval
  rank, model scores, popularity and genre affinity matter within a viewer’s candidates.
  On the same seed and candidates, temporal ranking raised Recall@20 from 0.1209 to 0.1329.
  It cannot recover a film outside the shortlist.
- **MMR considers the whole list.** Two individually relevant movies can have nearly
  identical genres. Each successive pick gets a penalty for its strongest similarity
  to an earlier pick. Validation selected λ = 0.9 under a 2% NDCG@10 loss budget.
  On test, diversity rose from 0.670 to 0.701 while NDCG@10 fell by 0.4% relative.

## Overview

- 11 recommenders trained and evaluated with one shared protocol: popularity (3 variants),
  ItemKNN, MF-BPR, two-tower, Node2Vec, GraphSAGE, GAT, LightGCN and a hybrid content + graph GNN
- global cutoff with a separate ranker leakage investigation, results reported per user group (warm / sparse / cold), 3 seeds
  and paired significance tests
- cold-start experiments: users without history, simulated new items, and new users who reveal
  k = 0..10 ratings
- a sparsity experiment with 100 / 50 / 20 / 10% of the training data
- FAISS retrieval (exact, IVF, HNSW), rankers (logistic regression, XGBoost LambdaMART, listwise
  MLP), MMR diversity re-ranking, exposure analysis, error analysis
- [experiment tables](results/tables) and [run logs](results/logs) support the reported results

## Problem

Top-K recommendation from implicit feedback: a rating of 4-5 stars counts as a positive. Using
only what happened before a cutoff date, the system recommends 20 movies per user that the user
has not rated yet. A list is good if it contains the movies the user liked after the cutoff. On the
user-movie graph this is link prediction: rank the edges that will appear above the ones that
will not.

## Main Question

**Does graph-based representation learning improve recommendation and cold-start performance
compared with conventional collaborative filtering?**

Short answer from the experiments:

- Graph propagation: yes, a little. LightGCN beats MF-BPR by +0.0066 recall@20 (95% CI
  [+0.0030, +0.0103]). The gain is largest for sparse users.
- Learned message passing: no. GraphSAGE and GAT end up at MF level.
- Sparse data: the graph models lose less. With 10% of the training data MF keeps 78% of its
  recall, LightGCN 83%, GAT 86% and the hybrid 88%.
- Cold-start: nothing beats demographic popularity for users with no history. For new items
  only content helps.

## Dataset

[MovieLens-1M](https://grouplens.org/datasets/movielens/1m/): 1,000,209 ratings from 6,040 users
on 3,706 movies (2000-2003), with user demographics and movie genres, year and title. It was
chosen over the alternatives for these reasons:

- ML-100K is too small for the sparsity and per-group results.
- ML-25M does not fit repeated full-graph GAT training on a 6 GB GPU.
- Amazon/Yelp-style datasets have no usable item metadata in the common versions, or become
  extremely sparse after the usual k-core filtering.

The license does not allow redistribution, so the data is downloaded by a script. Details are in
[data/README.md](data/README.md).

## EDA

Notebook: [01_eda.ipynb](notebooks/01_eda.ipynb). Two findings shaped the project.

- Long tail. The top 20% of movies receive 65% of the ratings, and 446 movies have fewer than
  10.
- Burst behaviour. 63% of the users gave all their ratings within 24 hours of their first one.
  A plain train/val/test split on time would validate on brand-new users and test on long-term
  users. The split is therefore one global time cutoff (the 80% quantile, 2 Dec 2000), with the
  users active after it divided into disjoint validation and test users. There are 881 of each;
  the test users are 487 warm, 73 sparse and 321 cold.

![ratings over time and burst behaviour](results/figures/eda_ratings_time.png)

## Feature Engineering

- Content vectors are the inputs of the two-tower and hybrid models:
  - movies: 18 genres + year + decade + a 16-d SVD of the title tf-idf
  - users: one-hot gender, age, occupation and zip region
- 32 ranking features per (user, candidate): user activity, pickiness, recency, genre entropy
  and mainstreamness; item popularity (all-time and last 30 days), smoothed rating and year; the
  scores of every trained model; genre affinity; popularity and year gaps.
- No leakage: all statistics use only pre-cutoff ratings. A unit test changes every post-cutoff
  rating and checks that no feature moves.

## Models

| model | idea | file |
|---|---|---|
| Popularity (all-time / last 7 days / per gender x age) | non-personalised baselines | `models/popularity.py` |
| ItemKNN | item-item cosine on co-likes, no training | `models/itemknn.py` |
| MF-BPR | user/item embeddings, BPR loss, sampled negatives | `models/mf.py` |
| Two-Tower | id + feature towers, in-batch softmax with logQ correction | `models/two_tower.py` |
| Node2Vec | biased random walks + skip-gram on the user-item graph | `models/node2vec.py` |
| GraphSAGE | mean-aggregation GNN, BPR link prediction | `models/gnn.py` |
| GAT | attention GNN, same training | `models/gnn.py` |
| LightGCN | weight-free normalised propagation, same training (added after the GNN diagnostics) | `models/gnn.py` |
| Hybrid | LightGCN propagation with id embedding + content projection | `models/gnn.py` |

All embedding models use 64 dimensions. Each has an "unknown user" embedding trained through id
dropout, so users without history get a learned representation instead of a random one.

## Latency benchmark

The [original experiment](REPORT.md) used an **Intel Core i5-13450HX laptop CPU**.
The project setup was Windows 11 and Python 3.11. The RTX 3050 was used for training.
The historical timing files do not record exact runtime builds or thread counts.

| History source | Requests | Mean | p95 |
|---|---:|---:|---:|
| [In memory](results/tables/final_pipeline_latency.json) | 200 | 18.7 ms | 22.3 ms |
| [PostgreSQL](results/tables/final_pipeline_latency_db.json) | 200 | 19.2 ms | 22.8 ms |

[The benchmark](scripts/evaluate_pipeline.py) samples test users without replacement
(seed 0) and processes one request at a time with models already loaded. It measures
history lookup, exact search and filtering, feature construction, XGBoost and MMR
for 200 candidates and ten outputs. The [timer](src/recsysx/pipeline.py) stops before
score formatting. Startup, HTTP, queueing and database writes are outside the measurement.
Features and ranking account for about 15.2 ms of the 18.7 ms in-memory mean.

After [training and evaluation](#evaluation), run `python scripts/evaluate_pipeline.py`
or add `--use-db` after loading PostgreSQL. Each run updates the corresponding JSON
above with stage timings, OS, processor information, package versions and sampling settings.

## Retrieval

Candidate recall on the test users with exact FAISS search
([retrieval_results.csv](results/tables/retrieval_results.csv)):

<!-- table:retrieval -->
| Retriever | Recall@50 | Recall@100 | Recall@200 | Recall@500 | Cold users Recall@200 | ms/query (N=200) |
|---|---|---|---|---|---|---|
| MF-BPR | 0.214 | 0.326 | 0.478 | 0.708 | 0.454 | 0.28 |
| Two-Tower | 0.222 | 0.335 | 0.489 | 0.723 | 0.482 | 0.32 |
| Node2Vec | 0.201 | 0.301 | 0.429 | 0.638 | 0.464 | 0.32 |
| GraphSAGE | 0.208 | 0.313 | 0.468 | 0.703 | 0.457 | 0.31 |
| GAT | 0.225 | 0.329 | 0.475 | 0.713 | 0.456 | 0.37 |
| LightGCN | 0.225 | 0.333 | 0.480 | 0.715 | 0.453 | 0.33 |
| Hybrid (id+content+graph) | 0.220 | 0.335 | 0.482 | 0.715 | 0.477 | 0.30 |
<!-- /table:retrieval -->

Notes on retrieval:

- The candidate generator limits everything downstream. About 48% of a user's future positives
  are among the 200 candidates. For movies outside the 20% most popular, the retriever is the
  bottleneck: 94% of the mid-popularity test positives are never retrieved.
- Exact search is the right index here. It takes 0.3 ms per query. With 3.7k movies,
  IVF/HNSW only lose recall (IVF with nprobe 16 finds 82% of the exact top 200) or are slower
  (HNSW 0.8 ms).

![retrieval](results/figures/retrieval_recall_latency.png)

## Ranking

The rankers below are trained on validation users (80% to fit, 20% to choose the ranker and N):

<!-- table:ranking -->
| N | Ranker | Val. recall@20 (selection) | Test recall@20 | Test NDCG@10 | Test NDCG@20 | Cold users R@20 |
|---|---|---|---|---|---|---|
| 50 | retrieval only | 0.1053 | 0.1209 | 0.3201 | 0.3004 | 0.1151 |
| 50 | logreg | 0.1138 | 0.1240 | 0.3319 | 0.3093 | 0.1176 |
| 50 | xgb | 0.1179 | 0.1305 | 0.3368 | 0.3155 | 0.1192 |
| 50 | neural | 0.1205 | 0.1304 | 0.3243 | 0.3089 | 0.1179 |
| 100 | retrieval only | 0.1053 | 0.1209 | 0.3201 | 0.3004 | 0.1151 |
| 100 | logreg | 0.1182 | 0.1260 | 0.3288 | 0.3094 | 0.1182 |
| 100 | xgb | 0.1249 | 0.1380 | 0.3406 | 0.3197 | 0.1191 |
| 100 | neural | 0.1254 | 0.1391 | 0.3292 | 0.3119 | 0.1203 |
| 200 | retrieval only | 0.1053 | 0.1209 | 0.3201 | 0.3004 | 0.1151 |
| 200 | logreg | 0.1198 | 0.1257 | 0.3258 | 0.3063 | 0.1166 |
| 200 | xgb | 0.1315 | 0.1434 | 0.3488 | 0.3274 | 0.1205 |
| 200 | neural | 0.1281 | 0.1403 | 0.3309 | 0.3142 | 0.1179 |
<!-- /table:ranking -->

XGBoost on 200 candidates was selected and raised test recall@20 from 0.1209 to 0.1434.

### Temporal leakage investigation

**Why question 0.1434?** Validation and test users were disjoint, but their labels
covered the same future period. A ranker could learn which releases became popular
after the prediction date. Release year and recent popularity ranked immediately
behind retrieval rank in [feature importance](results/tables/ranking_feature_importance.csv).
That pattern prompted a timing check. Feature importance alone cannot establish leakage.

**What changed?** [The temporal experiment](scripts/run_ranking_temporal.py) moved
the training clock back while holding the test candidates and features fixed.

| Time | Allowed use |
|---|---|
| Before T0 (70th percentile) | Retrain eight scoring models and build histories and features as of T0. |
| T0 inclusive to T exclusive (80th percentile) | Use likes as ranker labels, holding out 20% of these users for early stopping. |
| At T (2 Dec 2000) | Freeze the ranker and score candidates built from the normal pre-T snapshot. |
| From T onward | Evaluate future likes on held-out test users. |

**What survived?** In the [seed-42 comparison](results/tables/ranking_temporal_check.csv),
retrieval scored 0.1209. Before MMR, the same-period ranker scored 0.1434 and the
temporal ranker scored 0.1329. About **53% of the apparent gain remained**.
The earlier window also changes the training population and data volume, so the
0.0105 gap cannot be attributed entirely to leakage. The final result uses the
temporal ranker followed by MMR.

The ranker fit excludes post-T labels. Model settings, epoch budgets and pipeline
choices still draw on the main validation experiment. A fully prospective estimate
would repeat selection inside each historical window. Tests cover
[boundary timestamps](tests/test_temporal_window.py) and
[feature invariance to future ratings](tests/test_ranking_rerank.py).

## Graph ML

Getting the GNNs to work took most of the debugging time. The full log is in
[gnn_training_diagnostics.txt](results/logs/gnn_training_diagnostics.txt).

- Early stopping was too impatient. GraphSAGE first looked like popularity: its validation
  curve is flat for many epochs before it improves. Patience was raised from 10 to 20 for MF, the
  two-tower model and the GNNs.
- Cold users broke GAT. Logging the validation metric per user group showed that warm users
  got better while cold users fell from 0.11 to 0.004 recall@20. The "unknown user" embedding was
  trained with the users' edges still in the graph, while a real cold user has none. The fix
  removes the dropped users' edges during training (`cold_simulation`). It is kept as an ablation.
- Over-smoothing. The graph is extremely dense at two hops: a typical user shares a liked movie
  with 4,915 of 5,395 other users. Propagating genre profiles with mean aggregation makes users
  almost identical after three steps (mean cosine 0.986). Every GNN picked 1 layer in tuning, and
  with longer patience 2 layers were about equal.
- Learned transforms vs. propagation. LightGCN (no weights, no nonlinearity) was added to
  separate the two. It beats MF, while GraphSAGE and GAT do not.
- Node2Vec. It is significantly worse than MF, and its link-prediction AUC on sparse users is
  0.30, worse than random.

![depth](results/figures/gnn_depth_comparison.png)

## Cold-Start

Recall@20 per user group (mean ± std over 3 seeds):

<!-- table:user_groups -->
| Model | warm (n=487) | sparse (n=73) | cold (n=321) |
|---|---|---|---|
| Popularity | 0.0927 | 0.0900 | 0.1144 |
| Popularity (recent) | 0.1116 | 0.0895 | 0.1171 |
| Popularity (demographic) | 0.1055 | 0.0983 | 0.1188 |
| ItemKNN | 0.1081 | 0.1161 | 0.1144 |
| MF-BPR | 0.1168 ± 0.0034 | 0.1067 ± 0.0053 | 0.1122 ± 0.0012 |
| Two-Tower | 0.1209 ± 0.0030 | 0.1314 ± 0.0096 | 0.1098 ± 0.0010 |
| Node2Vec | 0.1096 ± 0.0076 | 0.0174 ± 0.0088 | 0.1152 ± 0.0007 |
| GraphSAGE | 0.1115 ± 0.0004 | 0.1119 ± 0.0040 | 0.1136 ± 0.0028 |
| GAT | 0.1150 ± 0.0031 | 0.1131 ± 0.0025 | 0.1123 ± 0.0003 |
| LightGCN | 0.1249 ± 0.0036 | 0.1327 ± 0.0018 | 0.1121 ± 0.0011 |
| Hybrid (id+content+graph) | 0.1262 ± 0.0046 | 0.1350 ± 0.0107 | 0.1138 ± 0.0017 |
<!-- /table:user_groups -->

New items (10% of the movies removed from training, all models retrained):

<!-- table:item_cold -->
| Model | Recall@20 among new items | NDCG@20 among new items | Recall@100 of new items, full catalog | Share of new items in top-20 | Overall recall@20 |
|---|---|---|---|---|---|
| Popularity | 0.0358 | 0.0218 | 0.0000 | 0.000 | 0.0975 |
| ItemKNN | 0.0358 | 0.0218 | 0.0000 | 0.000 | 0.1082 |
| MF-BPR | 0.0483 | 0.0306 | 0.0000 | 0.000 | 0.1140 |
| Two-Tower | 0.1260 | 0.0796 | 0.0380 | 0.047 | 0.1073 |
| Node2Vec | 0.0379 | 0.0242 | 0.0087 | 0.035 | 0.0995 |
| GraphSAGE | 0.0373 | 0.0279 | 0.0000 | 0.000 | 0.1071 |
| GAT | 0.0437 | 0.0280 | 0.0000 | 0.000 | 0.1123 |
| LightGCN | 0.0507 | 0.0386 | 0.0000 | 0.000 | 0.1154 |
| Hybrid (id+content+graph) | 0.1356 | 0.1064 | 0.0017 | 0.000 | 0.1185 |
| Content + graph (no id) | 0.1104 | 0.0701 | 0.0021 | 0.001 | 0.1101 |
| Content only | 0.0995 | 0.0619 | 0.0001 | 0.002 | 0.0937 |
<!-- /table:item_cold -->

New users revealing k ratings (recall@20, same users and targets for every k):

<!-- table:onboarding -->
| Model | k=0 | k=1 | k=3 | k=5 | k=10 |
|---|---|---|---|---|---|
| Popularity | 0.0986 | 0.0986 | 0.0986 | 0.0986 | 0.0986 |
| Popularity (demographic) | 0.1007 | 0.1007 | 0.1007 | 0.1007 | 0.1007 |
| ItemKNN | 0.0986 | 0.0741 | 0.0847 | 0.0992 | 0.1260 |
| MF-BPR | 0.0951 | 0.0812 | 0.0871 | 0.1006 | 0.1214 |
| Two-Tower | 0.0959 | 0.0738 | 0.0810 | 0.0966 | 0.1221 |
| Node2Vec | 0.0976 | 0.0781 | 0.0804 | 0.1026 | 0.1241 |
| GraphSAGE | 0.0997 | 0.0657 | 0.0947 | 0.1081 | 0.1193 |
| GAT | 0.0951 | 0.0812 | 0.0859 | 0.1099 | 0.1264 |
| LightGCN | 0.0957 | 0.0933 | 0.0933 | 0.0956 | 0.1007 |
| Hybrid (id+content+graph) | 0.0975 | 0.0980 | 0.0970 | 0.1012 | 0.1056 |
<!-- /table:onboarding -->

- No history. For users without history no model beats demographic popularity (0.119).
- New movies. Only the content models can rank new movies (hybrid 0.136, two-tower 0.126 among
  new movies). No model gets new movies into the top of the full ranking.
- New users with a few ratings.
  - One revealed rating makes the personalized models *worse* than popularity.
  - At 10 ratings the inductive GAT (0.126) and ItemKNN (0.126) are best.
  - LightGCN barely reacts to new edges: its normalisation keeps the new user's vector at cosine
    0.993 with the cold vector.

![onboarding](results/figures/cold_start_onboarding.png)

## Sparse Interaction Analysis

Recall@20 when only part of the training positives is available (3 seeds):

<!-- table:sparsity -->
| Model | 100% | 50% | 20% | 10% | kept at 10% |
|---|---|---|---|---|---|
| Popularity | 0.1004 | 0.1014 ± 0.0006 | 0.1000 ± 0.0004 | 0.0982 ± 0.0022 | 98% |
| ItemKNN | 0.1110 | 0.1074 ± 0.0017 | 0.0955 ± 0.0021 | 0.0823 ± 0.0033 | 74% |
| MF-BPR | 0.1143 ± 0.0023 | 0.1106 ± 0.0012 | 0.0974 ± 0.0034 | 0.0888 ± 0.0050 | 78% |
| Two-Tower | 0.1177 ± 0.0027 | 0.1130 ± 0.0019 | 0.1012 ± 0.0034 | 0.0960 ± 0.0015 | 82% |
| Node2Vec | 0.1040 ± 0.0043 | 0.0992 ± 0.0024 | 0.0886 ± 0.0013 | 0.0755 ± 0.0034 | 73% |
| GraphSAGE | 0.1123 ± 0.0010 | 0.0994 ± 0.0042 | 0.0995 ± 0.0019 | 0.0958 ± 0.0027 | 85% |
| GAT | 0.1139 ± 0.0017 | 0.1121 ± 0.0026 | 0.1043 ± 0.0040 | 0.0975 ± 0.0015 | 86% |
| LightGCN | 0.1209 ± 0.0016 | 0.1163 ± 0.0023 | 0.1091 ± 0.0015 | 0.0999 ± 0.0011 | 83% |
| Hybrid (id+content+graph) | 0.1224 ± 0.0025 | 0.1166 ± 0.0026 | 0.1116 ± 0.0015 | 0.1072 ± 0.0021 | 88% |
<!-- /table:sparsity -->

- The GNNs lose the least. MF loses 22% and ItemKNN 26% of their recall at 10%;
  GraphSAGE, GAT, LightGCN and the hybrid lose 12-17%. Node2Vec, which has no recommendation loss,
  loses 27%.
- Popularity is hard to beat with little data. At 10% only the hybrid and LightGCN are still
  above popularity.

![sparsity](results/figures/sparsity_curve.png)

## Diversity

MMR re-ranking on the final ranker's top 200 candidates, operating point picked on validation
users:

- Genre similarity, lambda = 0.9 (selected): genre diversity@10 0.670 -> 0.701 for -0.4%
  NDCG@10.
- Stronger lambda gets expensive: lambda = 0.5 reaches 0.870 diversity but costs 12% NDCG.
- MF-embedding similarity hardly changes genre diversity but raises coverage (0.098 -> 0.168)
  and novelty at lambda = 0.5, for -6.6% NDCG.

Exposure is very concentrated for every model. Test users actually liked 2,980 different movies
(Gini 0.70). The models show 97-779 movies in their top-10 lists (Gini 0.94-0.99), and the
learned ranker narrows the lists further.

![diversity trade-off](results/figures/diversity_tradeoff.png)

## Results

Test users, mean ± std over 3 seeds for the trained models:

<!-- table:main -->
| Model | Recall@10 | Recall@20 | NDCG@10 | NDCG@20 | Seeds |
|---|---|---|---|---|---|
| Popularity | 0.0601 | 0.1004 | 0.2958 | 0.2726 | 1 |
| Popularity (recent) | 0.0662 | 0.1118 | 0.2947 | 0.2793 | 1 |
| Popularity (demographic) | 0.0664 | 0.1097 | 0.3072 | 0.2873 | 1 |
| ItemKNN | 0.0669 | 0.1110 | 0.3178 | 0.2934 | 1 |
| MF-BPR | 0.0697 ± 0.0022 | 0.1143 ± 0.0023 | 0.3186 ± 0.0035 | 0.2948 ± 0.0031 | 3 |
| Two-Tower | 0.0692 ± 0.0005 | 0.1177 ± 0.0027 | 0.2988 ± 0.0045 | 0.2827 ± 0.0037 | 3 |
| Node2Vec | 0.0616 ± 0.0047 | 0.1040 ± 0.0043 | 0.2832 ± 0.0068 | 0.2637 ± 0.0036 | 3 |
| GraphSAGE | 0.0669 ± 0.0009 | 0.1123 ± 0.0010 | 0.3085 ± 0.0021 | 0.2885 ± 0.0028 | 3 |
| GAT | 0.0667 ± 0.0016 | 0.1139 ± 0.0017 | 0.3066 ± 0.0027 | 0.2861 ± 0.0018 | 3 |
| LightGCN | 0.0712 ± 0.0030 | 0.1209 ± 0.0016 | 0.3183 ± 0.0025 | 0.2982 ± 0.0019 | 3 |
| Hybrid (id+content+graph) | 0.0737 ± 0.0017 | 0.1224 ± 0.0025 | 0.3191 ± 0.0011 | 0.2988 ± 0.0014 | 3 |
<!-- /table:main -->

Final comparison (seed means; latency on CPU, one request at a time, see the report for
definitions):

<!-- table:final -->
| Model | R@5 | R@10 | R@20 | N@5 | N@10 | N@20 | P@10 | Cov@10 | Div@10 | Nov@10 | Cold users R@20 | New items R@20 | Train (s) | Retr. ms | Rank ms | Params |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Popularity | 0.0344 | 0.0601 | 0.1004 | 0.3113 | 0.2958 | 0.2726 | 0.2775 | 0.032 | 0.677 | 1.62 | 0.1144 | 0.0358 | 0 | n/a | n/a | 0 |
| Popularity (recent) | 0.0367 | 0.0662 | 0.1118 | 0.3107 | 0.2947 | 0.2793 | 0.2751 | 0.026 | 0.598 | 1.69 | 0.1171 | n/a | 0 | n/a | n/a | 0 |
| Popularity (demographic) | 0.0384 | 0.0664 | 0.1097 | 0.3252 | 0.3072 | 0.2873 | 0.2866 | 0.046 | 0.670 | 1.71 | 0.1188 | n/a | 0 | n/a | n/a | 0 |
| ItemKNN | 0.0389 | 0.0669 | 0.1110 | 0.3361 | 0.3178 | 0.2934 | 0.2963 | 0.092 | 0.674 | 1.95 | 0.1144 | 0.0358 | 1 | n/a | n/a | 0 |
| MF-BPR | 0.0419 | 0.0697 | 0.1143 | 0.3417 | 0.3186 | 0.2948 | 0.2954 | 0.126 | 0.669 | 1.97 | 0.1122 | 0.0483 | 46 | 0.28 | n/a | 624k |
| Two-Tower | 0.0400 | 0.0692 | 0.1177 | 0.3154 | 0.2988 | 0.2827 | 0.2797 | 0.197 | 0.615 | 2.57 | 0.1098 | 0.1260 | 73 | 0.32 | n/a | 712k |
| Node2Vec | 0.0361 | 0.0616 | 0.1040 | 0.3013 | 0.2832 | 0.2637 | 0.2629 | 0.214 | 0.679 | 2.80 | 0.1152 | 0.0379 | 94 | 0.32 | n/a | 624k |
| GraphSAGE | 0.0395 | 0.0669 | 0.1123 | 0.3312 | 0.3085 | 0.2885 | 0.2860 | 0.166 | 0.653 | 2.22 | 0.1136 | 0.0373 | 68 | 0.31 | n/a | 640k |
| GAT | 0.0393 | 0.0667 | 0.1139 | 0.3319 | 0.3066 | 0.2861 | 0.2847 | 0.208 | 0.649 | 2.36 | 0.1123 | 0.0437 | 115 | 0.37 | n/a | 628k |
| LightGCN | 0.0413 | 0.0712 | 0.1209 | 0.3425 | 0.3183 | 0.2982 | 0.2952 | 0.160 | 0.652 | 2.16 | 0.1121 | 0.0507 | 55 | 0.33 | n/a | 624k |
| Hybrid (id+content+graph) | 0.0427 | 0.0737 | 0.1224 | 0.3416 | 0.3191 | 0.2988 | 0.2960 | 0.151 | 0.647 | 2.16 | 0.1138 | 0.1356 | 42 | 0.30 | n/a | 638k |
| Final pipeline (no MMR) | 0.0468 | 0.0800 | 0.1329 | 0.3472 | 0.3296 | 0.3118 | 0.3056 | 0.098 | 0.670 | 2.06 | 0.1174 | n/a | n/a | 0.76 | 15.2 | n/a |
| Final pipeline + MMR (lambda=0.9) | 0.0467 | 0.0804 | 0.1325 | 0.3477 | 0.3283 | 0.3112 | 0.3039 | 0.095 | 0.701 | 2.05 | 0.1176 | n/a | n/a | 0.76 | 17.9 | n/a |
| Pipeline, same-period ranker (no MMR) | 0.0603 | 0.0932 | 0.1434 | 0.3696 | 0.3488 | 0.3274 | 0.3158 | 0.097 | 0.666 | 2.07 | 0.1205 | n/a | n/a | 0.76 | 15.2 | n/a |
| Pipeline, same-period ranker + MMR (lambda=0.9) | 0.0602 | 0.0930 | 0.1425 | 0.3714 | 0.3467 | 0.3259 | 0.3126 | 0.098 | 0.703 | 2.07 | 0.1201 | n/a | n/a | 0.76 | 17.9 | n/a |
<!-- /table:final -->

- Best single model: the hybrid (0.1224) and LightGCN (0.1209). LightGCN vs. MF is
  significant; hybrid vs. LightGCN is not.
- GraphSAGE and GAT are not distinguishable from MF.
- Strong simple baselines: recent popularity (0.1118) and ItemKNN (0.1110) are within 0.004 of
  MF.
- Final pipeline (hybrid retrieval + temporal XGBoost + MMR): 0.1325 recall@20,
  significantly better than the best single models (+0.0101 over the hybrid, CI [+0.0060, +0.0145],
  and +0.0116 over LightGCN).
  The same pipeline with the validation-trained ranker reaches 0.1425 (optimistic, see Ranking).

![final comparison](results/figures/final_comparison.png)

## Ablations

<!-- table:hybrid -->
| Variant | Recall@20 | NDCG@20 | Warm R@20 | Sparse R@20 | Cold R@20 |
|---|---|---|---|---|---|
| collaborative only (id, no graph) | 0.1140 ± 0.0004 | 0.2890 ± 0.0030 | 0.1159 ± 0.0010 | 0.1162 ± 0.0014 | 0.1107 ± 0.0002 |
| content only (no id, no graph) | 0.0927 ± 0.0020 | 0.2428 ± 0.0046 | 0.0904 ± 0.0031 | 0.0849 ± 0.0069 | 0.0978 ± 0.0009 |
| id + content (no graph) | 0.1120 ± 0.0019 | 0.2796 ± 0.0015 | 0.1141 ± 0.0032 | 0.1194 ± 0.0049 | 0.1071 ± 0.0006 |
| graph only (id + graph) | 0.1209 ± 0.0016 | 0.2982 ± 0.0019 | 0.1249 ± 0.0036 | 0.1327 ± 0.0018 | 0.1121 ± 0.0011 |
| content + graph (no id) | 0.1157 ± 0.0008 | 0.2866 ± 0.0019 | 0.1163 ± 0.0019 | 0.1106 ± 0.0047 | 0.1161 ± 0.0010 |
| hybrid (id + content + graph) | 0.1216 ± 0.0030 | 0.2998 ± 0.0019 | 0.1249 ± 0.0057 | 0.1291 ± 0.0041 | 0.1148 ± 0.0011 |
<!-- /table:hybrid -->

- Graph and content. Message passing adds +0.007 over the same model without it. Content adds
  nothing on top of the graph, except for new items.
- GNN design. Without cold simulation GAT loses 0.04 recall@20 on cold users, and without the
  unknown-user embedding cold users get random lists. Target-edge removal makes no measurable
  difference with 1 layer.
- Ranking. Removing the graph-model scores from the ranker costs 0.004 recall@20, and the ranker
  with only the retrieval score/rank gains nothing.

All ablations: [ablation_results.csv](results/tables/ablation_results.csv). The tables are in
section 25 of the report.

## Error Analysis

- Retrieval is the bottleneck outside the head. 84% of all test positives are not in the
  top 20 of any model. For the final pipeline, 45% of the popular (head) targets are never
  retrieved and 43% are retrieved but ranked below 20. For less popular targets, 94-100% are never
  retrieved.
- The heaviest users (>200 training positives) are among the hardest: their later likes are
  much less popular than their history.
- Narrow-taste users are where personalization pays off. Popularity drops to 0.078 there, while
  the pipeline reaches 0.146.
- One hypothesis that did not hold. GraphSAGE losing to MF on users whose movies are all
  blockbusters is not supported (Spearman -0.01, p = 0.76).

Concrete cases are picked by fixed rules in
[error_examples.md](results/tables/error_examples.md) and
[recommendation_examples.md](results/tables/recommendation_examples.md).

## Limitations

- One dataset with an unusual sign-up burst pattern. MovieLens shows popular movies during
  sign-up, which favours popularity.
- Thin content features: genres, year and title.
- Small sparse group (73 test users).
- Limited tuning: a small coordinate-wise tuning budget, and some experiments use a single
  seed.
- Offline evaluation only. It cannot say whether unrated recommendations would have been
  liked.
- Small catalog. With 3.7k movies, the FAISS experiments test correctness and exact-search
  latency, not large-scale approximate search.

## Project Structure

```
RECsysX/
├── configs/                 base.yaml (paths, split, metrics), models/*.yaml, selected.yaml (tuned)
├── data/                    README.md (dataset doc); raw/ and processed/ are created by the scripts
├── db/                      schema.sql, queries.sql (consistency checks)
├── src/recsysx/
│   ├── data/                download, preprocessing, split, RecData, negative sampling, PostgreSQL
│   ├── features/            ranking features
│   ├── graph/               graph construction and statistics
│   ├── models/              popularity, ItemKNN, MF, two-tower, Node2Vec, GNNs, shared trainer
│   ├── retrieval/           FAISS index + filtering
│   ├── ranking/             LogReg / XGBoost / neural rankers, MMR re-ranking
│   ├── evaluation/          metrics, full-ranking evaluator, link prediction
│   ├── experiments/         experiment suites and the shared run_model()
│   ├── analysis/            EDA, graph and error-analysis helpers
│   ├── pipeline.py          final integrated recommender
│   └── tracking.py          local JSON + optional Weights & Biases logging
├── scripts/                 command-line entry points (see below)
├── notebooks/               01 EDA, 02 graph analysis, 03 results analysis, 04 examples
├── tests/                   pytest (metrics, data, graph, retrieval, ranking, models, PostgreSQL)
├── results/
│   ├── tables/              every CSV / JSON / markdown table
│   ├── figures/             every figure
│   └── logs/                per-run JSON logs, stdout of every suite, GNN diagnostics
└── checkpoints/             trained models (git-ignored, recreated by the scripts)
```

## Setup

Python 3.11, tested on Windows 11 with an RTX 3050 6 GB laptop GPU. Everything also runs on CPU,
just slower. On Linux/macOS, use `source .venv/bin/activate` instead of the Windows activate
script.

```bash
python -m venv .venv
```

```bash
.venv/Scripts/activate
```

```bash
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124
```

```bash
pip install torch_cluster pyg_lib -f https://data.pyg.org/whl/torch-2.5.0+cu124.html
```

```bash
pip install -r requirements.txt
```

```bash
pip install -e .
```

For CPU only, use `https://download.pytorch.org/whl/cpu` and `torch-2.5.0+cpu.html` instead.

PostgreSQL. Set `DATABASE_URL` (e.g. `postgresql://user:pass@localhost:5432/recsysx`) to use an
existing server. Without it, the database scripts start a local server in `.pgdata/` through the
optional `pgserver` package (`pip install pgserver`). That is what I used on a laptop without a
PostgreSQL install. The database holds users, movies and ratings. The final pipeline reads user
histories from it at request time and writes recommendations back. Training reads the Parquet
snapshot instead, because it is faster and needs no server. `scripts/db_check.py` verifies with 13
SQL checks that the two agree, including a full round trip of the ratings table.

Weights & Biases. Optional. Add `--wandb` to the training scripts. Without an account,
`WANDB_MODE=offline` writes the runs to `wandb/`; they can be synced later with `wandb sync`. All
training runs in this repository were logged that way. The local JSON logs in `results/logs/` contain the
same information and are what the tables are built from.

## Training

```bash
python scripts/download_data.py
```

```bash
python scripts/prepare_data.py
```

```bash
python scripts/run_eda.py
```

Train one model. This uses the tuned values from `configs/selected.yaml` and prints validation and
test metrics:

```bash
python scripts/train.py --model mf
```

```bash
python scripts/train.py --model graphsage --set num_layers=2 --train-frac 0.2
```

Experiment suites (each writes `results/tables/<suite>_runs.csv`):

```bash
python scripts/run_experiments.py tune
```

```bash
python scripts/run_experiments.py main
```

The other suites are `gnn_ablation`, `hybrid`, `item_cold`, `sparsity` and `onboarding`. Adding
`--seeds 42 --max-epochs 2` gives a quick check run.

## Evaluation

```bash
python scripts/run_retrieval.py
```

```bash
python scripts/run_ranking.py
```

```bash
python scripts/run_ranking_temporal.py
```

```bash
python scripts/run_reranking.py
```

```bash
python scripts/evaluate_pipeline.py
```

```bash
python scripts/run_analysis.py
```

```bash
python scripts/make_tables.py
```

```bash
python scripts/make_figures.py
```

```bash
python scripts/update_docs.py
```

Recommendations for users from the final pipeline:

```bash
python scripts/recommend.py --user 634 0 --k 10
```

The same through PostgreSQL (load the data, run the checks, then read histories from and write
recommendations to the database):

```bash
python scripts/db_load.py
```

```bash
python scripts/db_check.py
```

```bash
python scripts/recommend.py --user 634 --use-db --to-db --run-id demo
```

Tests:

```bash
python -m pytest -q
```

## Reproducing Results

```bash
bash scripts/run_all.sh
```

This runs everything in order. On the RTX 3050 laptop the training runs took about 3.6 hours in
total (logged wall time), plus roughly 10 minutes for retrieval, ranking and the analysis scripts.
`QUICK=1 bash scripts/run_all.sh` runs the same pipeline with 2 epochs per model and one seed into
`results_quick/`. That only checks that everything runs; the numbers are meaningless.

Seeds are fixed: 42, 43 and 44 for the trained models, and 2024 for the validation/test user split.
GPU kernels are not fully deterministic, so re-runs can differ in the third decimal.

## Future Work

- Richer content. Real item text (plot summaries, tags) for the content tower and the hybrid,
  which is where new items and new users could gain most.
- Better inductive cold-start for LightGCN. For example, a learned weight on the
  revealed-rating neighbourhood, or fold-in on top of propagation.
- Ranker training on a recent rolling window. Repeated over several cutoffs, to get variance
  estimates for the strictly temporal setting.
- A larger dataset (MovieLens-25M or an Amazon category) with mini-batch neighbour sampling, to
  see whether learned message passing pays off when the graph is less dense at two hops.
- A retriever that covers more of the long tail, for example popularity-corrected scores or a
  second candidate source, since the ranker cannot recover what retrieval misses.

## License

Code: MIT ([LICENSE](LICENSE)). MovieLens-1M is under the GroupLens license (research use, no
redistribution); see [data/README.md](data/README.md). Dataset citation: F. Maxwell Harper and
Joseph A. Konstan. 2015. The MovieLens Datasets: History and Context. ACM TiiS 5, 4, Article 19.
