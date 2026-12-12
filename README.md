# Fashion Without a Designer — RK2 Final Project, Variant 7

**Course:** Machine Learning II (SFT6540) · **Data:** Fashion-MNIST (Zalando, public, 70 000 product images, 10 categories)

> **Thesis to defend:** *A generator's creativity is interpolation inside its training set.*

An online shop wants to (1) discover style groups in its catalogue, (2) generate new design ideas, (3) know who its data
leaves out, and (4) serve a style recommender. Every number below is produced by the code in this repository
(fixed seeds, mean ± std over 5 runs where randomness matters, 95 % bootstrap intervals for fairness metrics).

## Key results (all from `results/*.json`)

| Stage | Result |
|---|---|
| 1 Clustering | k = 3 chosen by 3 of 5 criteria (elbow, silhouette, Davies–Bouldin); clusters = *upper-body garments / footwear / long narrow items*. K-Means stability over 20 bootstraps: ARI 0.94 ± 0.03 (k = 3) vs 0.66 ± 0.09 (k = 10). |
| 1 Null-model trap | A single Gaussian with the same covariance gives silhouette 0.175 and bootstrap ARI 0.97 at k = 2: high-looking scores mean nothing without a null. At k = 3 real data beats the null (ARI 0.94 vs 0.69). |
| 1 DR | t-SNE perplexity 5 → 100: silhouette of true classes 0.10 → 0.17; trustworthiness ≈ 0.99 for all (local structure only). |
| 2 VAE β-sweep | β 0.5 → 8: KL 16.3 → 4.4, active units 7.8 → 4, FID 109 → 157 (5 seeds each). |
| 2 cGAN vs CVAE | Fashion-FID 31 ± 13 vs 103 ± 4; class consistency 0.87 vs 0.74; diversity ratio 0.67 vs 0.84 (partial mode collapse in cGAN); NDB 39/50 vs 41/50 (real data: 0/50). |
| 2 TSTR | Accuracy on real test: real 0.848 ± 0.011, CVAE 0.723 ± 0.016, cGAN 0.576 ± 0.019. |
| 2 Privacy | 0 % (cGAN) / 0.7 % (CVAE) of samples closer to a training image than the 1 % closest real held-out image. |
| 3 Fairness | Minority-style recall gap 5.5 pts (95 % CI 3.9–7.2); dark-garment gap 2.6 pts (1.1–4.1); worst subgroup Shirt × minority style 0.44 (0.37–0.51). Proxy: ink coverage, AUC 0.81. cGAN generates the minority style ×0.88 of its real share. |
| 3 Mitigation | Reweighing α = 1.5: gap 7.8 → 2.4 pts for −0.24 pts accuracy (5 seeds). |
| 4 Drift | No false alarms on clean batches (PSI 0.016); darker studio PSI 3.3 with no accuracy loss; flat-lay photos accuracy 0.09 caught by prediction PSI 2.3; taxonomy change (concept drift) invisible to PSI. |


## Repository layout

```
src/fashionlab/
  data.py                 loading + interpretable image statistics (ink, brightness, width, height, aspect, texture)
  models.py               VAE / CVAE, conditional GAN (projection discriminator, spectral norm), CNN
  train.py                training loops and generation helpers
  metrics.py              Fashion-FID, NDB, diversity ratio, nearest-neighbour distances, bootstrap CI, PSI, KS
  stage1_unsupervised.py  EDA, K-Means/GMM/Ward, PCA/t-SNE/UMAP, k selection, bootstrap ARI, profiles, null model
  stage2_generative.py    VAE beta sweep, latent space, interpolation, cGAN vs CVAE, mode collapse, TSTR, privacy
  stage3_fairness.py      style/tone groups, fairness metrics + CIs, intersectional groups, proxy, reweighing curve
  build_api_model.py      builds a versioned model bundle models/<version>/
  drift.py                drift simulation (PSI + KS) for 5 scenarios + gradual drift
  tracking.py             MLflow logging (SQLite backend: mlflow.db)
api/main.py               FastAPI: GET /health, POST /predict (Pydantic validation)
tests/                    pytest: API contract, validation, metrics, models
notebooks/RK2_variant7.ipynb   walk-through of all results (loads results/*.json and figures)
results/                  stage*.json (all numbers) and figures/
models/v1, models/v2      deployable bundles (committed, ~4 MB each); models/CURRENT = active version
MODEL_CARD.md             one-page model card for the recommender
Dockerfile, .github/workflows/ci.yml
```

## How to run

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt && pip install -e .

bash scripts/run_all.sh          # full reproduction, ~2 h on a 2-core CPU
# or stage by stage:
python -m fashionlab.stage1_unsupervised
python -m fashionlab.stage2_generative
python -m fashionlab.stage3_fairness
python -m fashionlab.build_api_model --version v1
python -m fashionlab.drift --version v1
# each stage also has --quick (tiny smoke run, used while developing)

mlflow ui --backend-store-uri sqlite:///mlflow.db   # browse all logged runs
```

### API

```bash
uvicorn api.main:app --reload                       # local
docker build -t fashion-api . && docker run -p 8000:8000 fashion-api
curl localhost:8000/health
curl -X POST localhost:8000/predict -H 'Content-Type: application/json' \
     -d '{"image": [0.0, ...784 values in [0,1]...], "top_k": 5}'
```

`/predict` returns the category, confidence, top-3 probabilities, the style group (Stage 1 clusters), the `top_k` most
similar catalogue items (cosine similarity of CNN embeddings) and a `low_confidence` flag (< 0.6).
Invalid input (wrong length, negative or out-of-range pixels, NaN, `top_k` outside 1–20) is rejected with HTTP 422.

### CI (GitHub Actions)

`lint` (ruff) → `test` (pytest, 20 tests) → `build` (docker build + container smoke test of `/health` and `/predict`).
**What it does not check:** model quality on new data, fairness regressions, drift, or that the research
scripts still reproduce the numbers (too slow for CI; run `scripts/run_all.sh` before a release).

## Rollback plan

Model bundles are immutable and versioned in `models/<version>/` (weights, catalogue, drift reference, metadata with
data hash and metrics). Each Docker image is tagged with the git SHA. Every training run is logged in MLflow.

1. **Trigger.** Roll back when any of these holds: `/health` fails; error rate > 1 %; drift monitor `ALERT`
   (PSI > 0.2) together with a drop of accuracy on the weekly labelled sample by > 3 points; the share of
   `low_confidence` answers doubles; or a fairness regression (minority-style recall falls below the previous
   version's 95 % CI).
2. **Act (≤ 5 minutes).** Restart with the last good bundle: `docker run -e MODEL_VERSION=v1 ...`
   (or `echo v1 > models/CURRENT` and restart, or redeploy the previous image tag). No retraining is needed.
3. **Verify.** `/health` reports the old version; run the smoke test from CI; compare the PSI and
   `low_confidence` rate on the next window.
4. **Investigate.** Decide whether the alert is *data drift* (inputs changed — e.g. new studio lighting: fix the
   pipeline or retrain on new images) or *concept drift* (the mapping changed — e.g. a taxonomy change: relabel and
   retrain). PSI only sees the first kind; the second needs labelled feedback.
5. **Record.** Write the incident and the decision in the changelog; a new version goes live only after it passes CI
   and beats the old version on the held-out half and on the fairness metrics.

## Use of AI tools

The code structure and parts of the implementation were drafted with an AI assistant (Claude) and then run, checked
and edited by me. All experiments were executed from this repository and every number comes from `results/*.json`.
<!-- edit this statement to describe exactly how you used it -->
