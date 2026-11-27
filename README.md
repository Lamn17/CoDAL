## CoDAL

CoDAL (`codal`) keeps CEC's class-wise top-N prior correction, builds its image
branch from a fixed zero-shot posterior, and scores reducible uncertainty as
cross-modal disagreement discounted by shared ambiguity. Batches maximize
conditional facility-location coverage beyond the labeled set.

Run it with one of the included learner configs:

```bash
uv run python main.py --config configs/codal/coop.yaml
```

CoDAL exposes only `codal_N: 10`, CEC's class-wise top-N prior estimate.
Prototype shrinkage is fixed to one pseudo-count. There is no beta, rho,
K-means, or medoid hyperparameter.

The image temperature is fitted automatically by entropy matching each round;
it is not an additional configuration parameter.
