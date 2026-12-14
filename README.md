# Prefix-Cache Observability Lab (v0.4.0)

A test bench for measuring prefix-cache timing signals, eviction boundaries, block-hash-chain invalidation, and tenant-isolation behavior on single-instance LLM servers.

**Preprint:** [Permeable by Default: Prefix Caching, Shared Token-Level Vehicles, and Responsibility for Instantiation](https://zenodo.org/records/24876450) — Efim Mikheev, 2026.

**Dataset:** [Zenodo](https://zenodo.org/records/24867406) — 8 runs, 420 trials.

## What's New in v0.4.0

- **Cost Axis & Amortization:** USD request-cost modeling using configurable `input`, `cache_read`, and `cache_write` rates; session break-even analysis over `K` calls. Modeled cost is an accounting estimate at configured rates, not a provider billing record. Under default rates (`cache_write == input`), the uncached portion of recovery is priced like cold input; total recovery cost equals cold request cost when no cached tokens are read. Enter a higher `cache_write` rate manually to model write premiums.
- **Eviction & Recovery Probe:** Configurable filler-load ladder (`0.0`–`5.0` capacity ratios), with cache normalization enabled by default before every level: at least `1.05x` capacity in unique tokens, intended to evict previous entries under LRU assumptions and an otherwise idle server. Normalization traffic is not logged as a separate trial. Includes `--block-size` sweep (`16`, `32`, `64`, `128`). **Normalized `v0.3+` eviction runs start from a cleared cache and are not directly comparable to unnormalized `v0.2` baseline runs.** Cache clearing is an eviction-based assumption, not an explicit server flush.
- **Block-Hash Mutation & Isolation Controls:** Mutate block `k` to probe cascading hash-chain invalidation; `/tokenize` verifies the divergence position when available (otherwise it is estimated). Includes an A/A negative control and three-way `cache_salt` isolation test (`same`, `cross`, `cold`), with TTFT and modeled-cost isolation premiums. Server restart detection uses `/metrics` snapshots when enabled and available.
- **Single-Instance Requirement:** Stateful probes — `Eviction & Recovery`, `Block Mutation`, `cache_salt`, and cold-start baseline — require `num_replicas == 1` and a single server instance without non-sticky load balancing.

Timing differences alone do not establish cross-tenant data disclosure. `cache_salt` requires a local/self-hosted server that actually honors the parameter.

## Quickstart

1. **Install dependencies** (includes `streamlit>=1.51.0`):
   ```bash
   pip install -r requirements.txt
   ```

2. **Start local vLLM** with prefix caching enabled:
   ```bash
   vllm serve Qwen/Qwen3-0.6B \
     --port 8000 \
     --enable-prefix-caching \
     --enable-prompt-tokens-details \
     --block-size 64
   ```

3. **Launch the application:**
   ```bash
   streamlit run app.py
   ```

Default endpoint: `http://localhost:8000/v1`.

## Operating Modes

- **Lab** — Randomized warm/cold TTFT trials, AUC, confidence intervals, classification accuracy, and modeled request costs.
- **Blind Test** — Guess the hidden warm/cold condition from TTFT and track classification performance.
- **Eviction & Recovery** — Filler-load experiments, recovery/warm comparisons, session amortization, cold-start baseline, and block-size sweep.
- **Block Mutation** — Compare clean prefixes against mutations at selected block positions and measure surviving cache fractions.
- **Controls** — A/A negative control and `cache_salt` same/cross/cold isolation experiments.
- **Data** — Inspect server metrics and identity, review run summaries, and export CSV, manifests, summaries, and stimulus files.

## Baseline Results (v0.2 / 420-Trial Zenodo Dataset)

**TTFT distributions**

![TTFT baseline](docs/figure1_ttft.png)

**Cache survival**

![Cache survival baseline](docs/figure2_survival.png)

## Citation

**Preprint**
```bibtex
@misc{mikheev2026permeable,
  author = {Mikheev, Efim},
  title = {Permeable by Default: Prefix Caching, Shared Token-Level Vehicles, and Responsibility for Instantiation},
  year = {2026},
  doi = {10.5281/zenodo.24876450},
  url = {https://zenodo.org/records/24876450}
}
```

**Dataset**
```bibtex
@misc{mikheev2026prefixcachedata,
  author = {Mikheev, Efim},
  title = {Prefix-Cache Observability Dataset},
  year = {2026},
  note = {8 runs, 420 trials},
  doi = {10.5281/zenodo.24867406},
  url = {https://zenodo.org/records/24867406}
}
```

## License

MIT License. Copyright (c) 2026 Efim Mikheev.