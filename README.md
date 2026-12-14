# Prefix-Cache Observability Lab (v0.4.1)

A test bench for measuring prefix-cache timing signals, eviction boundaries, block-hash-chain invalidation, and tenant-isolation behavior on single-instance LLM servers.

**Preprint:** [Permeable by Default: Prefix Caching, Shared Token-Level Vehicles, and Responsibility for Instantiation](https://zenodo.org/records/24876450) — Efim Mikheev, 2026.

**Dataset:** [Zenodo](https://zenodo.org/records/24867406) — 8 runs, 420 trials.

## What's New in v0.4.0

- **Cost Axis & Amortization:** Configurable USD request-cost modeling (`input`, `cache_read`, `cache_write`) and session break-even analysis (`K`).
- **Eviction & Recovery Probe:** Configurable filler-load ladder (`0.0`–`5.0`), cache normalization, and block-size sweep (`16`, `32`, `64`, `128`).
- **Block-Hash Mutation & Isolation Controls:** Block-`k` mutation with `/tokenize` verification, A/A negative control, and three-way `cache_salt` isolation test (`same`, `cross`, `cold`).
- **Server Restart Detection:** Detects server restarts using `/metrics` snapshots, restart counters, and server identity fingerprints.

## Quickstart

The Streamlit application runs on any computer with Python 3.10+; no GPU is required when connecting to an external OpenAI-compatible or Anthropic API. An NVIDIA GPU with CUDA is needed only for a local `vLLM` deployment.

1. **Install dependencies:**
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

## Known Limitations & Methodological Notes

- **Cost model:** Modeled cost is an accounting estimate at configured rates, not a provider billing record. Under default rates (`cache_write == input`), recovery cost equals cold request cost; enter a higher `cache_write` rate manually to model write premiums.
- **Eviction normalization:** Each level sends at least `1.05x` cache capacity in unique tokens before measurement. This traffic is not logged as a separate trial. Normalization is intended to clear previous entries under LRU assumptions and an otherwise idle server; it is not an explicit server cache-flush operation.
- **Baseline comparability:** Normalized `v0.3+` eviction runs start from a cleared cache and are not directly comparable to unnormalized `v0.2` baseline runs.
- **Single-instance requirement:** All stateful probes — `Eviction & Recovery`, `Block Mutation`, `cache_salt`, and cold-start baseline — require `num_replicas == 1` and a single server instance without non-sticky load balancing.
- **Isolation interpretation:** Timing differences alone do not establish cross-tenant data disclosure. The `cache_salt` test requires a local/self-hosted server that actually honors the parameter.
- **Instrumentation:** `/metrics`-based restart detection depends on endpoint availability and exposed metrics. Without them, server restarts cannot always be excluded.

## Baseline Results (v0.2 / 420-Trial Zenodo Dataset)

**TTFT distributions**

TTFT separation: `72.08 ms` warm median vs. `435.81 ms` cold median across enabled runs (`AUC = 1.000`, `168` trials), compared to weighted mean `AUC = 0.489` (`SE = 0.045`, `168` trials) when caching is disabled.

![TTFT baseline](docs/figure1_ttft.png)

**Cache survival**

Eviction boundary: intact below capacity (`24/24` trials), quantally evicted at capacity (`4 / 21` blocks, `19.0%` surviving in `6/6` trials), and fully evicted above capacity (`30/30` trials).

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

**Software**
```bibtex
@software{mikheev2026prefixcache,
  author = {Mikheev, Efim},
  title = {Prefix-Cache Observability Lab},
  year = {2026},
  url = {https://github.com/yurureru/prefix-cache-observability},
  version = {0.4.1}
}
```

## License

MIT License. Copyright (c) 2026 Efim Mikheev.
