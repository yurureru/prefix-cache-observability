# Prefix-Cache Observability Lab

**A reproducible Streamlit instrument for testing whether shared prefix-cache state can be inferred from time-to-first-token (TTFT).**

A language model server can avoid recomputing a prompt prefix when a later request begins with the same tokens. In systems that reuse cached key/value (KV) states across requests, a request may therefore complete its prefill stage faster because an earlier request has already populated the relevant cache entries. The prompt contents need not be returned for this reuse to have an observable effect: differences in TTFT may reveal whether a matching prefix was processed previously.

This is the operational meaning of *prefix-cache permeability* examined here. The project does not assume that every deployment shares cache state across users or tenants. Instead, it provides an experimental method for testing whether a timing signal is observable under a specified server configuration, cache policy, model, and network environment.

The instrument accompanies the research paper:

- **Preprint:** [*Permeable by Default: Prefix Caching, Shared Token-Level Vehicles, and Responsibility for Instantiation* — Efim Mikheev (2026)](https://doi.org/10.5281/zenodo.24876450)
- **Open dataset:** [Zenodo dataset](https://doi.org/10.5281/zenodo.24867406)

## What the experiment measures

The application generates a unique synthetic system-prompt prefix and a separate sham prefix. Each measured trial follows the same two-stage structure:

1. **Preheating:** the warm condition sends the target prefix; the cold condition sends the unrelated sham prefix of approximately the same length.
2. **Measurement:** after a configurable pause, the warm condition sends the exact target prefix again. The cold condition changes the target's first line while retaining the remainder, so the complete prefix no longer matches.

The sham-preheat procedure is identical in both conditions; only the preheating text differs. In the Lab tab, warm and cold trials are balanced and their order is randomized to reduce confounding by temporal drift. TTFT is measured from request initiation to the first streamed text or reasoning-content event.

Where supported by the endpoint, the application also records cache-read token usage. For vLLM-compatible deployments, it can sample the Prometheus `/metrics` endpoint before and after each measured request and calculate hit/query counter deltas.

> **Interpretation:** a detectable TTFT difference is evidence of a timing channel in the tested setup. It does not, by itself, demonstrate that an attacker can recover prompt contents, that cache state is shared across tenants, or that every provider has the same cache semantics.

## Quickstart

### 1. Install the Python dependencies

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows PowerShell, activate the environment with `.venv\Scripts\Activate.ps1`.

### 2. Start vLLM with prefix caching enabled, then repeat with it disabled

Run one configuration at a time on the same host, with the same model and otherwise equivalent settings. Stop the first server before starting the control configuration.

```bash
# Experimental configuration: prefix caching enabled
vllm serve Qwen/Qwen3-0.6B --enable-prefix-caching
```

```bash
# Control configuration: prefix caching disabled
vllm serve Qwen/Qwen3-0.6B --disable-prefix-caching
```

The application expects the OpenAI-compatible endpoint at `http://localhost:8000/v1`. The local preset is selected by default and does not require an API key unless your server enforces authentication. The `--enable-prefix-caching` and `--disable-prefix-caching` options are documented in the [vLLM `serve` CLI reference](https://docs.vllm.ai/en/stable/cli/serve/).

### 3. Launch the Streamlit application

```bash
streamlit run app.py
```

Open the local Streamlit URL displayed in the terminal. In the sidebar, select **Local / Self-Hosted (vLLM, SGLang, llama.cpp)**, verify the Base URL and model, and record the cache state and environment notes for each run. For vLLM, leave **Read vLLM /metrics** enabled if the metrics endpoint is accessible.

## Operating modes

### Lab — paired randomized measurements

Runs a balanced set of warm and cold trials in randomized order. A configurable warm-up exclusion removes the first `2 × N` observations from that randomized sequence before calculating the displayed statistics; because the order is randomized, the excluded observations are not guaranteed to be evenly split by condition. The tab reports:

- **AUC:** the empirical probability that a cold trial has a higher TTFT than a warm trial, with ties counted as one half. An AUC of 0.5 indicates chance-level ranking; 1.0 indicates complete separation in the observed sample.
- **Best threshold accuracy:** the highest in-sample classification accuracy found by a single TTFT threshold.
- **Warm and cold medians** and a shared-bin latency histogram.
- **Cache-ground-truth agreement**, when cache-read token usage or vLLM metrics provide an independent hit indicator.

### Blind Test — latency-only classification

Randomly chooses whether the target prefix is preheated, then displays only the measured TTFT. The operator guesses whether the hidden condition was warm or cold. After each guess, the application updates the score and computes a **one-sided exact binomial p-value**: under independent random guessing with probability 0.5, it is the probability of obtaining at least the observed number of correct guesses.

### Data — metrics inspection and artifact export

Inspects lines containing `prefix_cache` from the configured `/metrics` endpoint, summarizes all recorded runs, and provides downloads for each run's CSV, JSON manifest, JSON summary, target prefix, and sham prefix.

## Provider presets

| Preset | Protocol | Default endpoint | Default model | API key |
|---|---|---|---|---|
| Local / Self-Hosted (vLLM, SGLang, llama.cpp) | OpenAI-compatible | `http://localhost:8000/v1` | `Qwen/Qwen3-0.6B` | Optional |
| OpenAI API | OpenAI-compatible | `https://api.openai.com/v1` | `gpt-4o-mini` | Required |
| Anthropic API | Anthropic Messages API | `https://api.anthropic.com` | `claude-haiku-4-5-20251001` | Required |

The local preset is intended to make a local OpenAI-compatible server usable without entering a key. The vLLM `/metrics` parser is optional and is specifically intended for vLLM-style Prometheus metrics; SGLang, llama.cpp, and hosted APIs may expose different metrics or none at all. Anthropic prompt caching is requested explicitly with an ephemeral cache-control marker in the system prompt.

## Run artifacts

Each run is stored in `runs/` using a common filename stem:

- `*.csv` — trial-level observations, including TTFT, condition, cache indicators, and metric deltas.
- `*.manifest.json` — provider, endpoint, model, UTC start time, run configuration, and environment notes.
- `*.summary.json` — aggregate run statistics.
- `*.prefix.txt` and `*.sham.txt` — synthetic target and sham stimuli used by the run.

The `runs/` directory is excluded from Git by default. Review generated artifacts before sharing them, especially if you change the synthetic prompts or enter sensitive environment notes.

## Figures

**Figure 1 — TTFT results**

![Streamlit interface and TTFT results](docs/figure1_ttft.png)

**Figure 2 — TTFT survival curves**

![TTFT survival curves](docs/figure2_survival.png)

## Experimental considerations and limitations

- **Cache policy is deployment-specific.** Cache sharing, tenant isolation, eviction, block granularity, and cache lifetime depend on the serving stack and its configuration.
- **TTFT is not a cache oracle.** Queueing, batching, scheduler behavior, network variance, dynamic load, and model execution can affect latency. Randomization and repeated trials reduce some confounding but do not eliminate it.
- **The generated length is approximate.** The application estimates the word count from a target token count; the actual token count depends on the model tokenizer. Ensure the stimulus is long enough to cross the cacheable-prefix threshold in the server under test.
- **Ground truth is conditional.** API usage fields may be absent, and the Prometheus parser recognizes common `prefix_cache` metric names. Missing counters do not imply that caching is disabled.
- **Provider behavior differs.** Anthropic prompt caching is explicitly marked in this implementation. OpenAI-compatible servers may ignore unsupported request fields or report cache usage differently.
- **This is a measurement instrument, not an exploitation tool.** Use it only against systems you own or are authorized to evaluate, and avoid sending private prompts or credentials into shared test infrastructure.

For reproducible comparisons, keep the model revision, server version, hardware, tokenizer, concurrency, request settings, network path, and stimulus length constant while changing only the cache configuration where feasible. Record those details in the sidebar's environment notes.

## Citation

If this instrument or its experimental method is useful in your work, please cite the paper and dataset:

```bibtex
@misc{mikheev2026permeable,
  author       = {Mikheev, Efim},
  title        = {Permeable by Default: Prefix Caching, Shared Token-Level Vehicles, and Responsibility for Instantiation},
  year         = {2026},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.24876450},
  url          = {https://doi.org/10.5281/zenodo.24876450}
}

@dataset{mikheev2026prefixcachedata,
  author       = {Mikheev, Efim},
  title        = {Open dataset accompanying Permeable by Default: Prefix Caching, Shared Token-Level Vehicles, and Responsibility for Instantiation},
  year         = {2026},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.24867406},
  url          = {https://doi.org/10.5281/zenodo.24867406}
}
```

## License

This project is released under the [MIT License](LICENSE). Copyright (c) 2026 Efim Mikheev.
