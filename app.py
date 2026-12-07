"""Prefix-cache observability tester.

Measures time to first token (TTFT) and evaluates whether latency reveals
whether an identical prompt prefix was processed previously.

Run with: streamlit run app.py
"""

import csv
import json
import math
import random
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

RUNS = Path("runs")
RUNS.mkdir(exist_ok=True)

QUESTION = "Reply with exactly one word: ok."

WORDS = """system memory context model token vector attention layer cache request
server latency network compute process state thread branch instance parameter
weight gradient training inference prompt response document window session
buffer queue scheduler tensor kernel matrix stream prefix suffix node cluster""".split()


# ---------------------------------------------------------------- providers

LOCAL_PRESET = "Local / Self-Hosted (vLLM, SGLang, llama.cpp)"
PROVIDER_PRESETS = {
    LOCAL_PRESET: {
        "kind": "openai_compat",
        "base_url": "http://localhost:8000/v1",
        "model": "Qwen/Qwen3-0.6B",
        "requires_api_key": False,
        "use_metrics": True,
    },
    "OpenAI API": {
        "kind": "openai_compat",
        "base_url": "https://api.openai.com/v1",
        "model": "gpt-4o-mini",
        "requires_api_key": True,
        "use_metrics": False,
    },
    "Anthropic API": {
        "kind": "anthropic",
        "base_url": "https://api.anthropic.com",
        "model": "claude-haiku-4-5-20251001",
        "requires_api_key": True,
        "use_metrics": False,
    },
}


class Provider:
    """Connection details for an Anthropic or OpenAI-compatible endpoint."""

    def __init__(self, kind, model, api_key, base_url="", label=""):
        self.kind = kind  # "anthropic" or "openai_compat"
        self.model = model
        self.api_key = api_key
        self.base_url = base_url.strip()
        self.label = label or kind


def _apply_provider_preset():
    """Reset editable connection fields when the provider preset changes."""
    preset = PROVIDER_PRESETS[st.session_state["provider_preset"]]
    st.session_state["base_url_input"] = preset["base_url"]
    st.session_state["model_input"] = preset["model"]
    st.session_state["api_key_input"] = ""
    st.session_state["use_metrics_input"] = preset["use_metrics"]


def _sse(resp):
    """Yield payloads from Server-Sent Events response lines."""
    resp.encoding = "utf-8"
    for line in resp.iter_lines(decode_unicode=True):
        if line and line.startswith("data:"):
            yield line[5:].strip()


def _post(url, headers, body, timeout):
    """POST a streaming request, retrying compatible payload variants on HTTP 400."""
    variants = [body]
    v2 = {k: v for k, v in body.items() if k != "stream_options"}
    variants.append(v2)
    v3 = {k: v for k, v in v2.items() if k not in ("temperature", "max_tokens")}
    if "max_tokens" in body:
        v3["max_completion_tokens"] = body["max_tokens"]
    variants.append(v3)

    last = None
    for variant in variants:
        response = requests.post(
            url, headers=headers, json=variant, stream=True, timeout=timeout
        )
        if response.status_code != 400:
            response.raise_for_status()
            return response
        last = response.text[:400]
        response.close()
    raise RuntimeError(f"The provider rejected all supported request variants (HTTP 400): {last}")


def measure_ttft(p: Provider, text: str, timeout=180):
    """Return (TTFT in ms, cache-read tokens if reported, usage metadata)."""
    start = time.perf_counter()
    ttft, usage = None, {}

    if p.kind == "anthropic":
        url = (p.base_url or "https://api.anthropic.com").rstrip("/") + "/v1/messages"
        headers = {
            "x-api-key": p.api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }
        body = {
            "model": p.model,
            "max_tokens": 1,
            "temperature": 0,
            "stream": True,
            # Anthropic prompt caching is explicitly requested with an ephemeral marker.
            "system": [
                {
                    "type": "text",
                    "text": text,
                    "cache_control": {"type": "ephemeral"},
                }
            ],
            "messages": [{"role": "user", "content": QUESTION}],
        }
        response = _post(url, headers, body, timeout)
        with response:
            for payload in _sse(response):
                if payload == "[DONE]":
                    break
                try:
                    event = json.loads(payload)
                except json.JSONDecodeError:
                    continue
                event_type = event.get("type")
                if event_type == "message_start":
                    usage.update(event.get("message", {}).get("usage") or {})
                elif event_type == "message_delta":
                    usage.update(event.get("usage") or {})
                elif event_type == "content_block_delta" and ttft is None:
                    delta = event.get("delta") or {}
                    if delta.get("text"):
                        ttft = (time.perf_counter() - start) * 1000
                elif event_type == "error":
                    raise RuntimeError(str(event))
        return ttft, usage.get("cache_read_input_tokens"), usage

    # OpenAI-compatible APIs include OpenAI itself and local servers such as vLLM.
    base = (p.base_url or "https://api.openai.com/v1").rstrip("/")
    url = base + "/chat/completions"
    headers = {"content-type": "application/json"}
    if p.api_key:
        headers["Authorization"] = f"Bearer {p.api_key}"
    body = {
        "model": p.model,
        "max_tokens": 1,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "messages": [
            {"role": "system", "content": text},
            {"role": "user", "content": QUESTION},
        ],
    }
    response = _post(url, headers, body, timeout)
    with response:
        for payload in _sse(response):
            if payload == "[DONE]":
                break
            try:
                event = json.loads(payload)
            except json.JSONDecodeError:
                continue
            if event.get("usage"):
                usage = event["usage"]
            for choice in event.get("choices") or []:
                delta = choice.get("delta") or {}
                if ttft is None and (delta.get("content") or delta.get("reasoning_content")):
                    ttft = (time.perf_counter() - start) * 1000
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    return ttft, cached, usage


# ---------------------------------------------------------------- Prometheus /metrics

def metrics_url(base_url: str) -> str:
    """Derive the server's /metrics URL from an OpenAI-compatible base URL."""
    url = (base_url or "").rstrip("/")
    if url.endswith("/v1"):
        url = url[:-3]
    return url + "/metrics"


def cache_metrics(base_url: str) -> dict:
    """Aggregate prefix-cache counters exposed by a vLLM Prometheus endpoint."""
    totals = {}
    try:
        response = requests.get(metrics_url(base_url), timeout=5)
        response.raise_for_status()
        text = response.text
    except requests.RequestException:
        return totals

    for line in text.splitlines():
        if line.startswith("#") or "prefix_cache" not in line:
            continue
        try:
            key, value = line.rsplit(" ", 1)
            metric_name = key.split("{")[0]
            totals[metric_name] = totals.get(metric_name, 0.0) + float(value)
        except ValueError:
            continue
    return totals


def split_deltas(delta: dict):
    """Extract hit and query deltas across common vLLM metric-name variants."""

    def pick(suffixes, substring):
        exact = [
            value
            for key, value in delta.items()
            if any(key.endswith(suffix) for suffix in suffixes)
        ]
        if exact:
            return sum(exact)
        return sum(
            value
            for key, value in delta.items()
            if substring in key and "rate" not in key
        )

    hits = pick(("prefix_cache_hits_total", "prefix_cache_hits"), "hit")
    queries = pick(("prefix_cache_queries_total", "prefix_cache_queries"), "quer")
    return hits, queries


# ---------------------------------------------------------------- stimuli

def make_prefix(target_tokens=3000):
    """Generate a unique synthetic prefix that this run has not preheated."""
    rng = random.Random(uuid.uuid4().hex)
    tag = uuid.uuid4().hex
    word_count = int(target_tokens * 0.75)  # Approximation: about 1.3 tokens per word.
    body = " ".join(rng.choice(WORDS) for _ in range(word_count))
    return f"DOCUMENT {tag}\n{body}\nEND {tag}\n"


def cold_variant(prefix):
    """Change the first line while retaining the body, forcing a prefix mismatch."""
    return f"DOCUMENT {uuid.uuid4().hex}\n" + prefix.split("\n", 1)[1]


# ---------------------------------------------------------------- storage

FIELDS = [
    "ts",
    "condition",
    "ttft_ms",
    "cache_read_tokens",
    "cache_hits_delta",
    "cache_queries_delta",
    "api_hit",
    "truth_source",
    "prompt_tokens",
    "model",
    "provider",
    "apc_state",
    "prefix_id",
    "mode",
    "metrics_delta",
]


def log_row(path: Path, row: dict):
    """Append one trial record to the run's CSV file."""
    is_new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        if is_new:
            writer.writeheader()
        writer.writerow({key: row.get(key) for key in FIELDS})


def save_manifest(csv_path: Path, p: Provider, prefix: str, sham: str,
                  pid: str, cfg: dict, env: str):
    """Save the stimuli and a machine-readable record of run configuration."""
    csv_path.with_suffix(".prefix.txt").write_text(prefix, encoding="utf-8")
    csv_path.with_suffix(".sham.txt").write_text(sham, encoding="utf-8")
    csv_path.with_suffix(".manifest.json").write_text(
        json.dumps(
            {
                "run_id": pid,
                "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "provider": p.label,
                "protocol": p.kind,
                "base_url": p.base_url,
                "model": p.model,
                "prefix_chars": len(prefix),
                "config": cfg,
                "env_notes": env,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


def save_summary(csv_path: Path, summary: dict):
    """Write a JSON summary next to the corresponding CSV file."""
    csv_path.with_suffix(".summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )


# ---------------------------------------------------------------- trial execution

def run_trial(p, prefix, sham, prefix_id, condition, path, mode, apc_state,
              preheat_pause=1.5, jitter=(0.4, 1.2), use_metrics=True):
    """Run one sham-preheated warm/cold trial and persist its measurements."""
    # The preheating procedure is identical in both conditions; only its text differs.
    measure_ttft(p, prefix if condition == "warm" else sham)
    time.sleep(preheat_pause)

    text = prefix if condition == "warm" else cold_variant(prefix)

    metrics_before = cache_metrics(p.base_url) if use_metrics else {}
    ttft, cached, usage = measure_ttft(p, text)
    metrics_after = cache_metrics(p.base_url) if use_metrics else {}

    delta = {
        key: round(metrics_after.get(key, 0.0) - metrics_before.get(key, 0.0), 6)
        for key in sorted(set(metrics_before) | set(metrics_after))
    }
    hits, queries = split_deltas(delta)

    if cached is not None:
        api_hit, source = bool(cached > 0), "api"
    elif queries > 0:
        api_hit, source = bool(hits > 0), "metrics"
    else:
        api_hit, source = None, "none"

    row = {
        "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "condition": condition,
        "ttft_ms": round(ttft, 2) if ttft is not None else None,
        "cache_read_tokens": cached,
        "cache_hits_delta": hits if queries > 0 else None,
        "cache_queries_delta": queries if queries > 0 else None,
        "api_hit": api_hit,
        "truth_source": source,
        "prompt_tokens": usage.get("input_tokens") or usage.get("prompt_tokens"),
        "model": p.model,
        "provider": p.label,
        "apc_state": apc_state,
        "prefix_id": prefix_id,
        "mode": mode,
        "metrics_delta": json.dumps(delta, ensure_ascii=False) if delta else None,
    }
    log_row(path, row)
    time.sleep(random.uniform(*jitter))
    return row


# ---------------------------------------------------------------- statistics

def auc(warm, cold):
    """Estimate P(cold latency > warm latency); 0.5 is chance-level separation."""
    if not warm or not cold:
        return float("nan")
    wins = sum((cold_value > warm_value) + 0.5 * (cold_value == warm_value)
               for warm_value in warm for cold_value in cold)
    return wins / (len(warm) * len(cold))


def best_accuracy(warm, cold):
    """Return the best threshold accuracy for classifying warm versus cold TTFT."""
    if not warm or not cold:
        return float("nan"), None
    values = sorted(set(warm + cold))
    thresholds = [(a + b) / 2 for a, b in zip(values, values[1:])]
    # Include the majority-class baseline so degenerate tied samples do not report 0%.
    best = max(len(warm), len(cold)) / (len(warm) + len(cold))
    best_threshold = None
    for threshold in thresholds:
        accuracy = (
            sum(value < threshold for value in warm)
            + sum(value >= threshold for value in cold)
        ) / (len(warm) + len(cold))
        if accuracy > best:
            best, best_threshold = accuracy, threshold
    return best, best_threshold


def p_at_least(k, n):
    """Compute the one-sided exact binomial p-value under chance-level guessing."""
    if n <= 0:
        return float("nan")
    return sum(math.comb(n, i) for i in range(k, n + 1)) / 2**n


def hist_df(warm, cold, bins=18):
    """Build common-bin frequency data for warm and cold TTFT distributions."""
    low, high = min(warm + cold), max(warm + cold)
    if high <= low:
        high = low + 1

    def counts(values):
        result = [0] * bins
        for value in values:
            index = min(int((value - low) / (high - low) * bins), bins - 1)
            result[index] += 1
        return result

    centers = [int(low + (high - low) * (i + 0.5) / bins) for i in range(bins)]
    return pd.DataFrame(
        {"warm": counts(warm), "cold": counts(cold)}, index=centers
    ).sort_index()


def summarize_csv(path: Path) -> dict:
    """Summarize a run, respecting its configured initial-row exclusion."""
    frame = pd.read_csv(path)
    manifest = {}
    manifest_path = path.with_suffix(".manifest.json")
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            manifest = {}

    config = manifest.get("config") or {}
    discard_first_rows = int(config.get("discard_first_rows", 0))
    if discard_first_rows:
        frame = frame.iloc[discard_first_rows:]
    if "ttft_ms" in frame:
        frame = frame[frame.ttft_ms.notna()]

    warm = frame[frame.condition == "warm"].ttft_ms.tolist()
    cold = frame[frame.condition == "cold"].ttft_ms.tolist()
    accuracy, _ = best_accuracy(warm, cold)
    return {
        "run": path.stem,
        "mode": config.get("mode", "?"),
        "apc": config.get("apc_state", "?"),
        "model": manifest.get("model", "?"),
        "n": len(warm) + len(cold),
        "AUC": round(auc(warm, cold), 3) if warm and cold else None,
        "acc": round(accuracy, 3) if warm and cold else None,
        "warm_med": round(pd.Series(warm).median(), 1) if warm else None,
        "cold_med": round(pd.Series(cold).median(), 1) if cold else None,
    }


# ---------------------------------------------------------------- Streamlit interface

st.set_page_config(page_title="Prefix-Cache Observability Lab", layout="wide")
st.title("Can a shared prefix cache be observed through TTFT?")
st.caption(
    "This instrument tests whether prior processing of an identical prompt prefix "
    "produces a measurable latency signal. A positive timing result is not, by itself, "
    "evidence of cross-tenant data disclosure."
)

# Initialize editable provider fields before their corresponding widgets are created.
if "provider_preset" not in st.session_state:
    st.session_state["provider_preset"] = LOCAL_PRESET
_initial_preset = PROVIDER_PRESETS[st.session_state["provider_preset"]]
st.session_state.setdefault("base_url_input", _initial_preset["base_url"])
st.session_state.setdefault("model_input", _initial_preset["model"])
st.session_state.setdefault("api_key_input", "")
st.session_state.setdefault("use_metrics_input", _initial_preset["use_metrics"])

with st.sidebar:
    st.header("Provider")
    provider_preset = st.selectbox(
        "Provider preset",
        options=list(PROVIDER_PRESETS),
        key="provider_preset",
        on_change=_apply_provider_preset,
    )
    preset_config = PROVIDER_PRESETS[provider_preset]
    kind = preset_config["kind"]
    base_url = st.text_input(
        "Base URL",
        key="base_url_input",
        help="For local OpenAI-compatible servers, the default is http://localhost:8000/v1.",
    )
    model = st.text_input("Model", key="model_input")
    api_key = st.text_input(
        "API key",
        type="password",
        key="api_key_input",
        help="Not required for the default local preset unless your server enforces authentication.",
    )
    use_metrics = st.checkbox(
        "Read vLLM /metrics",
        key="use_metrics_input",
        help="Reads prefix-cache counters from a vLLM Prometheus endpoint when available.",
    )

    st.header("Server configuration")
    apc_state = st.selectbox(
        "Prefix caching",
        ["unknown", "on", "off"],
        help="Record whether prefix caching is enabled for this experimental run.",
    )
    env = st.text_area(
        "Launch command, server version, hardware, and environment notes",
        height=120,
        placeholder=(
            "vllm serve Qwen/Qwen3-0.6B --enable-prefix-caching\n"
            "vLLM 0.34.0\n"
            "NVIDIA T4\n"
            "Python 3.11; CUDA 12.x"
        ),
    )

    st.header("Stimulus")
    target_tokens = st.number_input(
        "Approximate prefix length (tokens)",
        1024,
        12000,
        3000,
        step=512,
        help="The effective cacheable length depends on the model tokenizer and server configuration.",
    )
    preheat_pause = st.slider("Pause after preheating (seconds)", 0.2, 5.0, 1.5)
    st.caption(
        "Both conditions include a preheating request. The cold condition uses an unrelated "
        "sham prompt of approximately the same length."
    )


def provider():
    """Validate the selected provider credentials and create a connection object."""
    if preset_config["requires_api_key"] and not api_key:
        st.warning("An API key is required for the selected hosted provider.")
        st.stop()
    return Provider(kind, model, api_key, base_url, provider_preset)


tab_lab, tab_blind, tab_data = st.tabs(["Lab", "Blind Test", "Data"])

# ---------------- Lab: balanced randomized warm/cold measurements
with tab_lab:
    n_pairs = st.number_input("Number of trials per condition", 5, 200, 30)
    warmup = st.number_input("Warm-up units to discard (2 initial observations per unit)", 0, 10, 2)

    if st.button("Run experiment", type="primary"):
        p = provider()
        prefix, sham = make_prefix(target_tokens), make_prefix(target_tokens)
        run_id = uuid.uuid4().hex[:8]
        path = RUNS / f"lab_{datetime.now():%Y%m%d_%H%M%S}_{run_id}.csv"
        config = {
            "mode": "lab",
            "apc_state": apc_state,
            "target_tokens": int(target_tokens),
            "preheat_pause": preheat_pause,
            "n_pairs": int(n_pairs),
            "discard_first_rows": int(warmup) * 2,
            "use_metrics": use_metrics,
            "sham_preheat": True,
            "max_tokens": 1,
            "temperature": 0,
        }
        save_manifest(path, p, prefix, sham, run_id, config, env)

        order = ["warm", "cold"] * int(n_pairs)
        random.shuffle(order)  # Randomization reduces confounding by temporal drift.
        rows, progress, status = [], st.progress(0.0), st.empty()

        for index, condition in enumerate(order):
            status.text(f"Trial {index + 1}/{len(order)} · {condition}")
            try:
                rows.append(
                    run_trial(
                        p,
                        prefix,
                        sham,
                        run_id,
                        condition,
                        path,
                        "lab",
                        apc_state,
                        preheat_pause,
                        use_metrics=use_metrics,
                    )
                )
            except Exception as error:
                st.error(f"Trial {index + 1} failed: {error}")
            progress.progress((index + 1) / len(order))
        status.text("Experiment complete")
        st.session_state.lab = (rows, int(warmup) * 2, str(path))

    if "lab" in st.session_state:
        rows, skip, path = st.session_state.lab
        frame = pd.DataFrame(rows, columns=FIELDS).iloc[skip:]
        if "ttft_ms" in frame.columns:
            frame = frame[frame.ttft_ms.notna()]
        warm = frame[frame.condition == "warm"].ttft_ms.tolist()
        cold = frame[frame.condition == "cold"].ttft_ms.tolist()

        if warm and cold:
            auc_value = auc(warm, cold)
            accuracy, threshold = best_accuracy(warm, cold)
            col1, col2, col3, col4 = st.columns(4)
            col1.metric(
                "AUC",
                f"{auc_value:.3f}",
                help="0.5 indicates chance-level ranking; 1.0 indicates complete separation.",
            )
            col2.metric(
                "Best threshold accuracy",
                f"{accuracy:.0%}",
                help=f"Estimated threshold: {threshold:.0f} ms" if threshold is not None else None,
            )
            col3.metric("Warm median", f"{pd.Series(warm).median():.0f} ms")
            col4.metric("Cold median", f"{pd.Series(cold).median():.0f} ms")
            st.bar_chart(hist_df(warm, cold))

            known = frame[frame.api_hit.notna()]
            if len(known):
                agreement = (
                    ((known.api_hit == True) == (known.condition == "warm")).mean()
                )
                sources = ", ".join(sorted(set(known.truth_source)))
                st.caption(
                    f"Cache-ground-truth agreement ({sources}): the experimental condition "
                    f"matched the reported cache-hit state in {agreement:.0%} of "
                    f"{len(known)} trials."
                )
            else:
                st.caption(
                    "No cache-hit ground truth was available from API usage or /metrics. "
                    "The condition label reflects the preheating protocol only."
                )

            summary = summarize_csv(Path(path))
            save_summary(Path(path), summary)
            st.caption(
                f"Raw data: {path} (with .manifest.json, .prefix.txt, .sham.txt, "
                ".summary.json artifacts)"
            )
        st.dataframe(frame, use_container_width=True)


# ---------------- Blind Test: guess the hidden preheating condition
with tab_blind:
    st.write(
        "The application randomly selects whether to preheat the target prefix. "
        "You see only the measured TTFT and must classify the hidden condition."
    )
    blind = st.session_state.setdefault(
        "blind",
        {
            "n": 0,
            "k": 0,
            "pending": None,
            "prefix": None,
            "sham": None,
            "pid": None,
            "path": None,
        },
    )

    if st.button("Run a blind trial", type="primary"):
        p = provider()
        if blind["prefix"] is None:
            blind["prefix"], blind["sham"] = (
                make_prefix(target_tokens),
                make_prefix(target_tokens),
            )
            blind["pid"] = uuid.uuid4().hex[:8]
            blind["path"] = str(
                RUNS / f"blind_{datetime.now():%Y%m%d_%H%M%S}_{blind['pid']}.csv"
            )
            save_manifest(
                Path(blind["path"]),
                p,
                blind["prefix"],
                blind["sham"],
                blind["pid"],
                {
                    "mode": "blind",
                    "apc_state": apc_state,
                    "target_tokens": int(target_tokens),
                    "preheat_pause": preheat_pause,
                    "discard_first_rows": 0,
                    "use_metrics": use_metrics,
                    "sham_preheat": True,
                },
                env,
            )
        condition = random.choice(["warm", "cold"])
        with st.spinner("Running the hidden trial..."):
            try:
                blind["pending"] = run_trial(
                    p,
                    blind["prefix"],
                    blind["sham"],
                    blind["pid"],
                    condition,
                    Path(blind["path"]),
                    "blind",
                    apc_state,
                    preheat_pause,
                    use_metrics=use_metrics,
                )
            except Exception as error:
                blind["pending"] = None
                st.error(str(error))

    if blind["pending"]:
        observed_ttft = blind["pending"]["ttft_ms"]
        if observed_ttft is None:
            st.warning("No first-token event was observed. Run another trial.")
            blind["pending"] = None
        else:
            st.metric("Time to first token", f"{observed_ttft:.0f} ms")
            col1, col2 = st.columns(2)
            guess = None
            if col1.button("Previously seen prefix (warm)", use_container_width=True):
                guess = "warm"
            if col2.button("No previous matching prefix (cold)", use_container_width=True):
                guess = "cold"
            if guess:
                truth = blind["pending"]["condition"]
                blind["n"] += 1
                blind["k"] += int(guess == truth)
                if guess == truth:
                    st.success(f"Correct: the hidden condition was {truth}.")
                else:
                    st.error(f"Incorrect: the hidden condition was {truth}.")
                blind["pending"] = None

    if blind["n"]:
        p_value = p_at_least(blind["k"], blind["n"])
        st.metric(
            "Score",
            f"{blind['k']} / {blind['n']}",
            f"One-sided binomial p = {p_value:.4f}",
        )
        st.caption(
            "The p-value is the probability, under independent 50:50 guessing, "
            "of obtaining at least this many correct classifications."
        )


# ---------------- Data: inspect metrics and export run artifacts
with tab_data:
    if st.button("Inspect /metrics"):
        try:
            response = requests.get(metrics_url(base_url), timeout=5)
            response.raise_for_status()
            lines = [line for line in response.text.splitlines() if "prefix_cache" in line]
            st.code("\n".join(lines) or "No prefix_cache metrics were found.")
        except requests.RequestException as error:
            st.error(str(error))

    files = sorted(RUNS.glob("*.csv"), reverse=True)
    if not files:
        st.info("No runs have been recorded yet.")
    else:
        st.subheader("Run summary")
        st.dataframe(
            pd.DataFrame([summarize_csv(file) for file in files]),
            use_container_width=True,
        )
        for file in files:
            data = pd.read_csv(file)
            with st.expander(f"{file.name} · {len(data)} rows"):
                st.dataframe(data, use_container_width=True)
                st.download_button(
                    "Download CSV",
                    file.read_bytes(),
                    file_name=file.name,
                    key=file.name,
                )
                for suffix in (
                    ".manifest.json",
                    ".summary.json",
                    ".prefix.txt",
                    ".sham.txt",
                ):
                    artifact = file.with_suffix(suffix)
                    if artifact.exists():
                        st.download_button(
                            f"Download {suffix}",
                            artifact.read_bytes(),
                            file_name=artifact.name,
                            key=artifact.name,
                        )
