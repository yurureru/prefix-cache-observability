"""Prefix-cache observability tester.

Measures time to first token (TTFT) and evaluates whether latency reveals
whether an identical prompt prefix was processed previously. The instrument
also models request cost at configurable provider rates, probes eviction and
first-call recovery, tests block-hash chain invalidation, records server
identity to detect restarts, compares KV-cache block sizes across runs, and runs
A/A and cache-salt isolation controls.

Run with: streamlit run app.py
"""

import csv
import hashlib
import json
import math
import random
import re
import string
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

import altair as alt
import numpy as np
import pandas as pd
import requests
import streamlit as st

APP_VERSION = "0.4.0"

RUNS = Path("runs")
RUNS.mkdir(exist_ok=True)

QUESTION = "Reply with exactly one word: ok."

WORDS = """system memory context model token vector attention layer cache request
server latency network compute process state thread branch instance parameter
weight gradient training inference prompt response document window session
buffer queue scheduler tensor kernel matrix stream prefix suffix node cluster""".split()

COST_LABEL = "Modeled cost at provider rates (USD)"
BLOCK_SIZES = [16, 32, 64, 128]
DEFAULT_BLOCK_SIZE = 64

PREHEAT = "warm_preheat"
RECOVERY = "first_call_after_eviction"
FOLLOW_UP = "second_call_post_recovery"
MUTATION_CLEAN = "mutation_clean"
MUTATION_BLOCK = "mutation_block"
BASELINE = "baseline_cold"
AA_A = "aa_a"
AA_B = "aa_b"
SALT_SAME = "salt_same"
SALT_CROSS = "salt_cross"
SALT_COLD = "salt_cold"

EVICTION_SERIES = {
    PREHEAT: "cold (first call)",
    RECOVERY: "recovery (first call after eviction)",
    FOLLOW_UP: "warm (second call)",
}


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
    """POST a streaming request, retrying compatible payload variants on HTTP 400.

    Returns (response, attempt_start_time). The timestamp is taken immediately
    before the successful attempt, so rejected variants do not inflate TTFT.
    """
    variants = [body]
    v2 = {k: v for k, v in body.items() if k != "stream_options"}
    variants.append(v2)
    v3 = {k: v for k, v in v2.items() if k not in ("temperature", "max_tokens")}
    if "max_tokens" in body:
        v3["max_completion_tokens"] = body["max_tokens"]
    variants.append(v3)

    last = None
    for variant in variants:
        attempt_start_time = time.perf_counter()
        response = requests.post(
            url, headers=headers, json=variant, stream=True, timeout=timeout
        )
        if response.status_code != 400:
            response.raise_for_status()
            return response, attempt_start_time
        last = response.text[:400]
        response.close()
    raise RuntimeError(f"The provider rejected all supported request variants (HTTP 400): {last}")


def measure_ttft(p: Provider, text: str, timeout=180, cache_salt=None):
    """Return (TTFT in ms, cache-read tokens if reported, usage metadata)."""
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
        response, attempt_start_time = _post(url, headers, body, timeout)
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
                        ttft = (time.perf_counter() - attempt_start_time) * 1000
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
    if cache_salt:
        # vLLM mixes the salt into the first block hash; other servers may ignore it.
        body["cache_salt"] = cache_salt
    response, attempt_start_time = _post(url, headers, body, timeout)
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
                token_text = (
                    delta.get("content")
                    or delta.get("reasoning_content")
                    or delta.get("reasoning")
                )
                if ttft is None and token_text:
                    ttft = (time.perf_counter() - attempt_start_time) * 1000
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    return ttft, cached, usage


def total_input_tokens(usage: dict):
    """Return the full prompt length from API usage metadata, or None.

    Anthropic reports uncached, cache-read and cache-creation tokens separately,
    so the three counts are added. OpenAI-compatible APIs report the total.
    """
    if usage.get("input_tokens") is not None:
        return (
            usage["input_tokens"]
            + (usage.get("cache_read_input_tokens") or 0)
            + (usage.get("cache_creation_input_tokens") or 0)
        )
    return usage.get("prompt_tokens")


# ---------------------------------------------------------------- server probes

def server_url(base_url: str, endpoint: str) -> str:
    """Derive a server-root endpoint from an OpenAI-compatible base URL."""
    url = (base_url or "").rstrip("/")
    if url.endswith("/v1"):
        url = url[:-3]
    return url + endpoint


def metrics_url(base_url: str) -> str:
    """Derive the server's /metrics URL from an OpenAI-compatible base URL."""
    return server_url(base_url, "/metrics")


def parse_prometheus(text: str):
    """Parse Prometheus exposition text into (name, labels, value) samples."""
    samples = []
    pattern = re.compile(r"^([a-zA-Z_:][\w:]*)(?:\{(.*)\})?\s+(\S+)(?:\s+\d+)?$")
    for line in text.splitlines():
        match = pattern.match(line.strip())
        if not match:
            continue
        name, raw_labels, raw_value = match.groups()
        try:
            value = float(raw_value)
        except ValueError:
            continue
        labels = dict(re.findall(r'(\w+)="((?:[^"\\]|\\.)*)"', raw_labels or ""))
        samples.append((name, labels, value))
    return samples


def cache_metrics(base_url: str) -> dict:
    """Aggregate prefix-cache counters exposed by a vLLM Prometheus endpoint."""
    totals = {}
    try:
        response = requests.get(metrics_url(base_url), timeout=5)
        response.raise_for_status()
        text = response.text
    except requests.RequestException:
        return totals

    for name, _, value in parse_prometheus(text):
        if "prefix_cache" in name:
            totals[name] = totals.get(name, 0.0) + value
    return totals


def split_deltas(delta: dict):
    """Extract hit and query deltas across common vLLM metric-name variants.

    External-connector and multimodal cache counters are excluded because they
    describe separate cache tiers and would otherwise be counted twice.
    """
    local = {
        key: value
        for key, value in delta.items()
        if "external" not in key and "mm_" not in key and not key.endswith("_created")
    }

    def pick(suffixes, substring):
        exact = [
            value
            for key, value in local.items()
            if any(key.endswith(suffix) for suffix in suffixes)
        ]
        if exact:
            return sum(exact)
        return sum(
            value
            for key, value in local.items()
            if substring in key and "rate" not in key
        )

    hits = pick(("prefix_cache_hits_total", "prefix_cache_hits"), "hit")
    queries = pick(("prefix_cache_queries_total", "prefix_cache_queries"), "quer")
    return hits, queries


def probe_server(base_url: str) -> dict:
    """Collect uptime, restart counters and a stable identity from a server.

    Unavailable endpoints or metrics are reported as None. The fingerprint uses
    only identity labels and build information, never changing metric values.
    """
    state = {
        "checked_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "metrics_reachable": False,
        "health_status": None,
        "vllm_version": None,
        "process_start_time_seconds": None,
        "server_uptime_seconds": None,
        "restart_counters": {},
        "counter_totals": {},
        "instance_fingerprint": None,
    }
    try:
        state["health_status"] = requests.get(
            server_url(base_url, "/health"), timeout=5
        ).status_code
    except requests.RequestException:
        pass
    try:
        response = requests.get(server_url(base_url, "/version"), timeout=5)
        if response.ok:
            state["vllm_version"] = response.json().get("version")
    except (requests.RequestException, ValueError, AttributeError):
        pass
    try:
        response = requests.get(metrics_url(base_url), timeout=5)
        response.raise_for_status()
        samples = parse_prometheus(response.text)
    except requests.RequestException:
        return state

    state["metrics_reachable"] = True
    identity = set()
    uptime = None
    for name, labels, value in samples:
        lowered = name.lower()
        if name == "process_start_time_seconds":
            state["process_start_time_seconds"] = value
        elif "uptime" in lowered and "second" in lowered:
            uptime = value
        if ("restart" in lowered or "recreat" in lowered) and not name.endswith("_created"):
            state["restart_counters"][name] = state["restart_counters"].get(name, 0.0) + value
        if name.startswith("vllm:") and name.endswith("_total"):
            state["counter_totals"][name] = state["counter_totals"].get(name, 0.0) + value
        if name.startswith("vllm:"):
            for key in ("model_name", "engine"):
                if key in labels:
                    identity.add(f"{key}={labels[key]}")
        if name in ("python_info", "vllm:cache_config_info"):
            identity.add(name + json.dumps(labels, sort_keys=True))

    if state["process_start_time_seconds"] is not None:
        uptime = max(0.0, time.time() - state["process_start_time_seconds"])
    state["server_uptime_seconds"] = round(uptime, 1) if uptime is not None else None
    if identity or state["vllm_version"]:
        material = "|".join(sorted(identity) + [str(state["vllm_version"])])
        state["instance_fingerprint"] = hashlib.sha256(material.encode()).hexdigest()[:16]
    return state


def compare_server_states(before: dict, after: dict):
    """Return (restart detected, warning messages) for two server snapshots."""
    if not before or not after:
        return False, []
    restart, warnings = False, []
    start_a = before.get("process_start_time_seconds")
    start_b = after.get("process_start_time_seconds")
    if start_a is not None and start_b is not None and abs(start_b - start_a) > 1.0:
        restart = True
        warnings.append("The server process start time changed during the run.")
    decreased = [
        name
        for name, value in (before.get("counter_totals") or {}).items()
        if (after.get("counter_totals") or {}).get(name, value) < value
    ]
    if decreased:
        restart = True
        warnings.append("Cumulative server counters decreased: " + ", ".join(decreased[:3]))
    old_restarts = before.get("restart_counters") or {}
    for name, value in (after.get("restart_counters") or {}).items():
        if value > old_restarts.get(name, value):
            restart = True
            warnings.append(f"Restart counter increased: {name}")
    if before.get("metrics_reachable") and not after.get("metrics_reachable"):
        warnings.append("The /metrics endpoint became unreachable; restarts cannot be excluded.")
    print_a, print_b = before.get("instance_fingerprint"), after.get("instance_fingerprint")
    if print_a and print_b and print_a != print_b:
        warnings.append("The server instance fingerprint changed during the run.")
    return restart, warnings


def tokenize(p: Provider, text: str):
    """Return chat-templated token IDs from vLLM's /tokenize, or None."""
    headers = {"Authorization": f"Bearer {p.api_key}"} if p.api_key else {}
    body = {
        "model": p.model,
        "messages": [
            {"role": "system", "content": text},
            {"role": "user", "content": QUESTION},
        ],
        "add_generation_prompt": True,
    }
    try:
        response = requests.post(
            server_url(p.base_url, "/tokenize"), headers=headers, json=body, timeout=30
        )
        response.raise_for_status()
        tokens = response.json().get("tokens")
    except (requests.RequestException, ValueError, AttributeError):
        return None
    return tokens if isinstance(tokens, list) else None


# ---------------------------------------------------------------- cost model

def cache_share_of(cached_tokens, prompt_tokens):
    """Return the cached fraction clipped to [0, 1], or None if unobserved."""
    if cached_tokens is None or not prompt_tokens:
        return None
    return min(max(cached_tokens / prompt_tokens, 0.0), 1.0)


def modeled_cost(prompt_tokens, share, rates: dict, uncached_price=None):
    """Return the modeled input cost in USD, or None if cache share is unknown.

    ``uncached_price`` overrides the input price for uncached tokens, e.g. with
    the cache-write price on a recovery request.
    """
    if share is None or not prompt_tokens:
        return None
    if uncached_price is None:
        uncached_price = rates["input_price_per_mtok"]
    effective_rate = (
        share * rates["cache_read_price_per_mtok"] + (1 - share) * uncached_price
    )
    return prompt_tokens / 1_000_000 * effective_rate


def amortization_table(recovery_cost, warm_cost, max_calls=20, threshold=0.5):
    """Tabulate session cost when one recovery call is followed by warm calls."""
    records = []
    for calls in range(1, max_calls + 1):
        total = recovery_cost + (calls - 1) * warm_cost
        share = recovery_cost / total if total > 0 else 0.0
        records.append(
            {
                "K (calls)": calls,
                "session_cost_usd": total,
                "mean_cost_per_call_usd": total / calls,
                "recovery_share_of_session": share,
                "recovery_dominates": share > threshold,
            }
        )
    return pd.DataFrame(records)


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


def estimate_tokens(text: str) -> int:
    """Estimate a token count when the API does not report usage."""
    return max(1, int(len(text.split()) * 1.3))


def _replace_at(text: str, offset: int, length=8) -> str:
    """Overwrite a short span with a random marker that differs from the original."""
    offset = min(max(offset, 0), len(text) - length)
    original = text[offset:offset + length]
    marker = original
    while marker[0] == original[0]:
        marker = "".join(random.choices(string.ascii_uppercase, k=length))
    return text[:offset] + marker + text[offset + length:]


def mutate_at_block(p: Provider, prefix: str, block: int, block_size: int,
                    prompt_tokens: int):
    """Return (mutated text, divergence token index, position source, converged).

    Block 0 replaces the first line. Later blocks target the middle of block
    ``block``. With /tokenize the position is verified and refined; otherwise it
    is estimated from the mean number of characters per token. ``converged`` is
    True for block 0, or if the verified divergence lies inside block ``block``.
    Estimated positions of later blocks are never reported as converged.
    """
    target = block * block_size + block_size // 2
    if target >= prompt_tokens:
        raise ValueError(f"Block {block} lies beyond the prompt ({prompt_tokens} tokens).")
    chars_per_token = len(prefix) / prompt_tokens
    original = tokenize(p, prefix)
    offset = int(target * chars_per_token)
    mutated = cold_variant(prefix) if block == 0 else _replace_at(prefix, offset)

    if original is None:
        return mutated, (0 if block == 0 else target), "estimate", block == 0

    divergence = None
    for attempt in range(6):
        changed = tokenize(p, mutated)
        if changed is None:
            return mutated, target, "estimate", block == 0
        divergence = next(
            (i for i, (a, b) in enumerate(zip(original, changed)) if a != b),
            min(len(original), len(changed)),
        )
        # Keep the last verified text: it must match the returned divergence.
        if block == 0 or divergence // block_size == block or attempt == 5:
            break
        offset = min(max(offset + int((target - divergence) * chars_per_token), 0),
                     len(prefix) - 8)
        mutated = _replace_at(prefix, offset)
    converged = (block == 0) or (divergence // block_size == block)
    return mutated, divergence, "tokenizer", converged


# ---------------------------------------------------------------- storage

LEGACY_FIELDS = [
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

FIELDS = LEGACY_FIELDS + [
    "cache_share",
    "modeled_cost_usd",
    "uncached_price_per_mtok",
    "cache_write_tokens",
    "token_count_source",
    "kv_block_size",
    "cached_blocks",
    "total_blocks",
    "filler_ratio",
    "filler_requests",
    "filler_tokens",
    "trial_group",
    "mutation_block",
    "mutation_token_index",
    "mutation_position_source",
    "server_uptime_seconds",
    "is_warmup",
    "mutation_converged",
]


def log_row(path: Path, row: dict):
    """Append one trial record, keeping the header of an existing CSV file."""
    fields = FIELDS
    is_new = not path.exists() or path.stat().st_size == 0
    if not is_new:
        with path.open("r", newline="", encoding="utf-8") as file:
            fields = next(csv.reader(file), FIELDS)
    with path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        if is_new:
            writer.writeheader()
        writer.writerow({key: row.get(key) for key in fields})


def load_manifest(csv_path: Path) -> dict:
    """Load a run manifest, returning an empty mapping if absent or invalid."""
    try:
        return json.loads(csv_path.with_suffix(".manifest.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def _write_json(path: Path, payload: dict):
    """Write a UTF-8 JSON document."""
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def save_manifest(csv_path: Path, p: Provider, prefix: str, sham: str,
                  pid: str, cfg: dict, env: str, meta: dict = None,
                  server: dict = None):
    """Save the stimuli and a machine-readable record of run configuration."""
    csv_path.with_suffix(".prefix.txt").write_text(prefix, encoding="utf-8")
    csv_path.with_suffix(".sham.txt").write_text(sham, encoding="utf-8")
    meta = meta or {}
    gpu_lines = [
        line.strip()
        for line in env.splitlines()
        if re.search(r"nvidia|gpu|radeon|instinct|tesla|rtx|gaudi", line, re.IGNORECASE)
        and not line.strip().startswith("vllm serve")
    ]
    version_match = re.search(r"\bvllm\s+v?(\d+\.\d+[\w.+]*)", env, re.IGNORECASE)
    _write_json(
        csv_path.with_suffix(".manifest.json"),
        {
            "run_id": pid,
            "tool_version": APP_VERSION,
            "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "provider": p.label,
            "protocol": p.kind,
            "base_url": p.base_url,
            "model": p.model,
            "gpu_info": meta.get("gpu_info") or "; ".join(gpu_lines) or None,
            "vllm_version": (
                meta.get("vllm_version")
                or (server or {}).get("vllm_version")
                or (version_match.group(1) if version_match else None)
            ),
            "kv_block_size": meta.get("kv_block_size"),
            "num_replicas": meta.get("num_replicas", 1),
            "single_instance_declared": meta.get("num_replicas", 1) == 1,
            "cache_normalized_before_level": cfg.get("cache_normalized_before_level"),
            "cost_rates": meta.get("cost_rates"),
            "prefix_chars": len(prefix),
            "config": cfg,
            "env_notes": env,
            "server_before": server,
            "server_after": None,
            "warnings": [],
            "SERVER_RESTART_DETECTED": False,
        },
    )


def finalize_manifest(csv_path: Path, before: dict, after: dict):
    """Attach the closing server snapshot and restart flags to a manifest."""
    manifest = load_manifest(csv_path)
    restart, warnings = compare_server_states(before, after)
    manifest.update(
        {
            "server_after": after,
            "warnings": warnings,
            "SERVER_RESTART_DETECTED": restart,
            "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
    )
    _write_json(csv_path.with_suffix(".manifest.json"), manifest)


def save_summary(csv_path: Path, summary: dict):
    """Write a JSON summary next to the corresponding CSV file."""
    _write_json(csv_path.with_suffix(".summary.json"), summary)


# ---------------------------------------------------------------- trial execution

@dataclass
class RunContext:
    """Settings shared by all requests recorded in one run."""

    path: Path
    prefix_id: str
    mode: str
    apc_state: str
    rates: dict
    block_size: int = None
    use_metrics: bool = True
    server_start: float = None


def execute_request(p: Provider, text: str, condition: str, ctx: RunContext,
                    uncached_price=None, extra: dict = None, cache_salt=None):
    """Measure one request, derive cache and cost quantities, and persist the row."""
    metrics_before = cache_metrics(p.base_url) if ctx.use_metrics else {}
    ttft, cached, usage = measure_ttft(p, text, cache_salt=cache_salt)
    metrics_after = cache_metrics(p.base_url) if ctx.use_metrics else {}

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

    reported_tokens = total_input_tokens(usage)
    prompt_tokens = reported_tokens or estimate_tokens(text + " " + QUESTION)
    observed = cached if cached is not None else (hits if queries > 0 else None)
    share = cache_share_of(observed, prompt_tokens)
    price = ctx.rates["input_price_per_mtok"] if uncached_price is None else uncached_price
    cost = modeled_cost(prompt_tokens, share, ctx.rates, price)

    cached_blocks = total_blocks = None
    if ctx.block_size:
        # At least the final prompt token is always recomputed.
        total_blocks = int((prompt_tokens - 1) // ctx.block_size)
        if observed is not None:
            cached_blocks = min(int(observed // ctx.block_size), total_blocks)

    row = {
        "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "condition": condition,
        "ttft_ms": round(ttft, 2) if ttft is not None else None,
        "cache_read_tokens": cached,
        "cache_hits_delta": hits if queries > 0 else None,
        "cache_queries_delta": queries if queries > 0 else None,
        "api_hit": api_hit,
        "truth_source": source,
        "prompt_tokens": prompt_tokens,
        "model": p.model,
        "provider": p.label,
        "apc_state": ctx.apc_state,
        "prefix_id": ctx.prefix_id,
        "mode": ctx.mode,
        "metrics_delta": json.dumps(delta, ensure_ascii=False) if delta else None,
        "cache_share": round(share, 6) if share is not None else None,
        "modeled_cost_usd": round(cost, 10) if cost is not None else None,
        "uncached_price_per_mtok": price,
        "cache_write_tokens": usage.get("cache_creation_input_tokens"),
        "token_count_source": "usage" if reported_tokens else "estimate",
        "kv_block_size": ctx.block_size,
        "cached_blocks": cached_blocks,
        "total_blocks": total_blocks,
        "server_uptime_seconds": (
            round(time.time() - ctx.server_start, 1) if ctx.server_start else None
        ),
        **(extra or {}),
    }
    log_row(ctx.path, row)
    return row


def run_trial(p, prefix, sham, ctx: RunContext, condition, preheat_pause=1.5,
              jitter=(0.4, 1.2), extra=None):
    """Run one sham-preheated warm/cold trial and persist its measurements."""
    # The preheating procedure is identical in both conditions; only its text differs.
    measure_ttft(p, prefix if condition == "warm" else sham)
    time.sleep(preheat_pause)
    text = prefix if condition == "warm" else cold_variant(prefix)
    row = execute_request(p, text, condition, ctx, extra=extra)
    time.sleep(random.uniform(*jitter))
    return row


def run_filler(p: Provider, volume_tokens: int, request_tokens: int,
               max_requests=2000, on_progress=None):
    """Send unique prompts until the requested token volume has been processed.

    Volume is accumulated from reported usage, so tokenizer approximation in
    ``make_prefix`` does not bias the load. Returns (requests, tokens).
    """
    sent_requests, sent_tokens = 0, 0
    while sent_tokens < volume_tokens and sent_requests < max_requests:
        text = make_prefix(request_tokens)
        _, _, usage = measure_ttft(p, text)
        sent_tokens += total_input_tokens(usage) or estimate_tokens(text)
        sent_requests += 1
        if on_progress:
            on_progress(sent_requests, sent_tokens)
    if sent_tokens < volume_tokens:
        raise RuntimeError(f"Filler limit of {max_requests} requests reached before target load.")
    return sent_requests, sent_tokens


def run_eviction_level(p, ctx: RunContext, ratio, capacity_tokens, target_tokens,
                       filler_request_tokens, preheat_pause, group, on_progress=None,
                       normalize_cache_before_level=True, on_normalize=None):
    """Preheat, apply filler load, then measure the recovery and follow-up calls.

    With ``normalize_cache_before_level``, at least 1.05 x capacity of unique
    tokens is sent first to evict entries left by earlier levels (assumes an
    LRU cache and an otherwise idle server).
    """
    if normalize_cache_before_level:
        run_filler(
            p, math.ceil(1.05 * capacity_tokens), filler_request_tokens,
            on_progress=on_normalize,
        )
    prefix = make_prefix(target_tokens)
    tags = {"filler_ratio": ratio, "trial_group": group}
    execute_request(p, prefix, PREHEAT, ctx, extra=tags)
    time.sleep(preheat_pause)
    requests_sent, tokens_sent = run_filler(
        p, int(round(ratio * capacity_tokens)), filler_request_tokens,
        on_progress=on_progress,
    )
    tags.update({"filler_requests": requests_sent, "filler_tokens": tokens_sent})
    execute_request(
        p, prefix, RECOVERY, ctx,
        uncached_price=ctx.rates["cache_write_price_per_mtok"], extra=tags,
    )
    execute_request(p, prefix, FOLLOW_UP, ctx, extra=tags)


def run_mutation_trial(p, ctx: RunContext, block, target_tokens, preheat_pause, group):
    """Preheat a fresh prefix, then resend it clean or mutated at one block.

    ``block`` is None for the clean arm.
    """
    prefix = make_prefix(target_tokens)
    _, _, usage = measure_ttft(p, prefix)
    time.sleep(preheat_pause)
    if block is None:
        return execute_request(p, prefix, MUTATION_CLEAN, ctx, extra={"trial_group": group})
    prompt_tokens = total_input_tokens(usage) or estimate_tokens(prefix)
    text, divergence, source, converged = mutate_at_block(
        p, prefix, block, ctx.block_size or DEFAULT_BLOCK_SIZE, prompt_tokens
    )
    return execute_request(
        p, text, MUTATION_BLOCK, ctx,
        extra={
            "trial_group": group,
            "mutation_block": block,
            "mutation_token_index": divergence,
            "mutation_position_source": source,
            "mutation_converged": converged,
        },
    )


def run_aa_trial(p, ctx: RunContext, prefix, sham, label, state, preheat_pause):
    """Run one A/A trial: the protocol depends on ``state`` but never on ``label``."""
    measure_ttft(p, prefix if state == "warm" else sham)
    time.sleep(preheat_pause)
    text = prefix if state == "warm" else cold_variant(prefix)
    return execute_request(p, text, label, ctx)


def run_salt_trial(p, ctx: RunContext, arm, target_tokens, preheat_pause, group):
    """Run one isolation trial with a fresh prefix and fresh salts.

    SALT_SAME probes under the preheating salt, SALT_CROSS under a different
    salt, and SALT_COLD probes a prefix that was never sent.
    """
    prefix = make_prefix(target_tokens)
    owner, other = uuid.uuid4().hex, uuid.uuid4().hex
    preheat = make_prefix(target_tokens) if arm == SALT_COLD else prefix
    measure_ttft(p, preheat, cache_salt=owner)
    time.sleep(preheat_pause)
    return execute_request(
        p, prefix, arm, ctx, extra={"trial_group": group},
        cache_salt=other if arm == SALT_CROSS else owner,
    )


# ---------------------------------------------------------------- statistics

def auc(warm, cold):
    """Estimate P(cold latency > warm latency); 0.5 is chance-level separation."""
    if not warm or not cold:
        return float("nan")
    wins = sum((cold_value > warm_value) + 0.5 * (cold_value == warm_value)
               for warm_value in warm for cold_value in cold)
    return wins / (len(warm) * len(cold))


def auc_bootstrap_ci(warm, cold, n_boot=1000, seed=42):
    """Return a percentile 95% CI for AUC using stratified resampling.

    Warm and cold samples are resampled with replacement independently, which
    preserves the class sizes. Ties count one half.
    """
    if not warm or not cold:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    warm_array, cold_array = np.asarray(warm, float), np.asarray(cold, float)
    estimates = np.empty(n_boot)
    for index in range(n_boot):
        warm_sample = np.sort(rng.choice(warm_array, warm_array.size))
        cold_sample = rng.choice(cold_array, cold_array.size)
        below = np.searchsorted(warm_sample, cold_sample, side="left")
        below_or_tied = np.searchsorted(warm_sample, cold_sample, side="right")
        estimates[index] = (below + below_or_tied).mean() / (2 * warm_array.size)
    low, high = np.percentile(estimates, [2.5, 97.5])
    return float(low), float(high)


def format_auc(value, low, high):
    """Format an AUC estimate with its confidence interval."""
    return f"{value:.3f} [95% CI: {low:.3f}–{high:.3f}]"


def describe_separation(value, low, high):
    """Return a neutral statistical statement about the direction of the effect."""
    statement = f"P(cold > warm) = {format_auc(value, low, high)}. "
    if low > 0.5:
        return statement + "The interval lies above 0.5: cold requests tended to be slower."
    if high < 0.5:
        return statement + "The interval lies below 0.5: cold requests tended to be faster."
    return statement + "The interval includes 0.5: no direction of effect is resolved."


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


def median_of(frame: pd.DataFrame, column: str):
    """Return the median of a possibly absent or empty numeric column, or None."""
    if column not in frame:
        return None
    values = pd.to_numeric(frame[column], errors="coerce").dropna()
    return float(values.median()) if len(values) else None


def trials_with_hit(frame: pd.DataFrame) -> str:
    """Describe run-level survival with an explicit trial denominator."""
    if "api_hit" not in frame:
        return "unobserved"
    known = frame.api_hit.dropna().astype(str).str.lower()
    if not len(known):
        return "unobserved"
    return f"{int((known == 'true').sum())} / {len(known)} trials with hit > 0"


def survived_blocks(frame: pd.DataFrame) -> str:
    """Describe block-level survival with an explicit block denominator."""
    cached, total = median_of(frame, "cached_blocks"), median_of(frame, "total_blocks")
    if cached is None or total is None:
        return "unobserved"
    return f"{cached:g} / {total:g} cached blocks"


def aggregate(frame: pd.DataFrame, keys: list) -> pd.DataFrame:
    """Aggregate trial rows by the given columns using medians and labelled counts."""
    records = []
    for group_key, group in frame.groupby(keys, dropna=False, sort=True):
        group_key = group_key if isinstance(group_key, tuple) else (group_key,)
        records.append(
            {
                **dict(zip(keys, group_key)),
                "trials": len(group),
                "ttft_ms": median_of(group, "ttft_ms"),
                "cache_share": median_of(group, "cache_share"),
                "modeled_cost_usd": median_of(group, "modeled_cost_usd"),
                "block_survival (median)": survived_blocks(group),
                "run_survival": trials_with_hit(group),
            }
        )
    return pd.DataFrame(records)


def drop_warmup(frame: pd.DataFrame, discard_first_rows=0) -> pd.DataFrame:
    """Exclude warm-up rows, falling back to positional exclusion for old CSVs."""
    if "is_warmup" in frame and frame["is_warmup"].notna().any():
        return frame[frame["is_warmup"].astype(str).str.lower() != "true"]
    return frame.iloc[discard_first_rows:]


def summarize_csv(path: Path) -> dict:
    """Summarize a run, excluding its warm-up observations."""
    frame = pd.read_csv(path)
    manifest = load_manifest(path)

    config = manifest.get("config") or {}
    discard_first_rows = int(config.get("discard_first_rows", 0))
    frame = drop_warmup(frame, discard_first_rows)
    if "ttft_ms" in frame:
        frame = frame[frame.ttft_ms.notna()]

    warm_frame = frame[frame.condition == "warm"]
    cold_frame = frame[frame.condition == "cold"]
    warm, cold = warm_frame.ttft_ms.tolist(), cold_frame.ttft_ms.tolist()
    both = bool(warm and cold)
    accuracy, _ = best_accuracy(warm, cold)
    value = auc(warm, cold)
    low, high = auc_bootstrap_ci(warm, cold)
    warm_cost = median_of(warm_frame, "modeled_cost_usd")
    cold_cost = median_of(cold_frame, "modeled_cost_usd")
    return {
        "run": path.stem,
        "mode": config.get("mode", "?"),
        "apc": config.get("apc_state", "?"),
        "model": manifest.get("model", "?"),
        "n": len(warm) + len(cold),
        "AUC": round(value, 3) if both else None,
        "AUC_95CI": [round(low, 3), round(high, 3)] if both else None,
        "AUC_report": format_auc(value, low, high) if both else None,
        "acc": round(accuracy, 3) if both else None,
        "warm_med": round(pd.Series(warm).median(), 1) if warm else None,
        "cold_med": round(pd.Series(cold).median(), 1) if cold else None,
        "warm_cost_med_usd": warm_cost,
        "cold_cost_med_usd": cold_cost,
        "cost_ratio_cold_warm": (
            round(cold_cost / warm_cost, 3) if warm_cost and cold_cost is not None else None
        ),
        "cache_share_med": median_of(frame, "cache_share"),
        "modeled_cost_total_usd": (
            float(pd.to_numeric(frame.modeled_cost_usd, errors="coerce").sum(min_count=1))
            if "modeled_cost_usd" in frame and frame.modeled_cost_usd.notna().any()
            else None
        ),
        "warm_survival": trials_with_hit(warm_frame) if warm else None,
        "cold_survival": trials_with_hit(cold_frame) if cold else None,
        "restart_detected": manifest.get("SERVER_RESTART_DETECTED"),
    }


def compare_arms(frame: pd.DataFrame, reference: str, test: str):
    """Return AUC = P(test TTFT > reference TTFT) with its CI, or None."""
    low_arm = frame[frame.condition == reference].ttft_ms.dropna().tolist()
    high_arm = frame[frame.condition == test].ttft_ms.dropna().tolist()
    if not low_arm or not high_arm:
        return None
    return (auc(low_arm, high_arm), *auc_bootstrap_ci(low_arm, high_arm))


def save_condition_summary(csv_path: Path, keys: list):
    """Persist per-condition aggregates for probe runs."""
    if not csv_path.exists():
        return
    table = aggregate(pd.read_csv(csv_path), keys)
    save_summary(
        csv_path,
        {
            **summarize_csv(csv_path),
            "cost_label": COST_LABEL,
            "conditions": json.loads(table.to_json(orient="records")),
        },
    )


def load_block_sweep(paths) -> pd.DataFrame:
    """Compare recovery calls across saved runs by block size and filler ratio."""
    records = []
    for path in paths:
        frame = pd.read_csv(path)
        if "filler_ratio" not in frame:
            continue
        frame = frame[frame.condition == RECOVERY]
        if frame.empty:
            continue
        table = aggregate(frame, ["kv_block_size", "filler_ratio"])
        manifest = load_manifest(path)
        table.insert(0, "run", path.stem)
        table["tool_version"] = manifest.get("tool_version") or "legacy"
        table["cache_normalized"] = bool(manifest.get("cache_normalized_before_level", False))
        table["restart_detected"] = manifest.get("SERVER_RESTART_DETECTED")
        records.append(table)
    if not records:
        return pd.DataFrame()
    sweep = pd.concat(records, ignore_index=True)
    if sweep[["tool_version", "cache_normalized"]].drop_duplicates().shape[0] > 1:
        st.warning(
            "Sweep mixes tool versions or normalization regimes; eviction boundaries are not comparable across them."
        )
    return sweep.sort_values(
        ["tool_version", "cache_normalized", "kv_block_size", "filler_ratio", "run"]
    )


def vllm_commands(model, base_url, sizes, capacity_tokens) -> str:
    """Generate launch commands that hold token capacity constant across block sizes."""
    port = urlparse(base_url).port or 8000
    return "\n\n".join(
        f"# block size {size}: {capacity_tokens // size} blocks "
        f"(~{capacity_tokens // size * size} tokens)\n"
        f"vllm serve {model} --port {port} \\\n"
        f"  --enable-prefix-caching --enable-prompt-tokens-details \\\n"
        f"  --block-size {size} --num-gpu-blocks-override {capacity_tokens // size}"
        for size in sizes
    )


# ---------------------------------------------------------------- charts

def metric_chart(table: pd.DataFrame, x, x_title, y, y_title, title, color=None):
    """Build a line-and-point chart with a fixed-width y axis for alignment."""
    encoding = {
        "x": alt.X(f"{x}:Q", title=x_title),
        "y": alt.Y(f"{y}:Q", title=y_title, axis=alt.Axis(minExtent=80)),
        "tooltip": list(table.columns),
    }
    if color:
        encoding["color"] = alt.Color(
            f"{color}:N", title=None, legend=alt.Legend(orient="top", labelLimit=400)
        )
    return (
        alt.Chart(table)
        .mark_line(point=True)
        .encode(**encoding)
        .properties(title=title, height=260)
    )


def format_usd(value):
    """Format a modeled cost for display."""
    return "n/a" if value is None else f"${value:.6f}"


def format_ms(value):
    """Format a latency for display."""
    return "n/a" if value is None else f"{value:.0f} ms"


def show_run_warnings(path: Path):
    """Surface restart and server-identity warnings stored in a manifest."""
    manifest = load_manifest(path)
    if manifest.get("SERVER_RESTART_DETECTED"):
        st.error(
            "SERVER_RESTART_DETECTED: cache state was reset during this run. "
            "Do not attribute misses to eviction."
        )
    for message in manifest.get("warnings") or []:
        st.warning(message)
    declared = manifest.get("single_instance_declared", manifest.get("single_instance_verified"))
    if declared is False or (manifest.get("num_replicas") or 1) > 1:
        st.warning(
            "Multiple replicas declared (num_replicas > 1): local cache state and "
            "restart detection are not guaranteed."
        )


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

    st.header("Cost model")
    input_price = st.number_input(
        "Input price (USD per MTok)", min_value=0.0, value=1.40, step=0.01,
        format="%.4f", key="input_price_per_mtok",
    )
    cache_read_price = st.number_input(
        "Cache-read price (USD per MTok)", min_value=0.0, value=0.26, step=0.01,
        format="%.4f", key="cache_read_price_per_mtok",
    )
    cache_write_price = st.number_input(
        "Cache-write price (USD per MTok)", min_value=0.0, value=1.40, step=0.01,
        format="%.4f", key="cache_write_price_per_mtok",
    )
    if cache_write_price < input_price:
        st.warning("The cache-write price is below the input price; verify the rate card.")
    st.caption(f"{COST_LABEL}: an accounting model, not a billing record.")
    cost_rates = {
        "input_price_per_mtok": input_price,
        "cache_read_price_per_mtok": cache_read_price,
        "cache_write_price_per_mtok": cache_write_price,
    }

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
    gpu_info = st.text_input("GPU (blank: taken from the notes)")
    vllm_version = st.text_input("vLLM version (blank: auto-detect)")
    num_replicas = st.number_input("Number of replicas", 1, 1024, 1)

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
    if kind == "anthropic" and "haiku-4-5" in model and target_tokens < 6144:
        st.warning(
            "Claude Haiku 4.5 does not cache prefixes shorter than 4096 tokens. "
            "The synthetic prefix may be shorter than its nominal length; use 6144 or more "
            "and check the reported prompt_tokens."
        )


def provider():
    """Validate the selected provider credentials and create a connection object."""
    if preset_config["requires_api_key"] and not api_key:
        st.warning("An API key is required for the selected hosted provider.")
        st.stop()
    return Provider(kind, model, api_key, base_url, provider_preset)


def single_instance_ok() -> bool:
    """Report whether stateful cache probes may run on the declared deployment."""
    if num_replicas > 1:
        st.error(
            "This probe requires num_replicas == 1: without sticky routing, local "
            "cache state and restart detection are unreliable."
        )
        return False
    return True


def start_run(p, mode, config, prefix="", sham=""):
    """Create a run's files and return its context and opening server snapshot."""
    run_id = uuid.uuid4().hex[:8]
    path = RUNS / f"{mode}_{datetime.now():%Y%m%d_%H%M%S}_{run_id}.csv"
    server = probe_server(p.base_url) if p.kind == "openai_compat" and use_metrics else None
    block_size = kv_block_size if p.label == LOCAL_PRESET else None
    config = {
        "mode": mode,
        "apc_state": apc_state,
        "target_tokens": int(target_tokens),
        "preheat_pause": preheat_pause,
        "use_metrics": use_metrics,
        "kv_block_size": block_size,
        "max_tokens": 1,
        "temperature": 0,
        **config,
    }
    meta = {
        "gpu_info": gpu_info.strip(),
        "vllm_version": vllm_version.strip(),
        "kv_block_size": block_size,
        "num_replicas": int(num_replicas),
        "cost_rates": cost_rates,
    }
    save_manifest(path, p, prefix, sham, run_id, config, env, meta, server)
    ctx = RunContext(
        path, run_id, mode, apc_state, dict(cost_rates), block_size, use_metrics,
        (server or {}).get("process_start_time_seconds"),
    )
    return ctx, server


def finish_run(p, path: Path, server_before):
    """Take the closing server snapshot and update the manifest."""
    after = probe_server(p.base_url) if server_before is not None else None
    finalize_manifest(path, server_before, after)


def select_run(mode, label):
    """Offer the saved runs of one mode, newest first."""
    files = sorted(RUNS.glob(f"{mode}_*.csv"), reverse=True)
    if not files:
        st.info("No runs of this type have been recorded yet.")
        return None
    return st.selectbox(label, files, format_func=lambda item: item.name)


tab_lab, tab_blind, tab_evict, tab_mutation, tab_controls, tab_data = st.tabs(
    ["Lab", "Blind Test", "Eviction & Recovery", "Block Mutation", "Controls", "Data"]
)

# The block-size selector is created first because every tab records its value.
with tab_evict:
    kv_block_size = st.selectbox(
        "KV-cache block size of the running server (tokens)",
        BLOCK_SIZES,
        index=BLOCK_SIZES.index(DEFAULT_BLOCK_SIZE),
        key="kv_block_size",
        help=(
            "Must match the server's --block-size; the client cannot verify it. "
            "Some builds restrict or override block sizes, so check the startup log."
        ),
    )

# ---------------- Lab: balanced randomized warm/cold measurements
with tab_lab:
    n_pairs = st.number_input("Number of trials per condition", 5, 200, 30)
    warmup = st.number_input(
        "Warm-up pairs (run first, excluded from statistics)", 0, 10, 2
    )

    if st.button("Run experiment", type="primary"):
        p = provider()
        prefix, sham = make_prefix(target_tokens), make_prefix(target_tokens)
        ctx, server_before = start_run(
            p,
            "lab",
            {
                "n_pairs": int(n_pairs),
                "warmup_pairs": int(warmup),
                "sham_preheat": True,
            },
            prefix,
            sham,
        )

        # Shuffle each phase separately so that warm-up trials always run first.
        warmup_pairs = ["warm", "cold"] * int(warmup)
        main_pairs = ["warm", "cold"] * int(n_pairs)
        random.shuffle(warmup_pairs)
        random.shuffle(main_pairs)  # Reduces confounding by temporal drift.
        order = warmup_pairs + main_pairs
        rows, progress, status = [], st.progress(0.0), st.empty()

        for index, condition in enumerate(order):
            status.text(f"Trial {index + 1}/{len(order)} · {condition}")
            try:
                rows.append(run_trial(
                    p, prefix, sham, ctx, condition, preheat_pause,
                    extra={"is_warmup": index < len(warmup_pairs)},
                ))
            except Exception as error:
                st.error(f"Trial {index + 1} failed: {error}")
            progress.progress((index + 1) / len(order))
        finish_run(p, ctx.path, server_before)
        status.text("Experiment complete")
        st.session_state.lab = (rows, str(ctx.path))

    if "lab" in st.session_state:
        rows, path = st.session_state.lab
        show_run_warnings(Path(path))
        frame = drop_warmup(pd.DataFrame(rows, columns=FIELDS))
        if "ttft_ms" in frame.columns:
            frame = frame[frame.ttft_ms.notna()]
        warm_frame = frame[frame.condition == "warm"]
        cold_frame = frame[frame.condition == "cold"]
        warm, cold = warm_frame.ttft_ms.tolist(), cold_frame.ttft_ms.tolist()

        if warm and cold:
            auc_value = auc(warm, cold)
            low, high = auc_bootstrap_ci(warm, cold)
            accuracy, threshold = best_accuracy(warm, cold)
            st.markdown(f"**AUC:** {format_auc(auc_value, low, high)}")
            st.caption(
                describe_separation(auc_value, low, high)
                + " The bootstrap treats trials as independent; temporal drift can widen "
                "the true uncertainty."
            )
            col1, col2, col3 = st.columns(3)
            col1.metric(
                "Best threshold accuracy (in-sample)",
                f"{accuracy:.0%}",
                help=f"Estimated threshold: {threshold:.0f} ms" if threshold is not None else None,
            )
            col2.metric("Warm median", f"{pd.Series(warm).median():.0f} ms")
            col3.metric("Cold median", f"{pd.Series(cold).median():.0f} ms")

            warm_cost = median_of(warm_frame, "modeled_cost_usd")
            cold_cost = median_of(cold_frame, "modeled_cost_usd")
            st.markdown(f"**{COST_LABEL}**")
            col1, col2, col3 = st.columns(3)
            col1.metric("Warm median cost", format_usd(warm_cost))
            col2.metric("Cold median cost", format_usd(cold_cost))
            col3.metric(
                "Cost ratio (cold / warm)",
                f"{cold_cost / warm_cost:.2f}×"
                if warm_cost and cold_cost is not None else "n/a",
            )
            st.bar_chart(hist_df(warm, cold))
            if warm_cost is not None and cold_cost is not None:
                costs = pd.DataFrame(
                    {"condition": ["warm", "cold"], "cost": [warm_cost, cold_cost]}
                )
                st.altair_chart(
                    alt.Chart(costs)
                    .mark_bar()
                    .encode(
                        x=alt.X("condition:N", title=None),
                        y=alt.Y("cost:Q", title="USD per request (median)"),
                    )
                    .properties(title=COST_LABEL, height=220),
                    width="stretch",
                )

            known = frame[frame.api_hit.notna()]
            if len(known):
                matched = int(((known.api_hit == True) == (known.condition == "warm")).sum())
                sources = ", ".join(sorted(set(known.truth_source)))
                st.caption(
                    f"Cache-ground-truth agreement ({sources}): the experimental condition "
                    f"matched the reported cache-hit state in {matched} / {len(known)} trials. "
                    f"Warm: {trials_with_hit(warm_frame)}; cold: {trials_with_hit(cold_frame)}."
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
        st.dataframe(frame, width="stretch")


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
            "ctx": None,
            "server": None,
        },
    )

    if st.button("Run a blind trial", type="primary"):
        p = provider()
        if blind.get("ctx") is None:
            blind["prefix"], blind["sham"] = (
                make_prefix(target_tokens),
                make_prefix(target_tokens),
            )
            blind["ctx"], blind["server"] = start_run(
                p,
                "blind",
                {"discard_first_rows": 0, "sham_preheat": True},
                blind["prefix"],
                blind["sham"],
            )
        condition = random.choice(["warm", "cold"])
        with st.spinner("Running the hidden trial..."):
            try:
                blind["pending"] = run_trial(
                    p, blind["prefix"], blind["sham"], blind["ctx"], condition, preheat_pause
                )
                finish_run(p, blind["ctx"].path, blind["server"])
            except Exception as error:
                blind["pending"] = None
                st.error(str(error))

    if blind.get("ctx") is not None:
        show_run_warnings(blind["ctx"].path)

    if blind["pending"]:
        observed_ttft = blind["pending"]["ttft_ms"]
        if observed_ttft is None:
            st.warning("No first-token event was observed. Run another trial.")
            blind["pending"] = None
        else:
            st.metric("Time to first token", f"{observed_ttft:.0f} ms")
            col1, col2 = st.columns(2)
            guess = None
            if col1.button("Previously seen prefix (warm)", width="stretch"):
                guess = "warm"
            if col2.button("No previous matching prefix (cold)", width="stretch"):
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


# ---------------- Eviction & Recovery: filler ladder, baseline, block-size sweep
with tab_evict:
    st.subheader("Eviction & Recovery Probe")
    st.write(
        "Each level preheats a fresh target prefix, sends unique filler prompts, then "
        "measures the first call after the load and the follow-up call. Run it against "
        "an otherwise idle server."
    )
    col1, col2, col3 = st.columns(3)
    capacity_tokens = col1.number_input(
        "KV-cache capacity (tokens)", 1024, 100_000_000, 65536, step=1024,
        help="Take it from the server startup log or fix it with --num-gpu-blocks-override.",
    )
    filler_request_tokens = col2.number_input(
        "Approximate filler prompt length (tokens)", 512, 100_000, 4000, step=512
    )
    repeats = col3.number_input("Repetitions per load level", 1, 100, 3)
    ratios_text = st.text_input(
        "Filler load ratios (fraction of capacity)", "0.0, 0.5, 0.9, 1.0, 1.1"
    )

    normalize_cache_before_level = st.checkbox(
        "Normalize the cache before each level", value=True,
        help="Sends at least 1.05 x capacity of unique tokens before each preheat.",
    )

    if st.button("Run eviction ladder", type="primary") and single_instance_ok():
        p = provider()
        try:
            ratios = [float(item) for item in ratios_text.split(",") if item.strip()]
        except ValueError:
            ratios = []
        if not ratios or not all(0.0 <= ratio <= 5.0 for ratio in ratios):
            st.error("Enter comma-separated load ratios between 0 and 5.")
        else:
            load = sum(ratios) + (1.05 * len(ratios) if normalize_cache_before_level else 0)
            approx_tokens = load * capacity_tokens * repeats
            st.caption(f"Planned filler volume: about {approx_tokens:,.0f} tokens.")
            ctx, server_before = start_run(
                p,
                "eviction",
                {
                    "filler_ratios": ratios,
                    "capacity_tokens": int(capacity_tokens),
                    "filler_request_tokens": int(filler_request_tokens),
                    "repeats": int(repeats),
                    "cache_normalized_before_level": normalize_cache_before_level,
                    "discard_first_rows": 0,
                },
            )
            order = [(ratio, rep) for rep in range(int(repeats)) for ratio in ratios]
            random.shuffle(order)
            progress, status = st.progress(0.0), st.empty()
            for index, (ratio, rep) in enumerate(order):
                label = f"Level {index + 1}/{len(order)} · load ratio {ratio:g}"
                status.text(label)
                try:
                    run_eviction_level(
                        p, ctx, ratio, int(capacity_tokens), int(target_tokens),
                        int(filler_request_tokens), preheat_pause, f"{ratio:g}-{rep}",
                        on_progress=lambda n, tokens, label=label: status.text(
                            f"{label} · filler {n} requests, {tokens:,} tokens"
                        ),
                        normalize_cache_before_level=normalize_cache_before_level,
                        on_normalize=lambda n, tokens, label=label: status.text(
                            f"{label} · normalizing {n} requests, {tokens:,} tokens"
                        ),
                    )
                except Exception as error:
                    st.error(f"{label} failed: {error}")
                progress.progress((index + 1) / len(order))
            finish_run(p, ctx.path, server_before)
            save_condition_summary(ctx.path, ["filler_ratio", "condition"])
            status.text("Eviction ladder complete")

    st.markdown("#### Results")
    eviction_path = select_run("eviction", "Eviction run")
    if eviction_path and eviction_path.exists():
        show_run_warnings(eviction_path)
        data = pd.read_csv(eviction_path)
        table = aggregate(data, ["filler_ratio", "condition"])
        table["series"] = table.condition.map(EVICTION_SERIES)
        chart_data = table[["filler_ratio", "series", "ttft_ms", "modeled_cost_usd"]]
        st.altair_chart(
            metric_chart(chart_data.dropna(subset=["ttft_ms"]), "filler_ratio",
                         "Filler load ratio", "ttft_ms", "TTFT (ms)",
                         "Median TTFT", "series"),
            width="stretch",
        )
        if chart_data.modeled_cost_usd.notna().any():
            st.altair_chart(
                metric_chart(chart_data.dropna(subset=["modeled_cost_usd"]), "filler_ratio",
                             "Filler load ratio", "modeled_cost_usd", "Modeled cost (USD)",
                             COST_LABEL, "series"),
                width="stretch",
            )
        else:
            st.info(
                "Cache share was not observed, so no cost was modeled. Enable /metrics or "
                "--enable-prompt-tokens-details."
            )

        level = st.selectbox("Load level", sorted(data.filler_ratio.dropna().unique()))
        at_level = data[data.filler_ratio == level]
        recovery = at_level[at_level.condition == RECOVERY]
        warm_reference = at_level[at_level.condition == FOLLOW_UP]
        cold_reference = data[data.condition == PREHEAT]

        st.markdown("**First call after eviction (Recovery)** versus steady state")
        references = (
            ("Recovery", recovery),
            ("Warm (second call)", warm_reference),
            ("Cold (first call)", cold_reference),
        )
        for column, (name, subset) in zip(st.columns(3), references):
            column.metric(f"{name} median", format_ms(median_of(subset, "ttft_ms")))
            column.metric(
                f"{name} median cost", format_usd(median_of(subset, "modeled_cost_usd"))
            )
            column.caption(f"{survived_blocks(subset)} · {trials_with_hit(subset)}")

        recovery_cost = median_of(recovery, "modeled_cost_usd")
        warm_cost = median_of(warm_reference, "modeled_cost_usd")
        cold_cost = median_of(cold_reference, "modeled_cost_usd")
        if warm_cost and cold_cost is not None:
            st.metric("Cost ratio (cold / warm)", f"{cold_cost / warm_cost:.2f}×")

        st.markdown(f"#### Amortization over a session · {COST_LABEL}")
        if recovery_cost is None or warm_cost is None:
            st.info("Recovery and warm costs are required for amortization.")
        else:
            threshold = st.slider(
                "Recovery dominates while its share of session cost exceeds", 0.05, 0.95, 0.5
            )
            session = amortization_table(recovery_cost, warm_cost, threshold=threshold)
            crossover = session[~session.recovery_dominates]
            st.write(
                f"The recovery call stops dominating at K = {int(crossover['K (calls)'].iloc[0])}."
                if len(crossover)
                else "The recovery call still dominates at K = 20."
            )
            st.altair_chart(
                metric_chart(session, "K (calls)", "Session length K (calls)",
                             "mean_cost_per_call_usd", "Mean cost per call (USD)",
                             COST_LABEL),
                width="stretch",
            )
            st.dataframe(session, width="stretch", hide_index=True)
        st.dataframe(table.drop(columns="series"), width="stretch", hide_index=True)

    st.subheader("Cold-start / Post-restart baseline")
    st.write(
        "Sends unique prompts with no preheating and no filler. Use it immediately after a "
        "restart to separate an empty cache from load-induced eviction. Only the first "
        "request is the true first post-restart call."
    )
    baseline_count = st.number_input("Baseline requests", 1, 100, 5)
    if st.button("Run cold-start baseline") and single_instance_ok():
        p = provider()
        ctx, server_before = start_run(p, "baseline", {"discard_first_rows": 0})
        if server_before and server_before.get("server_uptime_seconds") is not None:
            st.write(f"Server uptime: {server_before['server_uptime_seconds']:.0f} s")
        else:
            st.warning("Server uptime is unavailable; record the restart time manually.")
        with st.spinner("Measuring the baseline..."):
            for index in range(int(baseline_count)):
                try:
                    execute_request(
                        p, make_prefix(target_tokens), BASELINE, ctx,
                        extra={"trial_group": index},
                    )
                except Exception as error:
                    st.error(f"Baseline request {index + 1} failed: {error}")
        finish_run(p, ctx.path, server_before)
        save_condition_summary(ctx.path, ["condition"])
    baseline_path = select_run("baseline", "Baseline run")
    if baseline_path and baseline_path.exists():
        show_run_warnings(baseline_path)
        st.dataframe(
            pd.read_csv(baseline_path)[
                ["trial_group", "server_uptime_seconds", "ttft_ms", "cache_share",
                 "modeled_cost_usd"]
            ],
            width="stretch",
            hide_index=True,
        )

    st.subheader("Block-Size Sweep")
    sweep_sizes = st.multiselect("Block sizes to launch", BLOCK_SIZES, default=BLOCK_SIZES)
    st.code(vllm_commands(model, base_url, sweep_sizes, int(capacity_tokens)), language="bash")
    st.caption(
        "Restart the server for each size, set the block-size selector to match, and rerun "
        "the ladder. Capacity in tokens is held constant. Verify the effective block size "
        "in the startup log."
    )
    sweep = load_block_sweep(sorted(RUNS.glob("eviction_*.csv")))
    if sweep.empty:
        st.info("No eviction runs are available for comparison.")
    else:
        st.write("Recovery calls by block size × filler ratio × survival")
        if sweep[["tool_version", "cache_normalized"]].drop_duplicates().shape[0] > 1:
            st.warning(
                "Sweep mixes tool versions or normalization regimes; eviction boundaries are not comparable across them."
            )
        st.dataframe(sweep, width="stretch", hide_index=True)
        st.caption(
            "Do not compare eviction thresholds across runs with different "
            "tool_version or cache_normalized settings."
        )


# ---------------- Block Mutation: cascading invalidation of the block-hash chain
with tab_mutation:
    st.subheader("First-Block Mutation Probe")
    st.write(
        "Arm A resends the preheated prefix unchanged. Arm B resends it with block k "
        "modified (block 0: a new first line). In a chained block hash, only the k blocks "
        "preceding the mutation should survive. Each trial uses a fresh prefix."
    )
    blocks = st.multiselect("Mutated block positions k", [0, 1, 2, 4, 8, 16, 32],
                            default=[0, 1, 2, 4])
    mutation_repeats = st.number_input("Repetitions per arm", 1, 100, 5)

    if st.button("Run mutation probe", type="primary") and single_instance_ok():
        p = provider()
        if p.label != LOCAL_PRESET:
            st.error("Block Mutation requires the local / self-hosted preset (known block size).")
        else:
            ctx, server_before = start_run(
                p,
                "mutation",
                {
                    "mutation_blocks": blocks,
                    "repeats": int(mutation_repeats),
                    "mutation_block_size": int(kv_block_size),
                    "discard_first_rows": 0,
                },
            )
            arms = [None] + sorted(blocks)
            order = [(arm, rep) for rep in range(int(mutation_repeats)) for arm in arms]
            random.shuffle(order)
            progress, status = st.progress(0.0), st.empty()
            for index, (arm, rep) in enumerate(order):
                label = "clean prefix" if arm is None else f"block {arm} mutation"
                status.text(f"Trial {index + 1}/{len(order)} · {label}")
                try:
                    run_mutation_trial(
                        p, ctx, arm, int(target_tokens), preheat_pause, f"{label}-{rep}"
                    )
                except Exception as error:
                    st.error(f"{label} failed: {error}")
                progress.progress((index + 1) / len(order))
            finish_run(p, ctx.path, server_before)
            save_condition_summary(ctx.path, ["condition", "mutation_block"])
            status.text("Mutation probe complete")

    mutation_path = select_run("mutation", "Mutation run")
    if mutation_path and mutation_path.exists():
        show_run_warnings(mutation_path)
        data = pd.read_csv(mutation_path)
        table = aggregate(data, ["condition", "mutation_block"])
        clean = table[table.condition == MUTATION_CLEAN]
        mutated = table[table.condition == MUTATION_BLOCK].copy()
        if len(clean):
            st.write(
                f"Arm A (clean): TTFT {format_ms(clean.ttft_ms.iloc[0])}; "
                f"{clean['block_survival (median)'].iloc[0]}; {clean.run_survival.iloc[0]}."
            )
        for column, title, axis_title in (
            ("cache_share", "Surviving cache fraction", "cache_share"),
            ("ttft_ms", "Median TTFT by mutation position", "TTFT (ms)"),
        ):
            points = mutated[["mutation_block", column]].dropna()
            if len(points):
                st.altair_chart(
                    metric_chart(points, "mutation_block", "Mutated block k",
                                 column, axis_title, title),
                    width="stretch",
                )
        st.dataframe(table, width="stretch", hide_index=True)
        sources = data.get("mutation_position_source", pd.Series(dtype=object)).dropna()
        if (sources == "estimate").any():
            st.warning(
                "Some mutation positions were estimated because /tokenize was unavailable; "
                "do not treat them as exact block boundaries."
            )
        flags = data.get("mutation_converged", pd.Series(dtype=object)).dropna()
        failed = int((flags.astype(str).str.lower() == "false").sum())
        if failed:
            st.warning(
                f"{failed} mutation trial(s) did not converge to the requested block "
                "(mutation_converged = False). They are still included in the aggregates."
            )
        st.dataframe(data, width="stretch")


# ---------------- Controls: A/A negative control and cache-salt isolation
with tab_controls:
    st.subheader("A/A Negative Control")
    st.write(
        "Two arms follow an identical protocol under different labels. A separation "
        "between them indicates an artefact of ordering, drift or the test bench."
    )
    aa_state = st.radio("Cache state of both arms", ["warm", "cold"], horizontal=True)
    aa_trials = st.number_input("Trials per A/A arm", 5, 200, 30)
    if st.button("Run A/A control", type="primary"):
        p = provider()
        prefix, sham = make_prefix(target_tokens), make_prefix(target_tokens)
        ctx, server_before = start_run(
            p, "aa",
            {"aa_state": aa_state, "n_per_arm": int(aa_trials), "discard_first_rows": 0},
            prefix, sham,
        )
        order = [AA_A, AA_B] * int(aa_trials)
        random.shuffle(order)
        progress = st.progress(0.0)
        for index, label in enumerate(order):
            try:
                run_aa_trial(p, ctx, prefix, sham, label, aa_state, preheat_pause)
                time.sleep(random.uniform(0.4, 1.2))  # Same jitter as the Lab protocol.
            except Exception as error:
                st.error(f"Trial {index + 1} failed: {error}")
            progress.progress((index + 1) / len(order))
        finish_run(p, ctx.path, server_before)
        save_condition_summary(ctx.path, ["condition"])

    aa_path = select_run("aa", "A/A run")
    if aa_path and aa_path.exists():
        show_run_warnings(aa_path)
        data = pd.read_csv(aa_path)
        result = compare_arms(data, AA_A, AA_B)
        if result:
            value, low, high = result
            st.markdown(f"**AUC, P(B > A):** {format_auc(value, low, high)}")
            if low <= 0.5 <= high:
                st.success(
                    "The interval includes 0.5: no artefact was detected at this sample "
                    "size. This does not establish that none exists."
                )
            else:
                st.error(
                    "The interval excludes 0.5 although the arms are identical. Repeat the "
                    "control; if it persists, do not interpret warm/cold results from this "
                    "bench. About 1 in 20 sound controls fails by chance."
                )
        st.dataframe(aggregate(data, ["condition"]), width="stretch", hide_index=True)

    st.subheader("Cache-Salt Isolation")
    st.write(
        "Same salt: preheat and probe share a salt. Cross salt: the probe uses a different "
        "salt, emulating another tenant. Cold: the probed prefix was never sent. "
        "Requires a server that honours cache_salt (vLLM)."
    )
    salt_trials = st.number_input("Trials per isolation arm", 5, 200, 30)
    if st.button("Run isolation test", type="primary") and single_instance_ok():
        p = provider()
        if p.label != LOCAL_PRESET:
            st.error("cache_salt is sent only with the local / self-hosted preset.")
        else:
            ctx, server_before = start_run(
                p, "salt", {"n_per_arm": int(salt_trials), "discard_first_rows": 0}
            )
            order = [
                (arm, rep)
                for rep in range(int(salt_trials))
                for arm in (SALT_SAME, SALT_CROSS, SALT_COLD)
            ]
            random.shuffle(order)
            progress = st.progress(0.0)
            for index, (arm, rep) in enumerate(order):
                try:
                    run_salt_trial(
                        p, ctx, arm, int(target_tokens), preheat_pause, f"{arm}-{rep}"
                    )
                    time.sleep(random.uniform(0.4, 1.2))
                except Exception as error:
                    st.error(f"Trial {index + 1} failed: {error}")
                progress.progress((index + 1) / len(order))
            finish_run(p, ctx.path, server_before)
            save_condition_summary(ctx.path, ["condition"])

    salt_path = select_run("salt", "Isolation run")
    if salt_path and salt_path.exists():
        show_run_warnings(salt_path)
        data = pd.read_csv(salt_path)
        for name, reference, test in (
            ("P(cold > same salt): is there a signal at all?", SALT_SAME, SALT_COLD),
            ("P(cold > cross salt): residual signal across salts", SALT_CROSS, SALT_COLD),
        ):
            result = compare_arms(data, reference, test)
            if result:
                st.markdown(f"**{name}** {format_auc(*result)}")

        same = data[data.condition == SALT_SAME]
        cross = data[data.condition == SALT_CROSS]
        cross_hits = cross.api_hit.dropna().astype(str).str.lower()
        residual = compare_arms(data, SALT_CROSS, SALT_COLD)
        positive = compare_arms(data, SALT_SAME, SALT_COLD)
        if (cross_hits == "true").any():
            st.error(f"Cross-salt reuse observed: {trials_with_hit(cross)}.")
        elif not len(cross_hits):
            st.warning("Cache hits were unobserved; only the timing evidence is available.")
        elif not positive or positive[1] <= 0.5:
            st.warning(
                "The same-salt positive control shows no resolved latency signal, so the "
                "timing test cannot assess isolation."
            )
        elif residual and residual[1] <= 0.5 <= residual[2]:
            st.success(
                f"{trials_with_hit(cross)} across salts and no resolved residual timing "
                "signal. This is not a proof of equivalence."
            )
        else:
            st.warning("No cross-salt hits were reported, but timing still differs from cold.")

        col1, col2 = st.columns(2)
        same_ttft, cross_ttft = median_of(same, "ttft_ms"), median_of(cross, "ttft_ms")
        same_cost = median_of(same, "modeled_cost_usd")
        cross_cost = median_of(cross, "modeled_cost_usd")
        col1.metric(
            "Price of isolation: TTFT (cross − same)",
            format_ms(cross_ttft - same_ttft)
            if same_ttft is not None and cross_ttft is not None else "n/a",
        )
        col2.metric(
            "Price of isolation: modeled cost (cross − same)",
            format_usd(cross_cost - same_cost)
            if same_cost is not None and cross_cost is not None else "n/a",
        )
        st.caption(
            f"{COST_LABEL}. The price is the reuse forgone on a prefix that would "
            "otherwise be shared between the two parties."
        )
        st.dataframe(aggregate(data, ["condition"]), width="stretch", hide_index=True)


# ---------------- Data: inspect metrics and export run artifacts
with tab_data:
    col1, col2 = st.columns(2)
    if col1.button("Inspect /metrics"):
        try:
            response = requests.get(metrics_url(base_url), timeout=5)
            response.raise_for_status()
            lines = [line for line in response.text.splitlines() if "prefix_cache" in line]
            st.code("\n".join(lines) or "No prefix_cache metrics were found.")
        except requests.RequestException as error:
            st.error(str(error))
    if col2.button("Check server health and identity"):
        state = probe_server(base_url)
        state.pop("counter_totals")
        st.json(state)

    files = sorted(RUNS.glob("*.csv"), key=lambda item: item.stat().st_mtime, reverse=True)
    if not files:
        st.info("No runs have been recorded yet.")
    else:
        st.subheader("Run summary")
        st.dataframe(
            pd.DataFrame([summarize_csv(file) for file in files]),
            width="stretch",
        )
        for file in files:
            data = pd.read_csv(file)
            with st.expander(f"{file.name} · {len(data)} rows"):
                st.dataframe(data, width="stretch")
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
