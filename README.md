# Binary-Free IoT Firmware Risk Assessment via Multi-LLM Reasoning

Reference implementation of the tri-LLM, descriptor-based firmware security risk assessment framework from the paper:

>  *Binary-Free IoT Firmware Risk Assessment via Multi-LLM Reasoning*.

The framework scores IoT firmware **without executable access**. It does not decrypt, unpack, emulate, or reconstruct control-flow graphs. Each firmware instance is represented by a non-executable descriptor `f = (m, c, o)`: metadata, configuration semantics, and structural abstractions. Three LLM stages reason over this descriptor and exchange structured text. An interpretable analytical formulation then turns their aligned representations into a bounded risk score `S(f) ∈ (0, 1)`. The score supports relative triage. It is not a calibrated probability that a vulnerability exists.

> **Code only.** No dataset, firmware image, descriptor, LLM output, or request log ships with this repository. The `data/` folders are empty placeholders that show the expected layout. The controlled numerical benchmark is generated deterministically by the code.

---

## Architecture

```mermaid
flowchart LR
    subgraph D["Descriptor f = (m, c, o)"]
        M[m: metadata]
        C[c: configuration semantics]
        O[o: structural abstractions]
    end
    C --> P1["Φ1 configuration interpreter<br/>(LLaMA 3-8B, API)"]
    O --> P2["Φ2 structural analyser<br/>(DeepSeek v3, API)"]
    M -. context .-> P1
    M -. context .-> P2
    P1 -- "s̃1 (structured JSON)" --> P3["Φ3 semantic fusion<br/>(GPT-4o, API)"]
    P2 -- "s̃2 (structured JSON)" --> P3
    P1 & P2 & P3 --> A["Aligned representations h1, h2, h3 ∈ R^d"]
    A --> R["r1 = α1‖h1‖1 + β1<br/>r2 = α2 log(1+‖h2‖²)<br/>D(f) = KL(ĥ1‖ĥ3) + KL(ĥ2‖ĥ3)<br/>E(f) = ℓtot·ctot/(η+gtot) + ρT"]
    R --> S["S(f) = σ(ω(λ1r1 + λ2r2 + λ3D + κE) + ξ)"]
```

| Component | Paper | Module |
|---|---|---|
| Descriptor `f = (m, c, o)`, validation, normalization, missing evidence | Eq. 1, §III, Alg. 1 l.1–2 | `firmrisk.descriptor.schema`, `firmrisk.pipeline` |
| OpenWrt descriptor acquisition (init scripts, rc.d, UCI, passwd/shadow, procd capabilities) | §V-A | `firmrisk.descriptor.openwrt`, `firmrisk.descriptor.uci` |
| Φ1 / Φ2 / Φ3 stages with structured-text exchange | Eq. 4–7 | `firmrisk.llm.stages`, `firmrisk.llm.prompts`, `firmrisk.llm.schemas` |
| Aligned semantic coordinate space with neutral fill | Eq. 33–35 | `firmrisk.core.space` |
| Configuration and structural risk `r1`, `r2` | Eq. 8–9 | `firmrisk.core.risk` |
| Softmax, KL divergence `D(f)`, Euclidean `ℰ(f)`, entropy `H(ĥ3)` | Eq. 10–14 | `firmrisk.core.divergence` |
| Standardized latency, `c_i`, `g_i`, `T_i`, symbolic load `E(f)` | Eq. 15–19, 36 | `firmrisk.core.load` |
| Aggregation `R(f)` and logistic normalization `S(f)` | Eq. 20–21 | `firmrisk.core.risk` |
| Model-level symbolic load `E_j(f_i)` | Eq. 29–32 | `firmrisk.core.model_load` |
| Gaussian descriptor generator, architecture prior | Eq. 23–25 | `firmrisk.benchmark.synthetic` |
| 120-descriptor / 60-pair remediation benchmark | §V-G | `firmrisk.benchmark.remediation` |
| Baselines (rules, LR/RF/GB, fixed-weight, staged, single-LLM, grep) | Eq. 37–45, Table IV | `firmrisk.baselines` |
| AUROC, AP, PRA (stratified), paired bootstrap | Eq. 40–41, §V-H | `firmrisk.evaluation` |
| Welch, Pearson/Spearman, ANOVA (η², ω²), Tukey HSD, Shapiro–Wilk, Levene | §V-D, §VI | `firmrisk.evaluation.statistics` |
| Proxy-risk alignment and masking robustness | §VI-G | `firmrisk.evaluation.proxy` |
| Component ablation | §V-I | `firmrisk.evaluation.ablation` |
| CVE reference collection | Table II, XVIII | `firmrisk.benchmark.cve` |

---

## Repository layout

```
.
├── configs/
│   ├── analytical.yaml      # Table III parameters, semantic space, benchmark spec, sensitivity grid
│   ├── baselines.yaml       # Table IV baseline configuration and bootstrap settings
│   ├── llm.yaml             # API endpoints (placeholders), role assignment, decoding, retries
│   └── study.yaml           # LLM study sizes, exposure levels, model labels
├── data/                    # empty on purpose: user-supplied inputs only
│   ├── descriptors/         # firmware descriptors (*.json / *.jsonl)
│   ├── openwrt/             # real-world OpenWrt descriptors (e.g. openwrt25.json)
│   ├── cve/                 # matched descriptors for CVE release transitions
│   ├── manifests/           # optional persistent root for generated grep manifests
│   └── llm_scores/          # optional externally collected single-LLM scores
├── scripts/
│   ├── reproduce_numerical.sh
│   └── run_llm_experiments.sh
├── src/firmrisk/
│   ├── core/                # analytical formulation
│   ├── descriptor/          # schema, acquisition, featurization, masking, I/O
│   ├── llm/                 # async OpenAI-compatible client, prompts, schemas, stages, registry
│   ├── benchmark/           # remediation benchmark, Gaussian generator, manifests, CVE collection
│   ├── baselines/           # twelve comparative scoring configurations
│   ├── evaluation/          # metrics, bootstrap, statistics, invariants, proxy, ablation
│   ├── experiments/         # end-to-end experiment drivers and report writers
│   ├── pipeline.py          # Algorithm 1 (tri-LLM assessor) and deterministic analytical assessor
│   └── cli.py               # `firmrisk` command-line interface
└── tests/
```

---

## Installation

Python ≥ 3.10.

```bash
git clone <this-repository-url>
cd <repository>
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

---

## LLM API configuration

All three reasoning stages and the exploratory single-LLM baseline run through remote, **OpenAI-compatible** chat-completion APIs. Examples include OpenRouter, Together, DeepInfra, Groq, the DeepSeek platform, OpenAI, and vLLM or TGI gateways. The repository holds placeholders only: no keys, model access, or request logs.

1. Copy the template and fill in your own credentials:

   ```bash
   cp .env.example .env
   ```

   | Variable | Stage |
   |---|---|
   | `FIRMRISK_LLAMA_API_KEY`, `FIRMRISK_LLAMA_BASE_URL`, `FIRMRISK_LLAMA_MODEL` | Φ1 configuration interpreter (LLaMA 3-8B) |
   | `FIRMRISK_DEEPSEEK_API_KEY`, `FIRMRISK_DEEPSEEK_BASE_URL`, `FIRMRISK_DEEPSEEK_MODEL` | Φ2 structural analyser (DeepSeek v3) |
   | `FIRMRISK_GPT4O_API_KEY`, `FIRMRISK_GPT4O_BASE_URL`, `FIRMRISK_GPT4O_MODEL` | Φ3 semantic fusion (GPT-4o) |
   | `FIRMRISK_SINGLE_API_KEY`, `FIRMRISK_SINGLE_BASE_URL`, `FIRMRISK_SINGLE_MODEL` | Exploratory single-LLM baseline |

   `.env` is git-ignored. The values in `.env.example` (`<YOUR_...>`) are rejected at start-up, so nothing reaches an API by accident.

2. Optionally adjust `configs/llm.yaml`:
   - **`roles`** maps Φ1/Φ2/Φ3 to endpoints. Change it to test other model-role assignments.
   - **`decoding`** sets temperature, top-p, token limits, JSON mode, and per-stage overrides.
   - **`retry`** sets exponential back-off with full jitter and honours `Retry-After`.
   - Per-endpoint settings: **`max_concurrency`** and **`requests_per_minute`** (token-bucket rate limiting), plus **`supports_seed`** and **`supports_json_mode`** (provider capabilities).
   - **`logging.request_log`** writes a per-request JSONL audit: latency, client CPU time, token usage, attempts, prompt hash, seed. Prompt and response text are excluded unless `include_text: true`.

3. Check the configuration without sending any request:

   ```bash
   firmrisk check-llm
   ```

Each stage response is validated against a strict schema (`firmrisk.llm.schemas`). Malformed or out-of-range replies trigger bounded self-repair turns (`repair_attempts`) before the assessment is marked as failed.

---

## Data

No data is distributed. The code expects the following inputs; put them under `data/` or pass their paths explicitly.

**Firmware descriptor** (`*.json`, one descriptor per file, or `*.jsonl`):

```json
{
  "descriptor_id": "openwrt-23.05.3-ramips_mt7621",
  "metadata": {"vendor": "OpenWrt", "version": "23.05.3", "architecture": "mipsel", "target": "ramips/mt7621"},
  "configuration": {
    "services": [
      {"name": "dropbear", "enabled": true, "user": "root", "privileged": true,
       "endpoints": [{"protocol": "tcp", "port": 22, "interface": "wan"}], "authentication": "password"}
    ],
    "policies": [{"name": "Allow-SSH-WAN", "source_zone": "wan", "target": "ACCEPT", "proto": "tcp", "dest_port": 22}],
    "credentials": [{"account": "root", "uid": 0, "shell": "/bin/ash", "password_state": "hashed"}]
  },
  "structure": {"branching_density": 0.62, "loop_concentration": 0.41, "call_shape_entropy": 0.70, "dependency_depth": 0.55}
}
```

The structural abstractions come from external, upstream reports. If they are missing, the stages and the analytical mapping treat them as **missing evidence**: neutral coordinates, never imputed observations.

**OpenWrt acquisition** reads an OpenWrt *configuration tree* (`/etc/openwrt_release`, `/etc/init.d`, `/etc/rc.d`, `/etc/config/*` UCI files, `/etc/passwd`, `/etc/shadow`, `/etc/capabilities/*.json`). It does not read binaries:

```bash
firmrisk acquire-openwrt /path/to/config-tree --structural-report report.json -o data/openwrt/openwrt25.json
```

**CVE descriptors** (optional) are matched to the advisory release transitions by file name: `data/cve/openwrt-19.07.4.json`, `data/cve/openwrt-19.07.5.json`, and so on.

**Single-LLM scores** (optional): `firmrisk export-profiles` writes the 100 de-duplicated, rounded, and shuffled benchmark profiles. You can score them externally and save the result as `id,risk` in `data/llm_scores/single_llm_scores.csv`.

---

## Usage

| Command | Purpose | Paper artefacts | API |
|---|---|---|---|
| `firmrisk numerical` | Sensitivity grid, numerical bounds, invariant checks, remediation strategies, component ablation | Tables XIX, XX, XXI, V | no |
| `firmrisk comparative` | Twelve scoring configurations, paired bootstrap, grep execution, tool input coverage | Tables XXII–XXV | optional |
| `firmrisk cve` | Advisory reference collection and optional matched scoring | Tables II, XVIII | no |
| `firmrisk proxy [--offline]` | Proxy-risk alignment with metadata, configuration, and structural masking | Table XVI | yes (tri-LLM) |
| `firmrisk perturbation` | Medium vs. high exposure, model-role dashboards, ANOVA/Tukey, cross-layer propagation, symbolic load | Tables VI–XIV | yes |
| `firmrisk repeatability DESCRIPTOR --runs 60` | Fixed-input inference repeatability | Table XVII | yes |
| `firmrisk assess DESCRIPTOR` | Single tri-LLM assessment (Algorithm 1) | — | yes |
| `firmrisk score DESCRIPTOR` | Deterministic analytical score from descriptor features | — | no |
| `firmrisk reproduce` | Every API-free experiment in one run | — | no |

Every experiment writes `REPORT.md`, `run_metadata.json`, and each table as CSV, Markdown, LaTeX, and JSON under `outputs/<experiment>/`.

```bash
firmrisk reproduce --out outputs
firmrisk comparative --single-llm-scores data/llm_scores/single_llm_scores.csv
firmrisk perturbation --out outputs
firmrisk perturbation --observations outputs/perturbation/stage_observations.jsonl
```

### Programmatic use

```python
import asyncio
from firmrisk.descriptor import read_descriptor
from firmrisk.llm import LLMRegistry
from firmrisk.pipeline import TriLLMAssessor

registry = LLMRegistry.from_yaml("configs/llm.yaml")
descriptor = read_descriptor("data/openwrt/openwrt25.json")

async def main():
    async with TriLLMAssessor(registry) as assessor:
        runs = await assessor.assess_many([descriptor], base_seed=42, repeats=60)
        runs = assessor.rescore(runs)
        print(sum(a.score for a in runs) / len(runs))

asyncio.run(main())
```

---

## Reproducibility

**Deterministic numerical evaluation.** The remediation benchmark is regenerated exactly:

- NumPy `default_rng(42)`; visibility indicators shuffled first.
- Baseline coordinates drawn from `N(0, 0.85²)`.
- Perturbations drawn from `U(0.35, 1.15)` and zeroed for the 20 descriptor-invisible pairs.
- Logistic transform applied.

Representations follow Eq. 33–35, the latency proxy follows Eq. 36, and stage-wise standardization uses the benchmark mean and population SD. The test suite (`tests/test_numerical_reproduction.py`) checks the reported values:

- Table XX in full (AUROC 0.7517–0.7533, AP, PRA 0.8333, ΔS 0.0126–0.0542).
- Table XXI bounds.
- Table XIX.
- The deterministic rows of Table XXII.
- Table XXIII bootstrap intervals (2,000 pair-preserving resamples, seed 2026).

Random-forest and gradient-boosting AUROCs can differ in the third decimal across scikit-learn versions. Grep latency depends on the host.

**LLM-based experiments.** These depend on the provider, model snapshot, decoding settings, and server-side scheduling, so reruns are not bit-exact. The code fixes the things it controls:

- model identifiers, decoding parameters, output limits, concurrency, and retry policy;
- per-run seeds derived deterministically from `(base_seed, descriptor_id, repeat)` and forwarded when the provider supports them;
- request-level logs for every call.

The numerical scale of stage outputs (0–100 for stage scores, [0, 1] for aligned coordinates) is fixed by the schemas.

**Scope.** The symbolic computational-load indices are analytical proxies. They do not measure energy, hardware utilisation, or monetary cost. EMBA, FACT, and Firmwalker are assessed only for input eligibility (coverage). They are not executed.

---

## Citation

```bibtex
@article{jamshidi2026binaryfree,
  title   = {Binary-Free {IoT} Firmware Risk Assessment via Multi-{LLM} Reasoning},
  author  = {Jamshidi, Saeid and Nafi, Kawser Wazed and Khomh, Foutse and Abdul-Wahab, Omar and Bella{\"i}che, Martine},
  year    = {2026},
  note    = {Under review}
}
```

## License

MIT. See [LICENSE](LICENSE).
