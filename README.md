<p align="center">
  <img src="https://raw.githubusercontent.com/NewMediaStudio/hush-engine/main/assets/hush-engine-logo.png" alt="Hush Engine" width="400" />
</p>

# Hush Engine

[![PyPI version](https://img.shields.io/pypi/v/hush-engine.svg)](https://pypi.org/project/hush-engine/)
[![License: AGPL v3](https://img.shields.io/badge/License-AGPL_v3-blue.svg)](https://www.gnu.org/licenses/agpl-3.0)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Tests](https://github.com/NewMediaStudio/hush-engine/actions/workflows/tests.yml/badge.svg)](https://github.com/NewMediaStudio/hush-engine/actions/workflows/tests.yml)

Local-first PII detection for images, PDFs, and spreadsheets. Uses Microsoft Presidio for text detection and Apple Vision for OCR. Runs on your machine; nothing is uploaded.

> **Prefer a GUI?** [hushbee.app](https://hushbee.app) ships a free macOS app built on this engine. Drop files in, get redacted versions out.

## Features

**Formats**
Images (PNG, JPEG, HEIC), PDFs, Excel (.xlsx) and CSV. PDF pages are read at 400 DPI with Apple Vision.

**Detection**
About 30 types out of the box: names, emails, phone numbers, SSN, credit cards, IBAN, API keys, crypto wallets, passports, medical identifiers, and more. The full table is below.

**Our own word model**
A 4 MB model, built in and on by default, reads the text word by word. It hides what the rules leave readable, and drops weak guesses in English text. A second reader (7 MB) then goes over the whole page again with what was found. Both need no other package and no network. See [evaluation](evaluation/README.md#the-word-model).

**NER stack**
Apple's name finder and our rules come first. A 7,500-name curated database across 54 locales provides fallback coverage. Optional heavyweight models (Flair, Transformers/BERT, GLiNER, OpenAI Privacy Filter) slot into the cascade for workloads where recall matters more than throughput.

**Languages**
English first. Whole documents in Spanish, French, German, Portuguese, Italian, Dutch, Russian, Chinese, Japanese, Korean, Arabic and Hindi work too, but [more is missed there](#other-languages).

**International**
116 IBAN countries via `python-stdnum`. 249 phone country codes via `phonenumbers`. 35+ national ID formats. 800+ cities for LOCATION disambiguation.

**Validation**
Luhn for credit cards. Verhoeff for Aadhaar. Mod-11 and Mod-97 for other IDs. Context-aware thresholds boost confidence when headers or labels disambiguate.

**Extras**
Face detection (Apple Vision, or OpenCV where it is missing). QR and barcode decoding (Apple Vision). Runtime toggle for each NER backend.

## Install

```bash
pip install hush-engine
brew install poppler  # for PDFs
```

Optional extras:

```bash
pip install hush-engine[accurate]         # Flair + Transformers + GLiNER (~2GB)
pip install hush-engine[medical]          # Disease + drug NER
pip install hush-engine[address]          # libpostal bindings (requires brew install libpostal)
pip install hush-engine[names]            # names-dataset (GPL-3.0, opt-in)
pip install hush-engine[letopis]          # Letopis name model, macOS (~160 MB, Apache-2.0)
pip install hush-engine[privacy-filter]   # OpenAI Privacy Filter add-on backend (~3GB, Apache-2.0)
pip install hush-engine[full]             # medical + address + accurate + privacy-filter
```

## Quick start

```python
from hush_engine import FileRouter

router = FileRouter()

# Image
result = router.detect_pii_image("screenshot.png")
for d in result["detections"]:
    print(f"{d['entity_type']}: {d['text']} ({d['confidence']:.2f})")

# PDF
result = router.detect_pii_pdf("document.pdf")
print(f"{result['total_pages']} pages, {len(result['detections'])} detections")
```

Direct use of the detector:

```python
from hush_engine import PIIDetector
detector = PIIDetector()
for e in detector.analyze_text("John Doe's email is john@example.com"):
    print(f"{e.entity_type}: {e.text}")
```

## Entity types

| Category | Type | Notes |
|---|---|---|
| Personal | `PERSON` | Multi-NER cascade with 7,500-name database |
| | `EMAIL_ADDRESS` | Regex with validation |
| | `PHONE_NUMBER` | 249 countries via libphonenumber |
| | `DATE_TIME` | Multiple formats including DD/MM/YYYY and card expiry (MM/YY) |
| | `AGE` | "25 years old", "Age: 45" |
| | `GENDER`, `NRP` | Demographic references |
| Financial | `CREDIT_CARD` | Luhn-validated, reconstructs fragmented OCR blocks |
| | `FINANCIAL` | SWIFT/BIC, IBAN (116 countries), salaries (`$128k/yr`), labeled balances, masked accounts (`****7823`) |
| | `CRYPTO` | Wallet addresses |
| | `AWS_ACCESS_KEY`, `STRIPE_KEY` | Pattern-matched API keys |
| Government | `NATIONAL_ID` | SSN, passport, driver's license across 35+ countries |
| Medical | `MEDICAL` | ICD-10, conditions, medications (pattern-based by default) |
| Technical | `CREDENTIAL` | Passwords, tokens, keys (Shannon entropy) |
| | `USERNAME` | Labelled user names |
| | `IP_ADDRESS` | IPv4/IPv6 with version-string disambiguation |
| | `URL` | via `urlextract` |
| | `NETWORK` | MAC, IMEI, UUID, cookies, device IDs |
| Location | `LOCATION` | Addresses, cities, countries (libpostal optional) |
| | `COORDINATES` | Lat/long |
| Visual | `FACE`, `QR_CODE`, `BARCODE` | Apple Vision framework |
| Organization | `COMPANY`, `ORGANIZATION` | S&P 500 + international database |
| | `JOB_TITLE` | Only with the optional Job Titles package |
| Sensitive | `SENSITIVE` | Labelled religion, politics, union, orientation, immigration status |
| Vehicle | `VEHICLE` | VIN, license plates |
| Biometric | `BIOMETRIC` | Fingerprint IDs |
| Generic | `ID` | Employee ID, customer ID, generic identifiers |

See [docs/PII_REFERENCE.md](docs/PII_REFERENCE.md) for an example of each type, what is not found, and how the types relate to HIPAA and GDPR.

## Architecture

| Component | Role |
|---|---|
| `FileRouter` | Entry point for file-level processing |
| `PIIDetector` | Presidio analyzer with 50+ custom recognizers |
| `PersonRecognizer` | NER cascade: NLTagger → name database → (optional) spaCy/Flair/Transformers/GLiNER |
| `word_model` | Our own small language model: adds what the rules miss, drops weak guesses |
| `second_reader` | Reads the text again with what was found: hides more, and takes back ordinary words |
| `VisionOCR` | Apple Vision wrapper at 400 DPI |
| `PDFProcessor` | PDF-to-image with parallel page processing |
| `TableDetector` | Context-aware detection for spreadsheets and tables |
| `ImageAnonymizer`, `SpreadsheetAnonymizer` | Redaction output |
| `FaceDetector` | Apple Vision, or OpenCV where it is missing |
| `CredentialEntropy`, `HeuristicVerifier` | Precision verifiers |
| `DetectionConfig` | Runtime thresholds and toggles |

### PERSON cascade

```
pattern match → NLTagger → names database → [spaCy] → [Flair] → [Transformers] → [GLiNER] → [Privacy Filter]
```

Lightweight engines run first. The cascade exits early when a high-confidence match is found. Heavy engines are skipped unless installed and explicitly enabled.

When `openai_privacy_filter_authoritative=True`, Privacy Filter runs before anything else and its verdict replaces the rest of the cascade for PERSON.

## Custom recognizers

```python
from hush_engine import PIIDetector
from presidio_analyzer import Pattern, PatternRecognizer

detector = PIIDetector()
detector.analyzer.registry.add_recognizer(
    PatternRecognizer(
        supported_entity="CUSTOM_ID",
        patterns=[Pattern("custom", r"[A-Z]{3}-\d{6}", 0.8)],
    )
)
```

## Configuration

```python
from hush_engine import DetectionConfig

config = DetectionConfig()
config.set_threshold("PERSON", 0.60)
config.set_enabled_entity("FACE", False)
config.set_enabled_integration("flair", False)
```

Thresholds persist to `~/.hush/detection_config.json`. Integrations: `spacy`, `flair`, `transformers`, `gliner`, `name_dataset`, `libpostal`, `urlextract`, `phonenumbers`, `openai_privacy_filter`, `openai_privacy_filter_authoritative`, `word_model`, `word_model_cuts`. The last two are our own model and its right to drop weak guesses; both are on.

## Add-on model: Letopis

[Letopis](https://huggingface.co/smkrv/letopis-pii-mmbert-small-int8-coreml) finds some names the engine misses. The results under [Performance](#performance) were measured without it. It runs on macOS with Core ML, is off by default, and only adds to what the engine finds. After installing the extra, download the model once:

```bash
python -m hush_engine.offline letopis
```

```python
from hush_engine.detection_config import get_config
get_config().set_enabled_integration("letopis", True)
```

`python -m evaluation.letopis --split test` compares the engine with and without it.

## Add-on backend: OpenAI Privacy Filter

OpenAI released [Privacy Filter](https://openai.com/index/introducing-openai-privacy-filter/) on 2026-04-22 as an open-weight PII-redaction model: Apache-2.0, 1.5B parameters total with 50M active (mixture-of-experts), 128K context, bidirectional token classifier with constrained Viterbi span decoding. Weights sit on [HuggingFace](https://huggingface.co/openai/privacy-filter); source is at [github.com/openai/privacy-filter](https://github.com/openai/privacy-filter); the full methodology is in the [model card PDF](https://cdn.openai.com/pdf/c66281ed-b638-456a-8ce1-97e9f5264a90/OpenAI-Privacy-Filter-Model-Card.pdf).

Hush 1.11.0 ships an opt-in integration. Install the extra, then enable it through the config:

```bash
pip install hush-engine[privacy-filter]
```

```python
from hush_engine import DetectionConfig
cfg = DetectionConfig()
cfg.set_enabled_integration("openai_privacy_filter", True)
# Optional: let Privacy Filter's PERSON verdict short-circuit the cascade.
cfg.set_enabled_integration("openai_privacy_filter_authoritative", False)
```

Two gating modes:

- **candidate** (default when enabled): Privacy Filter votes in the ensemble alongside spaCy, Flair, Transformers. The cascade's early-exit threshold still applies, so it runs only when lighter engines haven't produced a high-confidence hit.
- **authoritative**: Privacy Filter's PERSON decision replaces the cascade output. Verifiers skip.

Privacy Filter covers 8 span categories: `private_person`, `private_email`, `private_phone`, `private_address`, `private_url`, `private_date`, `account_number`, `secret`. The 6 non-PERSON categories register as a Presidio recognizer that feeds into Hush's standard entity-type pipeline. To load weights from disk instead of HuggingFace Hub, set `HUSH_PRIVACY_FILTER_MODEL=/path/to/dir`.

### Supply-chain pinning (1.12.1+)

The loader pins `revision=7ffa9a043d54d1be65afb281eddf0ffbe629385b` when fetching the canonical `openai/privacy-filter` repo, so a future compromise of the upstream Hub repo cannot land on Hush users via an unattended `pip install`. Override with `HUSH_PRIVACY_FILTER_REVISION=<sha>` (or empty string to disable). Local checkpoints loaded via `HUSH_PRIVACY_FILTER_MODEL` bypass the pin.

### ONNX backend (1.12.1+)

For edge/CPU-only deployments where the torch wheel is too heavy, swap to the ONNX runtime path:

```bash
pip install hush-engine[privacy-filter-onnx]
export HUSH_PRIVACY_FILTER_BACKEND=onnx
# Optional: pick a different quantization. Defaults to onnx/model_quantized.onnx.
export HUSH_PRIVACY_FILTER_ONNX_FILE=onnx/model_q4f16.onnx
```

OpenAI publishes five ONNX variants in the repo: `model.onnx` (full), `model_fp16.onnx`, `model_q4.onnx`, `model_q4f16.onnx`, and `model_quantized.onnx`. The same files power the browser deployment path through [Transformers.js](https://huggingface.co/docs/transformers.js).

### Cascade modes (1.12.0+)

`privacy_filter_mode` replaces the `authoritative` boolean with five options. Default is `off`, so 1.11.x configs keep working unchanged.

| Mode | Trigger | Action |
|---|---|---|
| `off` (default) | — | Skip PF entirely. |
| `candidate` | Cascade didn't hit the early-exit confidence | PF votes in the ensemble alongside spaCy, Flair, Transformers. |
| `authoritative` | Always | PF's PERSON verdict short-circuits the cascade; verifiers skip. |
| `tiebreaker` | Any ensemble span in `privacy_filter_contested_band` (default `[0.45, 0.75]`) and no early-exit winner | PF runs once. Matching spans get boosted; PF-only spans are added. |
| `veto` | Every Hush detection with score < 0.75 | PF scans the document. Hush spans PF doesn't corroborate are dropped (unless an arbiter keeps them). |

```python
from hush_engine import DetectionConfig
cfg = DetectionConfig()
cfg.set_privacy_filter_mode("tiebreaker")
cfg.set_privacy_filter_contested_band([0.40, 0.80])
cfg.set_privacy_filter_excluded_entities(["PHONE_NUMBER"])  # default
```

### Per-entity exclude

`privacy_filter_excluded_entities` removes specific hush-mapped entity types from PF output. The default ships with `["PHONE_NUMBER"]` because the 2026-04-23 ablation showed PF dropping PHONE F1 by 5.71 pp versus Hush's libphonenumber-validated spans. Empty the list to let PF contribute phones when your document mix benefits.

### Arbiter callback

`PersonRecognizer(privacy_filter_arbiter=callable)` passes a callback that fires on tiebreaker/veto disagreements:

```python
def arbiter(text, span_text, start, end, hush_score, pf_score) -> float | None:
    """Return the new confidence, or None to drop the span."""
```

Scores are `None` when that engine didn't produce a hit. Plug in a local LLM, an external rules engine, or any custom heuristic to resolve hard cases.

License compatibility: Privacy Filter ships under Apache-2.0, which the AGPL-3.0 engine can link against. See the [LICENSE](LICENSE) for Hush and [COMMERCIAL-LICENSING.md](COMMERCIAL-LICENSING.md) for proprietary-deployment terms. The add-on does not change either.

## Release privacy gates

Set the `HUSH_AUDIT=1` environment variable to opt into internal audit logging (dev + calibration use). Release builds should leave it unset, which:

- Attaches a `NullHandler` to `hush.audit`, so `~/.hush/audit.log` never gets created.
- Removes `ingestTrainingFeedback` from the RPC allow-list, so the Swift UI has no path to read `~/.hush/training_feedback.jsonl` on end-user machines.
- Hashes filenames in any audit line that does emit (defense-in-depth), so a 10-char SHA-256 prefix takes the place of the filename.

`~/.hush/config.json` and `~/.hush/detection_config.json` stay unchanged. Those are user settings (locale, thresholds, enabled libraries), not telemetry.

Each engine process keeps its temporary files in its own folder in `~/.hush/tmp`. `FileRouter` deletes the folders of processes that are no longer running when it starts, deletes its own folder when it quits, and wraps every temp-file caller in `try/finally` unlink, so preview JPEGs don't accumulate between runs.

## Performance

The number that matters for redaction is how many documents still show something private after everything found is hidden.
On a Mac with default settings, scored letter by letter, with 95% intervals in brackets. 1.15.0 was the release before this one:

| | 1.15.0 | 1.16.0 |
|---|---|---|
| **1,000 documents**, one run of each release | | |
| Documents still showing something | 3.0% (2.0 to 4.2) | 1.4% (0.7 to 2.1) |
| Private values fully hidden | 99.2% (98.8 to 99.5) | 99.5% (99.2 to 99.8) |
| Ordinary text covered by mistake | 0.8% | 0.8% |
| False alarms per document | 0.71 | 0.68 |
| **1,633 documents from two sources**, counted several times | | |
| Documents still showing something | 2.8% (2.0 to 3.6) | 1.7% (1.1 to 2.3) |
| On the 833 by Gretel | 2.6% (1.7 to 3.8) | 0.8% (0.2 to 1.6) |
| On the 800 by NVIDIA | 3.0% (1.9 to 4.3) | 2.5% (1.5 to 3.7) |

What 1.16.0 missed in the 1,000: 25 of 5,183 values, in 14 documents. 11 were states or provinces and 5 were cities. The others were three cookies, two phone numbers, and one each
of an account number, a coordinate, a vehicle number and a password. No document shows something that 1.15.0 had hidden.

What these numbers do not say:

- Nobody had used the 1,000 before 1.15.0 was released; this is their second use. The 1,633 were counted several times while we worked on 1.16.0, and the kinds of value missed there guided that work.
  Nobody read either set and no limit was chosen on them, but expect a little less on documents that are new.
- All of these documents were made by a computer and are in English. Expect more misses on real ones, on pictures and in other languages, and check the result before you share it.
- The 1,000 come from NVIDIA's Nemotron-PII. Our models learned from other documents of that set, which helps it there. The Gretel documents are of a kind it did not learn from.
- In the NVIDIA documents, general words such as job titles, company names, plain dates and religion count neither way.

On 340 forms, letters and records of our own, which no rule was tuned on, 1.16.0 leaves nothing showing. They resemble what we write rules for, so the outside documents say more.

**Check it yourself.** `python -m evaluation.published` works the tables out again from [the counts of every document](evaluation/results), with the ids of the documents in the public data sets.
`python -m evaluation` runs our own documents; see [evaluation](evaluation/README.md).

### Beside language models

Three language models got the same 1,633 documents, the same list of what to hide and the same scoring. We wrote down what would count as winning against Gemma
before the engine ran, and ran it once. Qwen and GPT came later. That first run left 3.1% showing something, and 1.15.0 left 2.8%. The numbers here are for 1.16.0, after several more runs. No limit was chosen on these 1,633 documents,
but the kinds of value missed there told us what to work on. The language models had no such second chance, so read small differences with care.

| 1,633 documents | Hush Engine 1.16.0 | Gemma 4 12B | Qwen 3.5 9B | GPT-6.2 Sol |
|---|---|---|---|---|
| Documents still showing something | 1.7% (1.1 to 2.3) | 6.0% (4.9 to 7.3) | 15.1% (13.5 to 16.6) | **1.5%** (0.9 to 2.2) |
| Private values fully covered | 99.5% (99.3 to 99.7) | 98.2% (97.6 to 98.6) | 94.5% (93.3 to 95.4) | **99.6%** (99.4 to 99.8) |
| Ordinary text covered by mistake | 1.44% (1.2 to 1.7) | 1.60% (1.4 to 1.9) | **1.15%** (1.0 to 1.3) | 2.20% (1.9 to 2.5) |
| False alarms per document | 0.70 | 0.87 | **0.52** | 1.14 |
| Exact-span precision | 0.853 | 0.821 | **0.859** | 0.788 |
| Exact-span recall | 0.958 | 0.970 | 0.916 | **0.984** |
| Exact-span F1 | **0.902** (0.892 to 0.912) | 0.890 (0.877 to 0.903) | 0.887 (0.875 to 0.900) | 0.875 (0.861 to 0.889) |
| Exact-span F1, pieces not joined | **0.801** | 0.793 | 0.784 | 0.777 |
| Character F1 | **0.953** | 0.940 | 0.930 | 0.932 |
| Median time per document | **0.03 s** | 1.9 s | 0.9 s | 1.2 s |
| Cost per 1,000 documents | **none** | **none** | **none** | $2.24 |
| Where it reads the text | on the Mac | on the Mac | on the Mac | OpenAI's servers |

Bold is the best in each row. In brackets: 95% intervals. What to know about it:

- GPT misses the least, and covers more ordinary text than the others. Its lead over the engine, 24 documents against 27, can be chance: the difference is 0.2 points, between -0.5 and 0.9.
- The engine's exact-span F1 is higher than GPT's by 0.027 (0.018 to 0.037), Qwen's by 0.015 (0.005 to 0.027) and Gemma's by 0.013 (0.004 to 0.022). Exact spans punish
  a find that is one word too long, even though nothing private shows, so read them beside the first two rows.
- The engine covers about as much ordinary text as Gemma: 0.16 points less, between 0.0 and 0.3. Without amounts of money, which we hide on purpose, it is 1.10% against Gemma's 1.15%. Qwen covers the least.
- Our models were trained on other documents of the NVIDIA set, which helps it there. On Gretel's documents alone the engine leaves 0.8% showing something,
  Gemma 4.4%, Qwen 11.6% and GPT 0.6%. Gemma covers less ordinary text there (4.3% against 4.9%).
- On 534 harder documents from REDACT (Vats et al., EMNLP 2026), 10.6% still show something with the engine, 18.2% with Gemma and 7.2% with GPT, which is clearly ahead there, with 22.5, 17.1
  and 25.8 false alarms per document. We checked our scores on that set while improving the engine.
- All of it is made-up English text, without pictures. Other instructions could change the models' results.

### How we score

| Test set | Version | Documents | Licence | Seen by the engine before? |
|---|---|---|---|---|
| [gretel-pii-masking-en-v1](https://huggingface.co/datasets/gretelai/gretel-pii-masking-en-v1) | `e06eb14` | 833 | Apache 2.0 | No |
| [Nemotron-PII](https://huggingface.co/datasets/nvidia/Nemotron-PII) | `b70ffaf` | 800 | CC BY 4.0 | Not these documents. The models learned from others in the set |
| [REDACT](https://github.com/guneeshvats/REDACT-PII-Benchmark) | EMNLP 2026 | 534 | REDACT Dataset Terms | Scores checked while improving, texts not read |

- **Exact span.** A find counts when its first and last characters are both right. Spaces and punctuation at the ends are trimmed on both sides.
- **Joined pieces.** "Jane" and "Doe" are one span when only spaces, commas or hyphens stand between them. We do that to the labels and to every system's finds.
  The choice moves F1 by about 0.10, so the table has both.
- **Type.** We do not compare types: a city hidden as a name is still hidden.
- **Character F1** gives credit for a find that is partly right. It compares with token-level F1, not with span-level F1.
- **Fully covered** means every letter and digit of the value is hidden. One value that is not makes the document one that still shows something.
- **Neutral text** counts neither way: amounts, job titles, company names, plain dates and religion in the NVIDIA set.
- **Intervals** come from drawing the documents again 1,000 times (300 for F1).

### Other languages

100 documents per language from REDACT, also checked while improving the engine. With so few, the margin is up to 10 points.

| | Documents still showing something | Values fully covered |
|---|---|---|
| Italian | 9% | 99.1% |
| French / French (Canada) | 12% / 10% | 98.9% / 99.1% |
| German | 14% | 97.8% |
| Chinese, traditional / simplified | 16% / 29% | 98.1% / 96.5% |
| Dutch | 14% | 97.9% |
| Spanish | 16% | 98.5% |
| Hindi | 17% | 96.7% |
| Korean | 21% | 96.7% |
| Portuguese, Portugal / Brazil | 23% / 34% | 95.3% / 96.0% |
| Japanese | 24% | 96.6% |
| Russian | 25% | 96.2% |
| Arabic | 26% | 97.1% |

## Development

```bash
git clone https://github.com/NewMediaStudio/hush-engine.git
cd hush-engine
pip install -e ".[dev]"
pytest tests/ --ignore=tests/benchmark_accuracy.py --ignore=tests/benchmark_llm_comparison.py
python -m evaluation.gate   # leaks and false alarms, about a minute
```

### Benchmarks

```bash
python tests/benchmark_accuracy.py --samples 100
python tests/benchmark_accuracy.py --samples 1000
python tests/benchmark_server.py  # dashboard at http://localhost:8000
```

Bootstrap 95% confidence intervals:

```bash
python tools/bootstrap_ci.py --dataset tests/data/synthetic_golden.json
```

## Requirements

- macOS 10.15+ (Apple Vision OCR)
- Python 3.10 to 3.12

Windows and Linux support is on the roadmap but not yet available.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Report security issues per [SECURITY.md](SECURITY.md) instead of the public tracker.

## Maintainers

Built and maintained by [Valentine Makhouleen](https://new-media.ca) at [New Media Studio](https://wearenewmedia.com/).

## License

Hush Engine is dual-licensed.

**Open source:** [AGPL-3.0](LICENSE). Free to use, modify, and distribute under AGPL terms. If you run Hush over a network (for example, inside a SaaS), AGPL § 13 requires you to open-source the service that uses it.

**Commercial:** a paid commercial license is available for proprietary products, closed-source SaaS, or any use where AGPL obligations don't fit. See [COMMERCIAL-LICENSING.md](COMMERCIAL-LICENSING.md) or email **studio@wearenewmedia.com**.

## Related

- **[Hushbee](https://hushbee.app)** — free macOS app built on this engine. Download there for a drag-and-drop GUI over the same detection pipeline.
- **[Microsoft Presidio](https://github.com/microsoft/presidio)** — the detection framework Hush builds on.
- **[OpenAI Privacy Filter](https://openai.com/index/introducing-openai-privacy-filter/)** — add-on backend for contextual PII redaction ([HuggingFace](https://huggingface.co/openai/privacy-filter), [source](https://github.com/openai/privacy-filter), [model card PDF](https://cdn.openai.com/pdf/c66281ed-b638-456a-8ce1-97e9f5264a90/OpenAI-Privacy-Filter-Model-Card.pdf)).

## Acknowledgments

Built on [Presidio](https://github.com/microsoft/presidio), [Apple Vision](https://developer.apple.com/documentation/vision), [spaCy](https://spacy.io/), [Flair](https://github.com/flairNLP/flair), [GLiNER](https://github.com/urchade/GLiNER), [libpostal](https://github.com/openvenues/libpostal), and [python-stdnum](https://github.com/arthurdejong/python-stdnum). Optional add-on: [OpenAI Privacy Filter](https://huggingface.co/openai/privacy-filter).
