# Maritime Distress Call Intelligence & Response Support System

Prototype decision-support system that turns noisy multilingual (English, Hindi,
Tamil, Malayalam) VHF distress calls into structured incident reports for coast
guard operators: who, where, what, how many people, how severe, what is still
missing, and which rescue asset can get there first. A human operator verifies
every field; the system never dispatches on its own.

- [docs/DATASETS.md](docs/DATASETS.md): every dataset and open-source model used, and why
- [reports/](reports/): every evaluation result as JSON

## Quick start (laptop, CPU only)

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -e ".[dev,speech,web,ml]"
.venv/Scripts/python scripts/generate_dataset.py --n 20000          # Phase 1: synthetic dialogues
.venv/Scripts/python scripts/train_and_evaluate.py                  # Phases 3-4: train + evaluate
.venv/Scripts/uvicorn mdi.api:app --port 8000                       # Phase 7: operator console -> http://localhost:8000
```

### Operator console

`web/` (served by `mdi/api.py`, operations endpoints in `mdi/ops/`). Sign in with a
demo account from `data/seed_users.json`; accounts are scoped to a search-and-rescue region.

| View | What it does |
|---|---|
| Watch (home) | Control-room autopilot: calls arrive and are heard, transcribed, understood and planned automatically (units, nearby ships, search area, advice to the caller). The controller only presses Send, Hold or Resolved; sent units move on the map until on scene. See [docs/DEMO.md](docs/DEMO.md) |
| Radar | Live traffic picture: ~150 AIS vessels (simulated feed, real-feed hook in `mdi/ops/ais.py`), zone boundaries, the India-Sri Lanka boundary line, incidents. Click a vessel for MMSI, speed, course, destination, 6 h track; AIS-dark contacts are flagged |
| Incidents | Case file: key facts with quoted evidence and confidence, operator corrections (audited), safety notes, every vessel involved, calibrated severity with a 90% conformal set, drift search area, ships of opportunity, rescue assets, alert history |
| Live call | Streams a call in real time (transcript replay, audio through streaming ASR, or the microphone). Fields fill in as they are spoken; time to position and time to alert are measured. Network faults (packet loss, jitter, satellite delay) can be injected |
| Calls | Recorded and uploaded calls: ASR, translation, extraction, open as incident |
| Models | Every evaluation result from `reports/*.json` |
| Audit | Hash-chained log of every sign-in, edit, alert, acknowledgement and status change; tampering is detected |

Advanced views (Live call, Calls, Audit) sit behind **More**. The console works offline: the map library, coastline and fonts are local.

**Coastal languages.** Live calls in Hindi, Gujarati, Marathi, Konkani, Kannada, Malayalam, Tamil,
Telugu, Odia and Bengali (`mdi/ops/languages.py`). Code-mixed caller speech gets two ASR passes:
the caller's language for the record and English for extraction; Konkani and Odia, which Whisper
lacks, use the English pass only. A confirmed MRCC read-back of position, persons on board and
nature of distress overrides misheard caller audio. Each zone lists its usual languages and the
SAR plan suggests an interpreter.

**Bayesian search planning** (`mdi/ops/search.py`). The drift cloud becomes a prior probability
map; each unsuccessful search leg lowers the probability in the searched box by the probability of
detection, POD = 1 - exp(-W/S) (sweep width over track spacing, by unit and object), and Bayes' rule
renormalises the rest. The next box is the one that adds the most probability of success, and the
cumulative probability of success is tracked. Units on scene fly legs automatically on the Watch screen.

**Model monitoring** (`scripts/monitoring_demo.py`, `mdi/ops/monitoring.py`). Label-free drift
detection on field confidence, incident confidence and missing fields: population stability index,
Kolmogorov-Smirnov test and a one-sided CUSUM. When the stream switches to a noisier radio site, CUSUM
raises the alarm a few calls later with no false alarm before the switch.

**Active learning from operator corrections** (`scripts/active_learning.py`). Which calls should an
operator label first? Uncertainty, uncertainty + diversity, warm-start and random sampling are compared
with seeds and 95% bands, on the balanced synthetic pool and on a realistically skewed call mix.

**Alerts.** Rules map each incident to INFO / WARNING / URGENT / DISTRESS (`mdi/ops/alerts.py`).
DISTRESS shows a banner with a chime; an unacknowledged URGENT or DISTRESS alert
escalates to the supervisor after 60 s and the regional commander after 180 s.

**Regions and zones.** Three MRCC regions split into 11 zones (`mdi/ops/zones.py`).
Thresholds: positions outside the validity box are rejected; within 10 nm of a zone
border both zones are alerted; a drift cloud entering another zone alerts that zone;
positions near the maritime boundary line alert for coordination with MRCC Colombo.
A call received by one MRCC for another region is handed over with an URGENT alert.

**Safety layer.** `mdi/nlp/safety.py` wraps the models: negation ("no fire") and resolved
hazards are ignored, severity never drops below distress-rule floors, empty calls abstain,
cancelled MAYDAYs need supervisor confirmation, MAYDAY RELAY names the vessel in distress
rather than the relaying station, corrected positions replace the first one, and implausible
positions are flagged. `tests/test_safety.py` holds the critical-call regression cases.

```bash
.venv/Scripts/python scripts/evaluate_safety.py                     # triage with and without the safety layer
.venv/Scripts/python scripts/monitoring_demo.py                     # drift detection experiment (PSI, KS, CUSUM)
.venv/Scripts/python scripts/active_learning.py --skewed            # active learning on a realistic call mix
.venv/Scripts/python scripts/test_realtime.py --calls 5 --concurrency 5             # live-call latency (server running)
.venv/Scripts/python scripts/test_realtime.py --calls 1 --mode audio --loss 0.1 --jitter-ms 80 --delay-ms 500
```

Heavier ML components (each has its own script and report):

```bash
.venv/Scripts/python scripts/train_drift_ml.py --n 1600 --stride 6  # LightGBM drift correction on NOAA buoys
.venv/Scripts/python scripts/evaluate_llm.py                        # CRF vs Qwen2.5-1.5B vs learned routing
.venv/Scripts/python scripts/synthesize_audio.py --per-language 6 --out data/audio_indic --noise-dir data/noise_musan
.venv/Scripts/python scripts/evaluate_asr.py --audio data/audio_indic --indic --tag _indic_ft   # fine-tuned Indic Whisper
```

Optional audio (Phase 1-2):

```bash
.venv/Scripts/python scripts/download_noise.py                      # real ESC-50 background noise (~600 MB download)
.venv/Scripts/python scripts/synthesize_audio.py --split test --n 100
.venv/Scripts/python scripts/evaluate_asr.py --model small          # WER by language/SNR + audio-to-incident metrics
```

## LoRA fine-tuning (Whisper-small on simulated VHF audio)

Our own fine-tune: a LoRA adapter (r=32, alpha=64, `q_proj`/`v_proj`, dropout 0.05) on
`openai/whisper-small`, trained on free Colab T4 with the project's simulated marine-VHF
calls in all four languages. The split is by call (train, val and test calls come from
different dialogue files), and background-noise clips are split between train and test.

1. Export the audio (MMS-TTS + `simulate_vhf`, fixed seed; cached in `data/lora_audio/`):
   ```bash
   .venv/Scripts/python scripts/export_lora_data.py      # -> data/lora_export.zip (~276 MB), prints counts
   ```
2. Open `notebooks/whisper_lora_colab.ipynb` in Colab, set the runtime to T4 GPU, run all
   cells and upload `data/lora_export.zip` when asked (about 1 to 1.5 h). It reports WER/CER
   for base vs LoRA on the test CALLER turns and a call-level bootstrap 95% CI on the WER difference.
3. Download `whisper_lora_adapter.zip`, unzip it into `models/whisper_lora/`, save the printed
   JSON as `reports/asr_lora.json`, then check locally on CPU (needs `pip install peft`):
   ```bash
   .venv/Scripts/python scripts/evaluate_lora.py --base   # -> reports/asr_lora_local.json
   ```
   In code: `from mdi.speech_lora import transcribe_lora`.

Result: _not run yet. Fill in from `reports/asr_lora.json` (base WER, LoRA WER, 95% CI)._

## Key results

| Component | Test data | Result | Baseline |
|---|---|---|---|
| Entity extraction (CRF) | synthetic, held-out names and phrasings | micro-F1 0.89 | — |
| Incident type (TF-IDF + LR) | synthetic | macro-F1 0.89 | keyword rules 0.80 |
| Severity (calibrated LR) | synthetic | accuracy 81%, ECE 0.073, conformal coverage 89% | majority 46%, ECE 0.092 |
| Field extraction | MARTTS real radio dialogues (test split) | position 1.00, MMSI 0.82 | zero-shot 0.00 / 0.44 |
| Message category | SeaAlert, heavy ASR noise | macro-F1 0.56 | published LR 0.42 |
| Indic ASR (fine-tuned Whisper) | Kathbath real speech over a VHF channel | Hindi WER 0.28 | Whisper-small 0.73 |
| CRF + LLM routing | SeaAlert, heavy ASR noise | position 0.64, POB 0.69 | CRF alone 0.55 / 0.55 |
| Drift (physics + LightGBM) | 11 real NOAA buoys, buoy-grouped CV | 24 h error 8.9 nm (+2.1%, CI 0.6–3.6%) | physics 9.1 nm |

Known weak spots: 43% of CRITICAL calls are predicted HIGH
(`reports/severity_diagnostics.json`); class-conditional conformal sets compensate,
raising CRITICAL coverage from 68% to 88%. The labelled training data is synthetic.

## Pipeline

```
VHF audio ──► VHF channel sim (train/eval only) ──► Whisper ASR ──► transcript
transcript ─► CRF NER ─► field normalisers (position/number/MMSI parsers) ─┐
           └► TF-IDF + logistic regression (incident type, multi-label) ───┤
                                                                           ▼
     severity model (ordinal vs multinomial, temperature scaling, conformal sets, linear SHAP)
     missing-info + contradiction detection ─► suggested follow-up questions
     Monte Carlo drift ─► 90% search area ─► asset ETA ranking ─► Hungarian assignment
                                                                           ▼
                                         web operator console (FastAPI + MapLibre)
```

## Data science methods used

| Concept | Where |
|---|---|
| Synthetic data with labels sampled before text; leakage control by held-out entities and phrasings | `mdi/data/generator.py` |
| Sequence labelling (linear-chain CRF), feature engineering, entity-level F1 | `mdi/nlp/ner.py` |
| Multi-label text classification, TF-IDF char/word n-grams, baseline comparison | `mdi/nlp/models.py` |
| Ordinal regression (Frank & Hall) vs multinomial | `mdi/nlp/models.py` |
| Probability calibration (temperature scaling, ECE) | `mdi/nlp/models.py` |
| Uncertainty quantification (class-conditional split conformal prediction sets) | `mdi/nlp/models.py` |
| Explainability (exact linear SHAP contributions) | `mdi/pipeline.py` |
| Robustness analysis (metric vs word error rate) | `scripts/train_and_evaluate.py` |
| Bootstrap confidence intervals, stratified evaluation (language, style, seen/unseen) | `scripts/train_and_evaluate.py` |
| Signal processing (band-pass, SNR mixing, clipping) | `mdi/audio/channel.py` |
| Monte Carlo simulation (drift), optimisation (assignment problem), geodesy | `mdi/response/engine.py` |
| Physics-informed ML: LightGBM learns the physics model's residual; buoy-grouped CV, shrinkage, conformal radius | `scripts/train_drift_ml.py` |
| Transfer learning: Whisper checkpoints fine-tuned on Hindi/Tamil/Malayalam speech | `mdi/speech.py` |
| LLM structured extraction (grammar-constrained JSON), grounding guard, per-field routing learned on dev data | `mdi/nlp/llm.py`, `scripts/evaluate_llm.py` |

## Layout

```
mdi/schema.py            Incident / Dialogue data contracts
mdi/data/                gazetteer, spoken-number renderer, phrase banks, generator, ASR-noise simulator
mdi/audio/channel.py     VHF channel simulation
mdi/nlp/                 position/number parsing, CRF NER, classifiers, calibration, conformal
mdi/pipeline.py          transcript -> IncidentReport (with evidence spans and confidence)
mdi/response/engine.py   assets, ETA, drift, search area, assignment, live weather
mdi/speech.py            MMS-TTS, Whisper + Indic Whisper ASR, NLLB translation (lazy-loaded)
mdi/nlp/llm.py           Qwen2.5-1.5B extractor (llama.cpp), grounding guard, CRF/LLM merge rules
mdi/api.py               FastAPI backend for the operator console
web/                     operator console (HTML/CSS/JS, MapLibre map, no build step)
scripts/                 generate / synthesise / train / evaluate / download
tests/                   pytest suite
```
