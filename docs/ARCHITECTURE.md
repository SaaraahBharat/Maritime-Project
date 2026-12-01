# Architecture: Maritime Distress Call Intelligence

How the system is laid out, how a distress call flows through it, and how the parts fit
together. Everything runs offline on one CPU laptop; diagrams use Mermaid (GitHub renders them).

- [1. What the system does](#1-what-the-system-does)
- [2. System architecture](#2-system-architecture)
- [3. Project layout](#3-project-layout)
- [4. Offline pipeline: data, training, evaluation](#4-offline-pipeline-data-training-evaluation)
- [5. Live pipeline: from a radio call to a rescue](#5-live-pipeline-from-a-radio-call-to-a-rescue)
- [6. Language understanding and the safety layer](#6-language-understanding-and-the-safety-layer)
- [7. Response planning and Bayesian search](#7-response-planning-and-bayesian-search)
- [8. Operations layer](#8-operations-layer)
- [9. Model monitoring and active learning](#9-model-monitoring-and-active-learning)
- [10. Frontend](#10-frontend)
- [11. API](#11-api)
- [12. Data stores and artefacts](#12-data-stores-and-artefacts)
- [13. Running it](#13-running-it)
- [14. Technology](#14-technology)

---

## 1. What the system does

A coast guard rescue centre (MRCC) receives distress calls over VHF radio and phones, often
noisy, often in an Indian language mixed with English. The system:

1. **hears** the call (speech recognition in 10 coastal languages),
2. **understands** it (vessel, position, persons on board, emergency, severity, with quoted evidence),
3. **checks** it (a safety layer of radio-procedure rules around the learned models),
4. **plans** the response (units, search patterns, radio, notifications: an IAMSAR-style plan),
5. **searches** (a Bayesian probability map that updates as units search),
6. and leaves the **decision** to the controller: Send, Hold or Resolved.

Every action is audited; nothing is dispatched without a human click.

---

## 2. System architecture

```mermaid
flowchart LR
    subgraph Sources
        A1[Recorded / replayed calls<br/>data/audio_demo]
        A2[Browser microphone]
        A3[Uploaded recordings]
        A4[Simulated AIS fleet]
    end

    subgraph Live["Live layer (mdi/ops)"]
        L1[LiveCall<br/>live.py]
        L2[StreamingRecognizer<br/>push-to-talk, two-pass ASR]
        AP[Autopilot<br/>autopilot.py]
    end

    subgraph ML["Understanding (mdi/nlp, mdi/pipeline.py)"]
        N1[CRF NER]
        N2[Position / number parsers]
        N3[Incident classifier<br/>TF-IDF + LR]
        N4[Ordinal severity<br/>+ temperature + conformal]
        N5[Safety layer<br/>safety.py]
        N6[Optional LLM<br/>Qwen2.5-1.5B]
    end

    subgraph Response["Response (mdi/response, mdi/ops)"]
        R1[Drift: physics + LightGBM<br/>engine.py]
        R2[Planner + SAR plan<br/>planner.py]
        R3[Bayesian search<br/>search.py]
    end

    subgraph Ops["Operations (mdi/ops)"]
        O1[Incidents<br/>incidents.py]
        O2[Zones + thresholds<br/>zones.py]
        O3[Alerts + escalation<br/>alerts.py]
        O4[Accounts + roles<br/>auth.py]
        O5[Audit log<br/>store.py]
        O6[Monitoring<br/>monitoring.py]
    end

    DB[(SQLite<br/>data/ops.db)]
    API[FastAPI<br/>mdi/api.py + mdi/ops/api.py]
    UI[Web console<br/>web/]

    A1 --> AP --> L1
    A2 --> L1
    A3 --> API
    L1 --> L2 --> L1
    L1 --> ML
    N1 --> N5
    N2 --> N5
    N3 --> N4 --> N5
    N6 -.-> N5
    N5 --> O1
    O1 --> O2 --> O3
    O1 --> R2
    R1 --> R2
    R1 --> R3
    A4 --> R2
    R3 --> O1
    O1 --> DB
    O3 --> DB
    O4 --> DB
    O5 --> DB
    O6 --> DB
    API <--> Ops
    API <--> UI
    O3 -- WebSocket events --> UI
    L1 -- WebSocket stream --> UI
```

**Layers**

| Layer | Package | Responsibility |
|---|---|---|
| Data generation | `mdi/data`, `mdi/audio` | Synthetic labelled dialogues, spoken positions, VHF channel simulation |
| Speech | `mdi/speech.py`, `mdi/ops/live.py` | Whisper (faster-whisper), Indic Whisper, NLLB translation, MMS-TTS; streaming and two-pass recognition |
| Understanding | `mdi/nlp`, `mdi/pipeline.py` | NER, parsers, classifiers, calibrated severity, conformal sets, safety rules, optional LLM |
| Response | `mdi/response`, `mdi/ops/planner.py`, `mdi/ops/search.py` | Drift forecast, asset ranking and assignment, SAR action plan, Bayesian search |
| Operations | `mdi/ops` | Incidents, zones, alerts, accounts, audit, AIS picture, autopilot, monitoring |
| Interface | `mdi/api.py`, `mdi/ops/api.py`, `web/` | REST + WebSocket API, offline web console |

---

## 3. Project layout

```
Maritime_project/
├── README.md                     overview, quick start, key results
├── pyproject.toml                package and optional extras (dev, speech, web, ml)
│
├── mdi/                          the Python package
│   ├── schema.py                 Pydantic data model: Language, IncidentType, Severity, Incident, Dialogue
│   ├── pipeline.py               transcript -> IncidentReport (fields + evidence, severity, missing info)
│   ├── speech.py                 ASR (Whisper / Indic Whisper), TTS (MMS), translation (NLLB), audio loading
│   ├── speech_lora.py            transcription with a LoRA adapter (after the Colab fine-tune)
│   ├── api.py                    FastAPI app: calls, audio, extraction, drift response, metrics, static web
│   │
│   ├── data/                     synthetic data generation
│   │   ├── generator.py          samples incidents, renders multilingual dialogues with exact entity spans
│   │   ├── templates.py          phrase banks per language and caller style, MRCC questions
│   │   ├── spoken.py             positions and numbers as spoken (digit-by-digit, DDM, DMS, relative)
│   │   ├── gazetteer.py          landmarks, vessel names and types, POB ranges
│   │   └── noise_text.py         ASR-style text corruption (robustness tests, drift experiment)
│   ├── audio/
│   │   └── channel.py            VHF channel simulator: band-pass, noise, clipping, fades, squelch
│   │
│   ├── nlp/                      language understanding
│   │   ├── ner.py                linear-chain CRF tagger (vessel, MMSI, position, POB, incident, type)
│   │   ├── position.py           spoken/written position and number parsing (rejects impossible coordinates)
│   │   ├── models.py             incident classifier, ordinal severity, temperature scaling, conformal sets
│   │   ├── safety.py             negation, severity floors, cancellation, relay, read-back, plausibility
│   │   └── llm.py                Qwen2.5-1.5B extraction with JSON schema, grounding guard, learned routing
│   │
│   ├── response/                 response planning primitives
│   │   ├── engine.py             Monte Carlo drift, search area, assets, ETA, Hungarian assignment, weather
│   │   └── geo.py                GEBCO bathymetry / land mask, historical forcing
│   │
│   └── ops/                      operations layer (the live system)
│       ├── api.py                operations endpoints and WebSockets
│       ├── store.py              SQLite store and hash-chained audit log
│       ├── auth.py               PBKDF2 passwords, signed tokens, roles, region scoping, break-glass
│       ├── zones.py              3 MRCC regions, 11 zones, thresholds, border buffer, drift crossing, IMBL
│       ├── alerts.py             alert rules, levels, de-duplication, acknowledgement, escalation
│       ├── incidents.py          incident lifecycle, repeat-call merging, handover, hoax flag, shift summary
│       ├── ais.py                simulated AIS fleet, tracks, silent-vessel detection, ships of opportunity
│       ├── live.py               streaming calls: push-to-talk utterances, two-pass ASR, latency metrics
│       ├── autopilot.py          control-room autopilot: calls in, plans out, dispatch and search simulation
│       ├── planner.py            response roles per incident type, unit selection, IAMSAR-style SAR plan
│       ├── search.py             Bayesian search map: prior, POD, Bayes update, allocation, POS
│       ├── languages.py          the 10 coastal languages, zone defaults, ASR and NLLB codes
│       └── monitoring.py         live drift status against the reference distribution
│
├── scripts/                      reproducible experiments and tools
│   ├── generate_dataset.py       synthetic train / val / test dialogues
│   ├── train_and_evaluate.py     train CRF, classifiers, severity, conformal; end-to-end metrics
│   ├── evaluate_safety.py        triage with and without the safety layer
│   ├── severity_diagnostics.py   confusion matrices, reliability diagram, per-class coverage
│   ├── evaluate_seaalert.py      external validation on SeaAlert (real VHF messages + ASR)
│   ├── evaluate_martts.py        external validation on MARTTS (real radio dialogues)
│   ├── evaluate_llm.py           CRF vs LLM vs hybrid vs learned routing
│   ├── synthesize_audio.py       MMS-TTS + VHF channel audio for the test calls
│   ├── evaluate_asr.py           WER / CER by language and SNR, audio-to-incident metrics
│   ├── evaluate_indic_asr.py     Indic Whisper vs Whisper on Kathbath real speech
│   ├── prepare_kathbath_sample.py, summarize_indic_asr.py
│   ├── train_drift_ml.py         LightGBM residual drift model (buoy-grouped CV, shrinkage, conformal)
│   ├── validate_drift.py         physics drift vs NOAA drifters, conformal search radius
│   ├── ais_stats.py              vessel speed distributions from MarineCadastre AIS
│   ├── make_demo_calls.py        six scripted demo calls (code-mixed voices + marine noise + VHF)
│   ├── tts_onecore.ps1           Windows offline voices for the demo calls
│   ├── import_recorded_calls.py  replace demo voices with real human recordings
│   ├── test_realtime.py          live-call latency harness (packet loss, jitter, satellite delay)
│   ├── monitoring_demo.py        drift detection experiment (PSI, KS, CUSUM)
│   ├── active_learning.py        which calls to label first (balanced and skewed pools)
│   ├── export_lora_data.py       export audio for the Colab LoRA fine-tune
│   ├── evaluate_lora.py          base vs LoRA WER on the test clips
│   └── download_noise.py         real background noise for the channel simulator
│
├── notebooks/
│   └── whisper_lora_colab.ipynb  LoRA fine-tuning of Whisper-small on a free Colab GPU
│
├── web/                          offline operator console (no build step)
│   ├── index.html                shell: sign-in, rail, views
│   ├── styles.css                ivory / blue / cyan / red / orange theme, light and dark
│   ├── js/core.js                session, API client, events WebSocket, alerts, alarm, handover
│   ├── js/watch.js               Watch (home): autopilot cards, plan, Send/Hold/Resolved, search map
│   ├── js/radar.js               AIS radar, zones, vessel drawer
│   ├── js/incidents.js           case file, inline edits, SAR plan, search map, assets
│   ├── js/live.js                live call: replay audio / transcript / microphone, latency
│   ├── js/calls.js               call library, model performance charts, audit view
│   ├── data/land.geojson         offline coastline (Natural Earth, public domain)
│   └── vendor/                   MapLibre GL served locally
│
├── tests/                        73 tests (pytest)
│   ├── test_phase1.py            data generation, spans, splits
│   ├── test_nlp_response.py      parsers, ordinal model, conformal, drift, assignment
│   ├── test_safety.py            critical-call regression cases
│   ├── test_ops.py               accounts, zones, alerts, audit chain, AIS, planner, search, drift statistics
│   ├── test_llm_guard.py         LLM grounding guard
│   └── test_indic_asr.py         Indic ASR plumbing
│
├── reports/                      every evaluation result as JSON (read by the Models page)
├── models/                       trained artefacts (pipeline.joblib, drift_lgbm.joblib, llm_routing.json); not in git
├── data/                         datasets, demo audio, ops.db, seed_users.json; only seed_users.json in git
└── docs/
    ├── ARCHITECTURE.md           this file
    ├── DATASETS.md               every dataset and open model used, and why
    ├── DEMO.md                   how to run the live demo
    └── RECORDING_SCRIPT.md       lines to record for real-voice demo calls
```

---

## 4. Offline pipeline: data, training, evaluation

```mermaid
flowchart TB
    G[generator.py<br/>sample incident: type, severity, vessel, position, POB]
    T[templates.py + spoken.py<br/>render dialogue in en / hi / ta / ml<br/>3 caller styles, exact spans]
    S[(data/synthetic<br/>train / val / test<br/>20,000 dialogues)]
    G --> T --> S

    S --> CRF[CRF NER<br/>shape features, held-out vessel names]
    S --> IC[Incident classifier<br/>TF-IDF char + word, one-vs-rest LR]
    S --> SV[Severity<br/>ordinal LR on extracted features]
    SV --> TS[Temperature scaling<br/>on validation]
    TS --> CP[Class-conditional conformal<br/>90% sets]
    CRF --> P[(models/pipeline.joblib)]
    IC --> P
    CP --> P

    P --> E1[End-to-end metrics<br/>reports/metrics.json]
    P --> E2[Safety evaluation<br/>reports/safety_eval.json]
    P --> E3[External validation<br/>SeaAlert, MARTTS]

    TTS[MMS-TTS audio] --> CH[VHF channel simulator] --> ASR[ASR evaluation<br/>WER / CER by language, SNR]
    KB[Kathbath real speech] --> CH
    NOAA[NOAA drifters + ERA5 / Copernicus] --> DR[Physics drift + LightGBM residual<br/>buoy-grouped CV, conformal radius]
    DR --> M2[(models/drift_lgbm.joblib)]
```

**Leakage control.** Splits are made after severity is sampled (stratified) but before vessel
names and landmarks are drawn, so test calls use unseen names and places. Drift models are
cross-validated by buoy. External datasets were scored on test splits that were never inspected.

---

## 5. Live pipeline: from a radio call to a rescue

### 5.1 One call on the Watch screen

```mermaid
sequenceDiagram
    autonumber
    participant Radio as Radio audio (one turn per transmission)
    participant Live as LiveCall + StreamingRecognizer
    participant Pipe as Pipeline + safety layer
    participant Inc as Incidents / zones / alerts
    participant Plan as Planner + drift
    participant UI as Watch screen
    participant Ctl as Controller

    Radio->>Live: 0.5 s frames, push-to-talk
    Live->>UI: incoming call (audio plays)
    Live->>Live: end of transmission: two-pass ASR (caller's language + English)
    Live->>Pipe: transcript so far
    Pipe->>Inc: report (fields, evidence, severity, notes)
    Inc->>Inc: zone, border buffer, handover, repeat-call merge, AIS link
    Inc->>UI: alerts (DISTRESS banner, chime, escalation timer)
    Pipe->>Plan: incident with a plausible position
    Plan->>UI: plan: units + ETAs, ships to alert, search area, advice, full SAR plan
    Note over Live,Pipe: MRCC read-back of position, POB and nature<br/>overrides misheard caller audio unless the caller objects
    Ctl->>Inc: Send / Hold / Resolved
    Inc->>UI: units move on the map (60x speed-up)
    Plan->>UI: on scene: Bayesian search legs, heatmap, probability of success
    Plan->>UI: casualty located (with probability POD when a leg covers it)
```

### 5.2 Speech recognition for code-mixed calls

```mermaid
flowchart LR
    A[Caller turn<br/>e.g. Tamil + English radio words] --> B{Language}
    B -- English --> E1[Whisper small<br/>with radio vocabulary prompt]
    B -- Indian language --> N[Pass 1: Whisper in the caller's language<br/>no prompt, anti-repetition<br/>-> native transcript for the record]
    B -- Indian language --> EN[Pass 2: Whisper in English<br/>no prompt<br/>-> numbers, names, gist]
    E1 --> H[Drop Whisper noise artefacts<br/>'Thank you.' etc.]
    EN --> H
    N --> UI[Card: caller's own words]
    H --> X[Extraction]
```

Konkani and Odia have no Whisper model, so they get the English pass only. Live calls use
push-to-talk boundaries (one radio transmission is one utterance); microphone input uses an
energy voice-activity detector with load shedding of partial transcripts.

---

## 6. Language understanding and the safety layer

```mermaid
flowchart TB
    T[Transcript] --> NER[CRF NER spans]
    NER --> AV[Vessel backoff: cue words,<br/>name the MRCC answered by]
    T --> RB[Read-back fusion:<br/>MRCC position / POB / nature,<br/>accepted unless the caller objects]
    T --> NEG[Negation and resolved-hazard stripping]
    NEG --> IC[Incident classifier]
    IC --> SEV[Ordinal severity<br/>calibrated + conformal set]
    AV --> F[Fields with evidence + confidence]
    RB --> F
    NER --> PP[Position / POB / MMSI parsers]
    PP --> F
    SEV --> SL{Safety layer}
    F --> SL
    SL --> R[IncidentReport]

    SL -.- r1[Empty call: abstain]
    SL -.- r2[Cancelled MAYDAY: supervisor must confirm]
    SL -.- r3[MAYDAY RELAY: vessel in distress, not the relaying station]
    SL -.- r4[Severity floors: never below distress rules]
    SL -.- r5[Correction: latest position wins]
    SL -.- r6[Plausibility: impossible / on land / outside SRR]
    SL -.- r7[Several vessels: parties list]
```

The optional LLM (Qwen2.5-1.5B, 4-bit, JSON-schema constrained) fills fields per a routing
policy learned on dev data; every LLM value must quote the transcript (grounding guard) and
numbers are parsed by our own code, never by the LLM.

---

## 7. Response planning and Bayesian search

### 7.1 Plan

| Step | How |
|---|---|
| Roles | per incident type, e.g. capsizing: helicopter rescue + fast boat + patrol ship; medical: medevac; engine failure: tow |
| Sizing | life-threatening roles sized to persons on board and unit capacity |
| Units | fastest free unit per role (busy units excluded); helicopters grounded above 45 kn wind |
| Ships of opportunity | AIS vessels within 20 nm (nearest-neighbour by haversine) |
| Search area | Monte Carlo drift (wind, current, leeway) + LightGBM correction; 90% radius = max(Monte Carlo, conformal) |
| SAR plan | IAMSAR-style: phase (INCERFA / ALERFA / DETRESFA), SMC, OSC, datum, unit tasking with search pattern and track spacing, communications, notifications (incl. interpreter by zone language), medical, SITREP, termination |
| Safety | no plan from an implausible position; a corrected position re-routes units under way |

### 7.2 Bayesian search

```mermaid
flowchart LR
    P[Prior<br/>drift particles on a 24x24 grid<br/>+ Gaussian at the conformal radius] --> N[Next box<br/>max sum p x POD<br/>2-D prefix sums]
    N --> S[Search leg<br/>POD = 1 - exp(-W/S)]
    S -- not found --> U["Bayes update<br/>p' = p(1 - POD) / (1 - sum p POD)"]
    U --> N
    S -- found, prob POD --> F[Casualty located<br/>URGENT alert]
    U --> POS[Probability of success<br/>1 - sum p0 x prod(1 - POD)]
```

Sweep width W and track spacing S depend on the unit (helicopter, boat, ship) and the object
(person in the water or craft). The casualty's true cell is drawn once from the prior and kept
server-side, so finds in the demo are statistically honest.

---

## 8. Operations layer

```mermaid
flowchart TB
    subgraph Accounts
        U[Users: operator, supervisor, admin, liaison, auditor] --> RG[Region scope<br/>west / east / andaman / hq]
        RG --> BG[Break-glass access<br/>reason audited, owner alerted]
    end
    subgraph Zones
        Z[11 zones in 3 MRCC regions] --> TH[Thresholds: validity box,<br/>10 nm border buffer,<br/>drift crossing, IMBL 5 nm]
    end
    subgraph Alerts
        AR[Rules -> INFO / WARNING / URGENT / DISTRESS] --> AC[Acknowledge]
        AR --> ES[Escalate: supervisor at 60 s,<br/>commander at 180 s]
        AR --> DD[De-duplicate; one row per region]
    end
    subgraph Incidents
        IN[Create / update] --> MG[Repeat-call merge<br/>MMSI, fuzzy name, same spot]
        IN --> HO[Handover between MRCCs]
        IN --> RT[Region transfer: 6 h drift forecast<br/>mostly in another region -> propose,<br/>receiver accepts, old owner keeps view]
        IN --> HX[No-AIS-traffic check]
        IN --> SH[Shift handover summary]
    end
    AU[(Hash-chained audit log)]
    Accounts --> AU
    Alerts --> AU
    Incidents --> AU
```

---

## 9. Model monitoring and active learning

| Component | Method | Result |
|---|---|---|
| Drift detection (`scripts/monitoring_demo.py`) | PSI, Kolmogorov-Smirnov, one-sided CUSUM on label-free signals | alarm 4 calls after a noisier radio site starts, no false alarm |
| Live drift (`mdi/ops/monitoring.py`) | same statistics on incidents in the store | flags drift on 30+ calls |
| Active learning (`scripts/active_learning.py`) | uncertainty, uncertainty + diversity (clustering), warm start, random; 3 seeds, 95% bands | skewed call mix: warm start 0.75 vs random 0.70 macro-F1 after 510 labels; balanced pool: random as good |

---

## 10. Frontend

| View | File | Purpose |
|---|---|---|
| Watch (home) | `web/js/watch.js` | chart (calls, ships, units, search), case board by stage, focus card with Send help / Hold / Resolved, region handover, timeline |
| Radar | `web/js/radar.js` | AIS vessels, zones, silent vessels, vessel drawer with track |
| Incidents | `web/js/incidents.js` | case file, evidence, inline correction, severity, SAR plan, search map |
| Live call (More) | `web/js/live.js` | replay audio or transcript, microphone (10 languages), latency, network faults |
| Calls (More) | `web/js/calls.js` | call library, ASR, translation, extraction, upload |
| Models | `web/js/calls.js` | every report, active-learning and drift charts (inline SVG) |
| Audit (More) | `web/js/calls.js` | hash-chain status and entries |

No build step and no internet: MapLibre is served from `web/vendor/`, the coastline from
`web/data/land.geojson`, fonts are system fonts.

---

## 11. API

| Method | Path | Purpose |
|---|---|---|
| POST | `/api/auth/login`, GET `/api/auth/me` | sign-in, current user |
| GET | `/api/calls`, `/api/calls/{id}`, `/api/audio/{id}` | call library and audio |
| POST | `/api/calls/{id}/transcribe`, `/api/transcribe` | ASR on a stored call or an upload |
| POST | `/api/extract`, `/api/translate` | extraction (optional LLM), translation |
| POST | `/api/response`, GET `/api/assets`, POST `/api/assign` | drift and search area, assets, assignment |
| GET | `/api/zones`, `/api/zones/locate`, `/api/languages` | zones and thresholds, language catalogue |
| GET | `/api/vessels`, `/api/vessels/{mmsi}`, `/api/vessels/near`, `/api/vessels/dark` | AIS picture |
| GET / POST | `/api/incidents`, `/api/incidents/{id}`, `.../field`, `.../status`, `.../break-glass` | incidents |
| POST | `/api/incidents/{id}/decision` | Send / Hold / Resolved |
| GET / POST | `/api/incidents/{id}/search`, `.../search/sweep` | Bayesian search map |
| GET / POST | `/api/autopilot`, `/api/autopilot/start`, `/api/autopilot/stop`, `/api/demo/reset` | autopilot |
| GET / POST | `/api/alerts`, `/api/alerts/{id}/ack`, `/api/handover`, `/api/audit` | alerts, handover, audit |
| GET / POST | `/api/transfers`, `/api/incidents/{id}/transfer`, `/api/transfers/{id}/accept\|decline` | region transfer between MRCCs |
| GET | `/api/metrics`, `/api/report/{name}`, `/api/monitoring` | Models page data, live drift |
| WS | `/ws/events` | alerts, incidents, plans, dispatch, search (token sent as first message) |
| WS | `/ws/live` | live call stream: replay or microphone frames |

---

## 12. Data stores and artefacts

| Store | Contents |
|---|---|
| `data/ops.db` (SQLite) | users, incidents (report, plan, search map, transcripts), alerts, grants, audit chain |
| `models/` | `pipeline.joblib` (CRF, classifier, severity, conformal), `drift_lgbm.joblib`, `llm_routing.json` |
| `reports/` | every evaluation as JSON |
| `data/synthetic/` | generated dialogues (train / val / test) |
| `data/audio_demo/` | six demo calls (per-turn WAV, manifest, gold labels) |
| `data/cache/` | LLM response cache |
| `data/seed_users.json` | demo accounts (local demo only) |

---

## 13. Running it

```powershell
.venv\Scripts\uvicorn mdi.api:app --port 8000
```

Open http://localhost:8000, sign in with an account from `data/seed_users.json`, press
**reset**, then **Start live watch**. Full demo script: [DEMO.md](DEMO.md). Experiments:

```powershell
.venv\Scripts\python scripts\train_and_evaluate.py --eval-only
.venv\Scripts\python scripts\evaluate_safety.py
.venv\Scripts\python scripts\monitoring_demo.py
.venv\Scripts\python scripts\active_learning.py --skewed
.venv\Scripts\python -m pytest -q
```

---

## 14. Technology

| Area | Choice |
|---|---|
| Language | Python 3.12+, plain JavaScript |
| API | FastAPI, Uvicorn, WebSockets |
| ML | scikit-learn, sklearn-crfsuite, LightGBM, SciPy, NumPy |
| Speech | faster-whisper, Hugging Face Transformers (Indic Whisper, NLLB-200, MMS-TTS), PyAV |
| LLM | llama-cpp-python with Qwen2.5-1.5B-Instruct (Q4_K_M) |
| Storage | SQLite (schema maps to Postgres) |
| Map | MapLibre GL (local), Natural Earth coastline |
| Tests | pytest (73 tests) |
