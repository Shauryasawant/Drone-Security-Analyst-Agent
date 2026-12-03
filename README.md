# Drone Security Analyst

## Feature spec

The prototype turns a property patrol into a searchable timeline so an owner can
review what was seen, where it was seen, and which events need attention.

Key requirements:

1. Index timestamped frames and track-level events with zones, attributes, and
   telemetry so people can search by object, time, or location.
2. Raise alerts with deterministic rules; never let a language model invent or
   suppress an alert.
3. Use an optional LLM for selected video-frame captions, evidence-grounded
   questions, summaries, and follow-up suggestions. Answers must come from local
   SQLite query results.

## Architecture

```mermaid
flowchart LR
    V[Video clip] --> S[OpenCV frame sampling]
    S --> Y[YOLO detection and tracking]
    S --> C[Gemini captions on selected frames]
    T[Drone telemetry] --> F[Timestamp and zone fusion]
    Y --> E[Track events and object context]
    C --> I[Frame captions]
    F --> I
    E --> D[(SQLite event and frame index)]
    I --> D
    D --> R[Deterministic alert rules]
    R --> A[(Stored alerts)]
    D --> Q[Gemini tool-based Q&A and summaries]
    A --> Q
    D --> U[Streamlit dashboard]
    A --> U
    Q --> U
```

The bundled sample is a short, edited 1280x720 aerial training clip. Its detections
are sampled four times per second at higher YOLO resolution, short tracks are filtered,
and detections are assigned to the configured `property_view` region. The clip has
no synchronized drone telemetry, so its zone is a demo label rather than a verified
property location. After processing, the dashboard also renders a playback copy
with tracked-person and vehicle boxes; the source clip remains unchanged.

## Run locally

```bash
cp .env.example .env
# Add your Gemini key to GEMINI_API_KEY in .env
.venv/bin/pip install -r requirements.txt
.venv/bin/streamlit run app.py
```

The Gemini model is configured once in `src/config.py`. The dashboard uses
Gemini only after a user asks a question, requests a summary or recommendation,
or starts video processing. Video captions are requested for selected frames,
not every sampled frame. Without a Gemini key, deterministic local Q&A,
summaries, and YOLO captions remain available.

Keep `.env` private. For a hosted deployment, add `GEMINI_API_KEY` through the
hosting platform's secret manager instead of committing it to the repository.

## AI behavior and safeguards

- **Frame captions:** Gemini describes selected images; YOLO labels and bounding
  boxes remain the source for tracked object classes. Class-specific confidence
  thresholds filter weak detections. The log labels detections as YOLO candidates
  with their detector scores; it does not guess color or vehicle make/model from
  a whole bounding-box crop. Caption failures fall back to detector-based captions
  and show the provider's safe error detail in the dashboard.
- **Q&A:** Gemini can call local SQLite tools for time, object, zone, entry-count,
  and alert lookups. If Gemini answers without calling a tool, the app discards
  that ungrounded answer and transparently uses a deterministic local SQLite
  lookup instead. Vehicle make/model questions retrieve up to three indexed
  vehicle frames for visual review. A possible identification must be labeled
  tentative; if the aerial image is unclear, the agent says it cannot identify
  the make or model. SQLite alone does not guess vehicle brands.
- **Summaries:** Short timelines are summarized directly. Longer timelines are
  summarized by minute first, then combined into one patrol summary.
- **Recommendations:** The user can request suggestions for stored alerts.
  Gemini must retrieve the alerts first; suggestions are advisory and do not
  change rule outcomes.
- **Alerts:** Loitering, restricted-zone entry, repeat vehicles, configurable
  high vehicle activity, person-near-vehicle review prompts, and telemetry safety
  checks are deterministic and configured in `data/rules.json`. The sample's
  low-severity person-near-vehicle alert links the detected track's frames.
  Proximity alone does not establish loitering, intent, or wrongdoing.
- **Repeat vehicles:** A zone transition is not counted as another visit. The
  rule counts separate visits for the same tracker ID after a five-minute gap,
  or a repeated plate when one is available. It does not claim that two
  different tracker IDs are the same vehicle without a reliable identity.

The database and prototype are designed for a single patrol workspace. For
larger deployments, move media to object storage, use a managed database, and
persist generated summaries so multiple users do not repeat the same work.

## Demo walkthrough

1. Select **Sample drone video** to preview the provided aerial clip before
   processing. The displayed counts are saved analysis results; click
   **Process sample video** to rerun analysis and create fresh tracked playback,
   annotated thumbnails, and selected-frame captions. The person-related alert
   is explicitly a review prompt, not a confirmed loitering finding.
2. Review the video, then ask the **AI Analyst Agent** questions such as
   “Show all truck events” or “What happened near the gate?” The agent uses
   Gemini when configured and falls back to local SQLite tools when unavailable.
3. Review deterministic alerts directly below the agent, then explore the
   **Live Log**, **Indexed Frames**, and **Video Summary** tabs.
4. Request AI follow-up recommendations for alerts, or use the local
   rule-based fallback if Gemini is unavailable.

## Deployment notes

For Streamlit Community Cloud, deploy `app.py` from the repository root and add
a top-level `GEMINI_API_KEY = "..."` entry under the app's **Manage app →
Settings → Secrets**. The app reads Streamlit secrets as well as environment
variables, so the dashboard switches to Gemini for captions, summaries, and
evidence-based Q&A when this key is configured. For Hugging Face Spaces, use the
Streamlit SDK and add the same variable through Space **Settings → Secrets**.
Do not put keys in source files or commit `.env`. Video processing uses local
CPU and disk; for a production deployment, persist uploaded videos and generated
SQLite data outside the ephemeral app filesystem.

## Design experiments and limitations

- The packaged sample is sampled every 0.25 seconds at 1280-pixel inference
  resolution so the small person is more likely to be detected. Captions are
  requested only every ten seconds. Brief detector misses are associated by strong
  bounding-box overlap, and playback holds a last-known box for at most one
  second, clearing it immediately at a scene cut.
  Higher resolution and frequent sampling use more local CPU time than uploaded-video defaults.
- Short one-frame tracks are filtered, and the bus class has a stricter
  confidence threshold because the sample clip produced false bus labels.
- Vehicle re-identification across different tracker IDs is not implemented;
  repeated-vehicle alerts are limited to a tracked object returning after a
  five-minute observation gap or a matching plate.
- Gemini connectivity was smoke-tested with the configured model. That only
  verifies API access; review captions and detections against each new camera
  view because both vision models and object detectors can be wrong.
- The prototype does not identify people. A short clip cannot prove loitering;
  alerts are evidence-linked review prompts, not autonomous security actions.

## Tests

Run the suite with:

```bash
.venv/bin/python -m pytest -q
```

Tests use mocked model clients and do not require a Gemini key or network access.
They cover SQLite tool results, grounded tool calling, retry behavior, summary
hierarchy, video caption fallback, deterministic alerts, and dashboard startup.
