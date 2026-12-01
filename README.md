# Emo_Text

Turn a book into an audiobook with a cast. Emo_Text reads a PDF, EPUB, TXT or Markdown file, works
out who says each line and how, gives every character a consistent voice, and produces
chaptered MP3s and an M4B audiobook.

[![CI](https://github.com/MichaelMansour256/Emo_Text/actions/workflows/ci.yml/badge.svg)](https://github.com/MichaelMansour256/Emo_Text/actions/workflows/ci.yml)
![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)
![Next.js 16](https://img.shields.io/badge/Next.js-16-black.svg)

> **Status:** beta in development. It runs locally and the deployment is configured
> ([DEPLOY.md](./DEPLOY.md)), but it is not live yet. See [Status and limits](#status-and-limits).
> It began as a graduation project; that desktop app is kept as [legacy code](#legacy-desktop-app).

## What it does

- **Reads books:** chapters, word counts and text cleanup from PDF, EPUB, TXT and Markdown.
- **Directs them:** assigns a speaker, emotion and intensity to each line, using offline rules
  or Claude.
- **Casts voices:** one steady voice per character, chosen automatically or by you.
- **Produces audio:** MP3 chapters (44.1 kHz, 192 kbps, loudness-normalised) and a chaptered M4B.
- **Lets you fix it:** edit a line's speaker, emotion, strength or words and re-record only the
  lines that changed.
- **Pronunciations:** per-book respellings for names, without changing the book's text.
- **Listening check (opt-in):** transcribes every line and flags those that don't match the text.
- **Runs as a service:** accounts, free previews, credits with automatic refunds, Stripe Checkout,
  live progress, signed downloads.

## Quick start

### Command line

Needs Python 3.10+ and [ffmpeg](https://ffmpeg.org/) on your PATH.

```bash
git clone https://github.com/MichaelMansour256/Emo_Text.git
cd Emo_Text
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
pip install -e "backend[dev]"

emotext inspect samples/lighthouse.md
emotext build samples/lighthouse.md --provider gtts
```

The audiobook lands in `output/lighthouse/`: MP3s in `chapters/`, an M4B, `script.json` (every line
with its speaker, emotion and voice) and `manifest.json`. `gtts` is free but needs internet;
use `--provider tone` for an offline test that produces beeps.

### Web app

With Docker:

```bash
docker compose up --build       # web on http://localhost:3000, API docs on http://localhost:8000/docs
```

This stack uses a development sign-in that accepts any email, so never expose it publicly.
To run without Docker, see [web/README.md](./web/README.md).

### Optional API keys

Set these as environment variables, or in a `.env` file at the repo root for Docker.

| Key | Enables |
|-----|---------|
| `OPENAI_API_KEY` | expressive voices (`--provider openai`) and the listening check (`--qa`) |
| `ANTHROPIC_API_KEY` | the Claude Director (`--director claude`) |

With these options, the book's text is sent to the provider you choose. `gtts` sends it to Google.

## How it works

```mermaid
flowchart LR
    B["Book<br/>PDF, EPUB, TXT, MD"] --> I["Ingest<br/>chapters, cleanup"]
    I --> D["Director<br/>speakers, emotions"]
    D --> C["Casting<br/>a voice per character"]
    C --> T["Speech engine<br/>OpenAI, gTTS"]
    T --> A["Assembly<br/>ffmpeg"]
    A --> O["MP3 chapters, M4B"]
    T -.-> Q["Listening check"]
    Q -.-> E["Line editor"]
    E -.->|"changed lines only"| T
```

| Choice | Options |
|--------|---------|
| Speech engine | `openai` (emotional delivery), `gtts` (free, no emotion), `tone` (offline test beeps) |
| Director | `heuristic` (default, offline), `claude`, `none` (single narrator) |

The web app (Next.js) talks to a FastAPI service; a Celery worker renders books. Data lives in
Postgres or SQLite, and audio on disk or in an S3-compatible bucket such as Cloudflare R2.

## Project layout

```
Emo_Text/
├── backend/            FastAPI service, render worker and the emotext command line
│   ├── emotext/        ingest, director, casting, speech engines, pipeline, API, migrations
│   └── tests/
├── web/                Next.js app: library, player, line editor, billing
├── samples/            a sample book and the speaker-attribution test scenes
├── docker-compose.yml  local stack: web, API, worker, Redis, Postgres
└── *.py, tests/        the legacy desktop app
```

| Document | Covers |
|----------|--------|
| [backend/README.md](./backend/README.md) | engines, Director, quality tools, API endpoints, settings |
| [web/README.md](./web/README.md) | running the web app, sign-in, pages |
| [DEPLOY.md](./DEPLOY.md) | going live on Fly.io and Vercel |
| [GO_ONLINE_PLAN.md](./GO_ONLINE_PLAN.md) | product plan and what each sprint delivered |

## Tests

```bash
cd backend && pytest -q && ruff check .     # backend
cd web && npm ci && npm run build           # web: type-check and build (from the repo root)
```

CI is set up to run these, the legacy tests and both Docker builds on pull requests and on pushes
to `main`.

## Status and limits

- **Speaker attribution:** the heuristic Director scores 97.4% (38 of 39 quotations) on a small set
  of scenes written alongside it. That is a regression check, not a measure of real-book accuracy.
- **Not yet tested against the live services:** the listening check, Clerk sign-in, R2 storage and
  the production deployment. Automated tests cover the listening check and storage with stand-ins.
- **Scanned PDFs** are rejected: the service has no OCR.
- **Emotion in the audio** needs the `openai` engine; `gtts` reads every line the same way.
- **Not built yet:** single-line playback in the editor, an account-wide pronunciation
  dictionary, mastering presets.
- The terms and privacy pages are drafts to review before launch.

Only upload books you own or have permission to use.

## Legacy desktop app

The Python files in the repo root are the original graduation project: a Tkinter app
(`add_image_gui.py`) that extracts text from a PDF or image, labels its emotion with BERT and
reads it with gTTS, plus an experimental TensorFlow 1.x voice-conversion GAN that ships without
weights. None of it is used by the service, and it is no longer developed.

Its dependencies are in the root `requirements.txt`. Background on that code:
[CODE_REVIEW.md](./CODE_REVIEW.md), [TECH_STACK.md](./TECH_STACK.md),
[MODERNIZATION_ROADMAP.md](./MODERNIZATION_ROADMAP.md),
[MODERN_ARCHITECTURE.md](./MODERN_ARCHITECTURE.md),
[IMPLEMENTATION_PLAN.md](./IMPLEMENTATION_PLAN.md),
[PHASE_1_IMPLEMENTATION_REPORT.md](./PHASE_1_IMPLEMENTATION_REPORT.md) and
[MISSING_ASSETS.md](./MISSING_ASSETS.md).

## Contributing

Bug reports and pull requests are welcome; please open an issue before starting a larger change.

## License

There is no license file yet, so all rights are reserved by default.
