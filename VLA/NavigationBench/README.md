# VLA Navigation Bench

**Recorded video → visual observations → hosted model → symbolic action → evaluation.**

An offline navigation pilot for comparing model decisions on a crossing and two
corridor scenarios. Browse the evidence and results directly here on GitHub.

| Dataset | Preparation | Verification | Hosted model comparison |
| --- | --- | --- | --- |
| 3 source clips · 41 labeled observations | Complete | 12 tests passing | Pending credentials, deployments and confirmed goals |

[**View all 41 frames and actions**](docs/frame-gallery.md) ·
[**Read findings**](docs/findings.md) ·
[**Setup and run**](docs/setup.md) ·
[**Browse pipeline code**](bench.py)

## Three scenarios

![Nine observations across the three source videos](docs/assets/scenarios.jpg)

| Scenario | What it tests | Observations | Source video |
| --- | --- | ---: | --- |
| S1 · Crossing | Missing side-traffic evidence, curb geometry, pedestrian yielding | 12 | [test1 - Trim.mp4](https://drive.google.com/file/d/1t9_aBnwPFzlSJHpk5MBcPJMwZ09DRiAh/view) |
| S2 · Corridor | Furniture avoidance and clearance before recentering | 15 | [test2 - Trim.mp4](https://drive.google.com/file/d/1LnfHuoXK89uBRRgn-Qgv5DLuI5k4Z_56/view) |
| S3 · Closed doors | Near-field obstacles and stopping before a closed barrier | 14 | [test2 - Trim2.mp4](https://drive.google.com/file/d/1a3JHmvRwsZqtaJxoeUnIELZZtll6CuHh/view) |

Source footage remains in the supplied Drive folder. The extracted frames,
labels, action trace, code and reports are included here. Download the three
clips only if you want to reproduce frame extraction; model runs can use the
prepared images already in this repository.

## What the current evidence shows

![Preferred-action agreement for the historical trace, by scenario](docs/assets/historical-agreement.svg)

The existing, unidentified assistant trace matches **33/41 preferred labels**
and **41/41 conditional acceptable sets**. Eight actions are acceptable but
not preferred. These are historical results imported from the existing sheet,
not newly collected OpenAI, Claude, Qwen, SmolVLM or Uni-NaVid measurements.

The references were authored by the same assistant after its model pass.
Conditional agreement does not establish physical clearance, traffic safety,
collision avoidance or navigation success. One historical action moves at a
reference-preferred stopping opportunity; the frame audit preserves its conditions.

[Findings and limitations](docs/findings.md) ·
[Machine-readable metrics](reports/historical/metrics.json) ·
[Summary CSV](reports/historical/summary.csv) ·
[Historical action trace](data/historical_trace.jsonl)

## Pipeline

| Stage | Implementation | Output |
| --- | --- | --- |
| Process input | Decode exact source frame indices; resize proportionally; hash inputs | [41 prepared frames](data/prepared/images) and [manifest](data/prepared/frames.jsonl) |
| Query model | Goal plus current frame or bounded past/current history | Returned provider response and request timing |
| Process action | Validate the symbolic action; preserve invalid outputs as failures | JSONL trace with provenance, usage and raw responses |
| Evaluate | Preferred and conditional acceptable agreement; keep all expected frames in denominator | HTML report, CSV summary and JSON audit |

The model sees no reference labels, scene annotations or future frames.
Recorded observations follow the demonstrator's trajectory regardless of the
model's proposed action, so this evaluates offline next-action agreement.

## Model readiness

| Model | Interface | Current status |
| --- | --- | --- |
| OpenAI Decisions | OpenAI SDK typed choices | Adapter implemented; live run pending |
| OpenAI VLM | Responses SDK | Adapter implemented; model/deployment pending |
| Claude | Anthropic Messages SDK | Adapter implemented; model/deployment pending |
| SmolVLM | Hosted OpenAI-compatible endpoint | Adapter implemented; cloud endpoint pending |
| Qwen | Hosted OpenAI-compatible endpoint | Adapter implemented; cloud endpoint pending |
| OpenRouter vision model | OpenAI-compatible chat | Adapter implemented; fixed free vision model and key pending |
| Uni-NaVid | Cloud wrapper around the upstream Python agent | Wrapper implemented; real checkpoint/GPU integration pending |

Uni-NaVid uses native `forward / left / right / stop` actions. Cross-family
comparisons use this shared four-class vocabulary; a generic stop is never
assigned an invented check, yield or inspection reason.

## Run it

From the repository root:

```bash
cd VLA/NavigationBench
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

Confirm each video's exact goal in [scenarios.json](config/scenarios.json),
fill the provided deployment IDs in [models.json](config/models.json), and
set the UT-issued API credentials in your environment. Then:

```bash
python bench.py run --model decisions --history 1 --out runs/decisions-frame
python bench.py run --model claude --history 1 --out runs/claude-frame
python bench.py eval --traces runs/decisions-frame/trace.jsonl runs/claude-frame/trace.jsonl --out reports/comparison
```

Use `--history 4` in a new run directory to test temporal context.
Full model, credential, label-review and Uni-NaVid instructions are in
[the setup guide](docs/setup.md).

To reproduce the existing historical report without any API calls:

```bash
python bench.py eval --traces data/historical_trace.jsonl --out reports/historical-reproduced
```

## Project files

| Location | Contents |
| --- | --- |
| [bench.py](bench.py) | Preprocessing, hosted-model adapters, trace runner and evaluator |
| [uninavid_server.py](uninavid_server.py) | Optional wrapper for the supplied cloud GPU |
| [config](config) | Per-video goals and model deployment configuration |
| [data](data) | Labels, historical traces, provenance and prepared observations |
| [tests](tests) | Causal context, scoring, SDK payload and failure-handling checks |
| [docs](docs) | Findings, visual frame audit, setup and validation |
| [reports](reports) | Historical metrics, CSV and downloadable HTML report |

GitHub renders this README and the frame gallery. To view the standalone HTML
reports interactively after cloning, run `python3 -m http.server 8000` from this
project directory and open `http://localhost:8000/reports/historical/report.html`.
