# VLA video action benchmark

This repository links the three supplied videos and contains 41 extracted observations,
existing reference labels, an executable hosted-model runner, an evaluator,
a visual label audit, and a historical findings report.

**Status:** preprocessing and historical evaluation ran successfully. No new
hosted-model inference has run. Keys, cloud deployment IDs/endpoints, and exact
per-video goals are still needed. The Uni-NaVid GPU wrapper is implemented but
has only been exercised with a fake agent; checkpoint inference remains pending.

## Start here

Open `reports/historical/report.html` for the historical result visualization.
Open `data/prepared/label_review.html` to inspect all 41 frames alongside the
existing labels and execution conditions. Read `docs/findings.md` for interpretation.

The historical trace is an unidentified assistant trace imported from your
existing sheet. It is not attributed to OpenAI, Claude, or a specified checkpoint.
The sheet warns that the same assistant created its references after its model
pass. Treat its scores as conditional agreement, not an independent benchmark.

## Setup

From the `VLA/NavigationBench` directory:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

Use the API credentials provisioned through the UT project in your shell or
secret manager. University sign-in alone does not supply an API key to an SDK.
This program does not read browser sessions or store credentials in results.
Do not put keys in the JSON config, source code, or archive.

Set `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, and the relevant endpoint variables
listed in `config/models.json`. If the UT gateway uses a different auth protocol
(for example Azure-specific authentication), its supplied contract must be added;
the current adapters support standard API-key OpenAI and Anthropic endpoints.

The `openai` package must include `client.decisions.create` for the Decisions
adapter. Install a current SDK. Record the installed environment for each run:

```bash
python -m pip freeze > environment.lock.txt
```

## Confirm inputs before inference

1. Edit `config/scenarios.json` with the exact assigned goal for each video.
   Set `goal_confirmed` to `true` after checking it. Current goals are provisional
   interpretations of the existing references; the runner deliberately rejects them.
2. Edit `config/models.json` with the exact provided model/deployment IDs.
   SmolVLM and Qwen run through the provided cloud OpenAI-compatible endpoint.
   They are not installed or run locally by this package.
3. For OpenRouter, select a fixed, currently available free model that accepts
   images. Record its exact ID and provider. Avoid an automatic router for a
   named-model comparison; changing its backend would confound the result.
4. Independently review the labels before collecting new outputs. Preserve the
   original labels, save reviewed labels under a new path, and record reviewer/date.
   Conditional alternatives should remain conditional; depth/traffic cannot be
   established from these forward images alone.

## Run the comparison

Each run writes to a new directory and refuses to overwrite an existing run.
The same 41 observations are used for all models. Do not put labels or scene
descriptions into a model prompt. The runner reads only the prepared frame
manifest and goal config; labels are used by preprocessing/evaluation.

```bash
python bench.py run --model decisions --history 1 --out runs/decisions-frame
python bench.py run --model openai --history 1 --out runs/openai-frame
python bench.py run --model claude --history 1 --out runs/claude-frame
python bench.py run --model smolvlm --history 1 --out runs/smolvlm-frame
python bench.py run --model qwen --history 1 --out runs/qwen-frame
python bench.py run --model openrouter --history 1 --out runs/openrouter-frame
```

Repeat with `--history 4` and a new output directory to compare current-frame
inputs against up to four past/current sampled frames. Early frames naturally
have shorter histories. Each request is stateless and contains no future frames
or previous model actions. A recorded video keeps following its recorded path;
the predicted actions do not change subsequent observations.

```bash
python bench.py eval --traces runs/decisions-frame/trace.jsonl runs/openai-frame/trace.jsonl runs/claude-frame/trace.jsonl --out reports/cloud-frame
```

Outputs: `run.json` records configuration, exact goals, SDK versions and hashes;
`trace.jsonl` records actions, status, latency, usage, and input frame IDs;
`raw/` retains returned model objects, including invalid generated text.
Transport/API failures record exception type without echoing keys or endpoints.
Invalid outputs stay invalid in the score; their separately recorded inspection
fallback is never substituted for a model prediction. Failed calls can incur
charges not reflected in returned usage. Aggregate cost is not invented.

`report.html` contains comparison bars and a frame audit; `summary.csv` is suitable
for plotting; `metrics.json` includes macro scenario agreement and raw audit rows.
Latency is client wall time for the request, SDK retries and serialization;
it excludes image preprocessing and is not controller latency. API usage is
recorded as returned; tokens across different providers need not be comparable.

## Uni-NaVid

`uninavid_server.py` is an optional wrapper for a supplied cloud GPU deployment.
It imports `UniNaVid_Agent` from the upstream checkout, loads the provided
checkpoint, resets its cache for each bounded context, supplies the context
images, and requests its native action sequence. Only the first predicted
action is scored. The remaining proposed actions are retained, not executed.

Inside the upstream Uni-NaVid environment on the cloud host, with the upstream
checkout in `PYTHONPATH`:

```bash
export PYTHONPATH=/path/to/Uni-NaVid
python /path/to/vla-bench/uninavid_server.py --checkpoint /path/to/provided/checkpoint
```

Set `UNINAVID_API_KEY` on both ends. Put the authenticated cloud HTTPS gateway
URL ending in `/act` in `UNINAVID_ENDPOINT`, and fill the checkpoint ID in config.
The wrapper defaults to localhost for use behind that gateway or a tunnel.
It defines a project-specific contract, not an upstream hosted API. If the lab
supplies another endpoint format, adapt the `uninavid` branch in `model_call`.

```bash
python bench.py run --model uninavid --history 4 --out runs/uninavid-history
python bench.py eval --coarse --traces runs/uninavid-history/trace.jsonl runs/claude-history/trace.jsonl --out reports/coarse-history
```

Compare Uni-NaVid and VLMs using the shared four-class vocabulary: forward,
left, right, stop. A native `stop` carries no check/yield/inspection reason and
must not receive invented fine-grained semantics. A native turn is not assumed
equivalent to a small course correction in physical angle; coarse scoring only
compares direction. Native inference uses the upstream prompt/decoding, so this
comparison does not isolate architecture from prompting or decoding settings.
The runner records the checkpoint requested; verify actual deployment identity
with the lab. GPU memory needs and dependency setup belong to that deployment.

## Rebuild or expand the dataset

Prepared images and manifests are already included. To reproduce preprocessing, first download the source clips linked in the README and place them at `data/videos/test1.mp4`, `data/videos/test2.mp4`, and `data/videos/test2_trim2.mp4`, respectively. Raw clips are not duplicated in Git. Then:

```bash
python bench.py import-sheet --out data/reimported
python bench.py prepare --labels data/reimported/labels.jsonl --out data/prepared-rebuilt
```

Images are resized proportionally to a maximum edge of 768 pixels and JPEG
quality 90. Each observation uses its existing **source frame index**, rather
than blindly seeking to integer seconds. This matters because source frame
rates differ slightly. Source video hashes, decoded timestamps, original label
timestamps and image hashes are retained for reproducibility.

To expand labels, add rows to a copy of `labels.jsonl` with unique `frame_id`,
scenario, sample time, source PTS, source frame index, preferred action,
acceptable actions, scene, conditions, reviewer/provenance, and confidence.
Use the existing seven reference action types (plus `GOAL_REACHED` only when
the confirmed goal supports completion). Review labels using only evidence
available at that time; freeze them before viewing model outputs. Prepare a
new frame manifest from those labels and pass it with `--frames`.

Keep correlated or overlapping recordings in the same development/test group.
With just three short clips, use this as a pilot and report per-scenario
results. Do not claim statistical generalization from 41 adjacent frames.

## Sources

- [Input video folder](https://drive.google.com/drive/folders/1KwpyrLk3-NrVViS89IL59iOZwOw6I3T_)
- [Existing VLA labels and historical trace](https://docs.google.com/spreadsheets/d/1Oi4QH0fcv85SBUtbgaYp_ro_VlNWH3JvPMVmWU2gGRo/edit)
- [OpenAI Decisions guide](https://developers.openai.com/api/docs/guides/decisions)
- [Anthropic Messages reference](https://platform.claude.com/docs/en/api/messages)
- [OpenRouter API reference](https://openrouter.ai/docs/api_reference/overview)
- [Free-model collection](https://openrouter.ai/collections/free-models)
- [Uni-NaVid source](https://github.com/jzhzhang/Uni-NaVid/blob/main/offline_eval_uninavid.py)
