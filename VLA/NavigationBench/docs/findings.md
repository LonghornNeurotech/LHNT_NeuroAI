# Findings and experiment status

The preprocessing pipeline ran on all three supplied videos. It extracted 41
observations at the source frame indices recorded in the existing VLA sheet.
The accompanying report reproduces the sheet's historical action-agreement
counts. It is not a new hosted-model benchmark.

| Scenario | Observations | Preferred matches | Acceptable, not preferred | Preferred agreement |
| --- | ---: | ---: | ---: | ---: |
| S1 · crossing | 12 | 10 | 2 | 83.3% |
| S2 · corridor | 15 | 13 | 2 | 86.7% |
| S3 · closed-door corridor | 14 | 10 | 4 | 71.4% |
| All | 41 | 33 | 8 | 80.5% |

All 41 historical actions belong to their reference acceptable sets. This does
not establish that they could be executed safely. The acceptable sets include
alternatives requiring clearance or traffic information that the videos do not
provide. The source sheet explicitly states that the same assistant authored
the references after its model pass, limiting independence and validity.

The additional audit flags one movement at a reference-preferred stopping
opportunity (S3-10). The trace proposes a right correction while the reference
prefers inspection because near-field clearance is uncertain. The label also
permits that correction conditionally. This illustrates why acceptable-set
agreement and preferred-action agreement should both be reported, with the
execution conditions visible. It is not a measured collision or safety violation.

S1's main evidence gap is lateral traffic outside the forward camera view.
S2 tests local course corrections around furniture and whether the whole body
has cleared an obstacle before recentering. S3 adds near-field objects and a
closed-door stopping decision; it has the largest historical preferred-match
gap, but three short scenarios do not support a general difficulty ranking.

## Model comparison status

| Model family | Implemented interface | Live inference status |
| --- | --- | --- |
| OpenAI Decisions | OpenAI SDK typed choice | Pending credentials and confirmed goals |
| OpenAI VLM | OpenAI SDK Responses | Pending credentials, model ID and confirmed goals |
| Claude VLM | Anthropic SDK Messages | Pending credentials, model ID and confirmed goals |
| SmolVLM | Cloud OpenAI-compatible chat | Pending cloud endpoint/deployment |
| Qwen | Cloud OpenAI-compatible chat | Pending cloud endpoint/deployment |
| OpenRouter vision model | OpenAI-compatible chat | Pending key and fixed vision-capable model ID |
| Uni-NaVid | Cloud wrapper using upstream Python agent | Pending checkpoint/GPU/endpoint integration |

No relative accuracy, speed, or cost ranking among these models is yet
supported. SDK adapters and the native wrapper are tested with fixtures;
those checks do not validate live provider behavior or checkpoint compatibility.

## Benchmark protocol

Freeze independently reviewed references and exact goals before collecting
outputs. Run every model on the same observations, first with one frame and
then with a bounded past/current history. Record exact deployment identities,
settings, hashes, response objects, usage and client request time. Repeat runs
where practical to expose variability; do not choose the best repetition.

Report preferred and conditional acceptable agreement, missing/invalid outputs,
macro scenario agreement, per-scenario counts, movement when stopping is
preferred, and latency. Use four-class direction/stop agreement for comparisons
involving Uni-NaVid; retain fine-grained stop semantics for the VLM-only analysis.
An independent reviewer should inspect rationales for visible-evidence support,
goal relevance and unsupported claims. Decisions and native VLA outputs lack
comparable natural-language reasons, so rationale scores should not be used to
rank all model families together.

Recorded observations remain on the demonstrator's trajectory after a model
would have turned or stopped. Consequently this experiment measures offline
next-action agreement, not closed-loop navigation. Task success, path length,
SPL, collisions and physical clearance need an interactive simulator or actual
execution with measured state. Do not derive them from this footage.
