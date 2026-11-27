
> [!IMPORTANT]
> This document was written entirely by AI. It has not been human-edited for readability.

# Cloud review segmentation and verbatim-copy failure audit

Date: 2026-10-26. This experiment uses the explicitly requested `opencode-go/deepseek-v4.1-flash` model through the installed `opencode run` CLI. It complements the [local zero/one/four-shot comparison](21_few-shot-review-segmentation.md) on the same 30 original reviews across 12 games. No embeddings or database records are changed.

The experiment is complete. [Open the cloud comparison and flagged copies](../../experiments/2026/segmentation-models/outputs/cloud-deepseek-v41/real-reviews-30/report/index.html). All 180 submissions are retained, including failures. Source-preserving ID selection is more reliable than asking the model to copy source text exactly in this run.

## Results

| Condition | Exact copies accepted | Modified copies | Non-whitespace changes | ID requests accepted |
| --- | ---: | ---: | ---: | ---: |
| Zero-shot | 23/30 | 7/30 (23.3%) | 0 | 29/30 |
| One-shot | 25/30 | 5/30 (16.7%) | 0 | 30/30 |
| Four-shot | 24/30 | 6/30 (20.0%) | 0 | 30/30 |
| Total | 72/90 | 18/90 (20.0%) | 0 | 89/90 |

Every rejected copy differed only in whitespace distribution. The 18 rejected attempts affect 11 distinct reviews across the three conditions. Examples include replacing a space with a newline before an inserted marker, adding paragraph spacing, dropping trailing newlines, and normalizing CRLF line endings to LF. No separate marker-rule failures occurred. These observations do not guarantee that future outputs will avoid non-whitespace edits, and whitespace classification is not a semantic-equivalence judgment. Each failed answer remains unmodified and linked to its source and first mismatch.

The single ID failure was the long No Place Like Home review at zero-shot, which exceeded the fixed 180-second request timeout. The same request completed with one and four examples. Every completed ID answer passed strict JSON and candidate-ID validation. Accepted ID sections are always sliced from the original source, so review copying cannot alter them.

Section totals below include **accepted answers only**, with the accepted-review denominator shown separately above:

| Method | Zero-shot sections / whole reviews | One-shot sections / whole reviews | Four-shot sections / whole reviews |
| --- | ---: | ---: | ---: |
| Prompt-only copy | 127 / 3 | 140 / 6 | 128 / 9 |
| Boundary IDs | 150 / 6 | 156 / 7 | 155 / 11 |

Examples have a smaller overall effect on cloud ID totals than on the local 27B ID arm. That does not establish equivalent partitions or semantic accuracy; the viewer retains the full sections. Cloud copying is often readable and can be exact, but needs the automated rejection gate. For any later pipeline, returning source boundary IDs avoids the observed whitespace-fidelity problem by construction.

Representative cases: cloud IDs give Dyson Sphere Program 10/9/9 sections across zero/one/four shots, and Loddlenaut's mixed assessment 11/11/11. The long Loddlenaut markup review receives 15/9/14 ID sections, compared with local 27B's 1/1/8; this is a useful qualitative comparison, not a scored accuracy result. The GTA migration complaint receives six cloud ID sections in every condition. Cloud generation retains default reasoning, whereas the local runs disable it, so these differences cannot be attributed to model size alone.

The CLI reports approximately **$0.34** across the 179 requests with cost metadata. The timed-out request has no final cost record, so this is an observed subtotal rather than a complete billing total. [Independent verification](../../experiments/2026/segmentation-models/outputs/cloud-deepseek-v41/real-reviews-30/report/verification.json) passed for all request artifacts, intended/actual prompts, model identities, accepted partitions, rejected-copy flags, source links and report rendering. Initial-fragment/hashchange actions were exercised for all 30 review cards with a mocked DOM; no browser visual inspection is claimed.

## Methods and conditions

The cloud run requests both methods at **zero, one and four shots**: 30 reviews × two methods × three conditions = **180 CLI submissions**, including 90 copy attempts. Each request gets a fresh session. At most two requests run concurrently. The experiment runner does not retry or repair outputs, and model tool actions are denied. Internal CLI/provider transport-retry behavior is not controlled by this runner.

* **Prompt-only copy:** Ask for the entire original review verbatim, inserting only `§` section markers. Unlike local constrained copying, the model is free to generate other text. An automated character replay checks the answer against the exact original source, allowing only inserted markers. Whitespace is not stripped, normalized or repaired. Changed wording, removed/added source whitespace, truncation, explanations and code fences are rejected. A failed answer remains available in full.
* **Boundary IDs:** Supply the complete review with the same `punctuation-lines` candidate map, then ask for IDs only. Strict JSON validation rejects extra prose, duplicate keys, unknown or repeated IDs and nonascending lists. Accepted sections are reconstructed directly from original source offsets. This guarantees source preservation after validation, independently of whether the selected boundaries are useful.

One-shot and four-shot use the [same frozen synthetic examples](../../experiments/2026/segmentation-models/examples/llm-sections-v1.json) as the local runs. The CLI accepts one user prompt rather than the local runner's message array, so demonstrations are serialized as labelled example user/assistant pairs followed by the actual request. Zero-shot contains only the original method request. Example text, expected section boundaries, system instruction and actual review text are retained unchanged. Count, content and order effects are not separately isolated.

## Exactness and failure accounting

Copy validation has two independent layers:

1. **Source preservation:** Every original character, including Unicode and whitespace, must occur in order exactly once. Only newly inserted `§` characters may differ. Literal source markers are consumed as source characters. The first mismatch is recorded with source/output offsets and excerpts. A diagnostic class separates whitespace-only changes from other content changes; that classification never turns a rejection into an accepted output. The class describes the changed characters, not semantic equivalence.
2. **Marker rules:** Separators cannot lead, trail, repeat, produce whitespace-only sections or split normal alphanumeric words. Source-preserving answers can still fail these placement checks; those failures are counted separately from rewritten source.

The report retains all attempted reviews in the denominator. It distinguishes changed source, marker-rule errors and other request/format failures. Modification rates use the number of completed copy answers actually checked; request failures without such an answer remain separately visible. Section and whole-review statistics include **accepted outputs only**, so they must not be compared to local counts without checking accepted-review coverage.

The unchanged copy template also places formatting newlines around the review inside XML-like delimiters. Exact trailing-whitespace failures can therefore reflect both model behavior and ambiguity about where source whitespace ends and wrapper formatting begins. This run deliberately retains the existing template. Its strict modification rate should not be interpreted as a paraphrasing rate; a future length-delimited or explicitly escaped input control could separate that ambiguity from content rewriting.

## CLI isolation and provenance

The installed CLI is OpenCode 2.1.4. A custom text-only primary agent uses the original sectioning system instruction, requests temperature 0, denies every tool, and disables sharing/autoupdate for these requests. [OpenCode's configuration documentation](https://opencode.ai/docs/config/) describes runtime overrides, and its [agent documentation](https://opencode.ai/docs/agents/) describes prompt, temperature and permission settings. Every exported transcript is checked for the selected provider/model, normal completion, exact user input, no attached files and no tool calls.

Three synthetic setup pilots preceded the real experiment. The first exposed that `opencode run` automatically appends inherited piped stdin; it received launcher text along with the synthetic prompt. A second showed positional-argument quote escaping. The final pilot verified **stdin-only input containing exactly the intended prompt**, with an isolated temporary working directory and a consistent `PWD`. No real review was sent until this was checked. The earlier pilots remain separate and are excluded from the 180-request experiment. Real requests supply only the deliberately constructed prompt through stdin; the session-export subprocess has stdin closed.

Every real request saves the exact prompt, JSON event stream, exported session, raw answer, validation result, duration and available token/cost metadata. The actual exported user message must match the saved intended prompt exactly. The selected model ID is recorded per response; cloud weights and backend settings cannot be pinned or inspected like the local checkpoints. The provider's default reasoning mode is retained and its exported reasoning-token usage is recorded. Local runs disable thinking, so this is a practical cloud/model/protocol comparison, not an isolated model-size or throughput benchmark. Reported costs are CLI metadata rather than a billing guarantee.

## Reproduction

Run from `06_review-segmentation`, with the existing authenticated OpenCode configuration and local experiment environment. Output directories must be new:

```sh
.venv-llm/bin/python run_cloud_sections.py --output outputs/my-cloud-run
.venv-llm/bin/python report_cloud_sections.py --input outputs/my-cloud-run/results.json --output outputs/my-cloud-run/report
.venv-llm/bin/python verify_cloud_sections.py --report outputs/my-cloud-run/report
.venv-bert-edu/bin/python -W error -m unittest discover -s tests
```

This sends the reviews to the configured cloud provider through OpenCode. `run_cloud_sections.py` retains failures instead of retrying them. The report shows raw rejected copies and first mismatches, flags each affected review, and links to the local zero/one/four-shot outputs. `verify_cloud_sections.py` replays all accepted source partitions and copy-failure flags, checks saved sessions and artifact identities, and verifies static report navigation. It does not make additional model calls. The segmentation/report suite currently has **46 passing tests**, including strict whitespace/Unicode checks, marker errors, unknown/duplicate IDs, tool-call rejection and failure-rate denominators.
