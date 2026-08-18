# StylePack V1

StylePack compiles a corpus of creative-writing samples into a reproducible prompt-conditioning packet for a local OpenAI-compatible/vLLM model. It preserves the original excerpts, measures deterministic prose mechanics, optionally performs schema-constrained local-LLM analysis, optionally generates embeddings, aggregates corpus-level style traits with provenance, retrieves task-relevant exemplars, and renders a final prompt packet.

## Design invariants

1. **Original prose remains authoritative.** LLM analysis annotates excerpts; it never replaces them.
2. **Measured and inferred evidence stay separate.** Deterministic mechanics and model-derived traits are recorded independently.
3. **Corpus claims retain provenance.** Each inferred claim records supporting chunk IDs.
4. **Negative style rules require stronger evidence.** A single excerpt cannot create a corpus-level `avoid` rule.
5. **Semantic similarity is only one retrieval feature.** Scene type, dialogue density, pacing, POV, tone, and diversity also affect ranking.
6. **Optional inference fails soft by default.** LLM/embedding errors are written to `analysis.errors.jsonl`; deterministic compilation remains usable unless configured otherwise.
7. **Prompt compilation and generation are separate.** You can inspect the exact conditioning packet before sending it to a model.

## V1 data flow

```text
source files
    |
    +--> normalize --> narrative-aware chunking --> deterministic mechanics
    |                                             |
    |                                             +--> exemplars.jsonl
    |
    +--> optional vLLM JSON-schema analysis ------+
    |
    +--> optional vLLM embeddings ----------------+--> embeddings.jsonl
                                                  |
                                                  v
                                         style-profile.json
                                                  |
scene.yaml + continuity.md -----------------------+
                                                  |
                                            rank exemplars
                                                  |
                                                  v
                                             prompt.md
```

## Requirements

- Python 3.11+
- A local vLLM/OpenAI-compatible chat endpoint for qualitative analysis (optional)
- A local OpenAI-compatible embeddings endpoint for semantic retrieval (optional)

The supplied default assumes the chat server is available at `http://127.0.0.1:8002/v1` and uses the served alias `chat-fast` for inexpensive non-thinking analysis. Embeddings are disabled until a served embedding model name is configured.

## Install

```bash
cd stylepack-v1
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

For development:

```bash
pip install -e '.[dev]'
pytest
ruff check .
```

## Quick start

Copy the example configuration:

```bash
cp examples/stylepack.yaml ./stylepack.yaml
```

Compile one or more files/directories:

```bash
stylepack compile ./writing-samples \
  --name my-style \
  --config stylepack.yaml \
  --output-dir ./profiles/my-style
```

Inspect the derived profile:

```bash
stylepack report ./profiles/my-style
```

Create a scene specification (see `examples/scene.yaml`) and render a standard packet:

```bash
stylepack prompt ./profiles/my-style \
  examples/scene.yaml \
  --continuity examples/continuity.md \
  --depth standard \
  --selection-output selected.json \
  --output prompt.md
```

You can then inspect `prompt.md` and send it through your preferred client or harness.

### Using the TUI

Stylepack also comes with a rich terminal user interface (TUI) for compiling profiles and generating scenes visually:

```bash
stylepack tui
```

The TUI features:
- **Tab 1 (Compile):** Visual control over chunk sampling, LLM analysis, and granular API generation knobs (`temp`, `top-p`, `reasoning_effort`, etc.).
- **Tab 2 (Prompt Gen):** Dynamically parses your compiled `style-profile.json` to auto-populate the most dominant POV and provide a selectable list of the top 10 dominant narrative tones.
- **Tab 3 (Scene Gen):** Safely pads the API token limits (e.g., `+12000` tokens) to accommodate hidden reasoning overhead, while using prompt engineering to hit your exact `Target Content Tokens` length.

## Configuration

Generate baseline configuration with:

```bash
stylepack init stylepack.yaml
```

Environment variables can override endpoint/model secrets and names without editing a persisted config:

```text
STYLEPACK_ANALYSIS_BASE_URL
STYLEPACK_ANALYSIS_API_KEY
STYLEPACK_ANALYSIS_MODEL
STYLEPACK_EMBEDDING_BASE_URL
STYLEPACK_EMBEDDING_API_KEY
STYLEPACK_EMBEDDING_MODEL
STYLEPACK_TOKENIZER_BASE_URL
STYLEPACK_TOKENIZER_API_KEY
STYLEPACK_TOKENIZER_MODEL
```

### Analysis

Analysis uses `POST /v1/chat/completions` with an OpenAI `response_format` JSON schema generated from the Pydantic `ChunkAnalysis` model. For Qwen-family models, V1 passes:

```json
{
  "chat_template_kwargs": {
    "enable_thinking": false,
    "preserve_thinking": false
  }
}
```

This stage is deliberately classification/extraction-oriented rather than creative generation.

### Embeddings

Set:

```yaml
embeddings:
  enabled: true
  base_url: http://127.0.0.1:8005/v1
  model: YOUR_SERVED_EMBEDDING_MODEL
```

At compile time, each exemplar receives an embedding stored separately in `embeddings.jsonl`. At prompt time, the scene specification is embedded and cosine similarity contributes 25% of the default score.

If the embedding endpoint is unavailable, prompt construction degrades to lexical similarity while retaining all metadata scoring.

### Token counting

The default `estimate` mode uses a conservative `1.35 tokens/word` approximation and records that method on every exemplar.

To use vLLM's tokenizer endpoint:

```yaml
tokenizer:
  mode: vllm
  base_url: http://127.0.0.1:8002
  model: chat
```

If `/tokenize` fails, V1 records and uses the estimate instead of failing compilation.

## Chunking

V1 prefers narrative/structural units:

- explicit scene separators (`***`, `---`, `___`);
- Markdown headings;
- paragraph groups near the configured target size.

It does not blindly split at a fixed token boundary. Small trailing chunks are merged into the preceding chunk when practical.

## Deterministic mechanics

Each exemplar records:

- word and character counts;
- sentence count and word-length mean/median/p25/p75/p90;
- paragraph count and length distribution;
- dialogue word and paragraph ratios;
- type/token ratio;
- semicolon, colon, em-dash, ellipsis, question-mark, and exclamation-mark rates;
- heuristic `-ly` adverb frequency;
- heuristic adjective-like suffix frequency.

The suffix measures are intentionally labeled heuristics; they are not POS-tagging claims.

## LLM-derived analysis

Each analyzed chunk receives structured fields for:

- POV and narrative distance;
- scene types and tones;
- pacing and interiority;
- characterization and exposition;
- humor;
- opening/closing patterns;
- dialogue mechanics;
- description mechanics;
- distinctive features;
- cautiously inferred avoidances;
- confidence and uncertainty notes.

Corpus aggregation counts normalized trait values and attaches supporting chunk IDs to derived claims.

## Retrieval

Default score weights:

```text
semantic similarity     0.25
scene-type match        0.20
dialogue-density match  0.15
pacing match            0.15
POV match               0.10
tone match              0.10
diversity bonus         0.05
```

Weights are normalized at runtime. The diversity term favors new source files and scene types during iterative selection, reducing near-duplicate exemplars.

Use:

```bash
stylepack select ./profiles/my-style examples/scene.yaml --count 5
```

for a JSON explanation of selected exemplars and component scores. Both `stylepack select` and `stylepack prompt` use stored/query embeddings when enabled, with lexical fallback on embedding failure.

## Prompt depths

The supplied defaults are:

| Depth | Style contract | Exemplars | Continuity | Scene | Exemplar count |
|---|---:|---:|---:|---:|---:|
| compact | 800 | 2,000 | 1,000 | 500 | 3 |
| standard | 1,500 | 6,000 | 2,000 | 1,000 | 5 |
| deep | 2,500 | 15,000 | 5,000 | 1,500 | 8 |

These are budgets, not a requirement to fill the entire budget.

## Compiled profile layout

```text
profiles/my-style/
├── manifest.json
├── config.resolved.yaml
├── mechanics.json
├── style-profile.json
├── exemplars.jsonl
├── embeddings.jsonl          # only when embedding generation succeeds
└── analysis.errors.jsonl     # only when an optional stage reports an error
```

`manifest.json` includes source SHA-256 values, the resolved configuration hash, model names, and output inventory. Each exemplar also carries source/text hashes and normalized-source character offsets.

## Prompt precedence

The generated packet explicitly establishes:

1. scene/continuity constraints;
2. corpus-level style contract;
3. repeated exemplar characteristics;
4. one-off exemplar details.

It also tells the generation model to generalize technique without quoting, closely paraphrasing, or continuing the supplied source passages.

## Current vLLM API assumptions

V1 targets current vLLM interfaces documented at:

- `https://docs.vllm.ai/en/latest/features/structured_outputs/`
- `https://docs.vllm.ai/en/latest/models/pooling_models/embed/`
- `https://docs.vllm.ai/en/latest/serving/online_serving/openai_compatible_server/`
- `https://docs.vllm.ai/en/latest/features/reasoning_outputs/`

The implementation uses ordinary HTTP through `httpx`, which keeps vLLM-specific request fields explicit and avoids depending on a specific OpenAI Python SDK release.

## V1 limitations

- Narrative chunking is heuristic; it does not attempt full literary scene-boundary classification.
- Sentence splitting is intentionally lightweight and can mis-handle unusual abbreviations.
- The lexical/style metrics are descriptive heuristics, not linguistic annotations.
- Qualitative trait aggregation depends on the local model emitting reasonably normalized labels.
- V1 stores vectors in JSONL rather than Qdrant. This keeps the first implementation auditable and portable; a future index backend can replace storage without changing the exemplar/profile contracts.
- V1 does not send the rendered prompt to the generation model. This is intentional so exact input can be audited first.

## Stylepack V2 (Upcoming Roadmap)

V2 will introduce **Continual Scene Generation Mode**, transforming the TUI into a continuous narrative generation engine. Planned features include:
- **Intelligent Beat-Based Context:** A secondary LLM pipeline that compresses prior generative prose into a structured Beat Hierarchy (Plot Advancements, Character Deltas, Unresolved Tension) to inject into the subsequent scene's constraints.
- **Dual-Corpus RAG Architecture:** While the Primary Stylepack Corpus remains static, generated scenes will be progressively compiled into a persistent, evolving **Secondary Story-Specific Corpus**.
- **Anti-Contagion Modulation:** A mathematically aggressive deduplication filter applied during Secondary Corpus digestion to block repetitive phrasing loops, ensuring the LLM does not train on its own hallucinatory echoes.
- **Editable Continuity Track:** A dedicated UI workspace to manually curate the LLM-extracted Beat Hierarchy before the next scene locks in.
