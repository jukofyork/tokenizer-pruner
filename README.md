NOTE: 110% slop, but uploaded as might be useful...

---

# Qwen-Tokenizer-Pruner

Tools for **pruning the vocabulary of large HuggingFace models that use a BPE
tokenizer** — shrinking the embedding (and untied lm_head) tensors of a
multi-hundred-GB checkpoint to a smaller vocab, so llama.cpp quantizations
can use a compact, English-focused token set. The pruner rewrites only the
shards that contain vocab matrices and copies everything else
byte-for-byte, so a full model load is never needed and the whole run
happens on CPU in minutes.

The repo contains three Python programs:

| Program | Purpose |
|---|---|
| [`count_token_freq.py`](#count_token_freqpy) | Count how often each token id appears in a text corpus (JSON array of paragraphs). Produces the `--freq-counts` input for the pruner. |
| [`prune_bpe_vocab.py`](#prune_bpe_vocabpy) | Select which tokens survive, rewrite the tokenizer + config + safetensors checkpoint, and verify the result. |
| [`measure_quality.py`](#measure_qualitypy) | Encode a corpus sample with the original and the pruned tokenizer and report the token-count ratio (100% = same efficiency). |

The typical workflow is:

```
count_token_freq.py  ──►  token-counts_<model>.json
                                │
corpus frequency  ┌─────────────▼──────────────┐
id order (or)     │  prune_bpe_vocab.py        │──►  <model>-new-vocab/
(fallback)        │  --target-vocab N          │       (complete HF model dir)
                  │  --freq-counts counts.json │
                  └────────────────────────────┘
```

The scripts were developed and tested against two very different BPE
families:

- **Cohere Command-R 04-2024 (35B)** — GPT-2-style *ByteLevel* BPE,
  256,000 tokens, tied embeddings, sharded across 15 shards.
  Pruned to 128,000 tokens.
- **Mistral Large Instruct 2407** — Tekken (SentencePiece-style)
  *byte-fallback* BPE, 32,768 tokens, untied lm_head, 51 shards.
  Pruned to 24,576 tokens.

and against three small single-file models used for regression-testing the
edge cases (see the quality table for what each vocabulary can be pruned
to):

- **Llama-3.2-1B-Instruct** — ByteLevel BPE, 128,256 tokens, tied
  embeddings, 256 special tokens at ids 128000+ whose
  `post_processor.special_tokens` ids also need remapping. Pruned to
  64,128 (padded 64,256).
- **Qwen2.5-0.5B-Instruct** — ByteLevel BPE, 151,665 tokens in a
  151,936-row embedding (271 unused tail rows reused as padding), an
  empty-string added token, tied embeddings. Pruned to 75,968 (padded
  76,032).
- **gemma-2-2b-it** — SentencePiece-style byte-fallback with only 255
  `<0xNN>` tokens (byte 9 is the literal `'\t'` token instead) and
  177k duplicate merge results. Pruned to 128,000.

Both flavors are auto-detected from the vocab itself; no flags are needed to
switch between them.

---

## count_token_freq.py

### What it does

Counts per-token-id frequencies over one or more corpus files, using a
model's **original** (unpruned) `tokenizer.json`. The output is a plain JSON
array of integers indexed by token id — `counts[token_id] = number of
times that token appeared in the corpus`.

```
python count_token_freq.py <model_dir> <output.json> <corpus.json> [<corpus.json> ...]
```

- `<model_dir>` — any HF model directory containing `tokenizer.json`. Only
  the tokenizer is loaded; the weights are never touched.
- `<output.json>` — where the counts array is written.
- `<corpus.json> [...]` — one or more corpus files. Each must be a **JSON
  array of objects with a `"text"` field**; all other fields are ignored.

Options:

- `--max-chars N` — stop after reading N characters of corpus text
  (useful for a quick debugging run; 0 = everything).

Example (the actual run used for Command-R):

```bash
python3 count_token_freq.py \
    command-r-04-2024-35b \
    english_fiction_paragraphs/token-counts_command-r-04-2024-35b.json \
    english_fiction_paragraphs/fiction-books--paragraphs.json \
    english_fiction_paragraphs/gutenberg-fiction-books--paragraphs.json
```

### How it works

1. **Streaming JSON parse.** Corpus files can be many GB (the fiction
   corpus above is ~10 GB total), so the file is never loaded into memory.
   `iter_texts()` reads the file in 4 MiB chunks and feeds each buffer to
   `json.JSONDecoder.raw_decode`, extracting one `{"text": ...}` object at
   a time. Memory stays bounded no matter how large the file is.
2. **Batched tokenization.** Texts are accumulated into batches of ~8 MiB
   of characters and encoded with `tokenizers.Tokenizer.encode_batch`
   (Rust, rayon-parallel, `add_special_tokens=False`). This is the bulk of
   the runtime — roughly 10 min for a 32k vocab over ~5 GB of text, ~20 min
   for a 256k vocab, on a many-core CPU.
3. **Counting.** All ids in a batch are flattened and accumulated with
   `np.bincount` into a single `int64` array of length
   `max(vocab id, added id) + 1`. Token ids that never appear (e.g. special
   tokens) simply stay 0.
4. **Report.** At the end it prints the 30 most frequent tokens with their
   counts (a quick sanity check that the corpus/tokenizer pair makes
   sense), then writes the counts array as JSON.

### Corpus format & caveats

- A corpus file is a top-level JSON array: `[{"text": "..."}, {"text": "..."}]`.
  Anything nested deeper or missing the `"text"` key is a hard error.
- The corpus is used **only to rank word-like tokens** (see the pruner
  section). It does not need to contain every kind of text — a
  single-domain corpus (English fiction paragraphs, in our case) is fine,
  because structural tokens such as punctuation, whitespace, digits, and
  newlines are never ranked by the corpus.
- Counts reflect exactly what `encode(text)` emits — the final merged token
  ids, not the intermediate merge steps the tokenizer performed internally.

---

## prune_bpe_vocab.py

### What it does

Takes a complete HF model directory (safetensors checkpoint +
`tokenizer.json` + configs) and produces a new directory containing the
same model with a pruned vocabulary:

```
python3 prune_bpe_vocab.py <model_dir> <output_dir> [options]
```

| Option | Default | Meaning |
|---|---|---|
| `--target-vocab N` | keep all eligible | Maximum number of tokens in the new vocab. Without it, every charset-eligible token is kept (no trimming). |
| `--freq-counts FILE` | off | Rank word tokens by corpus frequency (`count_token_freq.py` output) instead of original id order. **Requires** `--target-vocab`. |
| `--charset ascii\|latin1\|latin-extended` | `ascii` | Which characters a token may contain to be keep-able. `ascii` = printable ASCII + tab/newline/CR; `latin1` adds the Latin-1 supplement (U+00A0–U+00FF; C1 control characters U+0080–U+009F are excluded). `latin-extended` is subtractive: keep every character whose Unicode `Script_Extensions` intersects {Latin, Greek, Common, Inherited} (accented Latin, Greek for math, punctuation/symbols/emoji, combining marks) minus a few CJK-typography code points Unicode marks Common (fullwidth forms, ideographic space, CJK compat units); every other writing system — Han, Cyrillic, Arabic, Thai, … — is dropped, however obscure. Needs the `regex` package (a transformers dependency) for the Unicode tables. |
| `--exclude IDS\|TOKENS` | off | Tokens to drop from the new vocab, comma/whitespace separated and repeatable; each item is an original token id (integer) or the exact token string as it appears in `tokenizer.json` (e.g. `<MASK_TOKEN>`, `<\|YES_TOKEN\|>`). Added/special, byte and ordinary vocab tokens can all be excluded; the budget they free is reused, so `--target-vocab` still lands on the requested size. See [Dropping specific tokens](#dropping-specific-tokens---exclude). |
| `--pad-multiple N` | 256 | Round the embedding row count up to a multiple of N (llama.cpp-friendly). `1` disables padding. |
| `--dry-run` | off | Print the plan summary and exit; writes nothing, takes ~5 s. |
| `--verify-only` | off | Skip writing entirely; verify an existing output directory against its source. |
| `--overwrite` | off | Allow writing into a non-empty output directory. |

Examples:

```bash
# Plan only — see exactly which tokens would survive (~5 s, writes nothing):
python3 prune_bpe_vocab.py command-r-04-2024-35b /tmp/out --dry-run \
    --target-vocab 128000 \
    --freq-counts english_fiction_paragraphs/token-counts_command-r-04-2024-35b.json
```

The commands used for the two reference models:

```bash
# Cohere Command-R 35B: 256,000 -> 128,000 tokens (~2 min incl. verify)
python3 prune_bpe_vocab.py \
    command-r-04-2024-35b command-r-04-2024-35b-new-vocab \
    --target-vocab 128000 \
    --freq-counts english_fiction_paragraphs/token-counts_command-r-04-2024-35b.json

# Mistral Large 2407: 32,768 -> 24,576 tokens (~9 min incl. verify)
python3 prune_bpe_vocab.py \
    Mistral-Large-Instruct-2407 Mistral-Large-Instruct-2407-new-vocab \
    --target-vocab 24576 \
    --freq-counts english_fiction_paragraphs/token-counts_Mistral-Large-Instruct-2407.json
```

The three small regression models (each prunes in seconds; the same
`--freq-counts` pattern with `token-counts_<model>.json`):

```bash
python3 prune_bpe_vocab.py gemma-2-2b-it gemma-2-2b-it-new-vocab \
    --target-vocab 128000 \
    --freq-counts english_fiction_paragraphs/token-counts_gemma-2-2b-it.json
python3 prune_bpe_vocab.py Llama-3.2-1B-Instruct Llama-3.2-1B-Instruct-new-vocab \
    --target-vocab 64128 \
    --freq-counts english_fiction_paragraphs/token-counts_Llama-3.2-1B-Instruct.json
python3 prune_bpe_vocab.py Qwen2.5-0.5B-Instruct Qwen2.5-0.5B-Instruct-new-vocab \
    --target-vocab 75968 \
    --freq-counts english_fiction_paragraphs/token-counts_Qwen2.5-0.5B-Instruct.json
```

### Supported tokenizers (auto-detected)

Only BPE tokenizers (`tokenizer.json` with `"model": {"type": "BPE"}`) are
supported. Two byte-coverage schemes are detected automatically by looking
for the literal `<0x00>`…`<0xFF>` tokens in the vocab (≥128 of the 256
suffices — gemma ships only 255, with byte 9 covered by a literal `'\t'`
token, which is then treated as that byte's base token):

1. **ByteLevel (GPT-2 style, e.g. Cohere, Llama-3, Qwen2.5).** The 256
   base tokens are single unicode characters mapped through the reversible
   GPT-2 byte↔char table; token text is recovered by decoding those
   characters back to UTF-8 bytes. Tokens that don't decode to valid UTF-8
   are "partial UTF-8" fragments and are dropped.
2. **byte-fallback (SentencePiece/Tekken style, e.g. Mistral v3,
   gemma-2).** The 256 base tokens are the literal strings
   `<0x00>`–`<0xFF>`; the normalizer encodes spaces as `▁` (U+2581); any
   character missing from the vocab round-trips through its UTF-8 bytes
   via the `<0xXX>` tokens, so text coverage is always complete.

In both cases the byte tokens are **always kept** — that's what guarantees
the pruned tokenizer can still encode *any* text (dropped characters fall
back to bytes).

### How token selection works

Every token in the vocab is classified into exactly one bucket:

1. **Added / special tokens** (`added_tokens` in tokenizer.json, e.g.
   `<|END_OF_TURN_TOKEN|>`, BOS/EOS) — *always kept*. Their ids are
   remapped along with everything else; the config's `*_token_id` fields
   are patched to match.
2. **The 256 byte-level base tokens** — *always kept* (see above).
3. **Charset-eligible tokens** — tokens whose decoded text consists
   entirely of characters allowed by `--charset` (default: printable ASCII
   + tab/newline/CR). This is the pool the pruner may keep or drop.
4. **Everything else** — dropped: foreign-script tokens (Cyrillic, CJK,
   …), tokens containing characters outside the charset, and — for
   `ascii`/`latin1` — partial UTF-8 fragments. The byte tokens keep them
   recoverable: any text still encodes, one byte token per UTF-8 byte.
   `latin-extended` instead *keeps* partial fragments (some are merge
   ancestors of kept multi-byte tokens, e.g. the `E2 80` prefix of an
   em dash), and special tokens that exist only in
   `tokenizer_config.json`'s `added_tokens_decoder` (Qwen3.5's
   audio/tts tokens) are merged into the keep set as real embedding rows.

The mandatory set (1 + 2) plus the eligible pool (3) is what
`--target-vocab` slices. There are two ranking modes:

**Id-order mode (default, no `--freq-counts`).** Eligible tokens are kept
in original id order until the budget is full. BPE vocabs are built in
merge order, so low ids ≈ earliest merges ≈ most fundamental pieces — but
this assumes merge results have *higher* ids than their parts, which holds
for GPT-2-style vocabs (Cohere) and **fails** for SentencePiece/Tekken
layouts (Mistral), where single-char atoms sit at the *top* of the id
range: trimming by id would drop the atoms every merge needs. The pruner
therefore verifies after selection that every kept token's merge chain
survives, and hard-errors (suggesting `--freq-counts`) if not. It also
keeps foreign latin-alphabet words (French, German, Spanish, …) that
happen to be pure-ASCII, and it can't distinguish a common English word
from an obscure one.

**Frequency mode (`--freq-counts`).** The eligible pool is split by
*decoded content*:

- **Structural tokens** — no letter (`isalpha()`) in their decoded text:
  punctuation, spaces, digits, newlines, code symbols, and combinations
  like `.\n` or `!!`. These are kept **unconditionally**, outside the
  ranking. Reason: a corpus of isolated paragraphs cannot rank them fairly
  (no newlines, almost no code or markup), so any corpus-derived ranking
  would be meaningless for them. This is a deliberate design decision.
- **Word tokens** — at least one letter. These are ranked by corpus count,
  descending, with original id ascending as the tiebreak (so results are
  fully deterministic for a given counts file).

Frequency mode preserves **merge closure**: in BPE, a merged token is only
reachable if the tokens it was built from are also present
(`select_by_frequency` reconstructs the ancestor chain from the merges
list). A word is only selected once every merge ancestor it needs is kept
too, so the pruned tokenizer's merge table has no dead entries and the
encoder produces exactly the tokenization the selection was designed for.
Implementation: a binary search over "top-N by count" finds the largest
prefix whose full ancestor closure fits the word budget, then a top-up
pass fills any remaining slots with the highest-count tokens that are
already producible from the kept set. Ancestors pulled in this way
("pulled" in the log output) typically have low standalone counts but are
required pieces of common words. One caveat: if a required ancestor is not
itself charset-eligible, the script terminates with an error rather than
silently producing a broken merge table (this has not happened on either
reference tokenizer).

### Dropping specific tokens (`--exclude`)

Probing a model can show some tokens are dead weight: a never-trained
embedding row shared by a group of tokens, or leftover special tokens that
are never predicted and are harmful as prompt prefixes. `--exclude` removes
them:

```bash
python3 prune_bpe_vocab.py command-r-04-2024-35b command-r-04-2024-35b-new-vocab \
    --target-vocab 128000 \
    --freq-counts english_fiction_paragraphs/token-counts_command-r-04-2024-35b.json \
    --exclude '1,2,3,4,255002,255003,255004,255005,255009,255010,255011,255012,255013,255014,255015,255016,255017,255018,255019,255020,255021,255022,255023,255024,255025,255026,255027,255028'
```

- Items are **original** (source-tokenizer) ids or exact token strings, so a
  list can be carried between models by writing it as strings. A purely
  numeric item is read as an id; a note is printed when the same digits are
  also a token string with a different id.
- Whatever the token is — added/special, one of the 256 byte tokens, or an
  ordinary vocab entry — it is dropped from the vocab, `added_tokens`,
  `tokenizer_config.json`'s `added_tokens_decoder` and the embedding rows;
  merges that use it as a part or produce it disappear automatically, and
  ids are renumbered compactly as always.
- The freed budget is **reused**: with `--target-vocab 128000`, dropping 28
  tokens keeps 28 more count-5 word tokens and the new vocab still lands on
  128,000 (no padding rows). Without trimming, or when the target is above
  the eligible count, nothing refills and the embedding is padded as usual.
- The run **fails before writing** if a dropped token is still referenced: a
  `*_token_id` field in `config.json` / `generation_config.json`,
  `special_tokens_map.json`, the chat template, the post-processor, a
  `tokenizer_config.json` token field, or a merge ancestor of a kept token.
  `additional_special_tokens` is rewritten rather than treated as a
  reference. So dropping `<PAD>` / `<BOS_TOKEN>` / `<EOS_TOKEN>` (or
  anything the template names) needs those configs dealt with first.
- Some tokenizer classes hard-code defaults for special-token slots that
  `tokenizer_config.json` leaves unset (Cohere: `cls_token="<CLS>"`,
  `sep_token="<SEP>"`, `mask_token="<MASK_TOKEN>"`). Left alone,
  `transformers` would re-create a dropped token as a brand-new added token
  *past* the vocab — which the built-in verification also catches as
  `len(tokenizer) != kept`. When `--exclude` drops such a token, its
  `tokenizer_config.json` field is pinned to `null` so the slot stays empty.
- Byte tokens are not special-cased: excluding one is allowed, and the
  "any text still encodes" guarantee then holds only for valid UTF-8 (which
  matters for bytes 0xC0, 0xC1 and 0xF5–0xFF, none of which can occur in
  it).

Worked example: on Command-R 04-2024, `<MASK_TOKEN>`, `<|YES_TOKEN|>`,
`<|NO_TOKEN|>`, `<|GOOD_TOKEN|>`, `<|BAD_TOKEN|>`, `<|USER_0..9_TOKEN|>` and
`<|EXTRA_0..9_TOKEN|>` share a single never-trained embedding row, and
`<UNK>`, `<CLS>`, `<SEP>` are untrained leftovers — 28 tokens (400 KB of
embedding) that can go without changing the tokenization of normal text.

### Id renumbering

Kept tokens are renumbered **compactly, in original id order**: the sorted
old ids are assigned new ids `0..K-1`. Because added tokens and byte
tokens sit at the bottom of both reference vocabs, they almost always keep
their exact original ids — e.g. Mistral's `<0xXX>` bytes stay at 771–1026,
and Command-R's specials keep ids 0–7. Special tokens that lived at huge
ids (Cohere's `<|END_OF_TURN_TOKEN|>` = 255,001) land at compact ids near
the top of the new vocab. Merges are filtered (a merge survives only if
both its parts *and* its result survived) but never reordered.

### Embedding padding

The new vocab size K is rounded up to a multiple of `--pad-multiple`
(default 256, matching how Cohere ships a 255,029-token tokenizer inside a
256,000-row embedding). If the *original* model had unused tail rows
(embedding larger than its tokenizer, as Cohere does), those original rows
are reused as padding — otherwise the pad rows are zeros. Padding never
changes token ids; it just keeps the tensor shapes llama.cpp-friendly.

### Checkpoint rewriting

The pruner never loads the whole model:

1. `tokenizer.json` — vocab, merges, and `added_tokens` rewritten to the
   compact id space (compact JSON, no reformatting noise), plus the
   `post_processor.special_tokens` ids (e.g. Llama-3's BOS template
   references `<|begin_of_text|>` by id).
2. `tokenizer_config.json` — `added_tokens_decoder` ids remapped.
3. `config.json` / `generation_config.json` — `vocab_size` set to the
   padded size; every `*_token_id` field remapped through the id mapping.
4. Non-checkpoint files are copied verbatim (`cp --reflink=auto` where the
   filesystem supports it). **Stale sidecars are intentionally skipped**
   rather than copied: `tokenizer.model`, `tokenizer.model.v3`,
   `vocab.json`, `merges.txt`, `spiece.model`, `params.json` (the
   mistral-common reference format carries a stale `vocab_size`),
   `.bin`/`.gguf`/etc. — these
   describe the *old* vocab or other frameworks and would corrupt the new
   model. (llama.cpp's HF converter reads `tokenizer.json`, so this is
   safe.)
   If a stray `.safetensors` file exists that is not part of the
   checkpoint's weight map, it is reported and skipped (not copied) rather
   than blindly carried over.
5. Safetensors shards: shards whose tensors match a vocab dimension
   (`embed_tokens`, `lm_head`, `wte`, `word_embeddings`, `embed_in`,
   `embed_out`) are rewritten — the kept rows (+ pad rows) are
   `index_select`ed out and the shard is re-saved with its original
   metadata. Row-parallel *and* column-parallel orientations are handled
   (the vocab dim can be dim 0 or dim -1). **Every other shard is copied
   byte-for-byte.** Tied embeddings (Cohere) need no lm_head surgery; the
   untied case (Mistral) rewrites both tensors.
6. `model.safetensors.index.json` — `total_size` adjusted by the exact
   byte delta of the rewritten tensors.

Runtime is dominated by reading/writing the one or two shards that contain
vocab tensors: ~2 min for Command-R (15 shards, 1 rewritten), ~9 min for
Mistral Large (51 shards, 2 rewritten, two 32k×12k tensors), including
verification, on a CPU-only machine.

### Verification (runs automatically after every write)

After writing, and standalone via `--verify-only`, the pruner checks:

1. **Tokenizer loads and round-trips** via `transformers.AutoTokenizer`:
   `len(tokenizer)` equals the kept count, every sample text (including
   Russian/Chinese/emoji, exercising byte fallback) encodes within the new
   id range and decodes back exactly, and every added/special token
   resolves to its remapped id.
2. **Old-vs-new tokenization identity**: sample texts whose tokens all
   survived must tokenize to exactly `[mapping[old_id] for old_id]` under
   the new tokenizer.
3. **Bit-identical weights**: for every vocab tensor, every kept row of
   the new tensor is compared (with `torch.equal`) against the
   corresponding original row, plus the reused/zero pad rows. No
   re-training, no dtype games — the model's behavior on kept tokens is
   unchanged by construction.
4. **Non-vocab shards** are size-checked against the original (they were
   copied, not rewritten).

If any check fails, the script exits with an error instead of returning
silently.

### Choosing a target size

A dry-run prints the full plan summary — mandatory/structural/word token
counts, the frequency cutoff, how many merge ancestors get pulled in,
special-token remaps, and sample kept tokens — in about 5 seconds and
without writing anything; always dry-run first. Quality, measured as
tokens-of-English-prose relative to the original tokenizer (lower is
better; 100% = same efficiency; 200M-char fiction sample via
`measure_quality.py`):

| Retention | Cohere Command-R (256k) | Mistral Large (32,768) | Llama-3.2-1B (128,256) | Qwen2.5-0.5B (151,936) | gemma-2-2b (256k) |
|---|---|---|---|---|---|
| ~75% | 100.002% @ 128k (50%) | 100.03% @ 24,576 | 100.000% @ 96,192 | 100.000% @ 94,506 (ceiling) | 100.000% @ 173,937 (ceiling) |
| 50% | — | — | 100.016% @ 64,128 | 100.000% @ 75,968 | 100.076% @ 128,000 |
| 37.5% | — | — | 100.431% @ 48,096 | 100.036% @ 56,976 | 100.437% @ 96,000 |
| 25% | 124.2% @ 8,192 (3%) | 101.3% @ 16,384 (50%) | 102.898% @ 32,064 | 100.863% @ 37,984 | 101.491% @ 64,000 |
| 12.5% | — | 109.9% @ 8,192 (25%) | 115.492% @ 16,032 | 106.874% @ 18,992 | 106.226% @ 32,000 |

(The two Cohere/Mistral reference targets from the original runs are kept
as-is; the ceilings are the keep-every-ascii-eligible points — of Qwen's
151,665 tokens only 94,506 are pure-ASCII (62%), of gemma's 256,000 only
173,937 (68%), of Llama's 128,256 fully 98,228 are (77%) — so targets
above a ceiling simply keep every ascii-eligible token and are marked with
the ceiling size.)

Mistral at 24,576 tokens is effectively lossless on English prose; Cohere
at 128,000 is within 0.002% of the original. Frequency ranking only starts
to matter at aggressive targets (e.g. 8,192), where it trades a little
out-of-domain (code/technical) quality for better common-word coverage
than id-order selection.

---

## measure_quality.py

### What it does

Measures how much harder a pruned vocabulary makes the tokenizer work: it
encodes the same corpus sample with the original and with the pruned
`tokenizer.json` and reports the token-count ratio (100.0% = identical
efficiency, i.e. the pruned tokenizer needs exactly as many tokens as the
original for the same text).

```
python3 measure_quality.py <old_dir> <new_dir> <corpus.json> [<corpus.json> ...]
```

- `<old_dir>` / `<new_dir>` — original and pruned model directories; only
  their `tokenizer.json` is read, the weights are never touched.
- `<corpus.json> [...]` — same corpus format as `count_token_freq.py`
  (the streaming reader is imported from that script).

Options:

- `--sample-chars N` — stop after reading N characters of corpus text
  (default 200,000,000, roughly 50M tokens per side).

Output:

```
sample: 41213 paragraphs, 200.0M chars (command-r-04-2024-35b vs command-r-04-2024-35b-new-vocab)
  old 45,234,567 tokens, new 45,234,999 tokens (100.001%) in 236s
```

The numbers in [Choosing a target size](#choosing-a-target-size) came from
this script, run over the same fiction corpus as the frequency counts.

---

## Repo layout

```
prune_bpe_vocab.py        the pruner (selection + tokenizer/config/shard rewrite + verify)
count_token_freq.py       corpus token-frequency counter (writes --freq-counts input)
measure_quality.py        old-vs-new token-count ratio on a corpus sample
```

Nothing else is shipped: no model weights, no corpus, no counts files. The
model directories and `english_fiction_paragraphs/...` corpus/counts paths
in the examples above are the ones the reference runs used — substitute your
own paths.

Requirements: `torch` (CPU is enough), `safetensors`, `transformers`,
`tokenizers`, `numpy`, plus `regex` for `--charset latin-extended` (it ships
with `transformers`). No GPU, no network, and no full model load at any point.
