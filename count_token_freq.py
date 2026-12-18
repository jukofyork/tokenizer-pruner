#!/usr/bin/env python3
"""
count_token_freq.py - Count BPE token frequencies over a JSON corpus.

Reads one or more corpus files, each a JSON array of objects with a "text"
field (any other fields are ignored), tokenizes every text with a model's
original tokenizer.json (no special tokens, no BOS/EOS), and writes a JSON
array of per-token-id counts (index == token id) that prune_bpe_vocab.py can
consume via --freq-counts.

The JSON arrays are streamed object-by-object (json.JSONDecoder.raw_decode)
so memory stays bounded regardless of file size; tokenization runs through
tokenizers' parallel encode_batch.

Usage:
    python count_token_freq.py <model_dir> <output.json> <corpus.json> [...]

The output file has exactly max(vocab id, added id) + 1 entries so it can be
indexed directly by token id.
"""

import argparse
import json
import sys
import time

import numpy as np
from tokenizers import Tokenizer

# decode this many corpus bytes at a time from the file
CHUNK = 1 << 22  # 4 MiB
# accumulate texts until the batch holds roughly this many characters, then
# hand it to encode_batch (keeps per-batch memory and rust work balanced)
BATCH_CHARS = 8 << 20  # 8 MiB of text


def iter_texts(path):
    """Yield the "text" field of every object in a top-level JSON array."""
    dec = json.JSONDecoder()
    with open(path, "r", encoding="utf-8") as f:
        buf = ""
        pos = 0  # index of the next unparsed character inside buf
        started = False
        while True:
            # skip whitespace and structural characters between objects
            while True:
                while pos < len(buf) and buf[pos] in " \t\r\n":
                    pos += 1
                if pos >= len(buf) or buf[pos] in "[],":
                    if pos < len(buf):
                        if buf[pos] == "[" and not started:
                            started = True
                        elif buf[pos] == "]":
                            return  # end of the array
                        pos += 1
                    else:
                        break
                else:
                    break
            if pos >= len(buf) or buf[pos] != "{":
                # need more data (or a syntax error we can't skip past)
                chunk = f.read(CHUNK)
                if not chunk:
                    if pos >= len(buf) or buf[pos:].strip() == "":
                        return
                    sys.exit(
                        f"==> ERROR: {path}: unexpected content at offset "
                        f"~{f.tell() - len(buf) + pos}: {buf[pos : pos + 50]!r}"
                    )
                buf = buf[pos:] + chunk
                pos = 0
                continue
            # parse one object (retry with a bigger buffer if truncated)
            while True:
                try:
                    obj, end = dec.raw_decode(buf, pos)
                    break
                except json.JSONDecodeError:
                    chunk = f.read(CHUNK)
                    if not chunk:
                        raise
                    buf = buf[pos:] + chunk
                    pos = 0
            if not isinstance(obj, dict) or "text" not in obj:
                sys.exit(f"==> ERROR: {path}: object is not a dict with a 'text' field")
            yield obj["text"]
            pos = end


def flush_counts(tok, batch, counts):
    """Encode a batch of texts and add their token counts into `counts`."""
    enc = tok.encode_batch(batch, add_special_tokens=False)
    flat = np.concatenate([np.asarray(e.ids, dtype=np.int64) for e in enc if e.ids])
    counts += np.bincount(flat, minlength=len(counts))


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    p.add_argument("model_dir")
    p.add_argument("output_json")
    p.add_argument("corpus", nargs="+", help='JSON array file(s) of {"text": ...}')
    p.add_argument(
        "--max-chars",
        type=int,
        default=0,
        help="stop after this many corpus characters (0 = all; debugging)",
    )
    args = p.parse_args()

    import os

    tok_path = os.path.join(args.model_dir, "tokenizer.json")
    print(f"==> Loading tokenizer from {tok_path}")
    tok = Tokenizer.from_file(tok_path)
    n_entries = max(
        max(tok.get_vocab().values()) + 1,
        len(tok.get_vocab()),
    )
    # get_vocab() merges added tokens; be safe and cover added ids explicitly
    with open(tok_path, "r", encoding="utf-8") as f:
        added = json.load(f).get("added_tokens", [])
    if added:
        n_entries = max(n_entries, max(t["id"] for t in added) + 1)
    print(f"==> Tokenizer has {n_entries} possible token ids")

    counts = np.zeros(n_entries, dtype=np.int64)  # np.bincount's dtype
    t0 = time.time()
    total_chars = 0
    total_texts = 0
    t_parse = 0.0  # time spent pulling texts out of the JSON
    t_encode = 0.0  # time spent in the tokenizer

    for corpus in args.corpus:
        batch = []
        batch_chars = 0
        size = os.path.getsize(corpus)
        print(f"==> {corpus} ({size / 1e9:.2f} GB)")
        done_chars = 0
        texts = iter_texts(corpus)
        while True:
            t_next = time.perf_counter()
            try:
                text = next(texts)
            except StopIteration:
                t_parse += time.perf_counter() - t_next
                break
            if not text:
                continue
            t_parse += time.perf_counter() - t_next
            batch.append(text)
            batch_chars += len(text)
            if batch_chars >= BATCH_CHARS:
                t_enc = time.perf_counter()
                flush_counts(tok, batch, counts)
                t_encode += time.perf_counter() - t_enc
                done_chars += batch_chars
                total_chars += batch_chars
                total_texts += len(batch)
                batch, batch_chars = [], 0
                if done_chars >= (1 << 30):  # progress every ~1 GiB
                    rate = total_chars / max(time.time() - t0, 1e-9) / 1e6
                    print(
                        f"==>   {done_chars / 1e9:.1f} GB in this file "
                        f"({rate:.0f} MB/s overall, {total_texts} texts)",
                        flush=True,
                    )
                    done_chars = 0
                if args.max_chars and total_chars >= args.max_chars:
                    break
        if batch:  # flush the tail
            t_enc = time.perf_counter()
            flush_counts(tok, batch, counts)
            t_encode += time.perf_counter() - t_enc
            total_chars += batch_chars
            total_texts += len(batch)
        if args.max_chars and total_chars >= args.max_chars:
            break

    # ids never seen by encode_batch (added specials etc.) stay 0
    print(
        f"==> Tokenized {total_texts} texts ({total_chars / 1e9:.2f} GB) "
        f"in {time.time() - t0:.0f}s "
        f"(json parse {t_parse:.0f}s, tokenize {t_encode:.0f}s)"
    )
    used = int(np.count_nonzero(counts))
    print(f"==> {used} distinct token ids seen; top 30 by count:")
    inv = {v: k for k, v in tok.get_vocab().items()}
    for i in np.argsort(-counts)[:30]:
        print(f"      {i:>7} {counts[i]:>12}  {inv.get(i, '<added>')!r}")

    out = [int(c) for c in counts]
    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(out, f)
    print(f"==> Wrote {len(out)} counts to {args.output_json}")


if __name__ == "__main__":
    main()
