#!/usr/bin/env python3
"""
measure_quality.py - Fiction-tokenization quality of a pruned vocab vs the
original: encode the same corpus sample with both tokenizers and report the
token-count ratio (100.0% = identical efficiency).

Usage:
    python3 measure_quality.py <old_dir> <new_dir> <corpus.json>
       [<corpus.json> ...] [--sample-chars N]
"""

import argparse
import sys
import time

from tokenizers import Tokenizer

from count_token_freq import iter_texts

SAMPLE_CHARS = 200_000_000  # ~50M tokens per side, ~2 min per model pair


def total_tokens(tok_path, texts):
    tok = Tokenizer.from_file(tok_path)
    batch, n, chars = [], 0, 0
    for text in texts:
        batch.append(text)
        chars += len(text)
        if chars >= (1 << 23):  # 8 MiB batches
            for e in tok.encode_batch(batch, add_special_tokens=False):
                n += len(e.ids)
            batch, chars = [], 0
    if batch:
        for e in tok.encode_batch(batch, add_special_tokens=False):
            n += len(e.ids)
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("old_dir")
    ap.add_argument("new_dir")
    ap.add_argument("corpus", nargs="+")
    ap.add_argument("--sample-chars", type=int, default=SAMPLE_CHARS)
    args = ap.parse_args()

    texts = []
    total = 0
    for path in args.corpus:
        for t in iter_texts(path):
            texts.append(t)
            total += len(t)
            if total >= args.sample_chars:
                break
        if total >= args.sample_chars:
            break
    print(
        f"sample: {len(texts)} paragraphs, {total / 1e6:.1f}M chars "
        f"({args.old_dir} vs {args.new_dir})"
    )
    t0 = time.time()
    old_n = total_tokens(f"{args.old_dir}/tokenizer.json", texts)
    new_n = total_tokens(f"{args.new_dir}/tokenizer.json", texts)
    print(
        f"  old {old_n:,} tokens, new {new_n:,} tokens "
        f"({new_n / old_n * 100:.3f}%) in {time.time() - t0:.0f}s"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
