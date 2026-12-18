#!/usr/bin/env python3
"""
prune_bpe_vocab.py - Prune the vocabulary of a HuggingFace model that uses a
BPE tokenizer (tokenizer.json), without loading the full model.  Two BPE
flavors are supported, auto-detected from the vocab itself:

  * GPT-2-style "ByteLevel" (e.g. Cohere): the 256 base tokens are single
    unicode chars mapped through the reversible GPT-2 byte<->char table, and
    token text is recovered by decoding those chars back to UTF-8 bytes.
  * SentencePiece/Tekken-style "byte_fallback" (e.g. Mistral v3): the 256
    base tokens are the literal strings <0x00>..<0xFF>, spaces are encoded
    as U+2581 ("▁") by the normalizer, and token text is the literal string
    (with ▁ read back as a space).  Any character not in the vocab encodes
    as its UTF-8 bytes via the <0xXX> tokens, so coverage is guaranteed.

What it does
------------
1. Reads tokenizer.json and classifies every mergeable token by decoding it:
     * tokens listed in --exclude ........ always dropped, whatever bucket
       they belong to (added/special, byte or ordinary vocab token), given
       as original token ids or exact token strings; the budget they free
       is reused, so --target-vocab still lands on the requested size
     * added / special tokens ............ always kept (remapped to compact ids)
     * the 256 byte-level base tokens .... always kept (any text stays encodable)
     * tokens matching the --charset ..... kept, lowest original id first
       (original id order == BPE merge order == frequency priority), or
       ranked by --freq-counts corpus frequencies (see below)
     * everything else (foreign scripts, ...) dropped.  The ascii/latin1
       charsets also drop partial multi-byte fragments (byte strings that
       are not valid UTF-8); the latin-extended charset keeps them, as
       some are merge ancestors of kept multi-byte tokens (e.g. the UTF-8
       prefix of an em dash).
     * Special tokens that exist only in tokenizer_config.json's
       added_tokens_decoder (e.g. Qwen3.5's audio/tts tokens, with ids
       past tokenizer.json's vocab) are real embedding rows: they are
       merged into the added set, kept, and remapped like the rest.
2. If --target-vocab is given, trims the kept set to at most that many
   tokens; by default every charset-eligible token is kept.  Kept ids are
   renumbered compactly: ids sorted by original id are re-assigned 0..K-1,
   so the mandatory tokens (specials + bytes, which sit at the bottom of
   the vocab) usually keep their ids unchanged.  Special tokens that lived
   at huge ids (e.g. Cohere's <|END_OF_TURN_TOKEN|> = 255001) land at the
   top of the new vocab with sensible low ids.

   With --freq-counts FILE (written by count_token_freq.py), the
   charset-eligible tokens are ranked by corpus frequency instead of id:
   word-like tokens (containing at least one letter) are ranked by count,
   while structural tokens without any letter (punctuation, spaces, digits,
   newlines, code symbols) are kept unconditionally -- a corpus of isolated
   paragraphs cannot rank those fairly.  Merge closure is preserved: a word
   is only kept once every merge ancestor needed to build it is kept too,
   so the resulting BPE stays valid.  This pushes English words up and
   foreign latin-alphabet words (which score ~0 on an English corpus) out.
3. Pads the embedding up to a multiple of --pad-multiple (default 256, like
   Cohere's own 255029-token tokenizer inside a 256000-row embedding), reusing
   the original model's unused tail rows if it has any, else zeros.
4. Rewrites the checkpoint shard-by-shard on CPU: only shards containing vocab
   matrices (embed_tokens / lm_head) are touched, all other safetensors shards
   are copied byte-for-byte (reflink where the filesystem supports it).
   Tied embeddings need no lm_head surgery.
5. Patches config.json / generation_config.json (vocab_size, *_token_id) and
   the tokenizer files (tokenizer.json vocab+merges+added_tokens,
   tokenizer_config.json added_tokens_decoder), then verifies the result by
   reloading the tokenizer and comparing every pruned embedding row against
   the original checkpoint.  No full model load, no GPU required.

Usage
-----
    python prune_bpe_vocab.py <model_dir> <output_dir>
        [--target-vocab N]        # default: keep ALL charset-eligible tokens
        [--freq-counts FILE]      # rank word tokens by corpus frequency
                                 # (count_token_freq.py; needs --target-vocab)
        [--charset ascii|latin1|latin-extended]
                                  # default: ascii (printable ASCII + tab/nl/cr);
                                  # latin-extended keeps Latin/Greek/symbol
                                  # scripts and drops every other writing
                                  # system (Han, Cyrillic, Arabic, ...)
        [--exclude IDS|TOKENS]    # drop specific tokens, by original token id
                                  # or by token string; repeatable
        [--pad-multiple N]        # default: 256 (llama.cpp-friendly), 1 = off
        [--dry-run]               # print the plan, write nothing
        [--verify-only]           # skip writing; verify an existing output dir
        [--overwrite]             # allow writing into a non-empty output dir

Example
-------
    python prune_bpe_vocab.py \\
        command-r-04-2024-35b \\
        command-r-04-2024-35b-new-vocab

Only safetensors checkpoints (single-file or sharded) are supported.
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
import unicodedata
import zlib
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file


# --------------------------------------------------------------------------
# byte-level BPE helpers
# --------------------------------------------------------------------------


def bytes_to_unicode():
    """Reversible byte <-> unicode-char map used by every ByteLevel BPE (GPT-2)."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("\xa1"), ord("\xac") + 1))
        + list(range(ord("\xae"), ord("\xff") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


CHARSETS = {
    # printable ASCII + tab/newline/carriage-return
    "ascii": set(map(chr, range(0x20, 0x7F))) | {"\t", "\n", "\r"},
    # ... plus Latin-1 supplement (accented letters, GBP/EUR signs, degree, ...)
    "latin1": (
        set(map(chr, range(0x20, 0x7F)))
        | {"\t", "\n", "\r"}
        | set(map(chr, range(0xA0, 0x100)))
    ),
}

# "latin-extended": a subtractive charset.  Listing the codepoints a
# multilingual vocab should keep is unmaintainable (a real vocab touches
# 100+ Unicode blocks), so instead we keep a character iff its Unicode
# Script_Extensions property intersects SCRIPT_KEEP: the character is used
# by Latin or Greek writing (accented letters, IPA, polytonic Greek for
# math), or belongs to the script-neutral pools (Common = ASCII-adjacent
# punctuation, math, symbols, emoji, currency; Inherited = combining marks
# shared with Latin, e.g. U+0301 COMBINING ACUTE).  Every other writing
# system - however obscure - drops: Han, Kana, Hangul, Cyrillic, Arabic,
# Hebrew, Thai, Devanagari, ...  Script_Extensions (not Script) is the
# property that matters: U+060C ARABIC COMMA has Script=Common but
# Script_Extensions={Arabic}, so it drops, while U+0301 has
# Script_Extensions={Cyrillic,Greek,Latin} and stays.  Unicode data comes
# from the regex module (a transformers dependency), not hand-maintained
# tables.
#
# A few codepoints Unicode marks Common/Inherited are CJK typography in
# disguise (fullwidth forms, ideographic space, CJK compatibility units,
# the reference mark); SCRIPT_DENY_RANGES/CHARS remove them.  SCRIPT_LABELS
# only names scripts for the plan breakdown printout - the keep/drop
# decision never consults it.
SCRIPT_CHARSET = "latin-extended"
SCRIPT_KEEP = ("Latin", "Greek", "Common", "Inherited")
SCRIPT_DENY_RANGES = (
    (0x3000, 0x303F, "CJK punct"),  # ideographic space, 、。「」etc
    (0x3190, 0x33FF, "CJK compat"),  # kanbun, enclosed CJK letters, ㎡ units
    (0xFF00, 0xFFEF, "Fullwidth"),  # ！Ａｶ - CJK typographic forms
)
SCRIPT_DENY_CHARS = {"\u203b": "CJK punct"}  # ※ reference mark
SCRIPT_LABELS = (
    "Han",
    "Hangul",
    "Hiragana",
    "Katakana",
    "Bopomofo",
    "Cyrillic",
    "Greek",
    "Arabic",
    "Hebrew",
    "Syriac",
    "Thaana",
    "NKo",
    "Devanagari",
    "Bengali",
    "Gurmukhi",
    "Gujarati",
    "Oriya",
    "Tamil",
    "Telugu",
    "Kannada",
    "Malayalam",
    "Sinhala",
    "Thai",
    "Lao",
    "Khmer",
    "Tibetan",
    "Myanmar",
    "Georgian",
    "Armenian",
    "Ethiopic",
    "Cherokee",
    "Mongolian",
    "Yi",
    "Braille",
)


def make_script_keep():
    """Return (keep_char, script_of) for the latin-extended charset.

    keep_char(c) decides for a single character; script_of(c) names the
    script a dropped character belongs to (breakdown printout only).
    """
    try:
        import regex
    except ImportError:
        sys.exit(
            "==> ERROR: --charset latin-extended needs the 'regex' module "
            "for Unicode script data (pip install regex)"
        )
    keep_rx = [regex.compile(r"\A\p{Script_Extensions=%s}\Z" % s) for s in SCRIPT_KEEP]
    label_rx = [
        (n, regex.compile(r"\A\p{Script_Extensions=%s}\Z" % n)) for n in SCRIPT_LABELS
    ]
    cache = {}

    def keep_char(c):
        hit = cache.get(c)
        if hit is None:
            o = ord(c)
            hit = o < 0x80 or (
                not any(lo <= o <= hi for lo, hi, _ in SCRIPT_DENY_RANGES)
                and c not in SCRIPT_DENY_CHARS
                and any(rx.match(c) for rx in keep_rx)
            )
            cache[c] = hit
        return hit

    def script_of(c):
        for lo, hi, name in SCRIPT_DENY_RANGES:
            if lo <= ord(c) <= hi:
                return name
        if c in SCRIPT_DENY_CHARS:
            return SCRIPT_DENY_CHARS[c]
        for name, rx in label_rx:
            if rx.match(c):
                return name
        try:
            word = unicodedata.name(c).split()[0]
        except ValueError:
            return "Unassigned"
        return "Han" if word == "CJK" else word.capitalize()

    return keep_char, script_of


# tensor-name substrings that identify vocab matrices (row- or column-parallel)
VOCAB_TENSOR_HINTS = (
    "embed_tokens",
    "lm_head",
    "wte",
    "word_embeddings",
    "embed_in",
    "embed_out",
)

# files this script always rewrites itself
REWRITTEN_FILES = {
    "tokenizer.json",
    "tokenizer_config.json",
    "config.json",
    "generation_config.json",
    "model.safetensors.index.json",
    "model.safetensors",
}
# stale sidecars that would describe the *old* vocab / other frameworks
SKIP_FILES = {
    "vocab.json",
    "merges.txt",
    "vocab.txt",
    "params.json",  # mistral-common reference format; carries a stale vocab_size
    "tokenizer.model",
    "tokenizer.model.v3",
    "spiece.model",
    "spm.model",
    "pytorch_model.bin.index.json",
}
SKIP_SUFFIXES = (
    ".bin",
    ".pt",
    ".pth",
    ".gguf",
    ".model",
    ".ckpt",
    ".safetensors",
    ".msgpack",
    ".h5",
)


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def dump_json(obj, path, compact=False):
    with open(path, "w", encoding="utf-8") as f:
        if compact:
            json.dump(obj, f, ensure_ascii=False, separators=(",", ":"))
        else:
            json.dump(obj, f, ensure_ascii=False, indent=2)
        f.write("\n")


def copy_file(src, dst):
    """reflink copy if possible (instant on xfs/btrfs), else a real copy."""
    try:
        r = subprocess.run(
            ["cp", "--reflink=auto", "--", str(src), str(dst)], check=False
        )
        if r.returncode == 0:
            return
    except FileNotFoundError:
        pass
    shutil.copy2(src, dst)


# --------------------------------------------------------------------------
# step 1: decide which tokens survive
# --------------------------------------------------------------------------


def merge_parts(m):
    """Parse a merge entry ("a b" string or [a, b] list) into its two parts."""
    if isinstance(m, list):
        if len(m) != 2:
            sys.exit(f"==> ERROR: cannot parse merge entry {m!r}")
        return m[0], m[1]
    parts = m.split(" ")
    if len(parts) != 2:
        sys.exit(f"==> ERROR: cannot parse merge entry {m!r}")
    return parts[0], parts[1]


def parse_exclude_items(specs):
    """Flatten the --exclude values (comma/whitespace separated) into a list."""
    items = []
    for spec in specs:
        for item in re.split(r"[,\s]+", spec.strip()):
            if item:
                items.append(item)
    return items


def resolve_excludes(items, vocab, added_ids):
    """Turn --exclude items into a set of original token ids.

    A purely numeric item is a token id; anything else must be the exact
    token string as it appears in tokenizer.json (a model vocab entry or an
    added_tokens content, e.g. '<MASK_TOKEN>' or '<|YES_TOKEN|>')."""
    by_content = {t["content"]: i for i, t in added_ids.items()}
    known_ids = set(vocab.values()) | set(added_ids)
    excluded = set()
    for item in items:
        if item.isdigit():
            i = int(item)
            if i not in known_ids:
                sys.exit(
                    f"==> ERROR: --exclude id {i} is not a token id of this tokenizer"
                )
            if item in vocab and vocab[item] != i:
                print(
                    f"==> NOTE: --exclude {item!r} read as token id {i}, not as "
                    f"the token {item!r} (id {vocab[item]}); use that id to "
                    f"drop the token itself"
                )
            excluded.add(i)
        elif item in vocab:
            excluded.add(vocab[item])
        elif item in by_content:
            excluded.add(by_content[item])
        else:
            sys.exit(
                f"==> ERROR: --exclude {item!r} is neither a token id nor a "
                f"token string of this tokenizer"
            )
    return excluded


def unproducible_tokens(vocab, merges, kept_strs):
    """Kept vocab entries whose merge chain cannot be built from kept parts.

    Kept tokens stay reachable only if both parts of a merge producing them
    survived, all the way down to the base pieces.  Trimming by id assumes
    merge results have HIGHER ids than their parts (true for GPT-2-style
    vocabs, false for SentencePiece/Tekken layouts where single-char atoms
    sit at the top of the id range); the charset filter and --exclude can
    also drop a merge part.  Returns the offending token strings, by id."""
    parents = {}
    children = {}
    for m in merges:
        a, b = merge_parts(m)
        parents.setdefault(a + b, []).append((a, b))
        children.setdefault(a, set()).add(a + b)
        children.setdefault(b, set()).add(a + b)
    producible = {s for s in kept_strs if s not in parents}
    stack = list(producible)
    while stack:
        for r in children.get(stack.pop(), ()):
            if (
                r not in producible
                and r in kept_strs
                and any(a in producible and b in producible for a, b in parents[r])
            ):
                producible.add(r)
                stack.append(r)
    return sorted(
        (s for s in kept_strs if s in parents and s not in producible),
        key=lambda s: vocab[s],
    )


def find_excluded_refs(obj, excluded_ids, excluded_strs, path=""):
    """Paths in a JSON blob that still reference a token we are dropping.

    Strings are compared for equality anywhere in the structure (config token
    fields, special_tokens_map.json, post_processor token names); integers
    only where they are token ids by construction, i.e. `*_token_id` fields
    and `ids` lists (post_processor templates).  Returns [(path, value)]."""
    refs = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            child = f"{path}.{k}" if path else str(k)
            if k == "ids" and isinstance(v, list):
                refs += [
                    (child, x)
                    for x in v
                    if isinstance(x, int) and x in excluded_ids
                ]
            elif k.endswith("_token_id"):
                vals = v if isinstance(v, list) else [v]
                refs += [
                    (child, x)
                    for x in vals
                    if isinstance(x, int) and x in excluded_ids
                ]
            else:
                refs += find_excluded_refs(v, excluded_ids, excluded_strs, child)
    elif isinstance(obj, list):
        for n, v in enumerate(obj):
            refs += find_excluded_refs(v, excluded_ids, excluded_strs, f"{path}[{n}]")
    elif isinstance(obj, str) and obj in excluded_strs:
        refs.append((path, obj))
    return refs


def select_by_frequency(
    vocab, merges, eligible, base, counts, budget, old2str, excluded=frozenset()
):
    """Pick up to `budget` rankable token ids by corpus frequency, keeping BPE
    valid: a token is only kept if the whole chain of merges that builds it
    (its "ancestors") is kept too, so every kept token stays reachable from
    the base pieces.

    `base` is the set of ids kept unconditionally (mandatory + structural
    tokens); it seeds the closure but does not consume `budget`.  `eligible`
    is the full eligible pool (used to validate ancestors); the ids actually
    ranked are `eligible` minus `base`.  `counts` is a list indexed by
    token id.  `excluded` are the ids --exclude drops: a kept token that
    needs one of them as a merge ancestor is a hard error, since it could
    no longer be produced.  Returns (kept_ids, stats) where kept_ids
    excludes `base`.
    """
    # result string -> (left, right) of the first merge producing it
    parent = {}
    dup_results = 0
    for m in merges:
        a, b = merge_parts(m)
        if a + b in parent:
            dup_results += 1
        else:
            parent[a + b] = (a, b)
    if dup_results:
        print(
            f"==> NOTE: {dup_results} merge results have more than one producing "
            f"merge (using the first for ancestor tracking)"
        )

    eligible_set = set(eligible)
    base_set = set(base)
    # rank by count desc, then original id asc for determinism
    ranked = sorted(
        (i for i in eligible if i not in base_set), key=lambda i: (-counts[i], i)
    )

    def closure(n):
        """base + the top-n ranked ids + every merge ancestor they need."""
        seen = set(base_set)
        seen.update(ranked[:n])
        stack = list(seen)
        while stack:
            i = stack.pop()
            if i not in old2str:  # added/special tokens have no vocab entry
                continue
            p = parent.get(old2str[i])
            if p is None:
                continue
            for part in p:
                pid = vocab.get(part)
                if pid is None:
                    sys.exit(
                        f"==> ERROR: merge part {part!r} is not in the vocab "
                        f"(corrupt merges?)"
                    )
                if pid not in seen:
                    if pid not in eligible_set and pid not in base_set:
                        if pid in excluded:
                            sys.exit(
                                f"==> ERROR: token {old2str[i]!r} needs merge "
                                f"ancestor {part!r} (id {pid}), which --exclude "
                                f"drops; remove it from the exclude list or let "
                                f"the token built from it go too"
                            )
                        sys.exit(
                            f"==> ERROR: merge ancestor {part!r} (id {pid}) is not "
                            f"charset-eligible, so token {old2str[i]!r} cannot be "
                            f"kept without breaking its merge chain"
                        )
                    seen.add(pid)
                    stack.append(pid)
        return seen

    # binary search the largest prefix of `ranked` whose ancestor closure
    # fits the budget (the closure only grows as more tokens are seeded)
    lo, hi = 0, len(ranked)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if len(closure(mid)) - len(base_set) <= budget:
            lo = mid
        else:
            hi = mid - 1
    kept_set = closure(lo)
    direct = lo
    pulled = len(kept_set) - len(base_set) - direct

    # fill any remaining budget with the highest-frequency tokens that are
    # already producible from what is kept (no new ancestors needed)
    topup = 0
    unreachable = set()
    while len(kept_set) - len(base_set) < budget:
        progressed = False
        for i in ranked:
            if i in kept_set:
                continue
            p = parent.get(old2str[i])
            if p is None:
                unreachable.add(i)
                continue
            if vocab[p[0]] in kept_set and vocab[p[1]] in kept_set:
                kept_set.add(i)
                topup += 1
                progressed = True
                if len(kept_set) - len(base_set) >= budget:
                    break
        if not progressed:
            break
    used = len(kept_set) - len(base_set)
    if used < budget:
        print(
            f"==> WARNING: only {used} of {budget} budget slots could be filled "
            f"({len(unreachable)} rankable tokens have no producing merge and "
            f"were skipped)"
        )
    stats = {
        "ranked": direct,
        "pulled": pulled,
        "topup": topup,
        "unreachable": len(unreachable),
        "cutoff_count": counts[ranked[direct - 1]] if direct else None,
    }
    return sorted(kept_set - base_set), stats


def build_plan(tok, charset_name, target, counts=None, exclude=()):
    """Classify every vocab entry and pick the keep-set. Returns a plan dict.

    `target` is the maximum vocab size, or None to keep every charset-eligible
    token (no trimming).  `counts` (optional) is a list of corpus frequencies
    indexed by token id; when given (with a `target`), eligible tokens are
    ranked by frequency instead of original id, subject to merge-closure.
    `exclude` (optional) is an iterable of --exclude items: original token
    ids, or exact token strings, or a mix of both."""
    model = tok["model"]
    if model.get("type") != "BPE":
        sys.exit(
            f"==> ERROR: tokenizer model type is {model.get('type')!r}, "
            f"only BPE tokenizers are supported"
        )

    vocab = model["vocab"]  # {token_str: id}
    if not isinstance(vocab, dict):
        sys.exit("==> ERROR: tokenizer.json vocab is not a dict (unsupported format)")
    merges = model["merges"]  # ["a b", ...] or [[a, b], ...]
    added = tok.get("added_tokens", [])  # [{id, content, special, ...}]

    b2u = bytes_to_unicode()
    u2b = {c: b for b, c in b2u.items()}

    # detect the tokenizer flavor and how token strings map back to text
    hex_re = re.compile(r"<0x([0-9A-Fa-f]{2})>\Z")
    hex_tokens = {s: i for s, i in vocab.items() if hex_re.match(s)}
    # 256 for Mistral; gemma ships only 255 (no <0x09> — tab is the literal
    # token '\t'), so require "most of" the byte range, not all of it
    if len(hex_tokens) >= 128:
        # SentencePiece/Tekken style: literal <0xNN> byte tokens, '▁' = space
        flavor = "byte_fallback (SentencePiece/Tekken style)"
        space_char = "▁"

        def decode(s):
            return s.replace(space_char, " ")

        byte_ids = {int(s[3:5], 16): i for s, i in hex_tokens.items()}
        # a byte with no hex token may be covered by a literal char token
        # instead (gemma: byte 9 is the single-char token '\t'); treat
        # those as byte tokens so they are always kept
        for b in range(256):
            if b not in byte_ids and chr(b) in vocab:
                print(
                    f"==> NOTE: byte {b} has no <0x{b:02X}> token; using the "
                    f"literal char token {chr(b)!r} (id {vocab[chr(b)]}) as "
                    f"its byte token"
                )
                byte_ids[b] = vocab[chr(b)]
    else:
        # GPT-2 style ByteLevel: 256 single-char tokens covering every byte
        flavor = "byte-level (GPT-2 style)"
        space_char = None

        def decode(s):
            try:
                return bytes(u2b[c] for c in s).decode("utf-8")
            except (KeyError, UnicodeDecodeError):
                return None  # partial multi-byte / non byte-level

        byte_ids = {}
        for s, i in vocab.items():
            if len(s) == 1 and s in u2b and u2b[s] not in byte_ids:
                byte_ids[u2b[s]] = i
        if "ByteLevel" not in (
            json.dumps(tok.get("pre_tokenizer", ""))
            + json.dumps(tok.get("decoder", ""))
        ):
            print(
                "==> WARNING: no ByteLevel pre_tokenizer/decoder found; "
                "assuming the GPT-2 byte mapping anyway"
            )
    print(f"==> Tokenizer flavor: {flavor}")
    missing_bytes = [b for b in range(256) if b not in byte_ids]
    if missing_bytes:
        print(
            f"==> WARNING: {len(missing_bytes)} byte-level base tokens are missing "
            f"from the vocab (byte fallback will be incomplete)"
        )

    # added / special tokens (mandatory)
    added_ids = {}
    for t in added:
        if t["id"] in added_ids:
            sys.exit(f"==> ERROR: duplicate added token id {t['id']}")
        added_ids[t["id"]] = t

    # explicit exclusions: original token ids or token strings, whatever
    # bucket the token belongs to (added/special, byte, or ordinary vocab)
    excluded = resolve_excludes(exclude, vocab, added_ids)
    byte_id_set = set(byte_ids.values())
    excluded_added = excluded & set(added_ids)
    excluded_byte = excluded & byte_id_set - excluded_added
    excluded_vocab = excluded - excluded_added - excluded_byte
    excluded_strs = set()
    if excluded:
        id2str_all = {i: s for s, i in vocab.items()}
        id2str_all.update({i: t["content"] for i, t in added_ids.items()})
        excluded_strs = {id2str_all[i] for i in excluded}
        print(
            f"==> Excluding {len(excluded)} token(s) via --exclude "
            f"({len(excluded_added)} added/special, {len(excluded_byte)} byte, "
            f"{len(excluded_vocab)} vocab): "
            f"{[id2str_all[i] for i in sorted(excluded)][:8]}"
            + (" ..." if len(excluded) > 8 else "")
        )

    # classify the rest by decoded text
    if charset_name in CHARSETS:
        allowed = CHARSETS[charset_name]
        keep_char = script_of = None
        keep_partials = False
    else:  # latin-extended: per-character script predicate
        allowed = None
        keep_char, script_of = make_script_keep()
        # partial multi-byte fragments are kept: some are merge ancestors
        # of kept multi-byte tokens (e.g. the E2 80 prefix of an em dash),
        # and byte substrings of a partial can never contain a dropped
        # character, so keeping them all is safe
        keep_partials = True

    mandatory = (set(added_ids) | byte_id_set) - excluded
    eligible, dropped_foreign, dropped_partial = [], 0, 0
    kept_partial = 0
    partial_ids = set()
    breakdown = {}
    for s, i in vocab.items():
        if i in mandatory or i in excluded:
            continue
        text = decode(s)
        if text is None:
            if keep_partials:
                eligible.append(i)
                kept_partial += 1
                partial_ids.add(i)
            else:
                dropped_partial += 1
        elif text and (
            all(c in allowed for c in text)
            if allowed is not None
            else all(keep_char(c) for c in text)
        ):
            eligible.append(i)
        else:
            dropped_foreign += 1
            if script_of is not None and text:
                bad = next(c for c in text if not keep_char(c))
                entry = breakdown.setdefault(script_of(bad), [0, []])
                entry[0] += 1
                if len(entry[1]) < 3:
                    entry[1].append(text[:10])
    eligible.sort()  # original id order == BPE merge priority

    if partial_ids:
        # A kept partial-UTF8 fragment can be dropped iff no kept vocab
        # entry is reachable from it through merge child-edges: a kept
        # token at the end of any merge chain starting at the partial
        # needs the fragment as a merge part, while a fragment from which
        # nothing kept is reachable is referenced by no kept merge at all
        # (dropping it only deletes merges whose result is dropped too).
        # Chains through other kept partials are followed, so a fragment
        # feeding a kept fragment that feeds nothing kept is itself
        # droppable - but the intermediate must survive, which the
        # conservative "any kept node reachable" terminal below handles
        # by treating kept partials as terminals.
        id2str = {i: s for s, i in vocab.items()}
        kept_strs = {id2str[i] for i in eligible} | {
            s for s, i in vocab.items() if i in byte_id_set - excluded
        }
        partial_strs = {id2str[i] for i in partial_ids}
        children = {}
        for m in merges:
            a, b = merge_parts(m)
            children.setdefault(a, set()).add(a + b)
            if a != b:
                children.setdefault(b, set()).add(a + b)

        def reaches_kept(p):
            stack, seen = [p], set()
            while stack:
                for r in children.get(stack.pop(), ()):
                    if r in kept_strs and r != p:
                        return True
                    if r in partial_strs and r not in seen and r != p:
                        seen.add(r)
                        stack.append(r)
            return False

        unreachable = {p for p in partial_strs if not reaches_kept(p)}
        if unreachable:
            eligible = [i for i in eligible if id2str[i] not in unreachable]
            kept_partial -= len(unreachable)
            print(
                f"==> NOTE: dropped {len(unreachable)} of {len(partial_strs)} "
                f"partial-UTF8 fragments: no kept token is reachable "
                f"from them (they only ever produced dropped tokens)"
            )

    if target is None:
        kept_extra = eligible  # keep every charset-eligible token
    else:
        budget = target - len(mandatory)
        if budget < 0:
            sys.exit(
                f"==> ERROR: target vocab ({target}) is smaller than the number of "
                f"mandatory tokens ({len(mandatory)}: added + byte tokens)"
            )
        if counts is None:
            kept_extra = eligible[:budget]
            if len(eligible) > budget:
                print(
                    f"==> Trimmed {len(eligible) - budget} charset-eligible tokens "
                    f"(kept the {budget} lowest-id / highest-priority ones)"
                )
                # Keeping the lowest ids assumes merge results have HIGHER
                # ids than their parts (true for GPT-2-style vocabs, false
                # for SentencePiece/Tekken layouts where single-char atoms
                # sit at the top of the id range).  Charset pruning can also
                # drop a merge part.  In both cases kept tokens would lose
                # the merge chain that produces them, changing tokenization:
                # verify every kept token stays reachable before writing.
                id2str = {i: s for s, i in vocab.items()}
                kept_strs = {
                    id2str[i] for i in set(kept_extra) | mandatory if i in id2str
                }
                broken = unproducible_tokens(vocab, merges, kept_strs)
                if broken:
                    sys.exit(
                        f"==> ERROR: id-order trimming is unsafe for this "
                        f"tokenizer/charset: {len(broken)} of the kept tokens "
                        f"would lose the merge chain that produces them "
                        f"(e.g. {broken[:5]!r}). Merge parts "
                        f"can sit at higher ids than their results "
                        f"(SentencePiece/Tekken layouts) or be dropped by "
                        f"the charset filter"
                        + (" or by --exclude" if excluded else "")
                        + ". Use --freq-counts, which "
                        f"enforces merge closure."
                    )
        else:
            max_id = max(vocab.values())
            if len(counts) <= max_id:
                sys.exit(
                    f"==> ERROR: --freq-counts file has {len(counts)} entries but "
                    f"the vocab has token id {max_id}; counts must cover every id"
                )
            old2str = {i: s for s, i in vocab.items()}

            # A corpus of isolated paragraphs cannot rank tokens fairly: it has
            # no newlines/tabs/titles, and next-to-no code or markup.  Split the
            # eligible pool: tokens with at least one letter are words the
            # corpus CAN rank; everything else (punctuation, spaces, digits,
            # newlines, symbols) is structural and kept unconditionally.
            def has_letters(i):
                text = decode(old2str[i])
                return text is not None and any(c.isalpha() for c in text)

            structural = [i for i in eligible if not has_letters(i)]
            structural_set = set(structural)
            words = [i for i in eligible if i not in structural_set]
            word_budget = budget - len(structural)
            if word_budget < 0:
                sys.exit(
                    f"==> ERROR: target vocab ({target}) is smaller than mandatory "
                    f"+ structural tokens ({len(mandatory) + len(structural)}); "
                    f"cannot apply frequency selection"
                )
            print(
                f"==> Frequency split: {len(structural)} structural tokens "
                f"(no letters: punctuation/space/digit/newline) always kept; "
                f"{len(words)} word tokens ranked by corpus count for "
                f"{word_budget} slots"
            )
            kept_words, fs = select_by_frequency(
                vocab,
                merges,
                eligible,
                mandatory | set(structural),
                counts,
                word_budget,
                old2str,
                excluded,
            )
            kept_extra = sorted(set(structural) | set(kept_words))
            print(
                f"==> Frequency selection: top {fs['ranked']} of {len(words)} "
                f"word tokens by corpus count (cutoff count "
                f"{fs['cutoff_count']}), {fs['pulled']} merge ancestors pulled "
                f"in, {fs['topup']} filled by top-up, {fs['unreachable']} "
                f"unreachable tokens skipped; {len(kept_words)}/{word_budget} "
                f"word slots used"
            )

    kept = sorted(mandatory | set(kept_extra))
    if excluded:
        # the id-order check above only runs when tokens were actually
        # trimmed away; an exclusion can break a merge chain at any target
        # (or with no target at all), so re-check the final keep-set
        id2str = {i: s for s, i in vocab.items()}
        broken = unproducible_tokens(
            vocab, merges, {id2str[i] for i in kept if i in id2str}
        )
        if broken:
            sys.exit(
                f"==> ERROR: --exclude drops merge parts that kept tokens need: "
                f"{len(broken)} kept token(s) would lose their merge chain "
                f"(e.g. {broken[:5]!r}); remove those tokens from the exclude "
                f"list (or drop every token built from them as well)"
            )
    return {
        "vocab": vocab,
        "merges": merges,
        "added": added,
        "added_ids": added_ids,
        "byte_ids": byte_ids,
        "kept": kept,
        "mandatory": mandatory,
        "eligible": eligible,
        "excluded": sorted(excluded),
        "excluded_strs": excluded_strs,
        "u2b": u2b,
        "byte_strs": (set(hex_tokens) if space_char is not None else set(u2b.values())),
        "stats": {
            "added": len(set(added_ids) - excluded),
            "bytes": len(byte_id_set - excluded),
            "excluded": len(excluded),
            "kept_extra": len(kept_extra),
            "eligible": len(eligible),
            "dropped_foreign": dropped_foreign,
            "dropped_partial_utf8": dropped_partial,
            "kept_partial_utf8": kept_partial,
            "breakdown": sorted(
                ((n, c, ex) for n, (c, ex) in breakdown.items()),
                key=lambda t: -t[1],
            ),
        },
    }


def build_new_tokenizer(tok, plan):
    """Renumber vocab / merges / added_tokens into the compact id space."""
    vocab, merges, added = plan["vocab"], plan["merges"], plan["added"]
    kept = plan["kept"]
    mapping = {old: new for new, old in enumerate(kept)}  # old id -> new id
    K = len(kept)

    new_vocab = {}
    old2str = {i: s for s, i in vocab.items()}
    for old in kept:
        if old in old2str:  # (added tokens may not be in vocab)
            new_vocab[old2str[old]] = mapping[old]

    # keep a merge only if its parts *and* its result survived
    new_vocab_set = set(new_vocab)
    new_merges = []

    def merge_parts(m):
        if isinstance(m, list):
            if len(m) != 2:
                sys.exit(f"==> ERROR: cannot parse merge entry {m!r}")
            return m[0], m[1]
        parts = m.split(" ")
        if len(parts) != 2:
            sys.exit(f"==> ERROR: cannot parse merge entry {m!r}")
        return parts[0], parts[1]

    for m in merges:
        a, b = merge_parts(m)
        if a in new_vocab_set and b in new_vocab_set and (a + b) in new_vocab_set:
            new_merges.append(m)

    new_added = []
    for t in added:
        if t["id"] not in mapping:  # dropped via --exclude
            continue
        t = dict(t)
        t["id"] = mapping[t["id"]]
        new_added.append(t)

    # kept vocab entries that no kept merge can produce: harmless (never
    # emitted by the encoder) but worth reporting
    produced = set()
    for m in new_merges:
        a, b = merge_parts(m)
        produced.add(a + b)
    byte_strs = plan["byte_strs"]
    added_contents = {t["content"] for t in new_added}
    dead = [
        s
        for s in new_vocab
        if len(s) > 1
        and s not in produced
        and s not in added_contents
        and s not in byte_strs
    ]
    if dead:
        print(
            f"==> NOTE: {len(dead)} kept vocab entries have no producing merge "
            f"(kept for coverage, never emitted), e.g. {dead[:5]}"
        )

    new_tok = dict(tok)  # preserves normalizer/pre/post/decoder
    new_tok["added_tokens"] = sorted(new_added, key=lambda t: t["id"])
    new_tok["model"] = dict(tok["model"])
    new_tok["model"]["vocab"] = {
        s: new_vocab[s] for s in sorted(new_vocab, key=new_vocab.get)
    }
    new_tok["model"]["merges"] = new_merges

    # post_processor.special_tokens.<name>.ids carry explicit token ids
    # (e.g. Llama's TemplateProcessing BOS); remap them like added_tokens
    pp = new_tok.get("post_processor")
    pp_fixed = []

    def fix_pp_ids(obj):
        if isinstance(obj, dict):
            if isinstance(obj.get("ids"), list):
                old_ids = obj["ids"]
                obj["ids"] = [remap_id(i, mapping) for i in old_ids]
                if obj["ids"] != old_ids:
                    pp_fixed.append((obj.get("id"), old_ids, obj["ids"]))
            for v in obj.values():
                fix_pp_ids(v)
        elif isinstance(obj, list):
            for v in obj:
                fix_pp_ids(v)

    if pp:
        fix_pp_ids(pp)
    for name, old_ids, new_ids in pp_fixed:
        print(f"==>   post_processor special token {name!r}: {old_ids} -> {new_ids}")
    return new_tok, mapping, K


# --------------------------------------------------------------------------
# step 2: config patching
# --------------------------------------------------------------------------


def remap_id(value, mapping):
    if isinstance(value, int):
        return mapping.get(value, value)
    if isinstance(value, list):
        return [remap_id(v, mapping) for v in value]
    return value


def patch_token_ids(obj, mapping):
    """Remap every *_token_id field in a config dict, in place."""
    for k, v in list(obj.items()):
        if isinstance(v, dict):
            patch_token_ids(v, mapping)
        elif k.endswith("_token_id"):
            obj[k] = remap_id(v, mapping)
    return obj


def patch_vocab_size(obj, old_vocab, padded):
    """Point every nested vocab_size equal to old_vocab at the padded size.

    Multimodal wrappers (e.g. Qwen3.5) keep the text config in a sub-dict;
    the top-level write in main() does not reach it.  Returns the number of
    fields patched."""
    n = 0
    for k, v in list(obj.items()):
        if isinstance(v, dict):
            n += patch_vocab_size(v, old_vocab, padded)
        elif k == "vocab_size" and v == old_vocab and v != padded:
            obj[k] = padded
            n += 1
    return n


# --------------------------------------------------------------------------
# step 3: checkpoint rewriting
# --------------------------------------------------------------------------


def scan_vocab_tensors(shard_paths, old_vocab):
    """Return {tensor_name: (shard_path, dim)} for tensors holding the vocab."""
    out = {}
    for shard in shard_paths:
        with safe_open(shard, framework="pt") as f:
            for key in f.keys():
                if not any(h in key.lower() for h in VOCAB_TENSOR_HINTS):
                    continue
                shape = f.get_slice(key).get_shape()
                if len(shape) == 2 and shape[0] == old_vocab:
                    out[key] = (shard, 0)
                elif len(shape) == 2 and shape[-1] == old_vocab:
                    out[key] = (shard, 1)
    return out


def slice_tensor(t, dim, kept_ids, pad_src_ids, padded):
    """Select kept rows (+ reused pad rows + zero rows) along `dim`."""
    n = len(kept_ids) + len(pad_src_ids)
    idx = torch.tensor(list(kept_ids) + list(pad_src_ids), dtype=torch.long)
    out = t.index_select(dim, idx).contiguous()
    if n < padded:
        rest = list(t.shape)
        rest[dim] = padded - n
        out = torch.cat([out, torch.zeros(rest, dtype=t.dtype)], dim=dim)
    return out


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------


def main():
    p = argparse.ArgumentParser(
        description="Prune a HuggingFace byte-level-BPE model's vocabulary."
    )
    p.add_argument("model_dir")
    p.add_argument("output_dir")
    p.add_argument(
        "--target-vocab",
        type=int,
        default=None,
        help="max number of tokens to keep (default: keep ALL "
        "charset-eligible tokens, no trimming)",
    )
    p.add_argument(
        "--charset",
        choices=sorted(CHARSETS) + [SCRIPT_CHARSET],
        default="ascii",
        help="which characters count as keep-able (default: ascii); "
        f"{SCRIPT_CHARSET} keeps Latin/Greek/symbol characters and "
        "drops every other writing system via Unicode script data",
    )
    p.add_argument(
        "--freq-counts",
        default=None,
        help="JSON file of per-token-id corpus frequencies (see "
        "count_token_freq.py); with --target-vocab, ranks eligible tokens "
        "by frequency instead of original id (merge closure is preserved)",
    )
    p.add_argument(
        "--exclude",
        action="append",
        default=[],
        metavar="IDS|TOKENS",
        help="tokens to drop from the pruned vocab, comma/whitespace separated "
        "and repeatable. Each item is either an original token id (integer) "
        "or the exact token string as it appears in tokenizer.json (e.g. "
        "'<MASK_TOKEN>' or '<|YES_TOKEN|>'). Added/special, byte and ordinary "
        "vocab tokens can all be dropped; the budget they free is reused, so "
        "--target-vocab still lands on the requested size. Refuses to drop a "
        "token the configs, special_tokens_map.json, chat template or "
        "post_processor still reference, or that a kept token needs as a "
        "merge ancestor.",
    )
    p.add_argument(
        "--pad-multiple",
        type=int,
        default=256,
        help="round the embedding row count up to a multiple of this "
        "(default 256, llama.cpp-friendly; use 1 to disable)",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="print the plan and exit without writing anything",
    )
    p.add_argument(
        "--verify-only",
        action="store_true",
        help="skip writing; verify an already-pruned output directory",
    )
    p.add_argument(
        "--overwrite",
        action="store_true",
        help="allow writing into a non-empty output directory",
    )
    args = p.parse_args()

    model_dir = Path(args.model_dir).resolve()
    out_dir = Path(args.output_dir).resolve()
    if not model_dir.is_dir():
        sys.exit(f"==> ERROR: {model_dir} is not a directory")
    if model_dir == out_dir:
        sys.exit("==> ERROR: output directory must differ from the model directory")
    if (
        out_dir.exists()
        and any(out_dir.iterdir())
        and not args.dry_run
        and not args.verify_only
        and not args.overwrite
    ):
        sys.exit(f"==> ERROR: {out_dir} exists and is not empty (use --overwrite)")

    t0 = time.time()
    print(f"==> Reading tokenizer from {model_dir}")
    tok = load_json(model_dir / "tokenizer.json")
    cfg = (
        load_json(model_dir / "config.json")
        if (model_dir / "config.json").exists()
        else {}
    )
    gen_cfg = (
        load_json(model_dir / "generation_config.json")
        if (model_dir / "generation_config.json").exists()
        else {}
    )

    # Special tokens can live only in tokenizer_config.json's
    # added_tokens_decoder (Qwen3.5's audio/tts tokens sit at ids past
    # tokenizer.json's vocab, inside the embedding's spare rows).  They are
    # real, addressable embedding rows: fold them into the added set so they
    # are kept, remapped and re-serialized like every other special token.
    tc_path = model_dir / "tokenizer_config.json"
    tc = load_json(tc_path) if tc_path.exists() else {}
    atd = tc.get("added_tokens_decoder") or {}
    by_id = {t["id"]: t for t in tok.get("added_tokens", [])}
    by_content = {t["content"]: t for t in tok.get("added_tokens", [])}
    config_only = []
    for k in sorted(atd, key=int):
        i, content = int(k), atd[k]["content"]
        if i in by_id:
            if by_id[i]["content"] != content:
                sys.exit(
                    f"==> ERROR: added token id {i} is {by_id[i]['content']!r} "
                    f"in tokenizer.json but {content!r} in tokenizer_config.json"
                )
            continue
        if content in by_content:
            sys.exit(
                f"==> ERROR: added token {content!r} has id "
                f"{by_content[content]['id']} in tokenizer.json but {i} in "
                f"tokenizer_config.json"
            )
        config_only.append({"id": i, "single_word": False, **atd[k]})
    if config_only:
        tok["added_tokens"].extend(config_only)
        tok["added_tokens"].sort(key=lambda t: t["id"])
        print(
            f"==> NOTE: merged {len(config_only)} special tokens that exist "
            f"only in tokenizer_config.json into the added set: "
            f"{[t['content'] for t in config_only]}"
        )

    # ---- locate the checkpoint (safetensors only) ----
    index_path = model_dir / "model.safetensors.index.json"
    single_path = model_dir / "model.safetensors"
    if index_path.exists():
        index = load_json(index_path)
        weight_map = index["weight_map"]
        shard_paths = [model_dir / s for s in sorted(set(weight_map.values()))]
    elif single_path.exists():
        index, weight_map, index_path = None, None, None
        shard_paths = [single_path]
    else:
        sys.exit(
            "==> ERROR: no safetensors checkpoint found "
            "(model.safetensors or model.safetensors.index.json); "
            ".bin checkpoints are not supported"
        )

    target = args.target_vocab  # None = keep every charset-eligible token
    counts = None
    if args.freq_counts:
        if target is None:
            sys.exit(
                "==> ERROR: --freq-counts requires --target-vocab (frequency "
                "selection only makes sense when trimming to a budget)"
            )
        print(f"==> Loading token frequencies from {args.freq_counts}")
        counts = load_json(Path(args.freq_counts))
        if not isinstance(counts, list) or not all(
            isinstance(c, int) and c >= 0 for c in counts
        ):
            sys.exit(
                f"==> ERROR: {args.freq_counts} is not a JSON array of "
                f"non-negative integers (write it with count_token_freq.py)"
            )
        nz = sum(1 for c in counts if c)
        print(
            f"==>   {len(counts)} token ids, {nz} with non-zero count, "
            f"total {sum(counts):,} tokens counted"
        )

    # ---- vocab size: config vocab_size, else infer from the embedding ----
    old_vocab = cfg.get("vocab_size")
    if old_vocab is None:
        for shard in shard_paths:
            with safe_open(shard, framework="pt") as f:
                for key in f.keys():
                    if any(h in key.lower() for h in VOCAB_TENSOR_HINTS):
                        old_vocab = f.get_slice(key).get_shape()[0]
                        break
            if old_vocab:
                break
        if old_vocab is None:
            sys.exit(
                "==> ERROR: config.json has no vocab_size and no embedding "
                "tensor was found in the checkpoint"
            )
    vocab_tensors = scan_vocab_tensors(shard_paths, old_vocab)
    if not vocab_tensors:
        # config vocab_size may disagree with the tensors; retry with the
        # row count of the first embedding-looking tensor we can find
        for shard in shard_paths:
            with safe_open(shard, framework="pt") as f:
                for key in f.keys():
                    if any(h in key.lower() for h in VOCAB_TENSOR_HINTS):
                        shape = f.get_slice(key).get_shape()
                        cand = shape[0] if shape[0] >= shape[-1] else shape[-1]
                        if cand != old_vocab:
                            print(
                                f"==> NOTE: config vocab_size ({old_vocab}) != "
                                f"{key} size ({shape}); retrying with {cand}"
                            )
                            old_vocab = cand
                        break
        vocab_tensors = scan_vocab_tensors(shard_paths, old_vocab)
    if not vocab_tensors:
        sys.exit(
            f"==> ERROR: no vocab-shaped tensors found in the checkpoint "
            f"(looked for tensors matching {old_vocab} rows)"
        )

    print(
        f"==> Checkpoint: {old_vocab} embedding rows, target vocab "
        f"{target if target is not None else 'unlimited (all charset tokens)'}, "
        f"charset '{args.charset}'"
    )
    plan = build_plan(
        tok, args.charset, target, counts, parse_exclude_items(args.exclude)
    )
    excluded = set(plan["excluded"])
    if excluded:
        # nothing that survives may still point at a dropped token: a
        # dangling pad/eos id, template reference or post_processor id loads
        # fine and only fails at run time, so refuse before writing anything
        refs = []
        for label, blob in (
            ("config.json", cfg),
            ("generation_config.json", gen_cfg),
            ("tokenizer.json post_processor", tok.get("post_processor") or {}),
            (
                "tokenizer_config.json",
                {
                    k: v
                    for k, v in tc.items()
                    if k
                    not in (
                        "added_tokens_decoder",
                        "chat_template",
                        "additional_special_tokens",
                    )
                },
            ),
        ):
            refs += [
                (f"{label}: {p}", v)
                for p, v in find_excluded_refs(blob, excluded, plan["excluded_strs"])
            ]
        stm_path = model_dir / "special_tokens_map.json"
        if stm_path.exists():
            refs += [
                (f"special_tokens_map.json: {p}", v)
                for p, v in find_excluded_refs(
                    load_json(stm_path), excluded, plan["excluded_strs"]
                )
            ]
        tmpl = json.dumps(tc.get("chat_template") or "", ensure_ascii=False)
        refs += [
            ("tokenizer_config.json: chat_template mentions it", s)
            for s in sorted(plan["excluded_strs"])
            if s in tmpl
        ]
        if refs:
            sys.exit(
                f"==> ERROR: --exclude drops tokens that are still referenced "
                f"({len(refs)} reference(s)): {refs[:8]}"
            )
        # A tokenizer class can hard-code defaults for special-token slots that
        # tokenizer_config.json leaves unset (Cohere: cls_token="<CLS>",
        # sep_token="<SEP>", mask_token="<MASK_TOKEN>").  transformers would
        # then re-create a dropped token as a brand-new added token past the
        # vocab, so pin every such slot to null explicitly.
        from transformers import AutoTokenizer

        src_tok = AutoTokenizer.from_pretrained(str(model_dir))
        for attr in (
            "bos_token",
            "eos_token",
            "unk_token",
            "sep_token",
            "pad_token",
            "cls_token",
            "mask_token",
        ):
            val = getattr(src_tok, attr, None)
            val = getattr(val, "content", val)  # AddedToken -> str
            if val is not None and val in plan["excluded_strs"]:
                tc[attr] = None
                print(f"==>   tokenizer_config.json: {attr} = null (token dropped)")
        # additional_special_tokens is just a list of contents, rewrite it
        ast = tc.get("additional_special_tokens")
        if ast is None:
            ast = getattr(src_tok, "additional_special_tokens", None)
        if ast:
            kept_ast = [v for v in ast if v not in plan["excluded_strs"]]
            if len(kept_ast) != len(ast):
                tc["additional_special_tokens"] = kept_ast
                print(
                    f"==>   tokenizer_config.json: additional_special_tokens "
                    f"dropped {len(ast) - len(kept_ast)} excluded entry/entries"
                )
    st = plan["stats"]
    kept = plan["kept"]
    K = len(kept)
    padded = (
        ((K + args.pad_multiple - 1) // args.pad_multiple) * args.pad_multiple
        if args.pad_multiple > 1
        else K
    )
    print(
        f"==> Keep plan: {st['added']} added/special + {st['bytes']} byte + "
        f"{st['kept_extra']} charset tokens = {K} tokens "
        f"(dropped {st['dropped_foreign']} foreign + {st['dropped_partial_utf8']} "
        f"partial-UTF8"
        + (f", excluded {st['excluded']} via --exclude" if st["excluded"] else "")
        + f"); embedding padded to {padded} rows "
        f"(multiple of {args.pad_multiple})"
    )
    if st["kept_partial_utf8"]:
        print(
            f"==>   ... plus {st['kept_partial_utf8']} partial-UTF8 merge "
            f"fragments kept (ancestors of kept multi-byte tokens)"
        )
    for name, count, examples in st["breakdown"]:
        print(f"==>   dropped {count:6d} {name:<12s} e.g. {examples}")

    new_tok, mapping, K = build_new_tokenizer(tok, plan)
    old2str = {i: s for s, i in plan["vocab"].items()}
    print(
        f"==> New tokenizer: {len(new_tok['model']['vocab'])} vocab entries, "
        f"{len(new_tok['added_tokens'])} added tokens, "
        f"{len(new_tok['model']['merges'])} merges"
    )
    print("==> Special token remap (old -> new):")
    sorted_added = sorted(set(plan["added_ids"]) - excluded)
    for old in sorted_added[:12]:
        print(
            f"      {old:>7} -> {mapping[old]:<7} {plan['added_ids'][old]['content']!r}"
        )
    if len(sorted_added) > 12:
        identities = sum(1 for old in sorted_added if mapping[old] == old)
        print(
            f"      ... and {len(sorted_added) - 12} more "
            f"({identities}/{len(sorted_added)} keep their old id)"
        )
    merge_ids = [i for i in kept if i not in plan["mandatory"]]
    if merge_ids:
        print(
            f"==> Kept merge tokens span old ids {min(merge_ids)}..{max(merge_ids)}; "
            f"sample kept: {[old2str[i] for i in merge_ids[:3]]} ... "
            f"{[old2str[i] for i in merge_ids[-3:]]}"
        )

    # ---- padding rows: reuse the original model's own unused tail if any ----
    old_tok_len = (
        max(max(plan["vocab"].values()), max(plan["added_ids"], default=0)) + 1
    )
    n_tail = max(0, old_vocab - old_tok_len)
    n_pad = padded - K
    pad_src_ids = (
        list(range(old_tok_len, old_tok_len + min(n_pad, n_tail))) if n_pad > 0 else []
    )
    if n_pad > 0:
        print(
            f"==> Padding: {n_pad} spare rows "
            f"({len(pad_src_ids)} reused from the original unused tail, "
            f"{n_pad - len(pad_src_ids)} zero rows)"
        )
    kept_ids = list(kept)  # new embedding row i <- old embedding row kept_ids[i]

    if args.dry_run:
        print("==> dry-run: nothing written")
        return
    if args.verify_only:
        if not (out_dir / "tokenizer.json").exists():
            sys.exit(f"==> ERROR: {out_dir} has no tokenizer.json to verify")
        verify(
            model_dir, out_dir, mapping, kept_ids, pad_src_ids, padded, vocab_tensors
        )
        return

    # ===========================================================
    # write everything
    # ===========================================================
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"==> Writing to {out_dir}")

    # ---- 1. tokenizer files ----
    dump_json(new_tok, out_dir / "tokenizer.json", compact=True)
    print(f"==>   tokenizer.json")

    if tc_path.exists():
        if atd:
            missing = [
                int(k) for k in atd if int(k) not in mapping and int(k) not in excluded
            ]
            if missing:
                sys.exit(
                    f"==> ERROR: tokenizer_config added_tokens_decoder ids are "
                    f"missing from the keep plan: {missing[:10]}"
                )
            tc["added_tokens_decoder"] = {
                str(mapping[int(k)]): v
                for k, v in sorted(atd.items(), key=lambda kv: int(kv[0]))
                if int(k) in mapping
            }
        dump_json(tc, out_dir / "tokenizer_config.json")
        print("==>   tokenizer_config.json (added_tokens_decoder remapped)")

    # ---- 2. model configs ----
    cfg = dict(cfg)
    cfg["vocab_size"] = padded
    nested = patch_vocab_size(cfg, old_vocab, padded)
    patch_token_ids(cfg, mapping)
    dump_json(cfg, out_dir / "config.json")
    print(
        f"==>   config.json (vocab_size={padded}"
        + (f", {nested} nested vocab_size patched" if nested else "")
        + ")"
    )
    if gen_cfg:
        gen_cfg = dict(gen_cfg)
        patch_token_ids(gen_cfg, mapping)
        dump_json(gen_cfg, out_dir / "generation_config.json")
        print(
            f"==>   generation_config.json (eos_token_id={gen_cfg.get('eos_token_id')})"
        )

    # ---- 3. copy every other small file verbatim ----
    for name in sorted(os.listdir(model_dir)):
        src = model_dir / name
        if not src.is_file():
            continue
        if name in REWRITTEN_FILES or name.endswith(".safetensors"):
            continue
        if name in SKIP_FILES or name.endswith(SKIP_SUFFIXES):
            print(f"==>   skipping stale sidecar file: {name}")
            continue
        copy_file(src, out_dir / name)
    known_shards = {Path(sp).name for sp in shard_paths}
    for name in sorted(os.listdir(model_dir)):
        if name.endswith(".safetensors") and name not in known_shards:
            print(f"==>   NOTE: ignoring non-checkpoint safetensors file: {name}")

    # ---- 4. checkpoint shards ----
    total_delta = 0
    for shard in shard_paths:
        shard_name = Path(shard).name
        tensors_here = {k: v for k, v in vocab_tensors.items() if v[0] == shard}
        if not tensors_here:
            copy_file(shard, out_dir / shard_name)
            print(f"==>   {shard_name}: copied unchanged")
            continue
        t_shard = time.time()
        with safe_open(shard, framework="pt") as f:
            meta = f.metadata()
            tensors = {k: f.get_tensor(k) for k in f.keys()}
        for name, (_, dim) in tensors_here.items():
            t = tensors[name]
            if t.shape[dim] != old_vocab:
                sys.exit(
                    f"==> ERROR: {name} has {t.shape[dim]} rows/cols, "
                    f"expected {old_vocab}"
                )
            old_numel = t.numel()
            tensors[name] = slice_tensor(t, dim, kept_ids, pad_src_ids, padded)
            total_delta += (tensors[name].numel() - old_numel) * t.element_size()
            print(f"==>   {name}: {list(t.shape)} -> {list(tensors[name].shape)}")
            del t
        save_file(tensors, str(out_dir / shard_name), metadata=meta or {"format": "pt"})
        del tensors
        print(
            f"==>   {shard_name}: rewrote vocab tensors ({time.time() - t_shard:.1f}s)"
        )

    # ---- 5. index ----
    if index is not None:
        index = load_json(index_path)
        index["metadata"]["total_size"] += total_delta
        dump_json(index, out_dir / "model.safetensors.index.json")
        print(f"==>   model.safetensors.index.json (total_size {total_delta:+d} bytes)")

    # ---- 6. crc32.txt (HF hub download checksums) ----
    # lists "<crc32>  <file>" for the small config files; the rewritten
    # tokenizer/config files need fresh checksums, entries for files this
    # script skips (vocab.json/merges.txt sidecars) are dropped
    crc_path = model_dir / "crc32.txt"
    if crc_path.exists():
        out_lines, dropped_crc = [], []
        for line in crc_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            m = re.match(r"^([0-9a-fA-F]{8})(\s+)(.+)$", line)
            if not m:
                sys.exit(f"==> ERROR: cannot parse crc32.txt line: {line!r}")
            crc, sep, name = m.group(1), m.group(2), m.group(3)
            f = out_dir / name
            if f.exists():
                out_lines.append(
                    f"{zlib.crc32(f.read_bytes()) & 0xFFFFFFFF:08x}{sep}{name}"
                )
            else:
                dropped_crc.append(name)
        (out_dir / "crc32.txt").write_text("\n".join(out_lines) + "\n")
        print(
            f"==>   crc32.txt refreshed ({len(out_lines)} checksums"
            + (
                f", dropped {len(dropped_crc)} missing files: {dropped_crc}"
                if dropped_crc
                else ""
            )
            + ")"
        )

    print(f"==> Done in {time.time() - t0:.1f}s")
    verify(model_dir, out_dir, mapping, kept_ids, pad_src_ids, padded, vocab_tensors)


# --------------------------------------------------------------------------
# verification (cheap: no full model load)
# --------------------------------------------------------------------------

SAMPLES = [
    "Hello, world!",
    "The quick brown fox jumps over the lazy dog. Testing 123: does this still work?",
    "def prune(model):\n    return model.prune(vocab=8192)  # yes\n",
    "Eagerly awaiting the results -- aren't you? (It costs $50.00, ~half price!)",
    "Здравствуйте! 你好 😀 emoji & café crème",
]


def verify(model_dir, out_dir, mapping, kept_ids, pad_src_ids, padded, vocab_tensors):
    print("==> Verifying ...")
    from transformers import AutoTokenizer
    from tokenizers import Tokenizer

    K = len(kept_ids)

    # 1. the new tokenizer loads, round-trips, and stays inside the new vocab
    tok = AutoTokenizer.from_pretrained(str(out_dir))
    if len(tok) != K:
        sys.exit(f"==> ERROR: len(tokenizer)={len(tok)} but kept {K} tokens")
    for text in SAMPLES:
        ids = tok(text)["input_ids"]
        if max(ids) >= K or min(ids) < 0:
            sys.exit(f"==> ERROR: token id out of range for {text!r}: {ids}")
        # the tokenizer may auto-prepend specials (e.g. <BOS_TOKEN>) -> skip them
        if tok.decode(ids, skip_special_tokens=True) != text:
            sys.exit(f"==> ERROR: round-trip failed for {text!r}")
    # every added/special token must resolve to its remapped id
    for t in json.load(open(out_dir / "tokenizer.json"))["added_tokens"]:
        if tok.convert_tokens_to_ids(t["content"]) != t["id"]:
            sys.exit(
                f"==> ERROR: special token {t['content']!r} resolves to "
                f"{tok.convert_tokens_to_ids(t['content'])}, expected {t['id']}"
            )
    print(f"==>   tokenizer ok ({K} tokens, round-trip + specials verified)")

    # 2. old vs new tokenizer agree on texts that only use kept tokens
    old_tok = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    new_tok = Tokenizer.from_file(str(out_dir / "tokenizer.json"))
    agree, checked = 0, 0
    for text in SAMPLES[:4] + [" the of and to in a is that for it"]:
        old_ids = old_tok.encode(text).ids
        new_ids = new_tok.encode(text).ids
        kept_frac = sum(i in mapping for i in old_ids) / max(1, len(old_ids))
        if all(i in mapping for i in old_ids):
            checked += 1
            if [mapping[i] for i in old_ids] != new_ids:
                sys.exit(f"==> ERROR: tokenization changed for {text!r}")
            agree += 1
        else:
            print(
                f"==>   note: {kept_frac:.0%} of old tokens kept for "
                f"{text!r} (dropped tokens re-tokenize into kept pieces)"
            )
    if checked == 0:
        sys.exit(
            "==> ERROR: no sample text was fully inside the kept vocab; "
            "cannot verify old-vs-new token equivalence"
        )
    print(
        f"==>   {agree}/{checked} fully-kept texts tokenize identically to the "
        f"original (same ids through the mapping)"
    )

    # 3. embedding rows: every row must match old[kept] (and the reused tail)
    for name, (old_shard, dim) in sorted(vocab_tensors.items()):
        new_shard = out_dir / Path(old_shard).name
        with safe_open(old_shard, framework="pt") as fo:
            old_t = fo.get_tensor(name)
        with safe_open(new_shard, framework="pt") as fn:
            new_t = fn.get_tensor(name)
        idx = torch.tensor(kept_ids + pad_src_ids, dtype=torch.long)
        expect = old_t.index_select(dim, idx)
        n = expect.shape[dim]
        if n < padded:  # zero-filled tail
            rest = list(expect.shape)
            rest[dim] = padded - n
            expect = torch.cat([expect, torch.zeros(rest, dtype=expect.dtype)], dim=dim)
        if not torch.equal(new_t, expect):
            sys.exit(f"==> ERROR: {name} does not match the pruned+remapped original")
        rows = tuple(new_t.shape)
        del old_t, new_t, expect
        print(
            f"==>   {name}: shape {rows[0]}x{rows[1]}, all "
            f"{idx.numel()} kept rows verified against the original"
            + (f" (column-parallel, dim {dim})" if dim else "")
        )
    print("==>   all vocab tensors verified row-by-row against the original")

    # 4. non-vocab shards copied byte-for-byte (size check) + index total
    index_path = model_dir / "model.safetensors.index.json"
    if index_path.exists():
        idx_old = load_json(index_path)
        vocab_shards = {Path(v[0]).name for v in vocab_tensors.values()}
        for shard in sorted(set(idx_old["weight_map"].values())):
            if shard in vocab_shards:
                continue
            a = (model_dir / shard).stat().st_size
            b = (out_dir / shard).stat().st_size
            if a != b:
                sys.exit(f"==> ERROR: copied shard size mismatch for {shard}")
        print("==>   all non-vocab shards copied byte-identically (size check)")
    print("==> Verification passed.")


if __name__ == "__main__":
    main()
