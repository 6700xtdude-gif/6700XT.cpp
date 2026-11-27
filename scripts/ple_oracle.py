"""PLE index oracle.

Faithful transliteration of `Qwen4ExpTextNGramEmbedding.forward` and
`_shift_right_ignore_eos` from transformers/models/qwen4_exp/modeling_qwen4_exp.py.

Transliteration, not execution: the HF module imports torch plus large parts of
transformers and cannot be imported standalone. The reading of the algorithm is
independently corroborated by reproducing the checkpoint's stored
`ngram_heads_vocab_sizes`, `ngram_heads_offsets` and `layer_multipliers`
(seed = 1234) exactly.

Emits specs/ple_index_vectors.json for the C++ test.
"""
import json

MASK64 = (1 << 64) - 1


def i64(v):
    """Wrap to signed 64-bit, as torch int64 arithmetic does."""
    v &= MASK64
    return v - (1 << 64) if v >= (1 << 63) else v


def torch_remainder(a, b):
    """torch.remainder is floor-mod: the result is non-negative for b > 0."""
    return a % b


CFG = json.load(open(r"C:\Users\6700XT\AppData\Local\Temp\opencode\config.json", encoding="utf-8"))["text_config"]

NGRAM_SIZE = CFG["ngram_size"]                 # 3
HEADS_PER_NGRAM = CFG["heads_per_ngram"]       # 8
CONTEXT_LEN = NGRAM_SIZE - 1                   # 2
N_HEADS = (NGRAM_SIZE - 1) * HEADS_PER_NGRAM   # 16
EOS = CFG["eos_token_id"]                      # 248044

# Stored in the checkpoint; verified byte-for-byte in ple_verify_constants.py.
LAYER_MULTIPLIERS = [23703573157769, 20109073645365, 8052911324071]
HEAD_VOCAB_SIZES = [20000003, 20000023, 20000033, 20000047, 20000059, 20000063, 20000069,
                    20000077, 20000081, 20000093, 20000107, 20000147, 20000153, 20000159,
                    20000161, 20000171]
HEAD_OFFSETS = [0, 20000003, 40000026, 60000059, 80000106, 100000165, 120000228, 140000297,
                160000374, 180000455, 200000548, 220000655, 240000802, 260000955, 280001114,
                300001275]


def shift_right_ignore_eos(token_history, shift):
    """Port of _shift_right_ignore_eos with the context already prepended."""
    n = len(token_history)
    out = []
    # previous_eos_inclusive = cummax of eos positions; previous_eos = shifted by one.
    prev_eos = -1
    for t in range(n):
        segment_start = prev_eos + 1
        position_in_segment = t - segment_start
        source_pos = t - shift
        valid = (position_in_segment >= shift) and (source_pos >= 0)
        out.append(token_history[source_pos] if valid else EOS)
        if token_history[t] == EOS:
            prev_eos = t
    return out


def ngram_indices(tokens, prev_context):
    """Returns one list of N_HEADS indices per position in `tokens`."""
    history = list(prev_context) + list(tokens)
    shifted = [shift_right_ignore_eos(history, s) for s in range(NGRAM_SIZE)]
    rows = []
    for t in range(len(prev_context), len(history)):
        blocks = []
        for ngram in range(2, NGRAM_SIZE + 1):
            start = (ngram - 2) * HEADS_PER_NGRAM
            end = start + HEADS_PER_NGRAM
            mixed = i64(shifted[0][t] * LAYER_MULTIPLIERS[0])
            for pos in range(1, ngram):
                mixed = i64(mixed ^ i64(shifted[pos][t] * LAYER_MULTIPLIERS[pos]))
            for h in range(start, end):
                blocks.append(torch_remainder(mixed, HEAD_VOCAB_SIZES[h]) + HEAD_OFFSETS[h])
        rows.append(blocks)
    return rows


CASES = []


def add_case(name, tokens, prev=None):
    prev = list(prev) if prev else [EOS] * CONTEXT_LEN
    idx = ngram_indices(tokens, prev)
    CASES.append({"name": name, "prev_context": prev, "tokens": list(tokens), "indices": idx})


add_case("ascii_sentence", [785, 3971, 13876, 16525, 16637, 728, 264, 11630, 5317, 13])
add_case("eos_mid_sequence", [785, EOS, 3971, 13876, EOS, EOS, 13, 264])
add_case("single_token", [151643])
add_case("two_tokens", [785, 3971])
add_case("leading_eos", [EOS, EOS, EOS, 785])
add_case("max_token_id", [248043, 248042, 1, 0, 248043])
add_case("zero_tokens", [0, 0, 0, 0, 0])

import random
rng = random.Random(1234)
add_case("random_ids", [rng.randrange(0, 248044) for _ in range(24)])

# Continuation: previous context carries real tokens, not EOS.
add_case("continuation", [3971, 13876, 13], prev=[11630, 5317])
add_case("continuation_after_eos", [3971, 13], prev=[EOS, 785])

out = {
    "source": "transliteration of transformers/models/qwen4_exp/modeling_qwen4_exp.py",
    "constants_verified_against": "checkpoint shards 5 and 37 (vocab sizes, offsets, multipliers)",
    "ngram_size": NGRAM_SIZE,
    "heads_per_ngram": HEADS_PER_NGRAM,
    "context_len": CONTEXT_LEN,
    "n_heads": N_HEADS,
    "eos_token_id": EOS,
    "layer_multipliers": LAYER_MULTIPLIERS,
    "head_vocab_sizes": HEAD_VOCAB_SIZES,
    "head_offsets": HEAD_OFFSETS,
    "cases": CASES,
}

path = r"C:\Users\6700XT\.gemini\antigravity\scratch\Taylormade\specs\ple_index_vectors.json"
with open(path, "w", encoding="utf-8", newline="\n") as fh:
    json.dump(out, fh, indent=1)

print(f"wrote {path}")
for c in CASES:
    print(f"  {c['name']:22s} tokens={len(c['tokens']):3d}  first_row={c['indices'][0] if c['indices'] else None}")
