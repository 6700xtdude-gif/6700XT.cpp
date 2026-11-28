# Freeze addendum — TAYLORMADE-QUANT-001

Added 2026-11-27 after the spec was frozen. Does not modify `TEST_SPEC.md`; the frozen
spec hash stays `37E69B3A7C033C4FFC41C122990EEF07D7F02A98BE8B40EE6737A1443E91582E`.

## Correction to `build_string`

At freeze time the four QSA `max-seq` fixes were still uncommitted. Review 2 case B then
returned `exit=0`, 513 tokens, `deterministic: BIT-IDENTICAL` (raw artifact
`reports/m4_18_seq1024.json`), so those fixes were committed immediately afterwards as
`730f126`. The frozen frontmatter line reading "plus 4 uncommitted QSA max-seq files" is
therefore stale as git provenance.

The **engine identity is unchanged**: `n22_serve.exe` was not rebuilt by that commit and its
SHA-256 is still `3D95FB226FCE6673336A532C998CE6E5CCB23320697E3BEB107D227F7211AA74`,
the value the dry-run verified. No measurement in this spec depends on the git state of
the source tree; it depends on that binary hash. Version 2 will re-freeze against a clean
tree and a freshly rebuilt binary.

## Canary closure of review 2 finding #1

- Case A, 513 tokens at default `--max-seq 512`: `FATAL: QSA at position 512 exceeds the
  KV cache capacity (512)`, `exit=3`.
- Case B, 513 tokens at `--max-seq 1024`: `791199.4 ms for 513 tokens`,
  `deterministic: BIT-IDENTICAL`, `exit=0`, wall 1581.4 s.

Finding #1 is closed. Findings #3, #4 and #5 remain open.
