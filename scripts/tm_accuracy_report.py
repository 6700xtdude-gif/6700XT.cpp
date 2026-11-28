"""Derive the pre-registered accuracy summary from a raw m2_quant JSON artifact.

No number is typed by hand. Usage:
  uv run --no-project python scripts/tm_accuracy_report.py <raw.json> <out.md>
"""

import hashlib
import json
import os
import sys


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: tm_accuracy_report.py <raw.json> <out.md>")
    src, dst = sys.argv[1], sys.argv[2]
    raw = json.load(open(src, encoding="utf-8"))
    gates = raw["pre_registered_accuracy_gates"]
    lines = [
        "# Pre-registered accuracy result - TAYLORMADE-QUANT-001",
        "",
        "Derived from `%s` (sha256 `%s`). No figure is hand-typed." %
        (os.path.basename(src), sha256_file(src)),
        "",
        "Gate sources: `%s`." % gates["source"],
        "",
        "Barred: `%s`." % gates["barred_bands"],
        "",
        "Limitation: `%s`." % gates["d1_note"],
        "",
        "Overall: **%s**." %
        ("all pre-registered gates pass" if gates["all_pre_registered_gates_pass"]
         else "at least one pre-registered gate failed"),
        "",
        "| Layer | Cell | matched rel_L2 | matched cos | free rel_L2 | free cos | M2 gate | AG falsifier |",
        "| --- | --- | ---: | ---: | ---: | ---: | :---: | :---: |",
    ]
    for layer in gates["layers"]:
        for cell in layer["cells"]:
            lines.append("| %s | %s | %.5f | %.5f | %.5f | %.5f | %s | %s |" % (
                layer["layer"], cell["cell"], cell["matched_rel_l2"],
                cell["matched_cos"], cell["free_rel_l2"], cell["free_cos"],
                "PASS" if cell["m2_gate"] else "FAIL",
                "PASS" if cell["ag_falsifier"] else "FAIL"))
    lines += [
        "",
        "The AG falsifier is `free cos >= 0.98` and `free rel_L2 <= 2 x Q4 free rel_L2`.",
        "Q4 reference free rel_L2: " +
        ", ".join("%s = %.5f" % (l["layer"], l["q4_free_rel_l2"])
                  for l in gates["layers"]) + ".",
        "",
        "`all_m2_gates_pass` in the raw file is a separate aggregate and is not changed by",
        "this report (review 2 finding #4 remains open).",
        "",
    ]
    with open(dst, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    print("WROTE=" + dst)


if __name__ == "__main__":
    main()
