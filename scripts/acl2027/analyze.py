"""Only compare runs with common IDs and the same benchmark selection."""

import os

from .compare import compare
from .data import WORK, result_dir
from .export import export


def main():
    pairs = [
        ("base", "full-10b"),
        ("base", "char-align"),
        ("char-align", "char-cpt"),
        ("char-cpt", "full-10b"),
        ("full-0", "full-6b"),
        ("full-6b", "full-10b"),
        ("full-0", "full-10b"),
        ("full-10b", "full-bare"),
        ("full-bare", "full-zero"),
        ("full-zero", "full-five"),
        ("qwen-zero", "qwen-five"),
        ("api-zero", "api-five"),
    ]
    seed = os.getenv("SECOND_SEED", "43")
    pairs.append((f"char-cpt-s{seed}", f"full-10b-s{seed}"))
    pairs.extend((f"trained-{code}", "full-10b") for code in ("a02", "a03", "m02", "m03", "l01", "l03"))
    pairs.extend(
        (variant, "full-bare")
        for variant in ("no_glyph", "no_phonetic", "static", "off", "early", "middle", "late")
    )
    errors = []
    for left, right in pairs:
        if all((result_dir(WORK, k) / "metrics.json").exists() for k in (left, right)):
            try:
                compare(left, right, glyph=os.getenv("GLYPH", "1") == "1")
            except (ValueError, OSError) as exc:
                errors.append(f"{right} - {left}: {exc}")
    export()
    if errors:
        raise RuntimeError("\n".join(errors))


if __name__ == "__main__":
    main()
