"""Generation ceilings for downstream HF inference."""

import os

C3_BUDGETS = {"classification": 32, "retrieval": 128, "ner": 256, "punctuation": 512, "translation": 1024}
FUXI_BUDGET = 2048


def token_budget(row, ceiling):
    if row["dataset"] == "fuxi":
        return FUXI_BUDGET
    if row["dataset"] == "c3":
        name = row["task"]
        default = C3_BUDGETS[name]
    else:
        return ceiling
    budget = int(os.getenv(name.upper() + "_MAX_NEW_TOKENS", default))
    if budget < 1:
        raise ValueError(f"{name} generation budget must be positive")
    return min(budget, ceiling)
