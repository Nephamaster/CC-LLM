"""RagID with raw upstream answer parsers and a local, offline generator."""

import ast
from pathlib import Path


def _functions(path, names):
    """Load just these functions from the trusted RagID checkout, without its API clients."""
    module = ast.parse(path.read_text(encoding="utf-8-sig"))
    module.body = [f for f in module.body if isinstance(f, ast.FunctionDef) and f.name in names]
    if len(module.body) != len(names):
        raise ValueError(f"Missing RagID functions in {path}")
    env = {}
    exec(compile(module, str(path), "exec"), env)
    return tuple(env[n] for n in names)


def parser_functions(repo):
    return _functions(Path(repo) / "tools/fileOperationTools.py",
                      ("getPredResult", "getFormatFewShotCommentResult"))


def prompt_functions(repo):
    """Bind the current query and feedback per §4, without leaking them into the demos."""
    path = Path(repo) / "cscStrategy.py"
    correct, judge = _functions(path, ("getPromptFromExamples", "getCommentFromDiscriminator"))
    templates = {}
    for fn in ast.parse(path.read_text(encoding="utf-8-sig")).body:
        if isinstance(fn, ast.FunctionDef) and fn.name in (correct.__name__, judge.__name__):
            for stmt in fn.body:
                if isinstance(stmt, ast.Assign) and any(getattr(x, "id", "") == "query_prompt" for x in stmt.targets):
                    templates[fn.name] = ast.literal_eval(stmt.value)

    def proposal(src, demos, previous, feedback):
        chat = correct(src, "", list(demos), "", True, True)
        chat[-1]["content"] = templates[correct.__name__].format(src, len(src), previous, feedback)
        return chat

    def discriminator(src, candidate):
        chat = judge(src, candidate)
        # The original template loop shadows its query argument with the last demo.
        chat[-1]["content"] = templates[judge.__name__].format(src, len(src), candidate, len(candidate))
        return chat

    return proposal, discriminator


def predictor(repo, generate, pool, neighbors):
    parse, decide = parser_functions(repo)
    propose, judge = prompt_functions(repo)

    def predict(rows):
        answers = [dict(neighbors=neighbors[r["id"]], rounds=[], accepted=False) for r in rows]
        pending = list(range(len(rows)))
        for _ in range(5):
            if not pending:
                break
            chats = []
            for i in pending:
                state = answers[i]
                last = state["rounds"][-1] if state["rounds"] else {}
                demos = [pool[j] for j in state["neighbors"]]
                chats.append(propose(rows[i]["src"], demos, last.get("proposal", ""), last.get("comment", "")))
            generated = generate(chats, 512)
            candidates = [parse(g["text"]) for g in generated]
            judgments = generate([judge(rows[i]["src"], p) for i, p in zip(pending, candidates, strict=True)], 160)
            retry = []
            for i, answer, p, judgment in zip(pending, generated, candidates, judgments, strict=True):
                passed, feedback = decide(judgment["text"], rows[i]["src"], p)
                state = answers[i]
                state["rounds"].append(dict(correction=answer, proposal=p, judge=judgment,
                                            comment=feedback, discriminator_pass=passed))
                if passed:
                    state.update(predict_raw=p, accepted=True)
                else:
                    retry.append(i)
            pending = retry
        for i in pending:
            answers[i]["predict_raw"] = rows[i]["src"]
        return answers

    return predict
