"""Pure public-view operations. Loaded inside the candidate namespace."""

import re


def explicit_format(messages):
    text = messages[-1]["content"].lower()
    if any(word in text for word in ("at least", "minimum", "explain", "justify", "essay", "paragraph")):
        return ""
    options = any(s in text for s in ("one of the following options", "answer with one of", "choose one of"))
    lines = any(s in text for s in ("new line", "newline", "separate line", "single space"))
    if options == lines:
        return ""
    return "options" if options else "layout"


def hint(messages, instruction):
    result = [dict(m) for m in messages]
    if not instruction:
        return result
    # Preserve the content and placement of the active tool result and all IDs.
    i = (
        0
        if result[0]["role"] == "system"
        else next(i for i in reversed(range(len(result))) if result[i]["role"] == "user")
    )
    if isinstance(result[i]["content"], str):
        result[i]["content"] += "\n\n" + instruction
    return result


def evidence_view(messages):
    """Remove identical Wikipedia records only within the current IRCoT example."""
    text = messages[-1]["content"]
    sections = text.split("\n\n")
    titles = set()
    out = []
    # IRCoT ends each demonstration with Q:/A:. Scope equality to one example.
    for part in sections:
        if part.startswith("Wikipedia Title:") and part in titles:
            continue
        if part.startswith("Wikipedia Title:"):
            titles.add(part)
        else:
            titles.clear()
        out.append(part)
    return [{**messages[-1], "content": "\n\n".join(out)}]


def focus_evidence(messages, state, events):
    """Rank current evidence, keeping every paragraph verbatim for later hops."""
    question = state.get("question")
    text = messages[-1].get("content")
    if not question or not isinstance(text, str):
        return messages
    before, marker, after = text.rpartition("\n\nQ: " + question + "\nA:")
    if not marker:
        return messages
    demonstrations, gap, context = before.rpartition("\n\n\n")
    docs = context.split("\n\n")
    public_titles = {
        doc["title"].casefold()
        for event in events
        if event.get("event") == "retrieval"
        for doc in event.get("documents", [])
    }
    title_prefix = "Wikipedia Title: "
    if not all(doc.startswith(title_prefix) for doc in docs):
        return messages
    paragraphs = [doc[len(title_prefix) :].partition("\n") for doc in docs]
    if not all(body and title.casefold() in public_titles for title, _, body in paragraphs):
        return messages

    def words(value):
        return " " + " ".join(re.findall(r"\w+", value.casefold())) + " "

    titles = [words(title) for title, _, _ in paragraphs]
    signal = words(question + " " + " ".join(state.get("sentences", [])))
    direct = {i for i, title in enumerate(titles) if title.strip() and title in signal}
    if not direct:
        return messages
    anchors = [words(paragraphs[i][2]) for i in direct]
    linked = {i for i, title in enumerate(titles) if title.strip() and any(title in body for body in anchors)}
    order = sorted(range(len(docs)), key=lambda i: (i not in direct, i not in direct and i not in linked))
    value = demonstrations + gap + "\n\n".join(docs[i] for i in order) + marker + after
    return messages[:-1] + [{**messages[-1], "content": value}]


def constraints(messages):
    """Observable requirements only. Multiple constraints can hold simultaneously."""
    text = messages[-1]["content"].casefold()
    patterns = {
        "length_floor": r"\bat least\b|\bminimum\b|\bno (?:fewer|less) than\b",
        "explanation": r"\b(explain|justify|essay|paragraphs?|reasons?|story|poem)\b",
        "count": r"\b(exactly|words?|sentences?|times|characters?|letters?)\b",
        "lexical": r"\b(include|exclude|contain|without|avoid|start|end|uppercase|lowercase|vowels?)\b",
        "structure": r"\b(json|list|lines?|bullet|format|table|sections?|sequence|order)\b",
        "answer_only": r"\b(only|nothing else|one of|choose|just the)\b",
    }
    return [key for key, pattern in patterns.items() if re.search(pattern, text)]


def answer_path(messages, path):
    guides = {
        "native": "",
        "direct": "Give the requested answer directly. Preserve every stated constraint.",
        "counted": "Plan the required counts before writing. Meet each bound and omit optional text.",
        "structured": "Use the requested structure directly, including every required item and no extra framing.",
        "developed": "Provide the full requested development and meet all length requirements. Omit optional framing.",
    }
    return hint(messages, guides[path])


def context(examples, paragraphs):
    return {"examples": examples, "paragraphs": paragraphs}


def finish_after(view, n):
    return {"view": view, "finish_after": n}
