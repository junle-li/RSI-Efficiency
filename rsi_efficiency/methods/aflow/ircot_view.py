"""Host-owned IRCoT request segments. Graphs select public indices, never rewrite the owner suffix."""

from dataclasses import dataclass
from functools import cache

from rsi_efficiency.common import ROOT
from rsi_efficiency.methods.aflow.views import CandidateError


@cache
def demonstrations() -> tuple[str, ...]:
    return tuple((ROOT / "configs/h0/HQA.prompt.txt").read_text().split("\n\n\n"))


@dataclass(frozen=True)
class Frame:
    examples: tuple[str, ...]
    paragraphs: tuple[str, ...]
    suffix: str
    original: str

    @classmethod
    def read(cls, text: str, question: str, paragraphs: tuple[str, ...]):
        examples = demonstrations()
        prefix = "\n\n\n".join(examples)
        divider = "\n\nQ: " + question + "\nA:"
        evidence = "\n\n".join(paragraphs)
        start = prefix + ("\n\n\n" + evidence if paragraphs else "")
        if not text.startswith(start):
            raise CandidateError("Request evidence differs from native retrieved paragraphs")
        before, marker, tail = text[len(start) :].partition(divider)
        if before.strip("\n") or not marker or "\n\n[Chat interface contract]\n" not in tail:
            raise CandidateError("Native IRCoT request boundary differs from its binding")
        return cls(examples, paragraphs, marker + tail, text)

    def view(self, examples, paragraphs) -> list[dict]:
        def select(source, indices):
            if indices is None:
                return source
            if (
                not isinstance(indices, list)
                or any(type(i) is not int or not 0 <= i < len(source) for i in indices)
                or len(set(indices)) != len(indices)
            ):
                raise CandidateError("Select distinct in-range public indices")
            return [source[i] for i in indices]

        chosen_examples, chosen_paragraphs = (
            select(self.examples, examples),
            select(self.paragraphs, paragraphs),
        )
        if tuple(chosen_examples) == self.examples and tuple(chosen_paragraphs) == self.paragraphs:
            return [{"role": "user", "content": self.original}]
        demos = "\n\n\n".join(chosen_examples)
        docs = "\n\n".join(chosen_paragraphs)
        return [{"role": "user", "content": "\n\n\n".join(x for x in (demos, docs) if x) + self.suffix}]
