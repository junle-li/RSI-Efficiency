"""Stage-specific chat transport for the unchanged IRCoT participant graph."""

import json

CONTINUATION = """Continue the CURRENT task's accepted reasoning by exactly ONE new sentence.
The native prompt above contains demonstrations and the current retrieved evidence.
The fields below identify the current question and the sentences already accepted.
Do not restart, restate or reproduce those sentences, the question, or the examples.
Write only the next reasoning sentence using the current evidence; it will be used
as the next retrieval query by IRCoT. If the evidence now establishes the answer,
the next sentence may be "The answer is <answer>." Do not output an entire solution,
headings, bullet lists, a Q:/A: prefix, or a separate explanation."""

FINAL = """This is IRCoT's FINAL answer_main_question stage, not a continuation step.
Answer the current question using the retrieved evidence and the native examples.
You may give the reasoning needed for the final answer. End with the native answer
expression "The answer is <answer>." Return one paragraph, without Q:/A: labels.
The one-next-sentence restriction of intermediate retrieval steps does not apply."""


def chat_messages(prompt, stage, question, sentences):
    if stage not in ("reasoning", "final"):
        raise ValueError("Unknown IRCoT generation stage")
    current = json.dumps(
        {"current_question": question, "accepted_reasoning_sentences": list(sentences)}, ensure_ascii=False
    )
    return [
        {
            "role": "user",
            "content": prompt
            + "\n\n[Chat interface contract]\n"
            + (CONTINUATION if stage == "reasoning" else FINAL)
            + "\n"
            + current,
        }
    ]


def generator_classes(context, scope):
    class Generator:
        stage = None

        def __init__(self, **kwargs):
            # Never send native newline stop to a provider with hidden reasoning.
            self.native_stop = kwargs.get("stop", ["\n"])

        def generate_text_sequence(self, prompt):
            if scope.get("stage") != self.stage:
                raise ValueError("IRCoT generator and participant stage disagree")
            messages = chat_messages(prompt, self.stage, scope["question"], scope["sentences"])
            result = context.complete(messages, stage=self.stage, temperature=0)
            text = result["data"]["choices"][0]["message"].get("content") or ""
            # Native StepByStepCOTGenParticipant still selects its first spaCy
            # sentence. Final QA keeps the full visible answer for its extractor.
            answer = text.strip()
            if self.stage == "final":
                # Native AnswerExtractor uses a non-DOTALL regex; preserve every
                # visible word while allowing its existing answer marker to match.
                answer = " ".join(answer.splitlines())
            context.event(
                "ircot_chat_generation",
                stage=self.stage,
                answer=answer,
                request_id=result["request_id"],
                native_stop_sent=False,
            )
            return [(answer, 0.0)]

    class ReasoningGenerator(Generator):
        stage = "reasoning"

    class FinalGenerator(Generator):
        stage = "final"

    return ReasoningGenerator, FinalGenerator
