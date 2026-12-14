"""Pinned IRCoT participant graph with Q27 and the fixed local BM25 service."""

import dataclasses
import json
import sys
from copy import copy

from rsi_efficiency.benchmarks.hotpotqa import HotpotQA
from rsi_efficiency.common import ROOT
from rsi_efficiency.core import Action

H0_VERSION = "H0-HQA-chat-v2"


def execute(record, payload, context):
    source = ROOT / "external/harnesses/ircot"
    sys.path.insert(0, str(source))
    import _jsonnet
    import commaqa.execution.llm_qa_model as qa
    import commaqa.inference.ircot as official
    from commaqa.inference.data_instances import QuestionGenerationStep, StructuredDataInstance
    from commaqa.inference.model_search import SearchState
    from commaqa.inference.participant_qa import LLMQAParticipantModel

    cfg = json.loads(
        _jsonnet.evaluate_file(
            str(source / "base_configs/ircot_qa_codex_hotpotqa.jsonnet"),
            ext_vars={"RETRIEVER_HOST": "local", "RETRIEVER_PORT": "0"},
        )
    )
    benchmark = HotpotQA(top_k=6, max_chars=4000)
    task = benchmark.load(record, payload)
    benchmark.reset(task)
    from rsi_efficiency.h0.ircot_chat import generator_classes

    scope = {}
    reasoning_generator, final_generator = generator_classes(context, scope)
    official.GPT3Generator = reasoning_generator
    qa.GPT3Generator = final_generator

    class RetrievalResponse:
        ok = True

        def __init__(self, documents):
            self.documents = documents

        def json(self):
            return {
                "retrieval": [
                    {
                        "title": d["title"],
                        "paragraph_text": d["text"],
                        "id": d["page_id"],
                        "corpus_name": "hotpotqa",
                    }
                    for d in self.documents
                ]
            }

    def retrieve(url, params):
        docs = benchmark.step(Action("search", {"query": params["query_text"]}))["documents"]
        context.event("retrieval", query=params["query_text"], documents=docs)
        return RetrievalResponse(docs)

    official.safe_post_request = retrieve
    prompt_path = ROOT / "configs/h0/HQA.prompt.txt"
    if not prompt_path.exists():
        raise FileNotFoundError("Freeze official IRCoT prompt before executing tasks")
    prompt = prompt_path.read_text()
    official.read_prompt = lambda **kwargs: prompt
    qa.read_prompt = lambda **kwargs: prompt
    classes = {
        "retrieve_and_reset_paragraphs": official.RetrieveAndResetParagraphsParticipant,
        "step_by_step_cot_gen": official.StepByStepCOTGenParticipant,
        "step_by_step_exit_controller": official.StepByStepExitControllerParticipant,
        "copy_question": official.CopyQuestionParticipant,
        "llmqa": LLMQAParticipantModel,
        "answer_extractor": official.AnswerExtractor,
    }
    participants = {}
    for key, params in cfg["models"].items():
        params = dict(params)
        name = params.pop("name")
        participants[key] = classes[name](**params)
    data = StructuredDataInstance(
        {
            "qid": task.task_id,
            "question": task.prompt,
            "titles": [],
            "paras": [],
            "metadata": {},
            "generated_sentences": [],
        }
    )
    data.add_qgen(QuestionGenerationStep(question=task.prompt, score=0, participant="input"))
    state = SearchState(data, cfg["start_state"])
    try:
        for step in range(64):
            if state.next == cfg["end_state"]:
                break
            stage = state.next
            scope.update(
                stage="final" if stage == "answer_main_question" else "reasoning",
                question=state.data["question"],
                sentences=list(state.data.get("generated_sentences", [])),
            )
            context.public_state = {"question": scope["question"], "sentences": scope["sentences"]}
            if (context.workflow is not None or context.archive_event is not None) and stage in (
                "step_by_step_cot_reasoning_gen",
                "answer_main_question",
            ):
                context.public_state["native_question"] = (
                    state.data.get_last_question() if stage == "answer_main_question" else scope["question"]
                )
                context.public_state["paragraphs"] = [
                    official.para_to_text(title, paragraph, participants[stage].max_para_num_words)
                    for title, paragraph in zip(state.data["titles"], state.data["paras"], strict=True)
                ]
            prior = state
            state = participants[stage].query(state)
            if isinstance(state, list):
                if len(state) != 1:
                    raise RuntimeError("Unexpected IRCoT branch count")
                state = state[0]
            if context.workflow is not None and stage == "step_by_step_exit_controller":
                depth = len(prior.data["generated_sentences"]) if state.next == "step_by_step_bm25_retriever" else None
                context.workflow.decisions[-1].continuation_depth = depth
                bound = context.workflow.finish_after
                if depth is not None and bound is not None and depth >= bound:
                    exit_controller = copy(participants[stage])
                    exit_controller.max_num_sentences = bound
                    state = exit_controller.query(prior)
                    context.workflow.decisions[-1].forced_final = True
            context.event(
                "ircot_state", stage=stage, next=state.next, sentences=state.data.get("generated_sentences")
            )
        else:
            raise RuntimeError("IRCoT graph exceeded its bounded control steps")
        answer = state.data.get_last_answer()
        try:
            answer = json.loads(answer)
        except (json.JSONDecodeError, TypeError):
            pass
        return {
            "answer": answer,
            "evaluation": dataclasses.asdict(benchmark.evaluate(task, answer)),
            "h0_version": H0_VERSION,
            "official_entrypoint": "ircot_qa_codex_hotpotqa participant graph",
            "retriever": {"top_k": 6, "max_chars": 4000, "global_max_num_paras": 15, "max_sentences": 10},
        }
    finally:
        benchmark.close()
