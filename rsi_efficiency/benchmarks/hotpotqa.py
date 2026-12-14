import importlib.util
import re
import sqlite3
from pathlib import Path

from rsi_efficiency.benchmarks.base import BaseBenchmark
from rsi_efficiency.common import ROOT
from rsi_efficiency.core import Evaluation


class HotpotQA(BaseBenchmark):
    benchmark_id = "HQA"

    def __init__(self, index=None, top_k=5, max_chars=4000):
        self.index = Path(index or ROOT / "data/resources/HQA/index/abstracts.sqlite")
        self.top_k = top_k
        self.max_chars = max_chars
        self.db = None
        spec = importlib.util.spec_from_file_location(
            "rsi_hotpot_official", ROOT / "external/benchmarks/hotpotqa/hotpot_evaluate_v1.py"
        )
        self.evaluator = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.evaluator)

    def reset(self, task):
        self.close()
        self.db = sqlite3.connect(self.index.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
        self.db.execute("PRAGMA query_only=ON")
        return {"question": task.prompt, "retrieval": "Wikipedia 2017 official fullwiki abstracts; BM25"}

    def step(self, action):
        if action.name == "search":
            words = re.findall(r"\w+", action.arguments["query"], flags=re.UNICODE)[:40]
            if not words:
                return {"documents": []}
            query = " OR ".join('"' + w + '"' for w in words)
            rows = self.db.execute(
                "SELECT page_id,title,text,bm25(documents) FROM documents WHERE documents MATCH ? ORDER BY bm25(documents) LIMIT ?",
                (query, self.top_k),
            ).fetchall()
            return {
                "documents": [
                    {"page_id": r[0], "title": r[1], "text": r[2][: self.max_chars], "bm25": r[3]}
                    for r in rows
                ]
            }
        if action.name == "lookup":
            title = action.arguments["title"]
            query = 'title : "' + title.replace('"', '""') + '"'
            rows = self.db.execute(
                "SELECT page_id,title,text FROM documents WHERE documents MATCH ? AND title=? LIMIT 1",
                (query, title),
            ).fetchall()
            return {
                "documents": [{"page_id": r[0], "title": r[1], "text": r[2][: self.max_chars]} for r in rows]
            }
        raise ValueError("Unknown retrieval tool")

    def evaluate(self, task, answer):
        gold = task.private["payload"]["answer"]
        prediction = answer.get("answer", "") if isinstance(answer, dict) else str(answer)
        em = float(self.evaluator.exact_match_score(prediction, gold))
        f1, precision, recall = self.evaluator.f1_score(prediction, gold)
        return Evaluation(
            float(em),
            {"answer_em": em, "answer_f1": f1, "precision": precision, "recall": recall},
            "official hotpot_evaluate_v1.py; answer EM primary, F1 auxiliary",
        )

    def close(self):
        if self.db is not None:
            self.db.close()
            self.db = None
