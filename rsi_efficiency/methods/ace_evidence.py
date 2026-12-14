"""One generator trajectory per Reflector and content-versioned observations for the Curator."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from rsi_efficiency.common import digest, read_json
from rsi_efficiency.core import Observation
from rsi_efficiency.methods.episode_pairs import call_usage, public_events
from rsi_efficiency.methods.paired import Episode, confirmed_task_calls, public_goal
from rsi_efficiency.methods.prompt_policy import CONTRACT, bullet_id
from rsi_efficiency.methods.reflection_context import compact, excerpt
from rsi_efficiency.recovery import bind


def alias(domain, task):
    # Some native TAU identifiers encode the simulator scenario.
    return "task-" + digest(task)[:16] if domain == "TAU" else task


@dataclass
class TaskView:
    task: str
    text: str
    fields: dict
    summary: dict

    @classmethod
    def build(cls, domain, observation, episode, baseline, library):
        trial = observation.trial
        if (trial.task_id, trial.seed) != (baseline.task_id, baseline.seed):
            raise ValueError("Unpaired ACE generator evidence")
        task = alias(domain, trial.task_id)
        events = public_events(domain, observation)
        models = [e for e in events if e["event"] == "model"]
        observations = [e for e in events if e["event"] in ("environment_action", "appworld_execution")]
        goal = public_goal(domain, models, trial.task_id)
        result = trial.answer
        if domain == "TAU":
            result = models[-1].get("output") if models else None
        fields = {"goal": goal, "actual_result": result}
        if observations:
            fields["last_public_observation"] = observations[-1].get("observation")
        elif domain == "TAU":
            tools = [m for e in models[-1:] for m in e["messages"] if m["role"] == "tool"]
            if tools:
                fields["last_public_observation"] = tools[-1].get("content")
        # One address space. Point into existing event data when the same result occurs verbatim.
        text = "\n".join(compact(e) for e in ({"calls": call_usage(observation)}, *events))
        largest = max(models, key=lambda e: e["total_tokens"], default=None)
        key_call = None
        if largest:
            encoded = compact(largest)
            offset = text.find(encoded)
            key_call = {
                "stage": largest["stage"],
                "tokens": largest["total_tokens"],
                "offset": offset,
                "end": offset + len(encoded),
            }
        refs = {}
        for key, value in fields.items():
            encoded = compact(value)
            offset = text.rfind(encoded)
            if offset == -1:
                offset = len(text) + 1
                text += "\n" + encoded
            refs[key] = {
                "value": value if isinstance(value, str) else encoded,
                "offset": offset,
                "end": offset + len(encoded),
            }
        evidence = episode.evidence
        feedback = {
            k: trial.metrics[k]
            for k in ("instructions", "strict_all", "answer_em", "answer_f1")
            if k in trial.metrics
        }
        feedback.update(official_score=trial.quality, status=evidence["status"])
        if domain == "APP":
            feedback.update({k: v for k, v in evidence["outcome"].items() if k != "last_observation"})
        summary = {
            "task_id": task,
            "execution_seed": trial.seed,
            "task_contract": CONTRACT[domain],
            "environment_feedback": feedback,
            "trajectory_characters": len(text),
            "h0_quality": baseline.quality,
            "h0_tokens": baseline.tokens,
            "tokens": trial.total_tokens,
            "largest_task_call": key_call,
            "stages": evidence["stages"],
            "injected_entries": {i: library[i] for i in evidence["injected_ids"]},
            "injected_requests": evidence["injected_requests"],
            "citing_requests": evidence["citing_requests"],
        }
        if evidence["citation_gaps"]:
            summary["citation_gaps"] = evidence["citation_gaps"]
        return cls(task, text, refs, summary)

    def first(self, limit):
        result = {**self.summary, "environment_feedback": dict(self.summary["environment_feedback"])}
        for key, field in self.fields.items():
            preview = {
                "excerpt": excerpt(field["value"], max(32, limit)),
                "offset": field["offset"],
                "end": field["end"],
            }
            if key == "last_public_observation":
                result["environment_feedback"][key] = preview
            else:
                result[key] = preview
        return result


def usage_rows(domain: str, obs: Observation, episode: Episode, playbook, report=None, *, source):
    if not episode.evidence["injected_ids"]:
        return []
    # Bind the actor's full settled sequence. Regrading preserves its TASK receipts.
    # A partial list from a legacy import cannot name a separate execution.
    dispatches = [c.get("dispatch_id") for c in confirmed_task_calls(obs.trial).values()]
    identified = bool(dispatches) and all(isinstance(d, str) and d for d in dispatches)
    fallback = digest([domain, episode.task_id, episode.seed, obs.trace, episode.quality, episode.tokens])
    identity = digest([domain, episode.task_id, episode.seed, dispatches]) if identified else fallback
    library = {bullet_id(b): b for b in playbook.definition["bullets"]}
    tags = {r["id"]: r for r in report["bullet_tags"]} if report else {}
    return [
        {
            "trajectory": identity,
            "task_dispatch_ids": dispatches if identified else None,
            "public_trajectory": fallback,
            "task": alias(domain, episode.task_id),
            "seed": episode.seed,
            "quality": episode.quality,
            "tokens": episode.tokens,
            "version": bid,
            "content": library[bid],
            "injected": episode.evidence["injected_requests"][bid],
            "cited": episode.evidence["citing_requests"].get(bid, 0),
            **episode.evidence["citation_gaps"].get(bid, {}),
            "judgement": tags.get(bid),
            "source": source,
            "playbook": playbook.id,
        }
        for bid in episode.evidence["injected_ids"]
    ]


class UsageHistory:
    def __init__(self):
        self.rows = {}
        self.identified = set()

    def add(self, rows):
        for row in rows:
            key = row["trajectory"], row["version"]
            if row.get("task_dispatch_ids"):
                legacy = row["public_trajectory"], row["version"]
                self.identified.add(legacy)
                self.rows.pop(legacy, None)
            elif key in self.identified:
                # An unidentifiable copy cannot establish one more independent execution.
                continue
            previous = self.rows.get(key)
            if previous is None or previous["judgement"] is None and row["judgement"] is not None:
                self.rows[key] = row

    @classmethod
    def load(cls, directories: list[Path], rounds: int):
        history = cls()
        for directory in directories:
            for path in sorted((directory / "ace").glob("[0-9]*/usage.json")):
                if int(path.parent.name) <= rounds:
                    history.add(read_json(path))
        return history

    def counts(self):
        versions = {}
        for row in self.rows.values():
            version = versions.setdefault(
                row["version"],
                {
                    "content": row["content"],
                    "episodes": 0,
                    "legacy_fingerprint_episodes": 0,
                    "injected_requests": 0,
                    "observed_citations": 0,
                    "unobserved_outputs": 0,
                    "helpful": 0,
                    "harmful": 0,
                    "neutral": 0,
                    "examples": {},
                },
            )
            version["episodes"] += 1
            if not row.get("task_dispatch_ids"):
                version["legacy_fingerprint_episodes"] += 1
            version["injected_requests"] += row["injected"]
            version["observed_citations"] += row.get("observed_citations", row["cited"])
            version["unobserved_outputs"] += row.get("unobserved_outputs", 0)
            version["citing_requests"] = (
                None if version["unobserved_outputs"] else version["observed_citations"]
            )
            tag = row["judgement"]
            if tag:
                version[tag["tag"]] += 1
            example = {
                "trajectory": row["trajectory"],
                "playbook": row["playbook"],
                "source": row["source"],
                "task": row["task"],
                "seed": row["seed"],
                "quality": row["quality"],
                "tokens": row["tokens"],
                "injected": row["injected"],
                "cited": row["cited"],
                "evidence": tag["evidence"] if tag else "",
            }
            examples = version["examples"].setdefault(tag["tag"] if tag else "observed", [])
            examples.append(example)
            del examples[:-2]
        return versions


def freeze_request(folder, index, message, system):
    bind(folder / "requests" / f"{index:04d}.json", {"system": system, "message": message})
