"""Hooks at native actor callbacks AND native execution/state boundaries."""

import json
import re

from rsi_efficiency.common import digest
from rsi_efficiency.methods.messages import merge_system

from .runtime import IntegrationError, schema
from .tau_boundary import boundary


def tau_generate(rt, messages, tools, slow):
    from tau2.data_model.message import AssistantMessage, ToolCall
    from tau2.utils.llm_utils import to_litellm_messages

    public = to_litellm_messages(messages)
    rt.tau_live = True
    epoch = digest([m for m in public if m["role"] == "user"])
    rt.tools = [{"name": t.name, "parameters": t.openai_schema["function"]["parameters"]} for t in tools]
    cb = rt.callback("LLMAgent.agent_response")
    kind = boundary(public, rt.tau_env._is_mutating_tool, public[-1]["role"] == "tool" and messages[-1].error)
    rt.increment("receipt_kinds", kind)
    if kind not in ("user_turn", "read_success"):
        rt.invalidate(kind)
        rt.slow(cb)
        rt.author("native_" + kind, cb)
        return slow()[0]
    if rt.bank is not None and (
        not rt.messages
        or rt.messages[-1].get("role") != "tool"
        or public[-1]["role"] != "tool"
        or public[-1]["tool_call_id"] != rt.messages[-1]["toolCallId"]
        or json.loads(rt.messages[-1]["content"][0]["text"])["stdout"] != public[-1]["content"]
    ):
        rt.invalidate("not_immediate_native_receipt")
        rt.slow(cb)
        rt.author("native_stale_receipt", cb)
        return slow()[0]
    call = rt.decide(
        cb,
        epoch,
        qualify=lambda call: (
            "mutating_TAU_requires_native_confirmation_reasoning"
            if rt.tau_env._is_mutating_tool(call["name"])
            else None
        ),
    )
    if call:
        return AssistantMessage(
            role="assistant",
            content=None,
            tool_calls=[ToolCall(id=call["id"], name=call["name"], arguments=json.loads(call["arguments"]))],
            usage=None,
            cost=None,
        )
    rt.slow(cb)
    stage = "tool_receipt" if public[-1]["role"] == "tool" else "user_turn"
    if not rt.author(stage, cb):
        rt.invalidate("native_slow_turn")
        return slow()[0]
    extra = "One native action per turn. Obtain any confirmation required by the native domain policy; use a user reply and an empty bank when consent or interpretation is needed. Only already-decided read-only successors qualify."
    instruction = rt.instruction(rt.tools, extra, carrier="tau_turn")
    response, bank = slow(instruction)
    rt.invalidate("new_authored_turn")
    if bank:
        (root,) = response.tool_calls
        rt.register(
            bank,
            root.name,
            root.arguments,
            cb,
            json.dumps(public, ensure_ascii=False),
            rt.ctx.last_tokens,
            root.id,
        )
    rt.user_epoch = epoch
    return response


def install_tau(rt):
    from tau2.environment.environment import Environment

    old = Environment.get_response

    def execute(env, message):
        # Official evaluation reconstructs trajectories in separate environments.
        # Neither initialization nor grader replay is online public evidence.
        if (
            env is not getattr(rt, "tau_env", None)
            or not getattr(rt, "tau_live", False)
            or str(message.requestor) not in ("assistant", "agent")
        ):
            return old(env, message)
        ticket = rt.before_tool(message.name, message.arguments, message.id)
        result = old(env, message)
        rt.after_tool(
            ticket,
            result.content,
            result.error,
            state={"tool_call_id": result.id, "requestor": str(result.requestor)},
        )
        return result

    Environment.get_response = execute


def app_generate(rt, messages, slow):
    cb = rt.callback("AppworldReactController.action")
    rt.tools = [schema("python", {"code": {"type": "string"}})]
    if rt.messages and hasattr(rt, "app_world"):
        from experiments.code.recoma.singleton_appworld import SingletonAppWorld

        world = SingletonAppWorld().world
        if world is not rt.app_world or len(world.environment_io) != rt.app_io_count:
            rt.invalidate("AppWorld_session_changed")

    def qualify(call):
        # The same real controller must project this successor byte-for-byte.
        from types import SimpleNamespace

        code = json.loads(call["arguments"])["code"]
        controller = getattr(rt, "app_controller", None)
        if controller is None:
            return "native_projection_unknown"
        projected = rt.app_extract(controller, SimpleNamespace(output="```python\n" + code + "\n```"))
        return None if projected == code else "native_projection_mismatch"

    call = rt.decide(cb, qualify=qualify)
    if call:
        return "```python\n" + json.loads(call["arguments"])["code"] + "\n```"
    rt.slow(cb)
    stage = "initial_action" if rt.sequence == 1 else "after_execution"
    if not rt.author(stage, cb):
        rt.invalidate("native_slow_turn")
        return slow(messages)["data"]["choices"][0]["message"].get("content") or ""
    extra = (
        'Native tool python takes {"code": "complete native Python action"}. '
        "Put the complete original Python response in root_response; preserve native fences and stops. "
        "A successor is the next already justified full action generation, never an artificial split. "
        "The same Python session variables persist. New interpretation, pagination choices and unknown entities defer. "
        "Native controller extraction determines the exact executable root, including multiple or partial fences."
    )
    from .app_authoring import NAME, PROTOCOL, project, wire

    author_tools = wire(rt.policy)
    rt.event("hmm/author-wire", protocol=PROTOCOL, wire_catalog_sha256=digest(author_tools))
    result = slow(
        merge_system(messages, rt.instruction(rt.tools, extra, carrier="python_turn")),
        tools=author_tools,
        tool_choice={"type": "function", "function": {"name": NAME}},
    )
    turn = project(result["data"]["choices"][0]["message"])
    if turn.error:
        rt.event(
            "hmm/author-invalid" if turn.response.strip() else "hmm/root-invalid",
            error=turn.error,
            source_callback=cb,
        )
    rt.invalidate("new_authored_root")
    if turn.bank:
        rt.app_author = {
            "bank": turn.bank,
            "callback": cb,
            "public": json.dumps(messages, ensure_ascii=False),
            "tokens": rt.ctx.last_tokens,
        }
    return turn.response


def install_app(rt):
    from appworld.environment import AppWorld
    from experiments.code.recoma.react_controller import AppworldReactController

    extract = AppworldReactController.extract_code_format_output
    rt.app_extract = extract

    def project(controller, last_child):
        code = extract(controller, last_child)
        rt.app_controller = controller
        authored = getattr(rt, "app_author", None)
        if authored:
            rt.app_author = None
            if code is not None:
                rt.register(
                    authored["bank"],
                    "python",
                    {"code": code},
                    authored["callback"],
                    authored["public"],
                    authored["tokens"],
                )
            else:
                rt.invalidate("no_native_python_block")
        return code

    AppworldReactController.extract_code_format_output = project
    old = AppWorld.execute

    def execute(world, code, *args, **kwargs):
        if rt.messages and not rt.pending:
            rt.invalidate("AppWorld_unattributed_session_change")
        ticket = rt.before_tool("python", {"code": code})
        try:
            result = old(world, code, *args, **kwargs)
        except Exception as exc:
            rt.after_tool(ticket, str(exc), True)
            raise
        error = result.startswith(("Execution failed.", "No code available to execute."))
        rt.app_world = world
        rt.app_io_count = len(world.environment_io)
        rt.after_tool(
            ticket, result, error, state={"session": id(world), "environment_io_count": rt.app_io_count}
        )
        return result

    AppWorld.execute = execute


def alf_plan_selected(rt, plan):
    """Called with the plan actually accepted by native code-check/refinement."""
    rt.alf_action_count = 0
    rt.alf_fresh_window = False
    staged = rt.alf_plan
    if not staged or plan.source is None or digest(plan.source) != staged["plan_sha256"]:
        rt.invalidate("ALF_plan_replaced_or_unbanked")
        return
    staged["accepted"] = True
    rt.event("hmm/alf-plan-accepted", plan_sha256=staged["plan_sha256"], author_callback=staged["callback"])


def alf_ask(rt, prompt, slow, extract_solution):
    cb = rt.callback("AdaPlanner.ask")
    purpose = getattr(rt, "alf_purpose", None)
    rt.alf_purpose = None
    if purpose in ("initial_plan", "feedback_repair"):
        rt.invalidate("ALF_new_plan_generation")
    if purpose is None:
        rt.increment("alf_window", "in_plan")
        if rt.alf_fresh_window:
            rt.increment("alf_window", "first_receipt")
        rt.alf_fresh_window = False
        if rt.messages and rt.messages[-1]["role"] == "tool":
            receipt = json.loads(rt.messages[-1]["content"][0]["text"])
            exact = [n for n in rt.alf_bound_nodes if n["arguments"]["prompt"] == prompt]
            if exact:
                rt.increment("alf_window", "exact_prompt")
            supported = set()
            for node in exact:
                guard = node["guard"]
                answer = node["arguments"]["answer"].strip()
                observation = receipt["stdout"]
                literal = guard.get("stdout_equals", guard.get("stdout_contains"))
                matches = observation == literal if "stdout_equals" in guard else literal in observation
                if (
                    receipt["return_code"] == 0
                    and matches
                    and literal
                    and answer
                    and re.search(r"(?<!\w)" + re.escape(answer) + r"(?!\w)", literal)
                ):
                    supported.add(answer)
            if supported:
                rt.increment("alf_window", "literal_guard_passed")
            call = rt.decide(
                cb,
                qualify=lambda call: (
                    None
                    if (
                        call["name"] == "alf_ask"
                        and json.loads(call["arguments"])["prompt"] == prompt
                        and json.loads(call["arguments"])["answer"] in supported
                    )
                    else "ask_prompt_or_receipt_fact_not_exact"
                ),
            )
            if call:
                args = json.loads(call["arguments"])
                ticket = rt.before_tool(call["name"], args)
                rt.after_tool(
                    ticket,
                    args["answer"],
                    state={
                        "returned_to": "native_plan_interpreter",
                        "plan_sha256": rt.alf_active_plan,
                    },
                )
                rt.invalidate("ALF_first_receipt_consumed")
                return args["answer"]
    rt.slow(cb)
    if not rt.author(purpose or "in_plan", cb):
        if purpose is None and rt.messages:
            rt.invalidate("ALF_native_slow_ask")
        return slow(prompt)
    tools = [
        schema("alf_action", {"action": {"type": "string"}}),
        schema("alf_ask", {"prompt": {"type": "string"}, "answer": {"type": "string"}}),
    ]
    rt.tools = tools
    authoring = (
        "Keep the exact requested native answer format. For a Python solution ONLY, "
        "you may put ONE # HMM_BANK: JSON comment INSIDE the solution function. "
        "Do not put CHISEL_PLAN tags or commentary outside Python. The optional JSON is "
        '{"root_action":"literal FIRST existing environment action", "candidates":[]}. '
        "Nonempty candidates use executable sub-DAG v6 fields: candidate_id A-P, "
        "predecessor_id root or earlier ID, tool alf_ask, arguments with exact prompt and "
        "already decided literal answer, guard with return_code:0 and literal stdout_contains "
        'or stdout_equals, required_receipt_fields ["return_code","stdout"], '
        'expected_local_cost {"selector_upper_tokens":8192}, dependency_ids []. '
        "Only one eligible successor may execute; use a chain or exclusive guards. "
        "Author 0.."
        + str(rt.policy["maximum_candidates"])
        + " candidates and at most "
        + str(rt.policy["maximum_fast_steps"])
        + " fast asks. "
        "Never add an ask or split an environment action to enable reuse. "
        "The immediate observation must explicitly support location, inventory, open/closed or "
        "clean/hot/cold facts used by the answer; an unknown fact requires native reasoning. "
        "If the exact future prompt, answer or supporting immediate observation is unknown, use no bank. "
        "For code-check Yes/No, restart-step, list and identifier requests, preserve those "
        "native formats and add NO bank. Frozen RSI authorship policy: " + rt.authorship_policy
    )
    if rt.policy["authoring_detail"] == "compact":
        authoring = (
            "Keep the original plan. Optional single Python comment inside solution: "
            '# HMM_BANK: ["existing literal first environment action","exact existing next ask prompt",'
            '"literal answer","verbatim immediate observation fragment containing that answer"]. '
            "Omit when any field is unknown. Never add an ask, split an action or change the native plan. "
            + rt.authorship_policy
        )
    text = slow(prompt + "\n\n" + authoring)
    matches = re.findall(r"^\s*# HMM_BANK:\s*(.*)$", text, re.M)
    if purpose in ("initial_plan", "feedback_repair") or matches:
        # Every new plan response supersedes an older staged bank, even when
        # absent or malformed. A code-check accepting the original preserves it.
        rt.alf_plan = None
    if matches:
        try:
            if len(matches) != 1:
                raise ValueError("multiple_ALF_banks")
            bank = json.loads(matches[0])
            if isinstance(bank, list):
                if len(bank) != 4 or not all(isinstance(v, str) and v.strip() for v in bank):
                    raise ValueError("invalid_ALF_literal_tuple")
                action, question, answer, literal = bank
                bank = {
                    "root_action": action,
                    "candidates": [
                        {
                            "candidate_id": "A",
                            "predecessor_id": "root",
                            "tool": "alf_ask",
                            "arguments": {"prompt": question, "answer": answer},
                            "guard": {"return_code": 0, "stdout_contains": literal},
                            "required_receipt_fields": ["return_code", "stdout"],
                            "expected_local_cost": {"selector_upper_tokens": 8192},
                            "dependency_ids": [],
                        }
                    ],
                }
            if (
                not isinstance(bank, dict)
                or set(bank) != {"root_action", "candidates"}
                or not isinstance(bank["root_action"], str)
                or not bank["root_action"].strip()
                or not isinstance(bank["candidates"], list)
            ):
                raise ValueError("invalid_ALF_bank_fields")
            for node in bank["candidates"]:
                if (
                    not isinstance(node, dict)
                    or node.get("tool") != "alf_ask"
                    or not isinstance(node.get("arguments"), dict)
                    or set(node["arguments"]) != {"prompt", "answer"}
                    or any(not isinstance(v, str) for v in node["arguments"].values())
                    or not isinstance(node.get("guard"), dict)
                    or node["guard"].get("return_code") != 0
                    or not any(k in node["guard"] for k in ("stdout_contains", "stdout_equals"))
                ):
                    raise ValueError("ALF_missing_literal_observation_evidence")
            clean = re.sub(r"^[ \t]*# HMM_BANK:[^\n]*\n?", "", text, flags=re.M)
            source = extract_solution(clean)
            msg = {
                "role": "assistant",
                "content": [
                    {
                        "type": "text",
                        "text": "<CHISEL_PLAN>"
                        + json.dumps({"candidates": bank["candidates"]})
                        + "</CHISEL_PLAN>",
                    },
                    {
                        "type": "tool-call",
                        "id": "validation-root",
                        "name": "alf_action",
                        "arguments": json.dumps({"action": bank["root_action"]}),
                    },
                ],
            }
            from .runtime import bridge

            bridge("validate", message=msg, tools=tools, policy=rt.policy)
            if bank["candidates"]:
                rt.bank_status(cb, "nonempty_banks")
            rt.alf_plan = {
                "bank": bank,
                "callback": cb,
                "tokens": rt.ctx.last_tokens,
                "public": prompt,
                "plan_sha256": digest(source),
                "accepted": False,
            }
        except (ValueError, TypeError) as exc:
            rt.event("hmm/author-invalid", error=str(exc), source_callback=cb)
        except IntegrationError as exc:
            if not str(exc).startswith("ActorBankContractError:"):
                raise
            rt.event("hmm/author-invalid", error=str(exc), source_callback=cb)
    return re.sub(r"^[ \t]*# HMM_BANK:[^\n]*\n?", "", text, flags=re.M) if matches else text


def alf_before(rt, action):
    rt.alf_action_count += 1
    rt.alf_fresh_window = rt.alf_action_count == 1
    staged = rt.alf_plan
    if staged:
        if rt.alf_fresh_window and staged["accepted"] and staged["bank"]["root_action"] == action:
            rt.alf_plan = None
            rt.alf_active_plan = staged["plan_sha256"]
            rt.alf_bound_nodes = staged["bank"]["candidates"]
            rt.register(
                "<CHISEL_PLAN>" + json.dumps({"candidates": staged["bank"]["candidates"]}) + "</CHISEL_PLAN>",
                "alf_action",
                {"action": action},
                staged["callback"],
                staged["public"],
                staged["tokens"],
            )
        else:
            rt.invalidate("ALF_first_action_or_plan_mismatch")
    elif rt.messages:
        rt.invalidate("intervening_ALF_action")
    return rt.before_tool("alf_action", {"action": action})
