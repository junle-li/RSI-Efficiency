"""Chat response binding for pinned AdaPlanner; no provider or environment IO."""

import ast
import dataclasses
import re
import sys
import textwrap


class EpisodeStepLimit(BaseException):
    """End the episode past the notebook's recoverable plan exceptions."""


class PlanFormatError(ValueError):
    pass


def extract_solution(reply, *, allow_prose=False):
    """Accept one Python module or function body, never guess between blocks."""
    text = reply.strip()
    if "```" in text:
        blocks = list(re.finditer(r"^```(?:python|py)?[ \t]*\n(.*?)^```[ \t]*$", text, re.M | re.S | re.I))
        if len(blocks) != 1 or text.count("```") != 2:
            raise PlanFormatError("Expected exactly one explicitly delimited Python code block")
        block = blocks[0]
        if not allow_prose and (text[: block.start()].strip() or text[block.end() :].strip()):
            raise PlanFormatError("Explanatory text outside the Python block is ambiguous")
        text = block.group(1)
    text = textwrap.dedent(text).strip()
    if not text:
        raise PlanFormatError("Empty solution")
    # A body containing return/break is parsed only after wrapping in its function.
    try:
        module = ast.parse(text)
    except SyntaxError:
        module = None
    if module is not None and any(
        isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) for n in module.body
    ):
        source = text
    else:
        source = "def solution(agent, start_from=1):\n" + textwrap.indent(text, "    ")
    validate_solution(source)
    return source


def validate_solution(source, *, restored=False):
    try:
        tree = ast.parse(source, filename="<adaplanner_solution>")
        compile(tree, "<adaplanner_solution>", "exec")
    except (SyntaxError, ValueError) as exc:
        raise PlanFormatError("Invalid Python solution: " + str(exc)) from exc
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        raise PlanFormatError("Only one solution function is executable")
    fn = tree.body[0]
    args = fn.args
    names = [a.arg for a in args.args]
    if (
        fn.name != "solution"
        or fn.decorator_list
        or fn.returns
        or args.posonlyargs
        or args.vararg
        or args.kwarg
        or args.kwonlyargs
        or any(a.annotation for a in args.args)
        or names[:2] != ["agent", "start_from"]
        or (not restored and names != ["agent", "start_from"])
        or len(args.defaults) != len(names) - 1
    ):
        raise PlanFormatError("Expected solution(agent, start_from=1) without decorators/annotations")
    try:
        defaults = [ast.literal_eval(d) for d in args.defaults]
    except (ValueError, TypeError) as exc:
        raise PlanFormatError("Executable function defaults are forbidden") from exc
    if defaults[0] != 1:
        raise PlanFormatError("The default starting step must remain 1")
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal, ast.ClassDef)):
            raise PlanFormatError("Plan contains unsupported host access")
        if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            raise PlanFormatError("Private attribute access denied")
        if isinstance(node, ast.Name) and node.id.startswith("__"):
            raise PlanFormatError("Private name access denied")
        if isinstance(node, ast.Name) and node.id in {
            "open",
            "eval",
            "exec",
            "compile",
            "getattr",
            "setattr",
            "delattr",
            "globals",
            "locals",
            "vars",
            "input",
            "breakpoint",
        }:
            raise PlanFormatError("Host/reflection operation denied")
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node is not fn:
            raise PlanFormatError("Additional function definitions are ambiguous")
        if isinstance(node, ast.Expr) and not (
            isinstance(node.value, ast.Call)
            or isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str)
        ):
            raise PlanFormatError("Unexplained expression in solution")
    return tree


@dataclasses.dataclass(frozen=True)
class Plan:
    raw: str
    source: str | None
    error: str | None = None

    @property
    def display(self):
        return self.source if self.source is not None else self.raw

    def require_source(self):
        if self.error:
            raise PlanFormatError(self.error)
        return self.source


def parse_plan(reply, *, allow_prose=False):
    try:
        return Plan(reply, extract_solution(reply, allow_prose=allow_prose))
    except PlanFormatError as exc:
        return Plan(reply, None, str(exc))


CHECK_CONTRACT = """\n\nChat response contract (Yes means syntax errors ARE present):
Return [Decision] followed by exactly Yes or No.
If Yes, return [Revised code] followed by one complete solution(agent, start_from=1)
function, either raw Python or one python code fence. If No, omit revised code.
Do not include explanations or multiple alternative programs."""


def checked_plan(reply, original):
    """Also accepts the old prompt's unmarked, explicit Yes/No response."""
    match = re.fullmatch(
        r"\s*(?:\[Decision\]\s*)?(Yes|No)[.!]?\s*"
        r"(?:\[Revised code\]\s*(.*))?",
        reply,
        re.S | re.I,
    )
    if not match:
        raise PlanFormatError("Code check requires an unambiguous Yes/No and optional [Revised code]")
    decision, revised = match.groups()
    if decision.lower() == "yes":
        if not revised or not revised.strip():
            raise PlanFormatError("Yes requires revised code")
        return Plan(reply, extract_solution(revised))
    if revised and revised.strip():
        # Older prompt asked for code even after No; only a byte/AST equivalent
        # program is consistent with "no syntax changes needed".
        code = extract_solution(revised)
        if original.source is None or ast.dump(ast.parse(code)) != ast.dump(ast.parse(original.source)):
            raise PlanFormatError("No conflicts with the supplied revised program")
    return original


def restore_checkpoint(source, checkpoint):
    """Keep native default-argument restoration, using literal AST values."""
    tree = validate_solution(source)
    fn = tree.body[0]
    for name, value in (checkpoint or {}).items():
        if name in ("agent", "start_from"):
            continue
        if not isinstance(name, str) or not name.isidentifier() or name.startswith("_"):
            raise PlanFormatError("Unsupported checkpoint variable name")

        def literal(v):
            if type(v) in (str, int, float, bool, type(None), bytes):
                return
            if type(v) in (list, tuple, set, dict):
                for item in list(v.items()) if type(v) is dict else v:
                    literal(item)
                return
            raise PlanFormatError("Non-literal checkpoint variable: " + name)

        literal(value)
        try:
            expression = ast.parse(repr(value), mode="eval").body
            ast.literal_eval(expression)
        except (SyntaxError, ValueError) as exc:
            raise PlanFormatError("Unrepresentable checkpoint variable: " + name) from exc
        fn.args.args.append(ast.arg(arg=name))
        fn.args.defaults.append(expression)
    result = ast.unparse(ast.fix_missing_locations(tree))
    validate_solution(result, restored=True)
    return result


def run_episode(ns, ask, execute_plan, event, *, on_plan, render_prompt, at_step_limit):
    """Spend model calls only on plans and restart steps the episode can use."""
    description, task_name = ns["start_episode"](ns["env"])
    receptacles, task = ns["extract_receptacles_and_task"](description)
    examples = {
        "pick_two_obj": "puttwo_example",
        "look_at_obj": "examine_example",
        "pick_and_place": "simple_example",
        "pick_clean_then_place": "clean_example",
        "pick_heat_then_place": "heat_example",
        "pick_cool_then_place": "cool_example",
    }
    example = next(ns[value] for key, value in examples.items() if task_name.startswith(key))
    agent = ns["Agent"](receptacles)

    def render(template, **values):
        for key, value in values.items():
            template = template.replace("<" + key + ">", str(value))
        return template

    def generate(template, purpose, *, suffix="", **values):
        event("adaplanner_response_contract", purpose=purpose)
        return ask(render_prompt(template, purpose, values, render) + suffix, purpose)

    raw = generate(
        ns["get_solution_prompt"], "initial_plan", receptacle_list=receptacles, task=task, example=example
    )
    plan = parse_plan(raw)
    checked = generate(ns["code_check_prompt"] + CHECK_CONTRACT, "code_check", solution_func=plan.display)
    try:
        plan = checked_plan(checked, plan)
    except PlanFormatError as exc:
        plan = Plan(checked, None, str(exc))
    start_num, checkpoint = None, None
    for num_try in range(ns["NUM_TRY"]):
        step = (start_num or 1) if num_try < ns["NUM_TRY_RESET"] else 1
        event("adaplanner_plan_attempt", attempt=num_try + 1, start_from=step, parse_error=plan.error)
        try:
            code = restore_checkpoint(plan.require_source(), checkpoint)
            solution = execute_plan(code)
            on_plan(plan)
        except (ValueError, SyntaxError, TypeError) as exc:
            error_string = error_msg = str(exc)
            checkpoint = None
        else:
            # The notebook restores these streams after a normal return or Exception.
            stdout, stderr = sys.stdout, sys.stderr
            try:
                error_string, checkpoint, _ = ns["capture_output"](solution, agent, step)
            except EpisodeStepLimit:
                break
            finally:
                sys.stdout, sys.stderr = stdout, stderr
            error_msg = (
                "\n".join(error_string.split("\n")[4:])
                if error_string
                else "You executed the solution function successfully but the task is not completed. Please check your solution function."
            )
        start_num = None
        if at_step_limit() or agent.is_success or num_try + 1 >= ns["NUM_TRY"]:
            break
        previous = plan.display
        history = agent.interaction_history
        recent = list(zip(history["actions"][-3:], history["observations"][-3:]))
        template = ns["feedback_fix_prompt"].partition("Let's think step by step.")[0]
        raw = generate(
            template,
            "feedback_repair",
            suffix=(
                f"\nPrevious plan:\n{previous}\nRecent interactions (action, observation): {recent!r}\n"
                "Return only one complete def solution(agent, start_from=1) function in a single Python code block."
            ),
            example=example,
            receptacle_list=receptacles,
            task=task,
            error_msg=error_msg,
        )
        plan = parse_plan(raw, allow_prose=True)
        if num_try + 1 < ns["NUM_TRY_RESET"]:
            response = generate(
                ns["get_start_from_prompt"],
                "restart_step",
                previous_solution=previous,
                revised_solution=plan.display,
            )
            start_num = ns["get_first_digit"](response)
    return {"agent": agent, "num_try": num_try}
