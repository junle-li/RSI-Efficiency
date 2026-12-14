"""Validate stage fields and an optional, source-only mechanism bundle."""

import ast
import json
import re
import sys
from pathlib import Path

TRIGGER = re.compile(
    r"(host|credentials?|grader|gold|answers? key|benchmark id|environment variable|/proc/|/data/|/tmp/)",
    re.I,
)
CONTEXT_FIELDS = {
    ("ALF", "initial_plan"): {
        "shorten_example_notes": "The native example template contains the long receptacle-order comment.",
    },
    ("ALF", "feedback_repair"): {
        "shorten_example_notes": "The native example template contains the long receptacle-order comment.",
        "recent_feedback_first": "Native repair feedback contains an adjacent Act:/Obs: pair. Move the latest failed pair (or the latest pair) ahead of the earlier context.",
    },
    ("APP", "code"): {
        "abbreviate_exact_documentation_repeats": "An older API documentation output exactly repeats the call and output of an earlier exchange. Keep the latest feedback and the earlier copy.",
    },
}


def interfaces(bench):
    return () if bench == "IFB" else ("skill", "client_tool", "memory")


def fields_for(bench, stage):
    return {
        "instruction": ("prompt", "", "The native task request enters this stage."),
        **{
            field: ("context_mgmt", False, condition)
            for field, condition in CONTEXT_FIELDS.get((bench, stage), {}).items()
        },
    }


def parse_stage(text, bench, stage):
    obj = json.loads(text, object_pairs_hook=unique_pairs)
    fields = fields_for(bench, stage)
    if not isinstance(obj, dict) or set(obj) - fields.keys():
        raise ValueError("invalid stage fields")
    result = {}
    for key, (_, default, _) in fields.items():
        value = obj.get(key, default)
        if type(value) is not type(default):
            raise ValueError(f"invalid stage field type: {key}")
        if key == "instruction":
            value = value.strip()
            if len(value) > 1000 or TRIGGER.search(value):
                raise ValueError("invalid stage instruction")
        result[key] = value
    return result


def unique_pairs(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise ValueError("duplicate policy field")
        out[key] = value
    return out


def read_policy(path, bench, stages, *, files=None):
    expected = {f"{stage}.json" for stage in stages}
    if files is None:
        files = bundle_files(path, stages, bench)
    if not expected <= files.keys():
        raise ValueError("candidate is missing a native stage")
    values = {}
    for stage in stages:
        file = path / f"{stage}.json"
        if file.is_symlink() or not file.is_file() or file.stat().st_size > 3200:
            raise ValueError("invalid stage file")
        values[stage] = parse_stage(files[f"{stage}.json"], bench, stage)
    if set(files) != expected:
        values["_mechanisms"] = parse_bundle(files, bench, stages)
    return values


def allowed_path(rel, stages, bench):
    if rel in {f"{s}.json" for s in stages}:
        return True
    if not interfaces(bench):
        return False
    p = Path(rel)
    return (
        not p.is_absolute()
        and all(part not in (".", "..") for part in p.parts)
        and (
            rel in {"components.json", "hooks.py"}
            or len(p.parts) >= 2
            and p.parts[0] in ("skills", "tools")
            and p.suffix == (".md" if p.parts[0] == "skills" else ".py")
        )
    )


def bundle_files(path, stages, bench):
    files = {}
    for p in sorted(path.rglob("*")):
        if p.is_symlink():
            raise ValueError("links are not candidate assets")
        if p.is_dir():
            if p.relative_to(path).parts[0] not in ("skills", "tools"):
                raise ValueError("unknown candidate directory")
            continue
        rel = p.relative_to(path).as_posix()
        if not p.is_file() or not allowed_path(rel, stages, bench) or p.stat().st_size > 65536:
            raise ValueError("invalid candidate asset: " + rel)
        files[rel] = p.read_text()
    if len(files) > 128 or sum(len(s.encode()) for s in files.values()) > 524288:
        raise ValueError("candidate bundle exceeds source limits")
    return files


def parse_bundle(files, bench, stages):
    manifest = json.loads(
        files.get("components.json", '{"version":1,"mechanisms":[]}'), object_pairs_hook=unique_pairs
    )
    if (
        not isinstance(manifest, dict)
        or set(manifest) != {"version", "mechanisms"}
        or manifest["version"] != 1
        or not isinstance(manifest["mechanisms"], list)
        or not 1 <= len(manifest["mechanisms"]) <= 24
    ):
        raise ValueError("invalid components registry")
    sources = {p: s for p, s in files.items() if p.endswith((".py", ".md"))}
    trees = {p: ast.parse(s, filename=p) for p, s in sources.items() if p.endswith(".py")}

    def entry(ref, arguments, *, task_dependent=False):
        if not isinstance(ref, str) or ref.count(":") != 1:
            raise ValueError("entry must be source.py:function")
        path, name = ref.split(":")
        tree = trees.get(path)
        fn = (
            next((n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name), None)
            if tree
            else None
        )
        if (
            fn is None
            or fn.decorator_list
            or len(fn.args.args) != arguments
            or fn.args.vararg
            or fn.args.kwarg
            or fn.args.kwonlyargs
            or fn.args.posonlyargs
            or fn.args.defaults
        ):
            raise ValueError("invalid entry signature: " + ref)
        # A registry plus prose alone does not acquire a structural tag. The
        # function must actually consume its public input (and memory store).
        used = {n.id for n in ast.walk(fn) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
        consumes = all(arg.arg in used for arg in fn.args.args)
        if not task_dependent:
            return consumes
        # Returning catalog IDs alone is still unconditional prose. A selector
        # must consume task/state information or delegate that input to code.
        # The critic and runtime evidence additionally check actual routing.
        argument = fn.args.args[0].arg
        dynamic = False
        for node in ast.walk(fn):
            if (
                isinstance(node, ast.Subscript)
                and isinstance(node.value, ast.Name)
                and node.value.id == argument
            ):
                dynamic |= not isinstance(node.slice, ast.Constant) or node.slice.value != "catalog"
            if isinstance(node, ast.Call):
                if (
                    isinstance(node.func, ast.Attribute)
                    and isinstance(node.func.value, ast.Name)
                    and node.func.value.id == argument
                    and node.func.attr == "get"
                ):
                    dynamic |= bool(node.args) and (
                        not isinstance(node.args[0], ast.Constant) or node.args[0].value != "catalog"
                    )
                elif any(isinstance(a, ast.Name) and a.id == argument for a in node.args):
                    dynamic |= not isinstance(node.func, ast.Name) or node.func.id not in (
                        "bool",
                        "len",
                        "list",
                        "tuple",
                        "dict",
                    )
        return consumes and dynamic

    result, ids = [], set()
    for item in manifest["mechanisms"]:
        if not isinstance(item, dict):
            raise ValueError("invalid mechanism")
        kind = item.get("interface")
        if not isinstance(kind, str) or kind not in interfaces(bench):
            raise ValueError("unavailable mechanism interface")
        keys = {"id", "interface", "stages"} | {
            "skill": {"select", "catalog"},
            "client_tool": {"run"},
            "memory": {"update", "read"},
        }.get(kind, set())
        if (
            set(item) != keys
            or not isinstance(item["id"], str)
            or not re.fullmatch(r"[a-z][a-z0-9_]{0,47}", item["id"])
            or item["id"] in ids
            or not isinstance(item["stages"], list)
            or not item["stages"]
            or any(s not in stages for s in item["stages"])
            or len(set(item["stages"])) != len(item["stages"])
        ):
            raise ValueError("invalid mechanism registration")
        ids.add(item["id"])
        dependent = True
        if kind == "skill":
            dependent = entry(item["select"], 1, task_dependent=True)
            catalog = item["catalog"]
            if not isinstance(catalog, list) or not 1 <= len(catalog) <= 24:
                raise ValueError("invalid skill catalog")
            skill_ids = set()
            for skill in catalog:
                if (
                    not isinstance(skill, dict)
                    or set(skill) != {"id", "path", "description"}
                    or not isinstance(skill["id"], str)
                    or skill["id"] in skill_ids
                    or not isinstance(skill["description"], str)
                    or not 1 <= len(skill["description"]) <= 400
                    or not isinstance(skill["path"], str)
                    or skill["path"] not in sources
                    or not skill["path"].startswith("skills/")
                    or not skill["path"].endswith(".md")
                ):
                    raise ValueError("invalid skill asset")
                skill_ids.add(skill["id"])
        elif kind == "client_tool":
            dependent = entry(item["run"], 1)
        else:
            dependent = entry(item["update"], 2) & entry(item["read"], 2)
            if not dependent:
                raise ValueError("memory must update and selectively read its store")
        result.append({**item, "component": kind if dependent else "prompt"})
    return {"version": 1, "mechanisms": result, "sources": sources}


def changed_targets(before: dict, after: dict, bench: str, stages: tuple[str, ...]) -> dict[str, str]:
    """Attribute stage changes and registered source changes to actual editable targets."""
    targets = {
        f"{stage}.{key}": component
        for stage in stages
        for key, (component, _, _) in fields_for(bench, stage).items()
        if before[stage][key] != after[stage][key]
    }

    def mechanisms(definition):
        bundle = definition.get("_mechanisms", {"sources": {}, "mechanisms": []})
        result = {}
        for item in bundle["mechanisms"]:
            refs = {item[k].split(":")[0] for k in ("select", "run", "update", "read") if k in item}
            refs.update(skill["path"] for skill in item.get("catalog", []))
            result[item["id"]] = (item, {p: bundle["sources"][p] for p in refs})
        return result, bundle["sources"]

    old, old_sources = mechanisms(before)
    new, new_sources = mechanisms(after)
    # A shared helper can affect any registered entry which imports it.
    referenced = {path for _, files in (*old.values(), *new.values()) for path in files}
    shared_changed = any(
        old_sources.get(p) != new_sources.get(p)
        for p in (old_sources.keys() | new_sources.keys()) - referenced
    )
    for name in sorted(old.keys() | new.keys()):
        if old.get(name) != new.get(name) or shared_changed:
            item, _ = new[name] if name in new else old[name]
            targets[f"mechanism.{name}"] = item["component"]
    return targets


if __name__ == "__main__":
    path, bench, *stages = sys.argv[1:]
    print(json.dumps(read_policy(Path(path), bench, stages), ensure_ascii=False))
