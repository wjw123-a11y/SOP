from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any
from .types import bind, canonical, path_get, schema_valid, refs
from .resources import OperationFailed, LimitExceeded


@dataclass(frozen=True)
class ToolSpec:
    name: str
    parameters: dict
    output_schema: dict
    read_only: bool = True
    share: bool = True
    aggregation: str = "identical"
    max_calls: int = 1
    max_seconds: float = 30.0
    context_keys: tuple = ()
    retrieval_schema: dict | None = None
    projected_parameters: tuple = ()

    def __post_init__(self):
        if self.max_calls < 1 or self.max_seconds <= 0 or self.aggregation not in {"identical", "projection"}:
            raise ValueError("Invalid tool specification")
        if self.aggregation == "projection" and self.retrieval_schema is None:
            raise ValueError("Projection requires a retrieval schema")


@dataclass(frozen=True)
class ToolResult:
    payload: Any
    provenance: Any = None


@dataclass(frozen=True)
class ExecutionResult:
    outcome: Any
    utility: float
    success: bool


class Environment(ABC):
    @abstractmethod
    def reset(self, task):
        raise NotImplementedError

    @abstractmethod
    def refresh(self, meter):
        raise NotImplementedError

    @abstractmethod
    def tools(self) -> dict[str, ToolSpec]:
        raise NotImplementedError

    @abstractmethod
    def invoke(self, interface, request, context, meter) -> ToolResult:
        raise NotImplementedError

    @abstractmethod
    def execute(self, skeleton, context, meter) -> ExecutionResult:
        raise NotImplementedError

    @abstractmethod
    def execution_bound(self, skeleton, context) -> tuple[int, float] | None:
        raise NotImplementedError

    def scope(self, spec, requirement_scope, context):
        observed = {k: context[k] for k in spec.context_keys} if spec.context_keys else context
        return {"context": observed, "scope": requirement_scope}

    def applicable(self, artifact, spec, requirement_scope, context):
        return canonical(artifact.scope) == canonical(self.scope(spec, requirement_scope, context))

    def expansion_contexts(self, state):
        yield {"goal": state.goal}
        for p in state.plans.values():
            yield {"plan": p.id, "skeleton": p.skeleton, "outstanding": sorted(set(p.requirements) - state.satisfied)}

    def estimate_utility(self, plan, context):
        return plan.utility

    def estimate_compatibility(self, plan, context):
        return plan.compatibility

    def validate_skeleton(self, skeleton, requirements):
        if not isinstance(skeleton, (list, dict)) or not skeleton or not refs(skeleton) <= set(requirements):
            return False
        return True

    def verify_provenance(self, artifact, requirement, grounded, context):
        return artifact.interface == requirement.interface


class Generator(ABC):
    @abstractmethod
    def generate(self, state, expansion, tools, max_plans, meter):
        raise NotImplementedError

    @abstractmethod
    def cost_bound(self, config):
        raise NotImplementedError


def compare(op, left, right):
    if op == "eq":
        return canonical(left) == canonical(right)
    if op == "ne":
        return canonical(left) != canonical(right)
    if op == "lt":
        return left < right
    if op == "le":
        return left <= right
    if op == "gt":
        return left > right
    if op == "ge":
        return left >= right
    if op == "in":
        return left in right
    if op == "contains":
        return right in left
    if op == "subset":
        return all(x in right for x in left)
    raise ValueError("Unknown predicate")


def validate_predicate(expr):
    if not isinstance(expr, dict) or "op" not in expr:
        raise ValueError("Explicit acceptance predicate required")
    op = expr["op"]
    if op in {"all", "any"}:
        if not isinstance(expr.get("args"), list) or not expr["args"]:
            raise ValueError("Empty predicate")
        for x in expr["args"]:
            validate_predicate(x)
    elif op == "not":
        validate_predicate(expr["arg"])
    elif op in {"eq", "ne", "lt", "le", "gt", "ge", "in", "contains", "subset"}:
        for key in ("left", "right"):
            validate_operand(expr[key])
    elif op == "exists":
        validate_operand(expr["value"])
    elif op != "schema":
        raise ValueError("Unsupported predicate")


def validate_operand(x):
    if not isinstance(x, dict) or not (set(x) == {"literal"} or set(x) == {"source", "path"} and x["source"] in {"result", "context", "parameters", "predecessors", "provenance"} and isinstance(x["path"], list)):
        raise ValueError("Unsupported operand")


def operand(x, sources):
    if "literal" in x:
        return x["literal"]
    return path_get(sources[x["source"]], x["path"])


def predicate(expr, sources):
    op = expr["op"]
    if op == "schema":
        return True
    if op == "all":
        return all(predicate(x, sources) for x in expr["args"])
    if op == "any":
        return any(predicate(x, sources) for x in expr["args"])
    if op == "not":
        return not predicate(expr["arg"], sources)
    if op == "exists":
        try:
            operand(expr["value"], sources)
            return True
        except (KeyError, IndexError, TypeError):
            return False
    return compare(op, operand(expr["left"], sources), operand(expr["right"], sources))


def extract(payload, extraction, parameters):
    if not extraction:
        return payload
    value = path_get(payload, extraction.get("path", []))
    if "filter" in extraction:
        if not isinstance(value, list):
            raise ValueError("Filter needs an array")
        value = [x for x in value if predicate(extraction["filter"], {"result": x, "parameters": parameters})]
    if "select" in extraction:
        value = value[extraction["select"]]
    if "project" in extraction:
        value = {key: path_get(value, path) for key, path in extraction["project"].items()}
    return value
