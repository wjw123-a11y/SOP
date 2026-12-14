from dataclasses import dataclass, field
from typing import Any
import json
import copy
import jsonschema


OPS = ("discover", "merge", "split", "resolve", "commit")


def canonical(x):
    return json.dumps(x, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def path_get(value, path):
    for key in path:
        value = value[key]
    return value


def refs(x):
    if isinstance(x, dict):
        if "$ref" in x:
            if set(x) - {"$ref", "path"} or not isinstance(x["$ref"], str) or not isinstance(x.get("path", []), list):
                raise ValueError("Malformed reference")
            return {x["$ref"]}
        return set().union(*(refs(v) for v in x.values()))
    if isinstance(x, list):
        return set().union(*(refs(v) for v in x))
    return set()


def bind(x, values):
    if isinstance(x, dict):
        if "$ref" in x:
            return copy.deepcopy(path_get(values[x["$ref"]], x.get("path", [])))
        if "$context" in x:
            return copy.deepcopy(path_get(values["$context"], x["$context"]))
        return {k: bind(v, values) for k, v in x.items()}
    if isinstance(x, list):
        return [bind(v, values) for v in x]
    return x


@dataclass(frozen=True)
class Requirement:
    id: str
    plan: str
    interface: str
    parameters: dict
    output_schema: dict
    acceptance: dict
    predecessors: tuple[str, ...]
    scope: Any = None
    extraction: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Plan:
    id: str
    skeleton: Any
    requirements: tuple[str, ...]
    utility: float = 0.0
    compatibility: float = 0.0


@dataclass(frozen=True)
class Obligation:
    members: tuple[str, ...]
    request: Any


@dataclass(frozen=True)
class Artifact:
    id: int
    interface: str
    request: Any
    scope: Any
    payload: Any
    provenance: Any


@dataclass(frozen=True)
class Certificate:
    requirement: str
    value: Any
    artifact: int
    signature: str
    scope: Any
    predecessors: tuple[tuple[str, int], ...]
    version: int


@dataclass(frozen=True)
class Proposal:
    operation: str
    argument: Any
    limit: float


@dataclass
class State:
    goal: Any
    context: Any
    plans: dict[str, Plan] = field(default_factory=dict)
    requirements: dict[str, Requirement] = field(default_factory=dict)
    obligations: list[Obligation] = field(default_factory=list)
    artifacts: dict[int, Artifact] = field(default_factory=dict)
    certificates: dict[str, Certificate] = field(default_factory=dict)
    satisfied: set[str] = field(default_factory=set)
    frontier: set[str] = field(default_factory=set)
    next_version: int = 1
    next_artifact: int = 1
    discovery_count: int = 0

    def values(self):
        return {"$context": self.context, **{r: self.certificates[r].value for r in self.satisfied}}

    def incidence(self):
        return {p.id: tuple(i for i, o in enumerate(self.obligations) if set(o.members).intersection(p.requirements)) for p in self.plans.values()}

    def eligible(self):
        return tuple(p.id for p in self.plans.values() if set(p.requirements) <= self.satisfied)

    def ancestors(self, r):
        seen = set()
        stack = [r]
        while stack:
            x = stack.pop()
            if x not in seen:
                seen.add(x)
                stack.extend(self.requirements[x].predecessors)
        return seen

    def topological(self):
        pending = set(self.requirements)
        done = set()
        while pending:
            ready = sorted(r for r in pending if set(self.requirements[r].predecessors) <= done)
            if not ready:
                raise ValueError("Cyclic dependencies")
            for r in ready:
                yield r
                done.add(r)
                pending.remove(r)


def schema_valid(schema, value):
    return jsonschema.Draft202012Validator(schema).is_valid(value)
