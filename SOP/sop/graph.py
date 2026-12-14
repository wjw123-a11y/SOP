from dataclasses import replace
from itertools import combinations
import copy
import jsonschema
from .types import State, Requirement, Plan, Obligation, Artifact, Certificate, Proposal, OPS, canonical, bind, refs, schema_valid
from .interfaces import predicate, validate_predicate, extract
from .resources import OperationFailed, LimitExceeded


ERRORS = (KeyError, IndexError, TypeError, ValueError, jsonschema.exceptions.ValidationError, jsonschema.exceptions.SchemaError, OverflowError)


def rename(x, ids):
    if isinstance(x, dict):
        if "$ref" in x:
            return {**x, "$ref": ids[x["$ref"]]}
        if x.get("source") == "predecessors" and x.get("path"):
            return {**x, "path": [ids[x["path"][0]], *x["path"][1:]]}
        return {k: rename(v, ids) for k, v in x.items()}
    if isinstance(x, list):
        return [rename(v, ids) for v in x]
    return x


def symbolic(x):
    return bool(refs(x)) or isinstance(x, dict) and ("$context" in x or any(symbolic(v) for v in x.values())) or isinstance(x, list) and any(symbolic(v) for v in x)


def compatible(a, b):
    if isinstance(a, dict) and ("$ref" in a or "$context" in a) or isinstance(b, dict) and ("$ref" in b or "$context" in b):
        return True
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(compatible(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(compatible(x, y) for x, y in zip(a, b))
    return canonical(a) == canonical(b)


def check_template(schema, value):
    if isinstance(value, dict) and ("$ref" in value or "$context" in value):
        refs(value)
        if "$context" in value and (set(value) != {"$context"} or not isinstance(value["$context"], list)):
            raise ValueError("Malformed context binding")
        return True
    if not symbolic(value):
        return schema_valid(schema, value)
    if isinstance(value, dict):
        if schema.get("type", "object") != "object" or not set(schema.get("required", [])) <= value.keys():
            return False
        properties = schema.get("properties", {})
        extra = schema.get("additionalProperties", True)
        return all(check_template(properties[k] if k in properties else extra if isinstance(extra, dict) else {}, v) and (k in properties or extra is not False) for k, v in value.items())
    if isinstance(value, list):
        return schema.get("type", "array") == "array" and all(check_template(schema.get("items", {}), v) for v in value)
    return True


class Graph:
    def __init__(self, env, config):
        self.env = env
        self.c = config
        self.specs = env.tools()

    def parameters(self, state, r):
        x = bind(r.parameters, state.values())
        if not schema_valid(self.specs[r.interface].parameters, x):
            raise ValueError("Grounded parameter schema violation")
        return x

    def retrieval(self, spec, x):
        if spec.aggregation == "projection":
            return {k: v for k, v in x.items() if k not in spec.projected_parameters}
        return x

    def scope(self, state, r, grounded):
        scope = bind(r.scope, state.values()) if grounded else r.scope
        return self.env.scope(self.specs[r.interface], scope, state.context)

    def construct(self, state, members, grounded=False):
        members = tuple(sorted(set(members)))
        if not members:
            return None
        try:
            rs = [state.requirements[x] for x in members]
            spec = self.specs[rs[0].interface]
            if not spec.read_only or len(rs) > 1 and not spec.share or any(r.interface != spec.name for r in rs):
                return None
            if any(set(members).intersection(state.ancestors(r.id)) != {r.id} for r in rs):
                return None
            if grounded and any(not set(r.predecessors) <= state.satisfied for r in rs):
                return None
            params = [self.parameters(state, r) if grounded else r.parameters for r in rs]
            queries = [self.retrieval(spec, p) for p in params]
            scopes = [self.scope(state, r, grounded) for r in rs]
            for a, b in combinations(queries, 2):
                if not (canonical(a) == canonical(b) if grounded else compatible(a, b)):
                    return None
            for a, b in combinations(scopes, 2):
                if not (canonical(a) == canonical(b) if grounded else compatible(a, b)):
                    return None
            return Obligation(members, {"interface": spec.name, "query": queries[0], "templates": dict(zip(members, queries)), "scope": scopes[0], "extractors": {r.id: r.extraction for r in rs}})
        except ERRORS:
            return None

    def verify(self, state, r, artifact):
        try:
            spec = self.specs[r.interface]
            params = self.parameters(state, r)
            scope = bind(r.scope, state.values())
            if artifact.interface != r.interface or canonical(artifact.request) != canonical(self.retrieval(spec, params)) or not self.env.applicable(artifact, spec, scope, state.context) or not self.env.verify_provenance(artifact, r, params, state.context):
                return False, None
            if not schema_valid(spec.retrieval_schema if spec.retrieval_schema is not None else spec.output_schema, artifact.payload):
                return False, None
            value = extract(artifact.payload, r.extraction, params)
            if not schema_valid(r.output_schema, value):
                return False, None
            sources = {"result": value, "context": state.context, "parameters": params, "predecessors": {x: state.certificates[x].value for x in r.predecessors}, "provenance": artifact.provenance}
            return (True, value) if predicate(r.acceptance, sources) else (False, None)
        except ERRORS:
            return False, None

    def signature(self, state, r):
        return tuple((x, state.certificates[x].version) for x in r.predecessors)

    def certify(self, state, r, artifact, value):
        state.certificates[r.id] = Certificate(r.id, copy.deepcopy(value), artifact.id, canonical(self.parameters(state, r)), copy.deepcopy(artifact.scope), self.signature(state, r), state.next_version)
        state.next_version += 1
        state.satisfied.add(r.id)

    def reconcile(self, state):
        state.satisfied = set()
        for rid in state.topological():
            r = state.requirements[rid]
            cert = state.certificates.get(rid)
            valid = False
            if cert and set(r.predecessors) <= state.satisfied:
                try:
                    artifact = state.artifacts[cert.artifact]
                    ok, value = self.verify(state, r, artifact)
                    valid = ok and canonical(value) == canonical(cert.value) and cert.predecessors == self.signature(state, r) and cert.signature == canonical(self.parameters(state, r)) and canonical(cert.scope) == canonical(artifact.scope)
                except ERRORS:
                    valid = False
            if valid:
                state.satisfied.add(rid)
            else:
                state.certificates.pop(rid, None)
        outstanding = set(state.requirements) - state.satisfied
        state.frontier = {r for r in outstanding if set(state.requirements[r].predecessors) <= state.satisfied}
        groups = []
        covered = set()
        for o in state.obligations:
            members = tuple(sorted(set(o.members) & outstanding))
            if not members:
                continue
            if covered.intersection(members):
                raise RuntimeError("Overlapping obligations")
            q = self.construct(state, members)
            if q is None:
                q = Obligation(members, {**o.request, "templates": {r: o.request["templates"][r] for r in members}, "extractors": {r: o.request["extractors"][r] for r in members}})
            groups.append(q)
            covered.update(members)
        for r in sorted(outstanding - covered):
            o = self.construct(state, [r])
            if o is None:
                raise RuntimeError("Invalid singleton")
            groups.append(o)
        state.obligations = groups
        self.assert_partition(state)

    def assert_partition(self, state):
        flattened = [r for o in state.obligations for r in o.members]
        if len(flattened) != len(set(flattened)) or set(flattened) != set(state.requirements) - state.satisfied:
            raise RuntimeError("Obligation partition violated")

    def admit(self, state, raw):
        if not isinstance(raw, dict) or not isinstance(raw.get("requirements"), list):
            raise ValueError("Invalid plan")
        pid = f"p{state.discovery_count}_{len(state.plans)}"
        rows = raw["requirements"]
        ids = {x["id"]: f"{pid}:{x['id']}" for x in rows}
        if len(ids) != len(rows) or any(not isinstance(x, str) or not x for x in ids):
            raise ValueError("Duplicate or invalid requirement identifier")
        new = {}
        for x in rows:
            rid = ids[x["id"]]
            spec = self.specs[x["interface"]]
            if not spec.read_only:
                raise ValueError("Deliberation must be read only")
            parameters = rename(x["parameters"], ids)
            scope = rename(x.get("scope"), ids)
            acceptance = rename(x["acceptance"], ids)
            extraction = rename(x.get("extraction", {}), ids)
            pred = set(ids[v] for v in x.get("predecessors", [])) | refs(parameters) | refs(scope)
            validate_predicate(acceptance)
            def acceptance_refs(expr):
                if isinstance(expr, dict):
                    if expr.get("source") == "predecessors" and expr.get("path"):
                        return {expr["path"][0]}
                    return set().union(*(acceptance_refs(v) for v in expr.values()))
                if isinstance(expr, list):
                    return set().union(*(acceptance_refs(v) for v in expr))
                return set()
            pred |= acceptance_refs(acceptance)
            if rid in pred or not pred <= set(ids.values()) or not isinstance(parameters, dict) or not check_template(spec.parameters, parameters):
                raise ValueError("Invalid dependency or binding")
            schema = x["output_schema"]
            jsonschema.Draft202012Validator.check_schema(schema)
            if not isinstance(extraction, dict) or set(extraction) - {"path", "filter", "select", "project"}:
                raise ValueError("Invalid extraction")
            if "filter" in extraction:
                validate_predicate(extraction["filter"])
            new[rid] = Requirement(rid, pid, spec.name, parameters, schema, acceptance, tuple(sorted(pred)), scope, extraction)
        skeleton = rename(raw["skeleton"], ids)
        if not self.env.validate_skeleton(skeleton, new):
            raise ValueError("Invalid action skeleton")
        plan = Plan(pid, skeleton, tuple(sorted(new)), float(raw.get("utility", 0)), float(raw.get("compatibility", 0)))
        candidate = copy.deepcopy(state)
        candidate.plans[pid] = plan
        candidate.requirements.update(new)
        for rid in candidate.topological():
            if rid not in new:
                continue
            r = new[rid]
            if set(r.predecessors) <= candidate.satisfied:
                for artifact in reversed(tuple(candidate.artifacts.values())):
                    ok, value = self.verify(candidate, r, artifact)
                    if ok:
                        self.certify(candidate, r, artifact, value)
                        break
        self.reconcile(candidate)
        state.__dict__.update(candidate.__dict__)

    def merge(self, state, indices):
        if len(set(indices)) < 2:
            raise OperationFailed("Invalid merge")
        selected = set(indices)
        merged = self.construct(state, [r for i in selected for r in state.obligations[i].members])
        if merged is None:
            raise OperationFailed("Incompatible merge")
        state.obligations = [o for i, o in enumerate(state.obligations) if i not in selected] + [merged]

    def split(self, state, index, partition):
        original = state.obligations[index]
        flattened = [r for group in partition for r in group]
        if len(partition) < 2 or sorted(flattened) != sorted(original.members):
            raise OperationFailed("Invalid split")
        children = [self.construct(state, group) for group in partition]
        if any(x is None for x in children):
            raise OperationFailed("Unsupported split")
        state.obligations = [o for i, o in enumerate(state.obligations) if i != index] + children

    def resolve(self, state, index, meter):
        original = state.obligations[index]
        o = self.construct(state, original.members, grounded=True)
        if o is None or not set(o.members) <= state.frontier:
            raise OperationFailed("Not executable")
        q = o.request
        spec = self.specs[q["interface"]]
        calls = meter.usage.calls
        meter.call_cap = calls + spec.max_calls
        old_deadline = meter.deadline
        try:
            import time
            meter.deadline = min(old_deadline, time.monotonic() + spec.max_seconds, time.monotonic() + self.c["resources"]["tool_seconds"])
            with meter.execution():
                result = self.env.invoke(spec.name, q["query"], state.context, meter)
        finally:
            meter.deadline = old_deadline
            meter.arm()
        if not 1 <= meter.usage.calls - calls <= spec.max_calls:
            raise OperationFailed("Adapter invocation accounting violated")
        a = Artifact(state.next_artifact, spec.name, copy.deepcopy(q["query"]), copy.deepcopy(q["scope"]), copy.deepcopy(result.payload), copy.deepcopy(result.provenance))
        state.next_artifact += 1
        state.artifacts[a.id] = a
        accepted = []
        for rid in o.members:
            r = state.requirements[rid]
            ok, value = self.verify(state, r, a)
            if ok:
                self.certify(state, r, a, value)
                accepted.append(rid)
        return bool(accepted)

    def resolve_bound(self, state, o):
        spec = self.specs[state.requirements[o.members[0]].interface]
        c = self.c["resources"]
        if spec.max_calls > c["max_tool_calls"]:
            return None
        return c["beta"] * (spec.max_calls / c["m_ref"] + min(spec.max_seconds, c["tool_seconds"]) / c["time_ref"]) + c["maintenance_limit"]

    def split_candidates(self, state, o):
        ready = tuple(r for r in o.members if r in state.frontier)
        waiting = tuple(r for r in o.members if r not in state.frontier)
        if ready and waiting:
            yield (ready, waiting)
        groups = []
        for r in ready:
            for g in groups:
                if self.construct(state, [*g, r], grounded=True) is not None:
                    g.append(r)
                    break
            else:
                groups.append([r])
        partition = tuple(tuple(g) for g in groups) + ((waiting,) if waiting else ())
        if len(partition) > 1:
            yield partition
        yield tuple((r,) for r in o.members)

    def proposals(self, state, allowance, generator):
        c = self.c["resources"]
        limits = self.c["planning"]["proposal_limits"]
        out = {k: [] for k in OPS}
        def add(k, arg, cost):
            if cost is not None and cost <= allowance and len(out[k]) < limits[k]:
                out[k].append(Proposal(k, arg, cost))
        for expansion in self.env.expansion_contexts(state):
            add("discover", expansion, generator.cost_bound(self.c) + c["maintenance_limit"])
            if len(out["discover"]) >= limits["discover"]:
                break
        indices = {}
        for i, o in enumerate(state.obligations):
            r = state.requirements[o.members[0]]
            q = {"query": o.request["query"], "scope": o.request["scope"]}
            key = None if symbolic(q) else canonical(q)
            indices.setdefault(r.interface, {}).setdefault(key, []).append(i)
        for buckets in indices.values():
            uncertain = buckets.get(None, [])
            def pairs():
                for key, bucket in buckets.items():
                    yield from combinations(bucket, 2)
                    if key is not None:
                        for i in bucket:
                            for j in uncertain:
                                yield min(i, j), max(i, j)
            for i, j in pairs():
                if len(out["merge"]) >= limits["merge"]:
                    break
                if self.construct(state, state.obligations[i].members + state.obligations[j].members) is not None:
                    add("merge", (i, j), c["maintenance_limit"])
        for i, o in enumerate(state.obligations):
            if len(o.members) > 1 and len(out["split"]) < limits["split"]:
                seen = set()
                for partition in self.split_candidates(state, o):
                    key = tuple(sorted(tuple(sorted(g)) for g in partition))
                    if key not in seen and all(self.construct(state, g) is not None for g in partition):
                        add("split", (i, key), c["maintenance_limit"])
                        seen.add(key)
            if set(o.members) <= state.frontier and self.construct(state, o.members, grounded=True) is not None:
                add("resolve", i, self.resolve_bound(state, o))
        for pid in state.eligible():
            try:
                skeleton = bind(state.plans[pid].skeleton, state.values())
                bound = self.env.execution_bound(skeleton, state.context)
                if bound is not None:
                    calls, seconds = bound
                    if 0 <= calls <= c["max_tool_calls"] and 0 < seconds <= c["commit_seconds"]:
                        add("commit", pid, c["beta"] * (calls / c["m_ref"] + seconds / c["time_ref"]) + c["maintenance_limit"])
            except ERRORS:
                continue
        return out
