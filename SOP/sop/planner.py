from dataclasses import dataclass, field
import copy
import math
import time
import torch
from .types import State, OPS
from .graph import Graph, ERRORS
from .policy import FeatureBuilder, GraphInput
from .resources import Budget, LimitExceeded, OperationFailed


@dataclass
class Transition:
    observation: GraphInput | None
    action: tuple[int, int] | None
    reward: float
    cost: float
    failure: bool = False
    old_logp: float = 0.0
    old_value: float = 0.0
    proposals: dict | None = None
    done: bool = False
    utility: float = 0.0
    progress: int = 0
    error: str | None = None


@dataclass
class Episode:
    outcome: object = None
    success: bool = False
    trajectory: list[Transition] = field(default_factory=list)
    remaining_budget: float = 0.0
    state: State | None = None
    usage: list = field(default_factory=list)

    @property
    def reward(self):
        return sum(t.reward for t in self.trajectory)


class SOPPlanner:
    def __init__(self, config, environment, generator, policy):
        self.c = config
        self.env = environment
        self.generator = generator
        self.policy = policy
        self.features = FeatureBuilder(config)

    def stage(self, budget, limit, fn):
        meter = budget.meter(limit)
        error = None
        result = None
        try:
            with meter.run():
                result = fn(meter)
        except (LimitExceeded, OperationFailed, *ERRORS) as exc:
            error = f"{type(exc).__name__}: {exc}"
        finally:
            cost = budget.charge(meter)
        return result, cost, error

    def synchronized_sample(self, x, deterministic):
        with torch.no_grad():
            k, u, lp, v = self.policy.sample(x, deterministic)
            if lp.is_cuda:
                torch.cuda.synchronize(lp.device)
            return k, u, float(lp), float(v)

    def run(self, task, budget_override=None, deterministic=False):
        goal, context = self.env.reset(task)
        state = State(copy.deepcopy(goal), copy.deepcopy(context))
        graph = Graph(self.env, self.c)
        c = self.c["resources"]
        budget = Budget(c, budget_override)
        episode = Episode()
        while budget.remaining > 0:
            before = budget.remaining
            prepared = None
            def prepare(meter):
                nonlocal prepared
                prepared = copy.deepcopy(state)
                prepared.context = copy.deepcopy(self.env.refresh(meter))
                graph.reconcile(prepared)
                allowance = before - min(c["preparation_limit"], before) - c["inference_limit"]
                proposals = graph.proposals(prepared, allowance, self.generator)
                if not any(proposals.values()):
                    return proposals, None
                return proposals, self.features.build(prepared, graph, proposals, before)
            prep, prep_cost, error = self.stage(budget, c["preparation_limit"], prepare)
            if error or prep is None or prep[1] is None:
                if error is None:
                    state = prepared
                episode.trajectory.append(Transition(None, None, -prep_cost, prep_cost, done=True, error=error))
                break
            proposals, observation = prep
            state = prepared
            sampled, infer_cost, error = self.stage(budget, c["inference_limit"], lambda meter: self.synchronized_sample(observation, deterministic))
            preparation = prep_cost + infer_cost
            if error or sampled is None:
                episode.trajectory.append(Transition(None, None, -preparation, preparation, done=True, error=error))
                break
            k, u, lp, value = sampled
            proposal = proposals[OPS[k]][u]
            candidate = None
            utility, failure, progress = 0.0, False, 0
            selected = proposal.operation
            result_holder = {}
            def perform(meter):
                nonlocal utility, failure, progress, candidate
                candidate = copy.deepcopy(state)
                arg = proposal.argument
                if selected == "discover":
                    batch = self.generator.generate(candidate, arg, graph.specs, self.c["planning"]["max_plans_per_discovery"], meter)
                    if not isinstance(batch, list) or len(batch) > self.c["planning"]["max_plans_per_discovery"]:
                        raise OperationFailed("Invalid discovery batch")
                    candidate.discovery_count += 1
                    admitted = 0
                    for raw in batch:
                        try:
                            graph.admit(candidate, raw)
                            admitted += 1
                        except ERRORS:
                            continue
                    failure = admitted == 0
                elif selected == "merge":
                    graph.merge(candidate, arg)
                elif selected == "split":
                    graph.split(candidate, *arg)
                elif selected == "resolve":
                    failure = not graph.resolve(candidate, arg, meter)
                elif selected == "commit":
                    candidate.context = copy.deepcopy(self.env.refresh(meter))
                    graph.reconcile(candidate)
                    if arg not in candidate.eligible():
                        raise OperationFailed("Commitment revalidation failed")
                    from .types import bind
                    skeleton = bind(candidate.plans[arg].skeleton, candidate.values())
                    bound = self.env.execution_bound(skeleton, candidate.context)
                    if bound is None:
                        raise OperationFailed("Commitment has no enforceable bound")
                    calls, seconds = bound
                    if calls < 0 or calls > c["max_tool_calls"] or seconds <= 0 or seconds > c["commit_seconds"] or c["beta"] * (calls / c["m_ref"] + seconds / c["time_ref"]) > meter.remaining():
                        raise OperationFailed("Commitment no longer admissible")
                    old_deadline = meter.deadline
                    meter.deadline = min(old_deadline, time.monotonic() + seconds)
                    meter.call_cap = meter.usage.calls + calls
                    try:
                        with meter.execution():
                            outcome = self.env.execute(skeleton, candidate.context, meter)
                    finally:
                        meter.deadline = old_deadline
                        meter.arm()
                    if not math.isfinite(outcome.utility):
                        raise OperationFailed("Nonfinite task utility")
                    result_holder["outcome"] = outcome
                    utility = float(outcome.utility)
                    failure = not outcome.success
                graph.reconcile(candidate)
                if selected == "resolve":
                    newly = candidate.satisfied - state.satisfied
                    progress = sum(bool(set(p.requirements) & newly) for p in candidate.plans.values())
                return True
            completed, operation_cost, error = self.stage(budget, proposal.limit, perform)
            if not completed or error:
                failure = True
                progress = 0
                utility = 0.0
                result_holder.clear()
            else:
                state = candidate
            cost = preparation + operation_cost
            done = selected == "commit" or budget.remaining <= 0
            episode.trajectory.append(Transition(observation, (k, u), utility - cost - c["eta"] * int(failure), cost, failure, lp, value, copy.deepcopy(proposals), done, utility, progress, error))
            if selected == "commit":
                if "outcome" in result_holder:
                    outcome = result_holder["outcome"]
                    episode.outcome, episode.success = outcome.outcome, outcome.success
                break
            if done:
                break
        episode.state = state
        episode.remaining_budget = budget.remaining
        episode.usage = budget.usages
        return episode
