"""Public accounting for recorded condition levels, independent of agent state.

Binding flags are clock_runs, reads_take_time, summary_call and wait_served.
Absent flags describe the native action surface. Facts and answer receipts supply
all prices, limits, durations and record extents. A walk never changes its ledger.
"""

import copy
import math

from .repair_completion import Rules, completion, schedule, verifies, visit_moments, wait_calls
from .plan_rules import KindRules, Ledger, Needs, StepCost, Walk
from .visits import joins, keeps_run


THINKING_CLOCKS = ("generation_time", "generated_tokens")


def visits(parameters, ledger):
    """Apply the public charge of the visits card."""
    ledger.facts.setdefault("prices", {})["visit"] = parameters["charge"]


def dependencies(parameters, ledger):
    """Apply the public dependencies and repair priorities of a card."""
    ledger.facts.setdefault("processes", {}).update(copy.deepcopy(parameters))


def channels_outside(bands, values):
    """Judge only values for which the facts publish a normal range."""
    return [[name, "below" if value < bands[name][0] else "above"]
            for name, value in sorted(values.items())
            if name in bands and not bands[name][0] <= value <= bands[name][1]]


class RecordedLevels(KindRules):
    """Rules for an asset whose measurements are recorded at condition levels."""

    def ledger(self, facts, flags, cards, task):
        return RecordedLedger(facts, flags, cards, task)


class RecordedLedger(Ledger):
    def __init__(self, facts, flags, cards, task):
        self.facts = None
        self.flags = dict(flags or {})
        self.cards = copy.deepcopy(cards)
        self.task = task
        self._status = {}
        self._paid = {}
        self.orders = {}
        self.indicating = {}
        self.commitment = None
        self.run = None
        self._verified = set()
        if facts is not None:
            self._set_facts(facts)

    def _set_facts(self, facts):
        self.facts = copy.deepcopy(facts)
        for card in self.cards:
            reader = {"visits": visits, "dependencies": dependencies}.get(card["kind"])
            if reader:
                reader(card["parameters"], self)

    @property
    def clock_runs(self):
        return self.flags.get("clock_runs", True)

    @property
    def grows(self):
        return self.clock_runs and (self.facts or {}).get("clock_mode") in THINKING_CLOCKS

    @property
    def time(self):
        return self._status.get("time", 0)

    @property
    def groups(self):
        return (self.facts or {}).get("sensor_groups") or {}

    def _durations(self):
        given = (self.facts or {}).get("durations") or {}
        components = (self.facts or {}).get("components") or ()
        return {"read": given.get("read_per_cycle", 0) or 0,
                "wait": given.get("advance_per_cycle", 1) or 1,
                "lead": {c: (given.get("lead_time") or {}).get(c, 0) or 0 for c in components},
                "down": {c: (given.get("repair_downtime") or {}).get(c, 0) or 0 for c in components}}

    def _prices(self):
        given = (self.facts or {}).get("prices") or {}
        return ({g: (given.get("read") or {}).get(g, 0) or 0 for g in self.groups},
                {c: ((given.get("parts") or {}).get(c, 0) or 0) + (given.get("repair_charge", 0) or 0)
                 for c in (self.facts or {}).get("components") or ()}, given.get("visit", 0) or 0)

    def _covers(self, group, other):
        return set(self.groups.get(other, ())) <= set(self.groups.get(group, ()))

    def paid(self, series):
        return tuple(sorted(set().union(*(units for group, units in self._paid.items()
                                         if group == series or self._covers(group, series)))))

    def ranges(self):
        return {name: (band["low"], band["high"])
                for name, band in ((self.facts or {}).get("normal_ranges") or {}).items()}

    def status(self):
        facts = self.facts or {}
        return {"time": self._status.get("time", 0 if self.facts is not None else None) if self.clock_runs else None,
                "time_limit": self._status.get("time_limit", facts.get("horizon")) if self.clock_runs else None,
                "budget_left": self._status.get("budget_left", facts.get("budget")),
                "steps_left": self._status.get("steps_left", facts.get("max_steps")),
                "over": self._status.get("over", self._status.get("episode_over"))}

    def limits(self):
        status = self.status()
        return tuple(key for key in ("time_limit", "budget_left", "steps_left") if status[key] is not None)

    def open_targets(self):
        return {order["component"]: order.get("expected_close_t") for order in self.orders.values()
                if order["status"] != "closed"}

    def pending(self):
        grouped = {}
        for identifier, order in self.orders.items():
            grouped.setdefault(order.get("prediction_id") or identifier, []).append(order)
        result = []
        for key, orders in grouped.items():
            if key in self._verified or any(o["status"] != "closed" for o in orders):
                continue
            closes = [o.get("closed_t") if o.get("closed_t") is not None else o.get("expected_close_t") for o in orders]
            if any(close is None for close in closes):
                continue
            result.append({"key": key, "targets": tuple(o["component"] for o in orders), "closed_at": max(closes)})
        return result

    def targets(self, candidate):
        values = candidate.get("levels", candidate.get("combination", candidate))
        healthy = (self.facts or {}).get("healthy") or {}
        return tuple(c for c, value in values.items() if c in healthy and value != healthy[c])

    def verifies(self, row, args, targets):
        group = args.get(row.series) if row.series else None
        return row.role == "observe" and group in self.groups and verifies(
            self.groups[group], targets, self.indicating, self.groups)

    def verifying_call(self, targets):
        prices, _, _ = self._prices()
        for group in sorted(self.groups, key=lambda g: (prices[g], g)):
            if verifies(self.groups[group], targets, self.indicating, self.groups):
                return group, 1
        return None

    def verdict(self, pending, observations):
        if self.open_targets():
            return None
        bands = self.ranges()
        rows = [row for row in observations if row.get("t") is not None and row["t"] >= pending["closed_at"]]
        if not bands or not rows:
            return None
        grouped = {}
        for row in rows:
            grouped.setdefault(row.get("series", row.get("sensor_group")), []).append(row)
        for group, values in grouped.items():
            if not verifies(self.groups.get(group, ()), pending["targets"], self.indicating, self.groups):
                continue
            if not any(row["field"] in bands for row in values):
                continue
            outside = [[row.get("n"), *entry] for row in values
                       for entry in channels_outside(bands, {row["field"]: row["value"]})]
            result = {"status": "verified by the normal ranges", "consistent": not outside, "outside": outside}
            self._verified.add(pending["key"])
            return result
        return None

    def _visits(self):
        result = {}
        downtime = self._durations()["down"]
        for order in self.orders.values():
            if order["status"] == "closed":
                continue
            close = order.get("expected_close_t")
            begun = close if close is not None and (order["status"] == "in_repair"
                        or close - downtime[order["component"]] < self.time) else None
            result.setdefault(order["visit"], []).append((order["component"], order["created_t"], begun))
        return result

    def _schedule(self, members):
        duration = self._durations()
        priority = ((self.facts or {}).get("processes") or {}).get("priority") or {}
        return schedule(members, duration["lead"], duration["down"], priority)

    def record(self, row, args, answer):
        """Consume public answers, including status on refused calls."""
        if row.facts and "result" in answer:
            self._set_facts(answer["result"])
        status = answer.get("status") or {}
        self._status.update(copy.deepcopy(status))
        refused = "refused" in answer
        result = answer.get("result")
        result = result if isinstance(result, dict) else {}
        if row.role == "advice":
            return
        order = result.get("work_order") if row.write == "repair" and not refused else None
        if not keeps_run(row.name):
            if order is not None and joins(True, order.get("mode") or "standard"):
                if self.run is None:
                    self.run = 1 + max((o["visit"] for o in self.orders.values()), default=0)
            else:
                self.run = None
        if not refused and row.commits:
            self.commitment = {"tool": row.name, "args": copy.deepcopy(args)}
        for mode in result.get("failure_modes") or ():
            self.indicating.setdefault(mode.get("component"), set()).update(mode.get("channels") or ())
        if result.get("component") and result.get("indicating_channels"):
            self.indicating.setdefault(result["component"], set()).update(result["indicating_channels"])
        if order is not None:
            item = copy.deepcopy(order)
            item.setdefault("prediction_id", args.get("prediction_id"))
            item["visit"] = self.run if self.run is not None else 1 + max((o["visit"] for o in self.orders.values()), default=0)
            self.orders[item["id"]] = item
            if "open_work_orders" not in status:
                members = self._visits().get(item["visit"], [])
                for component, _created, _execute, close in self._schedule(members):
                    for held in self.orders.values():
                        if held["visit"] == item["visit"] and held["component"] == component and held["status"] != "closed":
                            held["expected_close_t"] = close
        if "open_work_orders" in status:
            opened = {o["id"]: o for o in status["open_work_orders"]}
            for identifier, held in self.orders.items():
                if identifier in opened:
                    held["expected_close_t"] = opened[identifier].get("expected_close_t")
                elif held["status"] != "closed":
                    held["status"] = "closed"
        closed = list(result.get("work_orders_closed") or ())
        for notice in answer.get("notifications") or ():
            if (notice.get("event") or notice.get("kind")) == "work_order_closed":
                closed.append({**notice, "closed_t": notice.get("t_end", notice.get("t"))})
        for item in closed:
            if item.get("id") in self.orders:
                self.orders[item["id"]].update(status="closed", closed_t=item.get("closed_t"))
        if refused or row.role != "observe":
            return
        group = args.get(row.series) if row.series else None
        for served in result.get("served") or ():
            self._paid.setdefault(group, set()).add(served["t"])
        observations = answer.get("observations") or ()
        for observation in observations:
            if observation.get("t") is not None:
                self._paid.setdefault(group, set()).add(observation["t"])

    def walk(self):
        return RecordedWalk(self)

    def sections(self, vocabulary):
        sections = []
        until = self._status.get("recorded_until")
        if until is not None:
            first = self._status.get("recorded_from")
            rows = [(group, first, until, sum(1 for unit in self.paid(group)
                                            if (first is None or unit >= first) and unit <= until)) for group in self.groups]
            sections.append((f"Record of the {vocabulary.short_noun}", ["Series", "First", "Last", "Paid"], rows))
            if not self.clock_runs:
                sections.append(("Record status", [], ["The record stays as it is."]))
        walk = self.walk()
        note = walk.completion_note()
        if note:
            sections.append(("Repair completion", [], [note]))
        return sections


class RecordedWalk(Walk):
    def __init__(self, ledger):
        self.ledger = copy.deepcopy(ledger)
        self.time = ledger.time
        self.price = self.calls = self.duration = 0
        self.run = ledger.run
        self.visits = self.ledger._visits()
        self.opened = dict(ledger.open_targets())
        self.planned = []
        self.verified_at = None

    def totals(self):
        return self.price, self.duration, self.calls

    def open_targets(self):
        return {target: close for target, close in self.opened.items() if close is None or close > self.time}

    def _rules(self):
        ledger = self.ledger
        durations = ledger._durations()
        _, orders, visit = ledger._prices()
        return Rules(durations["lead"], durations["down"],
                            priority=((ledger.facts or {}).get("processes") or {}).get("priority") or {},
                            order_price=orders, visit_charge=visit,
                            read_duration=durations["read"] if ledger.flags.get("reads_take_time", True) else 0,
                            first_offset=int("recorded_until" in ledger._status),
                            summary_call=ledger.flags.get("summary_call", True), clock_runs=ledger.clock_runs,
                            wait_served=ledger.flags.get("wait_served", True), forward_read=self._forward())

    def _forward(self):
        ledger = self.ledger
        return (ledger._durations()["read"] if not ledger.flags.get("wait_served", True)
                and not ledger.flags.get("reads_take_time", True) and ledger.clock_runs else 0)

    def _targets(self):
        return tuple(sorted(set(self.opened) | set(self.planned)
                            | {target for item in self.ledger.pending() for target in item["targets"]}))

    def _tail(self, repairs=(), commit=None):
        ledger = self.ledger
        targets = tuple(set(self._targets()) | set(repairs))
        call = ledger.verifying_call(targets)
        read_price = self._read_units(call[0], 1)[0] * ledger._prices()[0][call[0]] if call else 0
        commit = ledger.commitment is None if commit is None else commit
        return completion(self._rules(), self.time, new=repairs, visits=self.visits,
                                 pending=[item["closed_at"] for item in ledger.pending()], read_price=read_price,
                                 commit=commit, run=None if commit else self.run, verifiable=call is not None)

    def needs(self, repairs):
        tail = self._tail(tuple(repairs))
        return Needs(tail.price, tail.cycles, tail.calls)

    def _read_units(self, group, count):
        ledger = self.ledger
        until = ledger._status.get("recorded_until")
        if until is None:
            return count, None
        first = ledger._status.get("recorded_from", until - count + 1)
        paid = set(ledger.paid(group)) | set((ledger._status.get("unrecorded") or {}).get(group) or ())
        fresh = [unit for unit in range(until, first - 1, -1) if unit not in paid][:count]
        return (count, None) if not fresh and (ledger.grows or self._forward()) else (len(fresh), fresh)

    def step(self, row, args):
        ledger = self.ledger
        if row.role == "advice":
            return StepCost(0, 0, 0, False, ())
        needs_facts = ledger.facts is None and (row.role == "observe" or row.write == "repair" or row.waits is not None or row.ends)
        if needs_facts:
            return StepCost(0, 0, 1, True, ())
        price = duration = 0
        calls = 1
        reasons = []
        joined = self.run
        self.run = None
        if row.role == "observe" and row.series:
            group, count = args[row.series], args.get("cycles", 1)
            if group not in ledger.groups:
                return StepCost(0, 0, 0, False, (f"unknown series {group!r}",))
            fresh, units = self._read_units(group, count)
            if not fresh and not ledger.clock_runs:
                self.run = joined
                return StepCost(0, 0, 0, False, (), "nothing_new")
            targets = self._targets()
            verifying = ledger.verifies(row, args, targets)
            forward = self._forward() and verifying and bool(targets)
            if forward:
                fresh, units = count, None
            price = fresh * ledger._prices()[0][group]
            duration = count * (self._forward() if forward else ledger._durations()["read"]
                                if ledger.flags.get("reads_take_time", True) else 0)
            if verifying:
                self.verified_at = self.time + duration if self._forward() else self.time
            if units is not None:
                ledger._paid.setdefault(group, set()).update(units)
        elif row.write == "repair":
            component = args[row.target]
            if component not in ledger._prices()[1]:
                return StepCost(0, 0, 0, False, (f"unknown repair target {component!r}",))
            if component in self.opened and (self.opened[component] is None or self.opened[component] > self.time):
                reasons.append(f"an order on {component} is still open")
            price = ledger._prices()[1][component]
            if joined is None:
                price += ledger._prices()[2]
                joined = ("plan", self.calls)
            self.run = joined
            self.visits.setdefault(joined, []).append((component, self.time, None))
            self.planned.append(component)
            for target, _created, _execute, close in ledger._schedule(self.visits[joined]):
                self.opened[target] = close
        elif row.waits:
            if not ledger.clock_runs:
                reasons.append("no clock runs, so no wait is possible")
                calls = 0
            else:
                duration = args[row.waits] * ledger._durations()["wait"]
                moments = set()
                for members in self.visits.values():
                    moments |= visit_moments(ledger._schedule(members))
                calls = wait_calls(self.time, self.time + duration, moments, ledger.flags.get("summary_call", True))
        if row.commits:
            ledger.commitment = {"tool": row.name, "args": copy.deepcopy(args)}
        if row.ends:
            reasons.extend(self.end())
        self.price += price
        self.duration += duration
        self.time += duration
        self.calls += calls
        return StepCost(price, duration, calls, False, tuple(reasons))

    def end(self):
        ledger = self.ledger
        tail = self._tail(commit=False)
        status = ledger.status()
        unlimited = lambda value: math.inf if value is None else value
        fits = (self.price + tail.price <= unlimited(status["budget_left"])
                and self.calls + tail.calls <= unlimited(status["steps_left"])
                and self.time + tail.cycles < unlimited(status["time_limit"]))
        if not fits:
            return []
        closes = [close for members in self.visits.values() for *_rest, close in ledger._schedule(members)]
        closes += [item["closed_at"] for item in ledger.pending()]
        if not closes:
            return []
        if max(closes) > self.time and (tail.reads or ledger.flags.get("wait_served", True)):
            return [f"finish precedes the last repair close at {max(closes)}; wait or read forward before finishing"]
        if tail.reads and (self.verified_at is None or self.verified_at < tail.first):
            return [f"read the repaired targets at or after {tail.first} before finishing"]
        return []

    def completion_note(self):
        """Explain a close that none of the available clock tools can reach."""
        tail = self._tail(commit=False)
        if tail.to_close and tail.first is None and (not self.ledger.clock_runs
                                                   or not self.ledger.flags.get("wait_served", True)):
            return "Known repairs cannot reach their close with the available clock tools."
        return None
