# Work orders tied to the agent's own beliefs

Status: settled, not built on this commit. This page is the whole design of two rules of the CausalDiagnosis agent (an order must follow from the agent's own stated beliefs, and a diagnosis must follow a reading), of the board texts that remove the cause of a repeated order, and of a fix to how the plan check counts the run of orders.

Base: the build lands after the alignment change of the agent, which renames the plan field that names the followed candidate from `branch` to `follow`, removes the plan mode, lets a diagnosis write its levels out, and makes the controller write itself the prediction identifier that an order cites. Paths and names below are those of this commit. Where the alignment change renames a field, the design says which behavior it means.

No environment file and no file of the CausalDiagnosis MCP server changes. The two reference designs (Plan-and-Execute and Agents-as-Tools) are untouched.

## 1. Problem

The CausalDiagnosis agent can place work orders that its own diagnosis contradicts. Nothing in the agent ties an order to what the agent believes:

- the plan check asks only that a diagnosis or a declaration exists;
- the controller asks only that a cited prediction identifier is known;
- the environment executes every well-formed order and records its cost in a hidden flag.

An order on a component that the submitted diagnosis holds healthy is counted by the verifier as an unnecessary replacement, which voids the pass. The fix must hold the agent to its own beliefs, must give an extra, wrong or unneeded order its cost, and must not let any refusal reveal hidden state.

## 2. Current behavior

### 2.1 The path of an order

| Place | Code | What it checks today |
| --- | --- | --- |
| Plan check, order step | the order branch of `step_problems` in `CausalDiagnosis/agents/Causal_Diagnosis_Agent/plan/plan_check.py` | The component is a component of the profile. A commitment exists on the board or earlier in the plan. No order on the component is open at that step. The price, the visit and the call are added to the walk. Nothing reads the levels of the commitment or of any candidate. |
| Controller, order step | `_order` in `CausalDiagnosis/agents/Causal_Diagnosis_Agent/controller.py` | The same commitment guard. With the server, any `prediction_id` that the board knows is accepted, without a check that its action covers the component, and identifiers never retire. The model's own floor `recovery_at_least` is the only expectation. Then the call. |
| Standing steps | the head of `CausalDiagnosis/agents/Causal_Diagnosis_Agent/plan/standing.py` | "No other kind stands: a work order is a new act each time", and an order on a component whose order is open "is refused by the plan check, not stood". |
| Environment | `_create_work_order` in `CausalDiagnosis/environment/Causal_Diagnosis_Environment/env.py` | Refuses an order before a commitment, on an unknown component, with malformed fields, on a component with an open order, or beyond the budget. It does not look at the level of the component. |
| Hidden flag | `create_order` in `CausalDiagnosis/environment/Causal_Diagnosis_Environment/clock/episode_clock.py` | Sets `unnecessary` when the component is at its healthy level at creation and is not held by an emergency repair. The flag is a hidden field, and `WorkOrder.public()` never shows it. |
| Verdict | `CausalDiagnosis/environment/Causal_Diagnosis_Environment/verifier/verdict.py` | The pass needs every diagnosed level right, the healthy combination at the end and no unnecessary order. The failure class is `unnecessary_replacement` (`CausalDiagnosis/environment/Causal_Diagnosis_Environment/verifier/failure_class.py`). `CausalDiagnosis/docs/metrics.md` states the same. |
| Prompts | the order line and the rules sentence of both system prompts in `CausalDiagnosis/agents/Causal_Diagnosis_Agent/prompts.py` | "The controller places the order after a diagnosis or a declaration only", and "no work order on a component with an open order; no work order without a prior diagnosis or declaration". No sentence says which components an order may name. |
| Rule path | `CausalDiagnosis/agents/Causal_Diagnosis_Agent/plan/rule_controller.py` | The model-free rule orders only the current faulty set of one candidate (`_current_faulty`), and "the fallback on the diagnosis never reorders a component that had an order". The rule path already behaves as this design asks. Only plans written by a model do not. |

### 2.2 How an order list can contradict the diagnosis

Read from the code, the path is this:

1. Before any reading the ranking is the uniform prior, yet the board prints the ranking table with ranks and a table of troubleshooting plans whose first row reads rank 1 with a repair plan (`_render_ranking` and `_render_branches` in `CausalDiagnosis/agents/Causal_Diagnosis_Agent/situation_board/board.py`).
2. The server orders candidates by mass and then by the combination in component order (`CausalDiagnosis/mcp_servers/Causal_Diagnosis_MCP/tools/causal_tools.py`). Under equal masses rank 1 is therefore the numerically smallest level tuple, an artifact of how levels are encoded, the same in every episode.
3. A model can plan a read, a diagnosis of rank 1 and orders on that candidate's faulty set.
4. When the read changes the top candidate, the read's expectation fails and the plan stops (a surprise, in `_execute` of the controller). The next board still lists the order steps of the stopped plan with the status "pending" (`_render_plan`).
5. The model can then repeat the stopped plan. The diagnosis of rank 1 now submits the new top candidate, the orders are sent unchanged, and an order on a component that the submitted diagnosis holds healthy passes the plan check, the controller and the environment.

The rule of section 3 removes the unnecessary orders. It does not by itself make such an episode pass, since a wrong diagnosis or a diagnosed component left without an order still voids the pass.

### 2.3 What already ties a repair to the belief, as advice

The agent already computes which repair the belief and the declared prices support, and all of it is advice. The server advises and never replaces the model, and the plan check keeps only the rules that do not come from the server.

- The server prices every previewed repair plan from the declared rules (`CausalDiagnosis/mcp_servers/Causal_Diagnosis_MCP/advice/decision_rule.py`, documented in `CausalDiagnosis/docs/causal-diagnosis-mcp.md`). A branch carries `expected_loss_if_acted` and `cost_to_restored.act_now`.
- The agent ranks the plans by that cost (`CausalDiagnosis/agents/Causal_Diagnosis_Agent/plan/repair_budget.py`) and prints the cheapest as advice (`CausalDiagnosis/agents/Causal_Diagnosis_Agent/plan/advice_lines.py`): before the commitment, after a refuted plan, and, only when no plan is left, the components of the faulty set with the most mass that hold no open work order (`Board.top_set`).
- "None of it binds the model" (`advice_lines.py`).

Two gaps follow. An order is checked against none of this. And after a commitment that was not refuted, while previewed plans exist, the advice says nothing about repairs, which is exactly the state of the deterioration row after a component drops.

### 2.4 The deterioration row

On the deterioration preset (`CausalDiagnosis/configs/layer_presets/deterioration.json`) a component drops one level in a cycle with a chance that grows with its depth (`CausalDiagnosis/environment/Causal_Diagnosis_Environment/layers/layer_5_deterioration_and_failure.py`), so a healthy component can become faulty after the diagnosis. The drops are hidden events. The diagnosis is scored against the truth at the write, while the pass also needs the healthy combination at the end. A component at its worst level fails after its declared patience, and the failure ends the episode. An order closes after its lead time and its repair downtime.

Every preset and ablation variant that lets levels move lists the priced layer. The only rows without prices are `CausalDiagnosis/configs/layer_presets/base.json` and `CausalDiagnosis/configs/healthy_control.json`, and neither has the deterioration layer or the repair rules.

### 2.5 What the declared prices say on each kind of row

The downtime rates are a switch of the third layer (`CausalDiagnosis/environment/Causal_Diagnosis_Environment/layers/layer_3_advanced_real_time.py`), so a row without that layer carries a table of zeros.

| Row | Part price and repair charge | Downtime rates | Stopped rate |
| --- | --- | --- | --- |
| base | none | none | none |
| priced, real_time | declared | all zero | zero |
| advanced_real_time, repair_rules, deterioration | declared | declared by level | declared |

On the priced and the real_time row a fault left unrepaired therefore costs no money, while the pass still needs the repair. Section 3.3 draws the consequence.

## 3. Design

### 3.1 The rule

A work order is the agent's claim that a component is faulty now. The rule holds the agent to its own stated beliefs, its commitment and the candidate its plan follows. It reads no hidden state, holds no number and no price, and names no asset.

Terms, each a fact the board already holds, plus one new counter:

- The commitment is the diagnosis or the declaration that stands (`Board.committed`). One commitment stands per episode. The diagnosed set D is the set of components that the submitted diagnosis holds off their healthy level (`Board.faulty_set`).
- A component holds a standing order when an order of the agent's on it is open, or has closed while no refutation stands. This is the rule path's own definition, so a repair that a later reading refuted no longer counts.
- A reading is newer than the commitment when the board has absorbed an observation after the commitment was written. The board counts observations (`Board.observations`). The one new fact is that count at the write of the commitment, recorded in `_diagnose` and `_declare` of the controller, as `Board.record_refuted` already keeps a count for a refuted plan.
- The followed candidate is the candidate that the plan names as the one it follows (the plan field `branch` on this commit, `follow` after the alignment change), a rank among `Board.candidates()`: the ranking's candidates, then the model's own. Its current combination is its belief about now, "which a closed order may have shrunk" (`rule_controller.py`).

An order step on component c is warranted when one clause holds at the moment the step is reached.

- **Clause A, the commitment.** The standing commitment is a diagnosis, c is in D, and c holds no standing order.
- **Clause B, a newer belief.** The commitment is a declaration, or a reading is newer than the diagnosis. In either case the followed candidate holds c off its healthy level in its current combination. A candidate of the model's own counts when the model listed it after that reading (`Board.candidates_seen`), since a list made before a reading cannot reflect it.

Nothing else warrants an order. A plan that follows no candidate has clause A alone. Section 3.4 says what happens to an order that is not warranted.

### 3.2 Why these two clauses

**Clause A is the only order set that can still pass.** The pass is one product on every row: a correct diagnosis, the healthy combination at the end and no unnecessary order. Let d be the submitted diagnosis and h the truth at the write. If d equals h, an order outside D is unnecessary and a component of D left without an order is a fault left, so every order set other than D loses the pass. If d differs from h, the pass is lost already. So after the write, on the evidence of the write, ordering exactly D is the only choice that keeps the pass, whatever the probabilities and the prices. The server's own loss on a row without prices says the same: "one level off, one unnecessary order or one fault left voids the pass" (`decision_rule.py`). The model-free rule path already orders this set and no other.

**Clause B exists because the belief can move after the write and the commitment cannot.** A reading after the diagnosis can show that a repair did not take (the repair rules, a refuted plan), that a component dropped on the deterioration row, or that the diagnosis missed a fault. The diagnosis is locked, so an order is the only act left that can answer the new belief, and the asset is restored only if that order is placed. The clause asks for two things the agent itself states: evidence that postdates the diagnosis, and a candidate that it chooses to follow and that holds the component faulty. The ranking only supplies the content of the candidates, as it does when a diagnosis names a candidate by rank ("A diagnosis submits the combination of the candidate it names", `board.py`). The model may follow any listed candidate or list one of its own, so the ranking stays advice.

**Why clause B asks for a newer reading after a diagnosis.** On the same evidence the diagnosis is the agent's statement that c is healthy. An order on c then contradicts it and can never raise the pass. On a row with downtime rates the expected money can favor such an order (section 3.3), and the rule gives that up on the same evidence, because the main comparison rests on the pass and Top-1.

### 3.3 The expected cost of an order, from the declared prices

The formula exists in the server. What matters is where it can decide and where it cannot.

**The formula.** With the costs that the server prices in the unit of the row, for one component c with fault probability p_c under the newest belief:

- ordering c costs, in expectation, `(1 - p_c) * U_c`, where U_c, an unnecessary replacement, is the part plus the repair charge plus the stopped rate over the repair downtime;
- leaving c costs, in expectation, the sum over its faulty levels of `P(c at level) * rate_c(level) * remaining horizon`, a missed fault.

The repair loss of the server adds these two parts component by component (`_component_losses` in `decision_rule.py`), so the order set with the least expected repair loss holds exactly the components for which the first quantity is below the second. With one faulty level and M_c its missed cost, that is `p_c > U_c / (U_c + M_c)`, the threshold of a cost-sensitive decision (Elkan, "The Foundations of Cost-Sensitive Learning", IJCAI 2001). No number is typed: U_c, the rates and the horizon are declared by the layer, and p_c comes from the ranking after the newest reading.

**Where it decides.**

| Row | What the comparison says |
| --- | --- |
| advanced_real_time, repair_rules, deterioration | A threshold that moves with the level and with the cycles left: it falls as the downtime rate of the level rises and rises as the horizon nears. A typed cut could not follow the horizon. |
| priced, real_time | Never order, since a fault left costs no money on these rows. The pass needs the repair all the same. |
| base | Not defined per component. The declared loss is joint and counted once, so "the best act is the most probable combination" (`CausalDiagnosis/docs/causal-diagnosis-mcp.md`). |

**The consequence.** A check that refused orders by expected money would refuse every repair on two kinds of row and would have no rule on a third. The declared prices do not carry the value of a restored asset on those rows. The pass does. The server met the same gap on the row without prices and closed it by charging "the calls left before the step cap" for anything that voids the pass (`decision_rule.py`). A binding money rule would first need that step for the priced rows, a design of its own. The rule of section 3.1 does not need it: clause A is derived from the pass, which is the same on every row, and uses no price.

**What the design does with prices.**

1. Prices advise, and the model weighs them. The board already shows, for every previewed repair plan, its price, its duration and its predicted cost, and the fault probability of every component. They answer the one question the rule leaves to the model: which candidate to follow under clause B.
2. The advice after a commitment gains the state it lacks today (section 2.3). After a commitment that was not refuted, the advice names the components that the agent's beliefs hold faulty and that hold no standing order: with no reading newer than the diagnosis, those of D; with a newer reading or after a declaration, those of the faulty set with the most mass (`Board.top_set`), with the rank of a candidate that holds that set, so that the model can follow it. This is the line that `advice_lines.py` prints today only when no plan is left, with its condition widened. It uses the belief and no price, so it is right on every row, and it never names an order that the rule would refuse.

### 3.4 The two gates and what happens to an order

**The plan check** judges the step when the board and the walk already decide it. The walk knows the commitment that an earlier step of the plan makes (`Walked.commitment` in `standing.py`) and the orders that earlier steps place. It cannot know the belief after a read that the plan still has to make. A diagnosis by rank is resolved when it is reached, after the controller has ranked again on the evidence of that read, so the commitment of the walk is then only the candidate of plan time. The plan check therefore defers an order whenever a read step that does not stand precedes it anywhere in the plan, and leaves it to the controller.

**The controller** (`_order`) asks the same function on the board as it is when the step is reached, beside the commitment guard. When clause B is needed and the ranking is not current (`Board.ranking_is_current`), it ranks again first, as `_diagnose` does.

Both gates call one function in one module, so the two cannot drift apart. It answers one of three things:

| Answer | When | What the gate does |
| --- | --- | --- |
| Warranted | Clause A or B holds | The order is placed. |
| Deferred (plan check only) | A read that does not stand precedes the order in the plan | The plan check accepts the step, and the controller decides at the step. |
| Refused | Everything else: c is outside every stated belief, or c holds a standing order of the agent's and clause B does not hold | The plan check cuts the plan at this step (`_cut_plan`): the steps before it run, the order and the steps after it do not, and the next planning turn reads the reason. At the step, the controller fails the order before any call, a surprise that stops the plan. |

**A repeated order is refused, and its cause is removed.** A repeated order on a component that holds a work order of the agent's is a mistake that must not occur. It is no standing step, the design removes its cause, and where it still occurs it is refused with a reason that names the order. `standing.py` keeps its head unchanged, and the test of the open order in `CausalDiagnosis/agents/Causal_Diagnosis_Agent/tests/test_standing_steps.py` keeps its expectation.

The two cases:

- **Open order.** It exists only where an order stays open after its call, a row with a clock or with the repair card on. There the plan check refuses a second order today with a text that names the order and its close (`core_texts.OPEN_REPAIR` with `OPEN_REPAIR_UNTIL` in `CausalDiagnosis/agents/utils/core_texts.py`), and the environment refuses it as well. Nothing changes in the plan check.
- **Closed order whose repair no reading has refuted.** On a row without a clock and with the repair card off, the environment settles an order inside its own call (`env.py`, `episode_clock.py`). A row has no clock when its clock mode is declared and every declared duration is zero, and the repair card is the dependency card or the visit card. The base row ("every declared duration is zero") and the priced row ("there is no clock") are such rows. A repeated order there meets a closed order, and on every other row it meets one once the order has closed. Today nothing checks it: the controller sends it, and the environment creates a second order and flags it as unnecessary when the first repair took. The rule refuses it with the reason that names the closed order, the same handling as the open case, so that the rows stay comparable.

What removes the cause, each from a fact that the board holds:

1. The steps behind a surprise are shown as "not run" (section 3.5), where today they stay "pending".
2. After a cut, the last plan on the board holds only the steps that ran, and a note names the cut steps with their reasons (`_cut_plan`). Unchanged.
3. The reason of a refused order lists the components of the diagnosis that have no work order yet and those that have one (section 3.5).
4. The board lists every work order with its status and its expected close, and where a clock runs the status names the open orders and their closes. Unchanged.
5. The advice after a commitment names only the components that still hold no standing order (section 3.3, item 2).
6. The repair plan column of the troubleshooting table marks a component that already holds a work order of the agent's (section 3.5). It is the last hunk of the board change and can be dropped alone, and nothing above rests on it.

**Why an unwarranted order is refused and not skipped.** A skipped order would let a `finish` of the same plan end the episode on a plan that the controller changed and the model never saw. The cost of a refusal is one planning request when the model drops the order.

**The turn after a refusal.** Plan P: diagnose (D holds x and z), order x, order y (outside D), order z, finish. A read precedes in an earlier plan, so the plan check judges the orders. It cuts at y. The diagnosis and the order on x run. The reason for y lists z as still without a work order and x as holding one. On a row where orders take time, x is now open and the board shows its close. On a row without a clock, x closed inside its call. Next turn, four behaviors:

1. The model writes what is left: order z, then its wait or read and finish. z is placed. No call of the environment lies between x and z, since a planning turn is none (`CausalDiagnosis/utils/public_rules/visits.py`), so z joins the visit of x and pays no second visit charge. Cost against a plan without y: one planning request.
2. The model repeats P without y. The diagnosis stands (clause `same_commitment` of `standing.py`). The order on x is refused: on a row where orders take time by today's reason, which names the open order and its close, and on the base and the priced row by the reason that names the closed order. The plan is cut at its second step, and nothing before the cut makes a call, so the turn takes the step without a call. z is not placed in this turn. That step counts against the step cap and is a step of the clock. It ends no run of orders, so z still joins the visit of x once the model writes behavior 1. Cost: two planning requests and one step.
3. The model repeats P with y. The plan is cut at x as in behavior 2, and the reasons for x and for y both go to the next turn. Cost as behavior 2.
4. The model repeats a plan that leads with a read. A read that is sent again stands only while the board holds every recorded cycle of its group and the record cannot have grown since the latest answer (clause `nothing_new` of `standing.py`). Where it stands, the turn is behavior 2 or 3. That is so on the base and the priced row, where no cycle passes outside a wait. Where thinking runs the clock, the record grows between calls and the read never stands, and the clock of record of the real_time, advanced_real_time, repair_rules and deterioration presets is such a clock. On a declared clock the read does not stand once a call that took time has recorded cycles that the board does not hold. In these cases the read is made again before the cut. It costs its price and a step, and as a call of the environment it ends the run of orders, so z, once written, opens a second visit with a second visit charge where a visit has one. This cost comes from the read and not from the refusal, and for an open order it is today's behavior as well.

A model that sends the same plan every turn never places z, because each plan is cut at x before z is reached. The episode then ends at the step cap with z unrepaired (risk 1). The board texts are there so that a model which sees its order as placed does not send it again, and the measurement of section 7.5 counts whether the served model still does.

### 3.5 The texts

**Reasons.** Each names the change first, as every reason of the plan check does, and uses only facts on the board. Wording for the builder to fit to the names of the tree it lands on:

| Case | Text |
| --- | --- |
| Refused. A diagnosis stands, c is outside D, no newer reading | "leave this step out, since your diagnosis holds {component} at its healthy level and no reading is newer than the diagnosis; the components it holds faulty that have no work order yet are {list or none}, and those with a work order of yours are {list or none}" |
| Refused. A newer reading exists or a declaration stands, and the followed candidate holds c healthy | "leave this step out, or follow a candidate that holds {component} faulty, since the candidate you follow, rank {rank}, holds it at its healthy level" |
| Refused. The same, and the plan follows no candidate | "name the candidate you follow, since a work order outside your diagnosis needs a candidate that holds {component} faulty" (after a declaration: "since a declaration names no faulty component") |
| Refused. The followed candidate is the model's own and was listed before the newest reading | "list your candidates again after the latest reading, since the candidate you follow was listed before it" |
| Refused. c holds an open order | The text of today's refusal, unchanged (`core_texts.OPEN_REPAIR` with `OPEN_REPAIR_UNTIL`). It names the order and its close. The function is not asked for a step that an existing check has already refused. |
| Refused. c holds a closed order whose repair no reading has refuted, and clause B does not hold | "leave this step out, since your work order {id} on {component} has closed and no reading since its close holds {component} faulty again; the components your diagnosis holds faulty that have no work order yet are {list or none}" |

**The open case at the controller.** An order on an open order that reaches the controller is sent today, and the environment refuses it. A refused call ends the run of orders and counts among the refusals of the episode, which feed the failure class of repeated malformed calls. Under this design the function refuses such an order before the call, with the same text. This departs from today at the controller alone.

**Prompts.** Both system prompts state the rule, since a refusal for a rule that the prompt never stated costs planning requests. The order line gains: "A work order names a component that your diagnosis holds faulty and that has no work order of yours yet, or, after a declaration or a reading newer than your diagnosis, a component that the candidate you follow holds faulty now." The rules sentence gains, beside "no work order without a prior diagnosis or declaration": "no work order on a component that neither your diagnosis nor, after a declaration or a later reading, the candidate you follow holds faulty". The prompt without the server keeps the same two sentences, with "your candidates" where the other says the ranking. The prompts hold a table of substitutions for a row that does not serve a step kind, where the sentences that name a declaration lose it. The new sentences name a declaration, so their pairs join that table.

**Board.**

- Ties. When the first two candidates of the ranking hold equal mass as the reply states them, the ranking section carries the sentence "The first {n} candidates hold equal mass, so none is ahead of the others and their order carries no information", n being the number of leading rows that tie (`_render_ranking`). The troubleshooting section (`_render_branches`) carries "The candidates of the ranking tie, so these plans are in no order of evidence". Its own mass column is the mass of a faulty set and differs between rows even under the prior, so the sentence there speaks of the candidates and not of that column. Equality of the reported candidate masses is the condition: no tolerance is typed, and the uniform prior ties exactly.
- Steps that did not run. After a surprise, the steps behind the stopped step are shown as "not run" in the last plan, where today they stay "pending" (the status is written in `_execute` and printed by `_render_plan`).
- Orders already placed. In the repair plan column of the troubleshooting table, the step of a component that holds a standing order of the agent's carries a mark with the order's identifier and status, from the board's own list of orders. The builder fits the wording so that the helpers of the suite still read the cell, or their edit goes into the checks change.

### 3.6 Why the environment must not refuse an order on a healthy component

1. A refusal would tell the agent the hidden level. `unnecessary` is a hidden field, and the public form of a work order never shows it. The environment states its own principle beside the hidden events: an ineffective repair "shows only in the readings, as on a real rig" (`env.py`).
2. A refusal would be a free oracle. An agent could order every component and read the faulty set from the refusals. `CausalDiagnosis/docs/metrics.md` names this play under the gaming notes of the pass: "Ordering every component restores the asset and counts an unnecessary order for every healthy component". With a refusal the same play would restore the asset with no unnecessary order.
3. The measure would disappear. `unnecessary_replacement` is one of the failure classes and a factor of the pass and of "restored with no unnecessary order". If the environment refused such orders, the count would be zero for every agent, and the tables could no longer separate a design that orders with care from one that does not.
4. A real maintenance system accepts a work order on a healthy component and charges for it. The cost of the unneeded work is the signal.

The same holds for any agent-side check that reads a hidden field. This design reads the board alone.

### 3.7 Walk-throughs

**The path of section 2.2.** The first plan holds a read, a diagnosis of rank 1 and its orders. The read does not stand, so the plan check defers the orders. The read then surprises and stops the plan, and the board of the next turn shows the stopped steps as "not run" and says that the first candidates of the prior were not ahead of one another. If the model repeats the plan all the same, the read now stands, so the plan check judges the orders: the diagnose step makes the commitment with its levels, an order on a component of D passes under clause A, and the order on a component that the diagnosis holds healthy is refused with the first reason of section 3.5. The plan is cut there, and section 3.4 walks the turn after it. Had the read not surprised, the controller would have judged each order at its step against the diagnosis actually submitted, with the same outcome.

**The deterioration row.** The agent diagnoses and orders D under clause A. A healthy component X then drops. The agent cannot know before a reading: the drop is a hidden event, and an alarm is a notification, not a reading.

- An order on X before any reading is refused: the agent holds no belief that X is faulty, and if X has not dropped, the environment counts the order as unnecessary at creation. A preventive order has no declared price that could justify it: the asset declares no collateral chance, and the flag does not know intent.
- After a reading, the ranking holds X faulty, the advice names X and the rank of a candidate that holds it faulty, the model follows that candidate and the order on X passes under clause B. A plan may hold the read and the order together: the plan check defers the order and the controller judges it on the ranking after the read.
- The diagnosis stays scored at the truth of its write, so the drop does not make it wrong, and the pass then needs the order on X.
- Time matters on this row: a component at its worst level fails after its patience, and an order takes its lead time and repair downtime to close. A refusal costs a planning turn, which moves the clock where thinking is timed, so the prompt states the rule before the first order.

**A declaration of insufficient evidence.** A declaration names no faulty component, so clause A has no set, and it cites a reading by an existing rule. Orders after it fall under clause B without the recency condition: the model names the candidate it follows and may order that candidate's current faulty set. The advice names the components of the faulty set with the most mass and a rank to follow. The rule path orders the current faulty set of the candidate it names after its declaration, which clause B accepts. After a declaration no pass is possible, while an unnecessary order still costs its price and the measure "restored with no unnecessary order". The design adds no rule on when to declare.

**The healthy start.** The diagnosis holds every component healthy, D is empty, and every order is refused unless a later reading and a followed candidate support it. The control passes "when the diagnosis names every component at its healthy level and no work order is created" (`CausalDiagnosis/configs/healthy_control.json`).

### 3.8 Sweep of the class: step kinds accepted without a tie to the belief

| Step or field | Today | Handling |
| --- | --- | --- |
| order, the component | the plan check checks the commitment only | Bound by this design. |
| order, the cited prediction | the controller accepts any known identifier, and identifiers never retire | The alignment change makes the controller write the identifier itself. If this build lands on a tree without that change, the hole stays and is a task of its own. |
| diagnose before any reading | accepted when candidates exist, and with the server the prior is a ranking; a declaration needs a reading; the verifier's first failure class is `premature_diagnosis` | Bound by section 3.10, a change of its own after the order rule. |
| diagnose while the server says read first | advice | Left as advice: the server advises and never replaces the model. |
| declare on a concentrated belief | accepted | Left. A rule on declarations would follow from a measurement and is not part of this design. |
| finish with components of the belief unrepaired | accepted, "a finish is never held back" (`prompts.py`) | Left unbound: a finish must stay available when the budget, the horizon or the step cap leaves no room. The advice line of section 3.3 names what is still unrepaired. |
| the rank a plan follows | checked only to lie among the candidates | Gains its meaning through clause B. |
| read | its own expectation `top_rank`, reads are advice | Left. |
| wait | no tie to the belief | Covered by CausalDiagnosis/docs/designs/waits-and-notices.md for its bound. |
| the server reply before any reading (not a step) | tied candidates are listed in level order, and troubleshooting plans are previewed for them | A change of the server's reply on every row with the server, so a design of its own. The board sentence of section 3.5 covers this agent meanwhile. |
| the cost choice among repair plans (not a step) | `cost_to_restored.act_now` adds the plan's price and the belief times what acting can cost beyond the outlay. On the priced and the real_time row a fault left costs nothing, so by this definition the cheapest plan with a component is the smallest one whatever its mass, and the advice after a refuted plan and the rule path after a declaration would follow it | An open fact, derived from the definition and the zero rates and not run, to be checked on development starts before anyone builds on the cost choice. It does not change which orders the rule accepts, and the new advice line does not use it. |
| a repeated order on a component that holds a work order of the agent's | the open case is refused and the plan is cut; the closed case is sent | Both refused with a reason that names the order (section 3.4). |

### 3.9 The run of orders behind a step that makes no call

**The fault.** Orders created one after another with no other call between them form one visit with one visit charge. The environment and the board end that run only at a call of the environment (`keeps_run` in `CausalDiagnosis/utils/public_rules/visits.py`, read by `board.py` and `env.py`). The walk of the plan check ends it at every step that is not an order ("every step but an order ends the run of orders", `plan_check.py`), also at a step for which the run makes no call: a step that stands and a recall. For two orders with such a step between them the walk therefore prices a second visit charge and schedules a second visit, where the environment charges and schedules one.

**The design.** In the walk, a step ends the run of orders only when the run of the plan will make a call of the environment for it. A step that stands and a recall leave the run as it was. The walk asks the one public rule for this (`keeps_run`) with the kind that the step will have in the run, a step without a call, and holds no second statement of the rule.

**Where it meets the order rule.** The order rule adds no standing step, since a repeated order is refused (section 3.4). The steps without a call that can lie between two orders are a step that stands by a clause of `standing.py` and a recall.

**What the walk counts for an order that the rule judges.** An order that the rule refuses will not run. The walk adds no price, no visit charge and no call for it and leaves the run of orders as it was, as it does today for an order on an unknown component, so that no reason on the plan as a whole (`_limit_problems`) rests on an order that the same rule refuses. A deferred order is counted by what the function answers on the walk's own state, the convention the walk already follows for a diagnosis by rank behind a read: nothing where the function refuses the order on that state, an order where it does not. A read of the plan can change the answer, and the walk then differs from the run by that one order (risk 9). Three behaviors of the base are left as they are: an order refused for want of a commitment is counted, so is an order refused on an open order, and the walk goes on counting the steps behind the first refused step.

**Why.** The head of `standing.py` states the aim: the plan check and the controller ask the same clauses so that the walk counts no call that the run will not make. The run of orders is the one place where the walk still counts such a call. A walk that prices a visit too many can refuse a plan that the budget pays, and a close scheduled a cycle late moves the finish check.

### 3.10 A diagnosis needs a reading before it

**The rule.** A diagnose step is refused when no reading precedes it. A reading precedes it when the board holds an observation (an identifier of the form `obs/` among `Board.known_ids()`), or when a read step that does not stand lies before it in the plan. This is the fact that the declaration rule already reads (`read_before` in `plan_check.py`). The opening reads (the profile, the failure modes, the fix history), an alarm and a recall are no readings.

**Why.** Without it a diagnosis of the prior makes blind orders coherent under clause A (risk 6): with the server the prior is a ranking, so rank 1 exists before any reading, and the plan check accepts its diagnosis today. The environment's verifier calls a diagnosis with no served read before it a premature diagnosis, the first class of its taxonomy (`failure_class.py`). The rule mirrors the one that the declaration has, reads the agent's own board, holds no number and is no rule of the server, so it is one of the rules that the plan check keeps.

**Two gates, one fact.**

- The plan check: the diagnose branch gives the reason below when `read_before` is false, for a step that does not stand. A diagnosis that stands restates the commitment and is not judged.
- The controller: `_diagnose` fails the step when the board holds no reading, after the check for a commitment that is held, so that a diagnosis that stands is not judged at this gate either, and before the call of the environment. The walk takes a read step as a reading, but the read can be refused or fail, it can serve nothing ("a read that the horizon or a repair left empty", `failure_class.py`), and with the expectations off a failed read lets the plan run on.
- Both read one predicate of the board, which holds the expression that `read_before` holds today, so that the two gates and the declaration rule cannot drift apart.

**Texts.** The reason, at both gates: "read a sensor group before this step, since a diagnosis needs a reading before it and none exists yet". The diagnose line of each prompt gains "It must follow a reading.", the words with which the declare line already opens its rule. The rules sentence of each prompt gains "no diagnosis before a reading" beside "no declaration before a reading it can cite". No text names a measure.

**What it does not change.** The existing reasons of the diagnose branch stay and come first ("no ranking exists yet; read first, or list candidates of your own under candidates"). The rule holds with and without the server. It covers a diagnosis that writes its levels out, since it judges the step by its kind. The two reference designs do not pass the plan check and are untouched.

**The rule-only path.** Its plan goes through the same check, and any reason replaces the plan by a bare finish (`_rule_or_finish`). The rule path reads while the board has no ranking, while the server advises a read or while a read batch is planned, and it diagnoses where the server advises the diagnosis, or where the ranking does not say read first or no test is affordable. Whether one of these occurs before any reading on a development start has not been run. Property 9 asserts that it does not. If property 9 is red on any start, the build stops and reports the property of the start, with no change to `rule_controller.py` inside this build.

**No exception.** Where no reading fits the budget, the horizon or the step cap, no diagnosis is possible, and the episode ends by a finish without a commitment, as it does today for a declaration. The rule is the mirror of the declaration's, which has no exception.

**The checks change.** The scripted helper `act_now` of the suite (`CausalDiagnosis/agents/Causal_Diagnosis_Agent/tests/test_causal_diagnosis_agent.py`) reads only while the board advises a read and else diagnoses at once, and many tests build a planner from it or from a helper named after it. Every scripted episode that diagnosed before a reading gains a read in the checks change, and the builder counts them before editing (criterion 18). The synthetic board of the suite (`_synthetic_board`) holds a reading, so the tests of the plan check on that board keep their boards.

### 3.11 Design choices and their reasons

| Choice | Why |
| --- | --- |
| An order must be warranted by a belief the agent itself stated, clause A first | after the write the diagnosed set is the only order set that can pass (section 3.2); the server's loss on a row without prices says the same; the rule path already orders this set |
| Clause B for a newer belief | one commitment per episode, the diagnosis scored at its write and the asset at the end, hidden drops on the deterioration row; troubleshooting acts on the current posterior after each observation (Heckerman, Breese and Rommelse, "Decision-Theoretic Troubleshooting", Communications of the ACM 1995, the source that `decision_rule.py` names) |
| The expected cost of an order advises and does not bind | it says "never repair" on the priced and the real_time row and is undefined per component on the base row (section 3.3); a value that can be computed is computed, and it is shown, not typed |
| Only self-consistency binds | the server advises and never replaces the model; `advice_lines.py` and the docstring of `step_problems` record the same |
| An order outside every stated belief is refused and cuts the plan; a repeated order is refused as well | a skipped unwarranted order followed by `finish` would end the episode on a plan the model never saw; a repeated order is a mistake that must not occur, and one handling of the open and the closed case keeps the rows comparable |
| Two gates, one function | a read between the plan and the order moves the belief; the commitment guard already stands at both places, and the controller already ranks again before a diagnosis |
| Each refusal names the change first and uses board facts only | the convention of the plan check |
| Both prompts state the rule | a refusal for a rule the prompt never stated costs planning requests |
| The board says when the first candidates tie, and shows stopped steps as not run | the two board texts behind the path of section 2.2 |
| The environment keeps executing orders on healthy components | section 3.6 |
| No preventive order on a component the agent believes healthy | the environment flags an order by the level at creation, and the asset declares no price for prevention |
| In the walk, only a step that makes a call ends the run of orders | the public rule of visits and the aim stated in `standing.py` |
| The advice after a commitment names what the beliefs hold faulty without a standing order | the line the code already prints when no plan is left, widened; it uses no price, so it holds on every row |
| A diagnosis needs a reading before it, at both gates | the declaration already needs one, and the verifier's first failure class is a diagnosis with no served read before it |

**Alternatives not taken.** A looser clause that lets an order outside D pass on the evidence of the diagnosis when the expected money favors it (section 3.3) would give up the pass on that evidence. A binding money rule would first need the loss on the priced and the real_time row, a new field of the ranking reply computed in `decision_rule.py` (the missed cost needs the level probabilities, which the compact reply leaves out, `CausalDiagnosis/mcp_servers/Causal_Diagnosis_MCP/tools/rank_root_causes.py`), and a statement in the paper, since every design on a row with the server would read that field and the server would no longer only advise. Neither is part of this design.

## 4. Edge cases

1. Healthy start (`CausalDiagnosis/configs/healthy_control.json`). D is empty, so clause A accepts no order. Clause B needs a later reading and a followed candidate with a fault. The control passes with no order.
2. Every component faulty. D holds every component, and each may be ordered once. No unnecessary order is possible on such a start, so it cannot show the fix (section 7.1).
3. Diagnosis of a candidate of the model's own, with or without the server. D comes from the submitted levels, and the same clauses apply.
4. Diagnosis with its levels written out (the alignment change, a diagnose step with no rank). D comes from the written levels, which the alignment change already turns into the commitment of the walk.
5. An order before the diagnose step of the same plan. The existing reason stays and comes first.
6. A read that does not stand anywhere before the order in the plan (read, diagnose, order, or diagnose, read, order). The plan check defers the order, and the controller judges it at its step.
7. The read moves the ranks, so the followed rank names another candidate. Where the read carries an expectation on the top rank, its failure stops the plan first. Otherwise the controller reads the candidate of that rank in the ranking that is current at the step, and a refusal stops the plan with the reason.
8. A repair that did not take (the dependency rule of the repair rules), found by the verifying read. The refutation ends the standing of the closed order, so clause A warrants the component again, as the rule path orders it again. Clause B warrants it as well when the followed candidate holds it faulty.
9. A second order on a component whose order closed and whose repair no reading has refuted. Refused with the reason that names the order, and the plan is cut (section 3.4). Today the order is sent, and the environment counts it as unnecessary when the repair took.
10. A component faulty again after its repair (a hazard drop; `CausalDiagnosis/docs/metrics.md`: a second fault of a component starts "an occurrence of their own"). Clause B after a reading that shows it. Until then a repeated order is refused.
11. An order on a component with an open order. Refused as today, with today's text and today's test. At the controller the function refuses it before the call (section 3.5).
12. A component drops after the diagnosis and no reading has shown it. No order is warranted. The model reads first.
13. A preventive order on a component believed healthy. Refused. `CausalDiagnosis/docs/metrics.md`: "An order placed before the drop counts for no occurrence" of that fault.
14. A component of D reaches its worst level and the failure card runs. Clause A accepts its order at once. Nothing in the rule delays an order on a diagnosed component.
15. Declaration. Section 3.7: clause B without the recency condition, a followed candidate needed.
16. A plan that follows no candidate. Clause A alone. The reason asks the model to name the candidate.
17. The followed candidate is the model's own and older than the newest reading. Refused with the reason that asks for the candidates again.
18. Budget, horizon, step cap. Unchanged. An accepted order must still fit.
19. Emergency orders. The agent's order step has no emergency argument (`CausalDiagnosis/agents/Causal_Diagnosis_Agent/plan/plan_schema.py`), so a held component does not arise from this agent. If a later change adds one, an order on a held component falls under clause B.
20. Unknown component, no profile. The existing reasons stay and come first.
21. Several components in one order step. The parser splits the step, and each order is judged alone.
22. Expectations switched off. A failed step then lets the plan run on. The order is still not sent: the controller returns before the call, as it does for the commitment guard.
23. Tied candidates with different faulty sets after a reading. The model chooses which to follow. The tie sentence says that none is ahead.
24. The rule-only path. It orders only current faulty sets of the candidate it names, so it never meets the rule. A property test asserts it (section 7.2).
25. The two reference designs. Untouched. They call the environment's tool directly, the environment does not change, and the difference is what the main comparison measures.
26. A row without the server. The model's own candidates are the belief. Clause A is unchanged. Clause B reads the model's candidate of the followed rank and when it was listed.
27. Another asset. Components, healthy levels and names come from the profile. No name, count or threshold of one asset enters the rule or its texts.
28. A combined repair plan of the server, one visit on the components of several candidate sets so that one reading rules out several root causes (a later build with a design of its own). Every order of it is judged like any other order, and none passes around the rule. The rule reads membership and nothing else: clause A reads the diagnosed set, and clause B reads the combination of the candidate at the followed rank (`current_combination`, else `combination`). So the union is placed only where the agent states the whole union as its belief. Laid over a diagnosis of a smaller set on the same evidence, the plan is refused at its first order outside D. That use cannot bring a pass: with a right diagnosis the added order is unnecessary, and with a wrong one the pass is lost at the write. The rule therefore takes from the combined plan a gain in price and time and no pass. Open for that design: an offer placed among `Board.candidates()` can be submitted by a diagnosis by rank and moves the continued ranks of the model's own candidates, it may enter the tie sentence and the advice line, which read the ranking, and it needs a level for every component, since the rule reads a combination and not a set.
29. A diagnosis before any reading. Refused by the plan check and by the guard at the step (section 3.10).
30. A read of the plan that is refused, fails or serves nothing, then the diagnosis. The walk took the read as a reading. The guard in `_diagnose` reads the board at the step and fails the diagnosis before the call when the board holds no reading.
31. No reading fits the budget, the horizon or the step cap. No diagnosis is possible, as no declaration is today. The episode ends by a finish without a commitment.
32. The rule-only path and the two new rules. Its plan goes through the same check, and any reason turns it into a bare finish. Properties 4 and 9 assert that it meets neither rule. If one is red, the build stops and reports (criterion 16).
33. The healthy control under the reading rule. A diagnosis of every component at its healthy level needs a reading too. A scripted control that diagnoses at once gains a read in the checks change.
34. A row that does not serve a declaration. The prompt sentences of sections 3.5 and 3.10 go through the table of substitutions, so that no prompt names a step that its row does not serve. Clause B then has the later reading alone.

## 5. Change list, in the order of the build

The build is cut as a sequence of changes, each cut when its tests are green. The names of the new module, of its function and of the board predicate are the builder's.

| Step | What | Green when |
| --- | --- | --- |
| 1 | Tests first: the new test file with red tests 1 to 9 and 11 and the helper that picks a start by a property (section 7.1). No code of the agent. | Criterion 1: on the tree before step 2 each test fails on its stated assertion. Criterion 3. |
| 2 | The order rule: the new module with the function and its texts, the order branch of the plan check, `_order`, the observation count at the commitment, the two prompt sentences of section 3.5. | Red tests 1, 2, 4, 5, 6, 7 and 8 and properties 1 to 7 are green. Criteria 4 to 9 and 12. |
| 3 | The run of orders in the walk, and what the walk counts for an order that the rule judges (section 3.9). | Red test 9 and property 8 are green. Criterion 13. |
| 4 | The board texts: the tie sentence, the status "not run", and as its last hunk the mark on orders already placed, which can be dropped alone. | Red test 3 is green, and with it the end-to-end play of criterion 11. |
| 5 | The advice line after a commitment (section 3.3, item 2). | Red test 11 is green. |
| 6 | The reading rule for a diagnosis (section 3.10): the board predicate, the diagnose branch of the plan check, the guard in `_diagnose`, the prompt sentences. Its red test 10 is cut first, as in step 1. | Red test 10 and property 9 are green. Criteria 14 to 16 and 18. |
| 7 | Checks changes, one beside each code change that alters an assertion of the base tree and never inside a code change: the prompt texts and their digests (steps 2 and 6), the board texts (step 4), the advice line (step 5), the scripted episodes that diagnose before a reading (step 6). | Criteria 10, 17 and 18. |
| 8 | Docs: one sentence for each of the two rules on the agent's page and on any page that lists the rules of the plan check. | Read by the verifier. |

By file (all under `CausalDiagnosis/agents/Causal_Diagnosis_Agent/` unless stated):

| File | Step | Change |
| --- | --- | --- |
| `plan/`, one new module beside `standing.py` | 2 | One function that answers, for a board, a component, the followed candidate and the state of the walk, one of the three answers of section 3.4: warranted, deferred, or refused with its reason. The texts of section 3.5 live here, each named once. Both gates import it. The handling of a component that holds a closed order whose repair no reading has refuted is one branch. |
| `plan/plan_check.py` | 2 | The order branch asks the function for a step that no existing check has refused (unknown component, no commitment, open order). The walk records whether a read step that does not stand precedes the order. The docstring of `step_problems` names the rule among those the check keeps. |
| | 3 | The run of orders ends only at a step that makes a call of the environment, asked of `keeps_run`. An order that the rule refuses adds no price, visit or call to the walk, and a deferred order is counted by the answer on the walk's state. |
| | 6 | The diagnose branch gives the reason of section 3.10 when no reading precedes the step. The docstring names the rule. |
| `controller.py` | 2 | `_order` asks the function beside the commitment guard, after ranking again when the ranking is not current and clause B is needed, and fails the step before any call when the answer is refused. `_diagnose` and `_declare` record the observation count at the write. |
| | 4 | `_execute` marks the steps behind a surprise as not run. |
| | 6 | `_diagnose` fails the step when the board holds no reading, after the check for a held commitment and before the call of the environment. |
| `situation_board/board.py` | 2 | One field for the observation count at the commitment, carried by the board's snapshot. |
| | 4 | The tie sentence in `_render_ranking` and `_render_branches`. `_render_plan` prints the new status. The mark on orders already placed in the repair plan column. |
| | 6 | One predicate, a reading is on the board, which holds the expression of `read_before` and which the plan check and the controller read. |
| `plan/advice_lines.py` | 5 | The line that today shows only when no plan is left also shows after a commitment that was not refuted while plans are previewed (section 3.3, item 2), built from `top_set` as today. The docstring names the state. |
| `prompts.py` | 2 | The two sentences of section 3.5 in both prompts, with their pairs in the table of substitutions. |
| | 6 | The sentences of section 3.10 in both prompts. |
| `CausalDiagnosis/docs` | 8 | As the table above says. |

Not changed: `plan/standing.py`, `plan/rule_controller.py`, `plan/repair_budget.py`, the two texts of `CausalDiagnosis/agents/utils/core_texts.py`, every file under `CausalDiagnosis/environment` and `CausalDiagnosis/mcp_servers`.

Tests: a new test file under `tests/` holds the red tests and the property tests of section 7. A test of the base tree whose assertion a change alters is edited in a checks change of its own, never in a code change. `tests/test_standing_steps.py` keeps every expectation, the refusal of an order on an open order among them (criterion 17).

The general agent (`CausalDiagnosis/agents/Causal_Diagnosis_Agent_next/plan/rules.py`) holds stubs for the rules of its check, one per row of the table in `CausalDiagnosis/docs/general-agent-plan.md`. These two rules are not among them. Adding their rows there is a later task, so that the two agents do not diverge.

## 6. Done criteria

Each is checked by a command in the builder's clone. T names the new test file.

1. The red tests fail on the base tree for the right reason: `python -m pytest T -q` on the tree before the code change, each test of section 7.1 failing on an assertion that its own row states, and the builder's note naming that assertion for each test. Red test 10 is judged on the tree before step 6 (criterion 14). A failure by an import error or a missing name does not count.
2. The same command exits 0 after the code change.
3. Every start the red tests play is a development start or the healthy control: the tests select the start through `development_starts` of `CausalDiagnosis/datasets/splits/development_split.py` by a property, one test asserts that the selected start is not in `starts_of_test_set`, and `grep -n "start" T` shows no literal combination.
4. Both gates call one function: `grep -n` of the function's name in `plan/plan_check.py` and `controller.py` shows one import and one call in each, and the reason texts appear in one module only.
5. The rule path never meets the rule: property 4 is green on every development start it samples and on the healthy control.
6. No environment or server file changed: `git diff --stat` of the code change lists no path under `CausalDiagnosis/environment` or `CausalDiagnosis/mcp_servers`.
7. No asset name, count or threshold in the rule: the contamination test of the repository is green, a search for the component names and the asset name of every shipped asset finds nothing in the new module and in the changed lines of `plan_check.py` and `controller.py`, and no numeric literal other than 0 and 1 appears in the new module.
8. The prompts state the rules and the refusals name the change first: a test asserts that each system prompt holds the sentences of sections 3.5 and 3.10, on a row that serves a declaration and on one that does not, and that each reason of the new module and the reason of the reading rule begins with the change ("leave this step out", "name the candidate", "list your candidates", "read a sensor group").
9. The second asset: the property tests of section 7.2 run on the tiny asset (`CausalDiagnosis/datasets/tests/tiny_asset.json`) as well as on the asset of the main tables, and are green.
10. The existing suite of the agent is green with the checks changes, and the diff of the checks changes touches only assertions on the texts that sections 3.3, 3.5 and 3.10 change, and the scripted plays that criterion 18 lists.
11. End to end on the path that ships: one episode on the base preset, widened to development starts, through the driver and the surface that the base row ships on (the path of `_aob_run` in the agent's tests), with a scripted model that follows the path of section 2.2. The verdict holds `unnecessary == 0` and the episode passes. On the base tree the same episode ends in `unnecessary_replacement`.
12. After a refusal the remaining order is placed, and a repeated order is refused by name: red tests 7 and 8 are green.
13. The walk and the environment agree on the run of orders: red test 9 and property 8 are green. On the base tree red test 9 fails on the visit charge.
14. The reading rule for a diagnosis, red then green: red test 10 fails on the tree before step 6 on the assertion that no diagnosis reached the environment before the first served reading, and is green after it.
15. The two gates of the reading rule and the declaration rule read one fact: `grep -n` of the predicate's name shows one definition in `situation_board/board.py` and its uses in `plan/plan_check.py` and in `_diagnose` of `controller.py`, and the expression of `read_before` appears nowhere else.
16. The rule-only path meets neither rule: properties 4 and 9 are green on the covering sample of development starts and on the healthy control. If one fails, the build stops, reports the property of the start, and holds no hunk in `plan/rule_controller.py`.
17. What the refusal of a repeated order keeps: `git diff --stat` of the changes does not list `plan/standing.py`, no hunk lies inside the test of the open order in `tests/test_standing_steps.py`, and `python -m pytest CausalDiagnosis/agents/Causal_Diagnosis_Agent/tests/test_standing_steps.py -q` exits 0 on the final tree.
18. The checks change of the reading rule is counted before it is made: the builder's delivery lists every scripted episode of the base tree that diagnosed before a reading, and every test of the plan check or of `_diagnose` on a board without a reading, by test name, with the read each gains.

## 7. Verification design

No test start sets or tunes anything. Every start a test plays is a development start or the healthy control, selected by a property of the asset's profile.

### 7.1 Red tests, on development starts only

Each fails on the base tree and is green after the code change (criteria 1 and 2). Each plays through the driver with a scripted model, as the suite's `_play` and `_aob_run` do. Every script reads before it diagnoses, so that the change of the reading rule does not have to edit a test that judged the order rule.

| Red test | Start, by property | Scripted model | Assertions |
| --- | --- | --- | --- |
| 1 | Base preset widened to development starts, a start with at least one healthy and one faulty component | Reads in one plan. In the next plan diagnoses rank 1 and orders every component of its diagnosis and one component the diagnosis holds healthy | The plan check cuts the second plan at the order on the healthy component. No `create_work_order` call names it (trajectory.json). The plan record holds the cut and a reason that begins with the change (plans.json). The next planning prompt carries the reason, which lists the components of the diagnosis without a work order and those with one. The verdict holds `unnecessary == 0`. |
| 2 | The same | One plan: reads, diagnoses rank 1, orders the components of its diagnosis and one component that the diagnosis holds healthy | The plan check accepts the plan (the orders are deferred behind the read). The controller places the orders of the diagnosis actually submitted and refuses the other at its step: no call for it, a surprise with the reason. |
| 3 | The same, a start with a healthy component that the first listed candidate of the prior holds faulty | The path of section 2.2: a first plan, written before any reading, that holds a read, a diagnosis of the first listed candidate and its orders; the surprise of the read; the stopped plan sent again | The first planning prompt after the opening holds the tie sentence. The prompt after the surprise shows the stopped steps as not run. The order outside the diagnosis is refused, and the episode passes once the scripted model writes the remaining order of its diagnosis (criterion 11). |
| 4 | Healthy control | Reads, diagnoses every component healthy, then orders one | The order is refused, no work order is created, the episode passes. |
| 5 | Development preset with scheduled drops (`CausalDiagnosis/configs/development/timed.json`), a start with a healthy component that the schedule then drops | Reads, diagnoses and orders its diagnosis, orders a component outside it before any later reading, then reads and follows the candidate that holds the dropped component faulty | The early order is refused (no newer reading). After the reading the order on the dropped component is accepted under clause B and reaches the environment. |
| 6 | A start with a healthy component, a declaration | Declares after a reading, then orders once without a followed candidate and once following a candidate | The first is refused with the reason that asks for the candidate. The second is accepted when the candidate holds the component faulty. |
| 7 | The start of red test 1 | After the cut of red test 1, writes only the remaining order of its diagnosis, then the read that verifies and finish | The order is placed and the episode passes (criterion 12). Run on the base preset widened to development starts and on a development preset where orders take time. |
| 8 | The start of red test 1, on the same two presets | After the cut, sends its whole plan again, once without the refused order and once with it, then writes only the remaining order | Each repeated plan is cut at the order on the component that already holds a work order, the turn makes no call, and the reason names that work order: where orders take time today's text with the close, on the base preset the text of the closed case. With the refused order in the plan, its reason is carried too. The remaining order is then placed and the episode passes. No step before the cut makes a call in this test. A read made again before the cut (behavior 4 of section 3.4) needs a clock that thinking runs or a call that took time since the read; no development preset has such a clock (each leaves the real-time layer out), so section 7.5 counts it. |
| 9 | A development preset with the repair rules (a visit charge), any development start with two faulty components or more | Reads, diagnoses, then orders one component, a step that stands (a repeated read of the opening) or a recall, and a second component | The price and the closes that the plan check computes for the plan equal what the environment charges and schedules: one visit charge, one visit (section 3.9). On the base tree the walk holds a second visit charge. |
| 10 | Any development start, and the healthy control (step 6) | Its first plan after the opening diagnoses rank 1 with no reading. Then it reads and diagnoses | The plan check refuses the diagnosis with the reason of section 3.10. No diagnosis call reaches the environment before the first served reading (trajectory.json). After the read the diagnosis is accepted. A second case calls `_diagnose` directly, as the suite already does in `tests/test_standing_steps.py`, on a board built without a reading: the step fails before any call of the environment. A third case restates a diagnosis that is held on such a board: neither gate judges it. |
| 11 | The start and the script of red test 5 (step 5) | The same | The planning prompt after the later reading holds the advice line that names the dropped component and a rank to follow. |

The helper that picks the start is new and general: it filters `development_starts(profile, ...)` by a predicate on the combination and the profile's healthy levels, where today's helper takes the first start. The first start is not a safe choice: in grid order it can be the first candidate of the uniform prior, on which a blind order list is right by coincidence, and on another asset it may have no healthy component.

### 7.2 Property tests and their invariants

1. Soundness: every work order that reaches the environment was warranted by clause A or B at the moment of its call. For every scripted episode of the new file, the test recomputes the clauses from the written files (the diagnosis and the order calls of trajectory.json, the candidates each plan record snapshots in plans.json) and compares with the calls made.
2. On the evidence of the diagnosis the accepted set is exactly D less the components already ordered. On synthetic boards (the suite's `_synthetic_board`), for every subset of the components as D and every component as the order, with no newer reading: accepted exactly when the component is in D and has no order.
3. Monotone in the belief: adding a component to D or to the followed candidate's faulty set never turns an accepted order into a refused one, and a later reading never switches clause A off. Synthetic boards, all pairs of nested sets.
4. The rule path lies inside the rule. Rule-only episodes on development starts that cover every faulty level (the suite's covering sample), on the healthy control, and on an episode whose repair plan is refuted with no other plan left, the one branch where the rule path orders again on a component that had an order: no plan record holds a reason of the new module, and no order step fails by it.
5. No hidden input. The new module imports nothing from the environment package, and its function takes the board, the component, the followed candidate and the state of the walk and nothing else. A test reads the module's imports, as the contamination test does for asset packages.
6. The texts name only what the board holds. With the tiny asset, whose components have other names, every reason holds the component of the step, components of D and a rank, and no name of another asset.
7. The check is pure. Checking one plan twice on one board gives the same reasons, and the board's snapshot is unchanged by the check.
8. A step without a call does not move the run of orders. For plans of orders on synthetic boards, inserting any number of standing steps or recalls between the orders leaves the walk's prices, closes and calls unchanged.
9. Every diagnosis that reaches the environment follows a served reading. For every scripted episode of the new file and for the rule-only plays of property 4, the test finds the first diagnosis call in trajectory.json and a served read before it, and no rule plan holds the reason of section 3.10. On synthetic boards without a reading every diagnose step gets that reason, with and without the server, and on boards with a reading none does.

Properties 2, 3, 5, 6, 7, 8 and the synthetic part of 9 run on the asset of the main tables and on the tiny asset (criterion 9).

### 7.3 Differential tests and the approved differences

Old tree against new tree on the same inputs: every scripted episode of the existing suite (acting at once, reading first, declaring, backtracking after a refuted plan, the healthy control, the rule-only path), comparing the sequence of tool calls in trajectory.json and the verdict.

Approved differences, and nothing else:

1. Each system prompt gains the sentences of sections 3.5 and 3.10.
2. The board gains the tie sentence where the first candidates tie, and the status "not run" behind a surprise.
3. The advice shows its line on what is still unrepaired after every commitment that was not refuted.
4. The board's snapshot gains one field.
5. In the new tests only, plans.json records a cut or a failed step with a reason of the new module.
6. An order on a component whose work order has closed and whose repair no reading has refuted is refused before any call, where the base tree sends it. Where an existing scripted episode sends such an order, its sequence of calls loses that call, and the builder lists each such episode.
7. Where a plan holds a standing step or a recall between two orders, the plan check prices one visit where it priced two, so a plan that it refused for the budget or the horizon can now be accepted.
8. After step 6 a diagnosis before a reading is refused. Each existing scripted episode that diagnosed before a reading gains a read in the checks change, and its calls change by that read and by what follows from it. The builder lists each (criterion 18).
9. The repair plan column of the troubleshooting table marks a component that holds a work order of the agent's.
10. At the controller an order on a component whose order is open is refused before the call, where the base tree sends it and the environment refuses it.

Apart from the cases of 6, 7, 8 and 10, which the builder lists one by one, the sequence of tool calls and the verdict of every existing scripted episode and of every rule-only episode must be identical. If a scripted helper of the suite reads a text that changes under items 1 to 3 or item 9 and the play it drives moves, that is a finding to report, and the edit of the helper goes into the checks change.

### 7.4 Cheap checks first

The lint and type checks of the repository, then the new test file, then the plan, prompt and board tests of the agent, then the end-to-end play of criterion 11. The full suite and the slow tests run once on the integrated tree.

### 7.5 Measurement with the served model, development starts only

Not a done criterion of the build.

- Which starts carry information: the development starts with a healthy component, and the healthy control. A start with every component faulty cannot show an unnecessary order, and a start whose faulty set equals that of the prior's first candidate passes without the fix. Results are reported by these groups.
- What is reported, before and after the change: orders refused by each reason at each gate, repeated orders refused by case (an open order, a closed order), planning turns without a call that a refusal caused (behaviors 2 and 3 of section 3.4), reads made again in a turn that a refused repeat cut and the second visits that followed (behavior 4), diagnoses refused for want of a reading, orders placed under clause B with the mass of the candidate followed, unnecessary orders, pass.
- Behavior 4 shows only on a row where thinking runs the clock or after a call that took time, so its count needs such a row, widened to development starts as the tests widen the base preset.
- The counts are read, not tuned: neither rule has a number that they could set. A refused repeat after the board texts is a finding, since the design holds that such a repeat should not occur. A visible share of clause B orders on low-mass candidates reopens the binding money rule of section 3.11 with numbers.
- Test starts are not played for this.

## 8. Risks

1. A model sends again an order that was refused, or an order that it has already placed, and keeps it in front of its warranted orders (behaviors 2 and 3 of section 3.4). There is no retry count, each such turn takes a step, and the warranted orders behind it are never placed, so the episode fails at the step cap. Handling: the prompt states the rule, the reason lists what is placed and what is still to order, and the board shows stopped steps as not run and every work order with its status. Counted in section 7.5 and pinned by red test 8.
2. After a later reading a model names an arbitrary rank to pass clause B. Left to the model by design, since the server only advises. Measured in section 7.5. A binding money rule would close it at the price of making the server bind.
3. On a row with downtime rates the rule gives up an order that the expected money favors on the evidence of the diagnosis (section 3.2).
4. The comparison by price advises and does not bind, because it is wrong for the pass on two kinds of row and undefined on a third (section 3.3). A reader who expects a binding price rule will not find one.
5. On the deterioration row a refusal costs a planning turn, which moves the clock where thinking is timed, and a component at its worst level fails after its patience. Handling: the rule is in the prompt before the first order, a read and an order in one plan are accepted and judged at the step, and an order on a diagnosed component is never delayed.
6. A blind diagnosis keeps blind orders self-consistent under clause A. Closed by the reading rule of section 3.10.
7. Development starts are kind to blind ordering when most of them hold many faulty components, so a development measurement can understate the failure. Handling: the groups of section 7.5 and the healthy control.
8. Without the server, a model that lists no candidates after a later reading cannot order outside its diagnosis. The reason asks for the candidates, at the cost of a turn.
9. The walk counts a deferred order by the belief of plan time (section 3.9). A read of the plan can change the answer, and the walk then differs from the run by the price, the visit and the call of that one order. No rule can count a step whose outcome rests on a reading not yet made, and the walk already takes a diagnosis by rank behind a read as the candidate of plan time. The controller judges at the step, and the environment refuses an action the budget cannot pay.
10. The checks change of the reading rule is large: many scripted tests diagnose at once. Criterion 18 counts them before the edit.
11. The rule-only path ends by a bare finish when its plan meets a reason, which would change that row without a visible error. Properties 4 and 9 and criterion 16 hold it, and the build stops and reports.
12. After the reading rule the first class of the failure taxonomy, a premature diagnosis, cannot occur on the rows of this agent and still can on the rows of the two reference designs. A fact for the failure analysis of the paper.
13. The board texts change cells that scripted helpers of the suite read. The differential test of section 7.3 shows any moved episode, the mark on placed orders is a hunk of its own, and the edit of a helper goes into the checks change.
14. The build touches the files of the alignment change and meets other designs on the same files. It lands after the alignment change (see Base).
15. Nothing has been executed for this design. Every statement about behavior after the change is a claim of the design until the red tests run (criteria 1, 2 and 11).
