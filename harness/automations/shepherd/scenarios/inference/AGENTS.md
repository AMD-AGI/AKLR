# Design constraints of end-to-end inference optimization

This holds for the playbook, workflows and code of the inference scenario, and for the two skills it uses, `diagnose-inference` and
`add-aklr-plugin`. Read the [general constraints](../../AGENTS.md) first. This file has only the rules of this scenario.

- [AKLR inference E2E optimization design](https://chatgpt.com/space/page_f6907c3aafe48191a8e09d141453d0cd): the authority on the design
- [`optimize-inference-e2e.md`](optimize-inference-e2e.md): the playbook that Shepherd follows

## 1. Goal and principles

The goal is that the real load named by the user reaches the end-to-end metric named by the user. A faster kernel, a process that runs
through and tasks that all succeed are only intermediate results.

1. **Real load**: the user's workload is what runs, and agents run it only through one interface and its parameters.
2. **Optimize in a loop**: keep what helps and profile the new version again, until the goal is met or a stop condition holds. One round is usually not enough.
3. **The agent judges**: skills and playbooks give goals, facts, questions to consider and limits, and prescribe no fixed steps of analysis.
4. **One session to the end**: Shepherd remembers what each round expected, what was measured and why something failed, and advances both the task and the automation itself.

## 2. One interface to start

This is the most important constraint of the scenario.

- Agents see only the interface and its parameters. They must not compose start commands, choose images or log in to a GPU machine to start a server.
- There is one way to start, from the repository's workload and serving recipe. Profiling and performance measurement start the same way, and profiling only adds the switches for capturing.
- The interface refuses unknown workloads, unknown parameters and changes beyond what was authorized. It neither guesses nor silently uses a default.
- Every run records the actual command, image, code version and load, so that results can be traced and compared.
- When the interface lacks an ability, extend it. Do not work around it in a skill, a playbook or an experiment's script.
- The agent that diagnoses is not on the GPU machine that runs the end-to-end test. It reads only traces and measurements.

## 3. What may be changed

| What | Rule |
| --- | --- |
| Kernels and AKLR interfaces | May be changed. Any hotspot can be optimized, not only those AKLR already has a kernel for |
| Serving arguments, environment variables | Only after the user wrote their names and values |
| Source of the inference engine and AITER | Not changed. Report the place, the evidence and the expected gain |
| Model, precision, load, concurrency | Fixed |

- Do not assume that the user allows tuning. When authorization is needed, state the change, the evidence, the expected gain and the command that grants it, and go on with other work meanwhile.
- No other metric may get worse beyond the noise. Ask the user when metrics have to be traded against each other.

## 4. Profiling only finds hotspots

- `diagnose-inference` answers where the time goes, why, and how much can be saved at most. It contains no knowledge of AKLR. Whether a hotspot has an AKLR interface is checked separately after the diagnosis.
- AMD's official TraceLens skill has to be used. Do not write another tool to analyze traces.
- The account of time adds up to the full step, including communication, waiting, the host and the gaps between kernels. List time that cannot be explained separately.
- Mark every conclusion as confirmed or as a hypothesis, with its evidence and the upper bound of the gain. State the hardware limit or other implementation the bound rests on.
- Shepherd diagnoses itself. A checking agent that sees only the evidence, and not the reasoning, then looks for counterexamples.
- A diagnosis must belong to the current accumulated version. After the version changed, use new traces and do not carry over old shares.

## 5. From hotspot to kernel

- Order by the upper bound of the end-to-end gain, not by a kernel's absolute time or how hard it is to write.
- A hotspot with an interface goes to `kernel-campaign` directly. For one without, first add the interface with `add-aklr-plugin`, after the example of existing plugins. Once the real load is confirmed to call it, dispatch the kernel at once without waiting for an end-to-end test.
- Every hotspot not yet handled is either dispatched or has a written reason for being postponed. None may be forgotten.
- Kernel optimization reuses `kernel-campaign` and KernelForge, which decide on methods and when to end. The inference scenario only states the problem accurately and does not interfere.
- Work may continue from an existing kernel and is not limited to schemas without one.

### The problem must match the real load

Compare with the real load before dispatching and when accepting:

- the sizes, and how often each occurs
- the distribution of input values, such as the expert routing of a MoE
- how the batch size changes over time, the state of caches, and what else runs at the same time
- the baseline, which must be the implementation that the real load uses now

The counterexample is round 6 of #167. The benchmark used evenly distributed experts, and a kernel measured at 1.10x alone lowered
end-to-end throughput by 3.6%. A local speedup is only a clue. The end-to-end result decides whether it stays.

### The kernel must really be used

- AKLR dispatches only kernels that have measurements. Before and after an end-to-end test, confirm that the state of the new kernel in the real load is `served`.
- An end-to-end test in which no new kernel was used is invalid and must not be recorded as "no gain". Find out first why it fell back.

## 6. Parallel work

- Kernel optimization takes long and mostly needs a single GPU, so run it in parallel as far as possible. End-to-end tests need the whole machine and are slow, so run few of them.
- By default, test once with everything after all kernels of the round ended. Test earlier when evidence shows that this gets closer to the goal sooner, and write down the reason.
- When the combined test does not pass, test one by one to find the harmful change.
- A request has only one end-to-end task at a time.
- Interface tasks that change the same op or the same call site run one after another. All others run in parallel.

## 7. Measuring and deciding

- The baseline includes all qualified kernels that were on `main` when the request began. Measure those without measurements first. Only changes that this request added count as gain.
- Alternate the new version and the last accumulated version on the same machine, and judge the difference by the measured noise.
- The gain of a round decides whether a change stays. The total gain compares with the original baseline. Gains of different loads or concurrencies must not be added or multiplied.
- A small change that passed its local checks may stay when the whole did not get worse. When the gain is within the noise, the round still counts as "no gain".
- `decision.py` and `acceptance.py` judge what stays and whether the goal is met. Agents must not change or bypass them.
- The version of an experiment Worker is temporary. Its numbers do not count as gain and must not go into the accumulated version directly.
- Simulated data must not support any conclusion about performance.

## 8. The accumulated version

- The accumulated version is on `shepherd/inference-<issue>`, one commit for each round, and only programs commit to it.
- During the loop it does not follow `main`, so that nobody else's changes count as gain.
- A change that was kept and later proved harmful can be removed, but an end-to-end test has to confirm the difference.
- Diagnostic code and switches for capturing must not enter the accumulated version.

## 9. Looking back on each round

- Before dispatching, write down the expected end-to-end gain and how it was calculated. Compare it with the measurement afterwards.
- Trace a difference to a cause with evidence before deciding what is next. "Had no effect" or "gain too small" is no explanation.
- Conclusions and failed directions go into the ledger. Do not repeat a failed direction without new evidence.
- When the local gains of several kernels did not turn into an end-to-end gain, first check the test inputs, the baseline and the automation itself. Do not go on dispatching tasks of the same kind.
- When traces and code cannot settle a question, design an experiment that tells the explanations apart, and write down before it runs what each result would mean.

## 10. When to stop

Optimization ends only when

1. the goal is met and the final acceptance passed,
2. the upper bounds of all remaining hotspots together are below the noise, or all need permissions the user did not grant,
3. two rounds in a row brought no gain and a new diagnosis finds no new direction, or
4. the user asks to stop.

- The number of rounds, GPU time and cost are no reason to stop, unless the user set a limit.
- A failed task, one round without gain, or all existing kernels being done is no reason to stop on its own.
- When the remaining upper bounds together do not reach the goal, tell the user at once and go on with what is worth doing.

## 11. Acceptance and delivery

- The final acceptance compares the original baseline with the accumulated version directly and does not derive the result from the gains of the rounds. Measure every concurrency and run the accuracy test.
- The request is complete only when the goal is met at its concurrency, no other metric got worse and the accuracy passed. Tell the user when another concurrency got worse.
- Delivery follows automatically. The user can also ask for what was reached so far at any time with `/shepherd deliver`, and optimization goes on afterwards.
- A delivery is one draft pull request on `shepherd/deliver-<issue>` with the latest `main` and the changes of this request, without the measurements on the request's branch.
- After the delivery passed its acceptance, a program marks it as ready for review, and a person merges it.
- The report gives throughput, P90 TTFT, P90 TPOT, noise and accuracy before and after under the same conditions, and states local speedups and end-to-end gains separately. When the goal was missed, state the gap, the current bottleneck and the authorization that is needed.
