"""``mixup-lab bench``: run a comprehensive benchmark against a local mixup cluster.

Records, per run: the generation summary, per-node resource/leader/routing snapshots,
the leader's per-expert/per-layer JSONL ledger (written by the node's MetricsCollector),
full docker log dumps, and — for fault-injection runs — the measured failover / expert-death
/ rejoin timings. Everything lands under ``bench/results/`` plus a live ``state.json`` so
``mixup-lab bench-status`` can report progress.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import threading
import time
from pathlib import Path

import docker
import requests

from mixup_core.constants import EXTERNAL_PORT_BASE, NETWORK_NAME
from mixup_core.lab import LabConfig

logger = logging.getLogger(__name__)

RESULTS_ROOT = Path("bench/results")
LEDGER_DIR = Path("var/ledger")

GENERATION_SIZES = {"small": 32, "medium": 128, "large": 512}
GENERATION_RUNS = {"small": 15, "medium": 10, "large": 5}
FAILOVER_RUNS = 15
FAILOVER_SCENARIOS = [
    "leader-failover",
    "expert-failover-gpu-1",
    "expert-failover-cpu-0",
    "rejoin-cpu-1",
    "kill-all-experts",
]
GEN_PROMPT = (
    "Write a detailed technical essay explaining the seven layers of the OSI model "
    "in order, covering the purpose and a real example protocol for each layer."
)
# Failover is always measured under a medium-sized in-flight request, so the kill
# lands mid-generation (128 tokens >> MID_GEN_DELAY of generation time).
FAILOVER_TOKENS = 128
MID_GEN_DELAY = 20.0  # seconds into a generation before we inject a fault


class BenchRunner:
    """Orchestrates the benchmark scenarios and collects everything."""

    def __init__(self, lab: LabConfig, results_dir: Path = RESULTS_ROOT):
        self.lab = lab
        self.results_dir = results_dir
        self.nodes: list[str] = lab.startup.nodes
        self.initial_leader = lab.startup.initial_leader
        self.urls = self._node_urls()
        self.docker = docker.from_env()
        # Total experts = highest expert id in the startup partition + 1 (ids are 0-based
        # and contiguous), so fault scenarios can wait for routing to cover all of them.
        self.num_experts = (
            max(e for ids in lab.startup.experts.values() for e in ids) + 1
        )

        for sub in ("logs", "metrics", "ledger"):
            (self.results_dir / sub).mkdir(parents=True, exist_ok=True)
        self.runs_path = self.results_dir / "runs.jsonl"
        self.state_path = self.results_dir / "state.json"

        self._ledger_offset = 0
        self._state: dict = {
            "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "results_dir": str(self.results_dir),
            "current_scenario": None,
            "scenarios": {},
            "completed_runs": 0,
            "total_runs": 0,
            "last_run_at": None,
        }

    # -- URL / leader helpers ------------------------------------------------

    def _node_urls(self) -> dict[str, str]:
        urls = {self.initial_leader: f"http://localhost:{EXTERNAL_PORT_BASE}"}
        others = [n for n in self.nodes if n != self.initial_leader]
        for offset, name in enumerate(others):
            urls[name] = f"http://localhost:{EXTERNAL_PORT_BASE + offset + 1}"
        return urls

    def _discover_leader(self) -> str | None:
        """Return the current leader (highest epoch across /leader projections)."""
        best, best_epoch = None, -1
        for url in self.urls.values():
            try:
                proj = requests.get(f"{url}/leader", timeout=2).json()
                if proj.get("leader") and proj.get("epoch", 0) > best_epoch:
                    best, best_epoch = proj["leader"], proj["epoch"]
            except requests.RequestException:
                pass
        return best

    # -- HTTP / docker helpers ----------------------------------------------

    def _get(self, url: str, timeout: float = 5.0) -> dict:
        return requests.get(url, timeout=timeout).json()

    def _generate(
        self, url: str, prompt: str, max_new_tokens: int, timeout: float | None = None
    ) -> dict:
        resp = requests.post(
            f"{url}/generate",
            json={"prompt": prompt, "max_new_tokens": max_new_tokens},
            timeout=timeout,
        )
        resp.raise_for_status()
        return resp.json()

    def _stop(self, node: str) -> None:
        self.docker.containers.get(node).stop(timeout=10)

    def _start(self, node: str) -> None:
        self.docker.containers.get(node).start()

    def _logs(self, node: str) -> str:
        return self.docker.containers.get(node).logs().decode("utf-8", errors="replace")

    # -- polling (timed) helpers --------------------------------------------

    def _poll_new_leader(
        self, exclude: str, start: float, timeout: float = 180.0
    ) -> tuple[str | None, float]:
        """Poll until a node (other than ``exclude``) is leader and ready.

        ``start`` is the kill timestamp, so the returned elapsed is the *failover time*:
        from the moment the leader was killed to when the new leader takes charge (ready
        to serve).
        """
        deadline = start + timeout
        while time.monotonic() < deadline:
            for node, url in self.urls.items():
                if node == exclude:
                    continue
                try:
                    proj = self._get(f"{url}/leader", timeout=2)
                    ready = self._get(f"{url}/health", timeout=2).get("ready")
                    if proj.get("leader") == node and ready:
                        return node, time.monotonic() - start
                except (requests.RequestException, ValueError):
                    pass
            time.sleep(1)
        return None, time.monotonic() - start

    def _poll_expert_experts(
        self, expert: str, want: str, start: float, timeout: float = 120.0
    ) -> float:
        """Poll the leader's /routing until ``expert`` has ``want`` ('zero'|'some').

        ``start`` is the kill (or restart) timestamp, so the returned elapsed is the
        *expert death* or *rejoin* time measured from the event.
        """
        deadline = start + timeout
        while time.monotonic() < deadline:
            try:
                leader = self._discover_leader() or self.initial_leader
                routing = self._get(f"{self.urls[leader]}/routing", timeout=3)
                count = sum(
                    1 for e in routing.get("assignment", {}).values() if e.get("node") == expert
                )
                if (want == "zero" and count == 0) or (want == "some" and count > 0):
                    return time.monotonic() - start
            except (requests.RequestException, ValueError):
                pass
            time.sleep(0.5)
        return time.monotonic() - start

    def _wait_ready(self, node: str, timeout: float = 180.0) -> bool:
        url = self.urls[node]
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            try:
                if self._get(f"{url}/health", timeout=2).get("ready"):
                    return True
            except (requests.RequestException, ValueError):
                pass
            time.sleep(1)
        return False

    def _wait_converged(self, timeout: float = 180.0, min_experts_per_node: int = 1) -> bool:
        """Wait until every node is ready, the routing covers every expert, and every node
        owns at least ``min_experts_per_node`` experts.

        Fault-injection runs must start from a clean *and balanced* state. If a node ends
        up owning zero experts (e.g. after a replan moved everything onto the GPUs), the
        next fault run would kill an already-empty node and record a ~0s "death" — an
        artifact, not a real failover measurement.
        """
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            try:
                leader = self._discover_leader()
                if leader is None:
                    time.sleep(1)
                    continue
                routing = self._get(f"{self.urls[leader]}/routing", timeout=3)
                assignment = routing.get("assignment", {})
                if len(assignment) != self.num_experts:
                    time.sleep(1)
                    continue
                owners: dict[str, int] = {}
                for entry in assignment.values():
                    node = entry.get("node")
                    owners[node] = owners.get(node, 0) + 1
                # every node must own at least ``min_experts_per_node`` experts, so a
                # later kill targets a node that actually holds experts.
                if any(owners.get(node, 0) < min_experts_per_node for node in self.nodes):
                    time.sleep(1)
                    continue
                all_ready = True
                for url in self.urls.values():
                    if not self._get(f"{url}/health", timeout=2).get("ready"):
                        all_ready = False
                        break
                if all_ready:
                    return True
            except (requests.RequestException, ValueError):
                pass
            time.sleep(1)
        return False

    # -- metric collection ---------------------------------------------------

    def _collect_snapshots(self, scenario: str, run: int) -> None:
        """Snapshot structured endpoints + full docker logs + the leader's ledger."""
        run_tag = f"run-{run:03d}"

        metrics_dir = self.results_dir / "metrics" / scenario / run_tag
        metrics_dir.mkdir(parents=True, exist_ok=True)
        for node, url in self.urls.items():
            snap: dict[str, object] = {}
            for ep in ("metrics", "store", "experts", "leader", "routing", "stats"):
                try:
                    snap[ep] = self._get(f"{url}/{ep}", timeout=3)
                except (requests.RequestException, ValueError):
                    snap[ep] = None
            (metrics_dir / f"{node}.json").write_text(json.dumps(snap))

        log_dir = self.results_dir / "logs" / scenario / run_tag
        log_dir.mkdir(parents=True, exist_ok=True)
        for node in self.nodes:
            with contextlib.suppress(Exception):  # a dead container has no logs
                (log_dir / f"{node}.log").write_text(self._logs(node))

        # leader's per-expert/per-layer ledger (MetricsCollector output), new lines only.
        ledger = LEDGER_DIR / f"metrics_{self.initial_leader}.jsonl"
        if ledger.exists():
            with open(ledger) as f:
                f.seek(self._ledger_offset)
                new = f.read()
                self._ledger_offset = f.tell()
            if new:
                out = self.results_dir / "ledger" / scenario / f"{run_tag}.jsonl"
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_text(new)

    def _finish_run(self, record: dict, scenario: str, run: int) -> None:
        record["timestamp"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        with open(self.runs_path, "a") as f:
            f.write(json.dumps(record) + "\n")
        self._collect_snapshots(scenario, run)
        self._state["current_scenario"] = scenario
        self._state["scenarios"].setdefault(scenario, {})["completed"] = (
            self._state["scenarios"].get(scenario, {}).get("completed", 0) + 1
        )
        self._state["completed_runs"] += 1
        self._state["last_run_at"] = record["timestamp"]
        self.state_path.write_text(json.dumps(self._state, indent=2))
        summary = {k: record[k] for k in record if k != "text"}
        logger.info("%s run %d done: %s", scenario, run, summary)

    def _announce(self, scenario: str, runs: int) -> None:
        self._state["current_scenario"] = scenario
        self._state["scenarios"].setdefault(scenario, {})["runs"] = runs
        self._state["total_runs"] = sum(s.get("runs", 0) for s in self._state["scenarios"].values())
        self.state_path.write_text(json.dumps(self._state, indent=2))

    # -- scenarios -----------------------------------------------------------

    def _residency_sampler(self, stop: threading.Event, samples: list[dict]) -> None:
        """Poll /store on every node so we capture where experts lived over time."""
        while not stop.is_set():
            snap: dict[str, object] = {"t": round(time.time(), 3)}
            for node, url in self.urls.items():
                try:
                    snap[node] = self._get(f"{url}/store", timeout=2)
                except (requests.RequestException, ValueError):
                    snap[node] = None
            samples.append(snap)
            stop.wait(5)

    @contextlib.contextmanager
    def _residency_sampling(self, scenario: str, run: int):
        """Run a residency sampler for the duration of one benchmark run."""
        stop = threading.Event()
        samples: list[dict] = []
        thread = threading.Thread(target=self._residency_sampler, args=(stop, samples), daemon=True)
        thread.start()
        try:
            yield
        finally:
            stop.set()
            thread.join(timeout=3)
            if samples:
                run_dir = self.results_dir / "metrics" / scenario / f"run-{run:03d}"
                run_dir.mkdir(parents=True, exist_ok=True)
                (run_dir / "residency.jsonl").write_text(
                    "\n".join(json.dumps(s) for s in samples)
                )

    def run_generation(self, size_name: str, size: int, runs: int) -> None:
        scenario = f"generation-{size_name}"
        self._announce(scenario, runs)
        leader = self._discover_leader() or self.initial_leader
        url = self.urls[leader]
        for run in range(runs):
            with self._residency_sampling(scenario, run):
                t0 = time.monotonic()
                resp = self._generate(url, GEN_PROMPT, size)
                client_elapsed = time.monotonic() - t0
            record = {
                "scenario": scenario,
                "run": run,
                "size": size,
                "leader": leader,
                "client_elapsed": round(client_elapsed, 4),
                "tokens": resp.get("tokens"),
                "elapsed_seconds": resp.get("elapsed_seconds"),
                "dense_seconds": resp.get("dense_seconds"),
                "dispatch_seconds": resp.get("dispatch_seconds"),
                "tokens_per_second": resp.get("tokens", 0) / resp.get("elapsed_seconds", 1),
            }
            self._finish_run(record, scenario, run)

    def run_leader_failover(self, runs: int) -> None:
        scenario = "leader-failover"
        self._announce(scenario, runs)
        for run in range(runs):
            with self._residency_sampling(scenario, run):
                leader = self._discover_leader() or self.initial_leader
                leader_url = self.urls[leader]

                result: dict = {}

                def _gen(result: dict = result, leader_url: str = leader_url) -> None:
                    t0 = time.monotonic()
                    try:
                        result["resp"] = self._generate(leader_url, GEN_PROMPT, FAILOVER_TOKENS)
                        result["completed"] = True
                    except requests.RequestException as exc:
                        result["error"] = str(exc)
                        result["completed"] = False
                    finally:
                        result["in_flight_seconds"] = round(time.monotonic() - t0, 3)

                t = threading.Thread(target=_gen, daemon=True)
                t.start()
                time.sleep(MID_GEN_DELAY)
                t_kill = time.monotonic()
                self._stop(leader)
                new_leader, failover_time = self._poll_new_leader(exclude=leader, start=t_kill)
                t.join(timeout=10)
            record = {
                "scenario": scenario,
                "run": run,
                "killed_leader": leader,
                "new_leader": new_leader,
                "failover_seconds": round(failover_time, 3),
                "generation_error": result.get("error"),
                "in_flight_completed": result.get("completed"),
                "in_flight_seconds": result.get("in_flight_seconds"),
            }
            self._finish_run(record, scenario, run)
            # restore the killed leader and wait for routing to reconverge
            self._start(leader)
            self._wait_converged()

    def run_expert_failover(self, expert: str, runs: int) -> None:
        scenario = f"expert-failover-{expert}"
        self._announce(scenario, runs)
        for run in range(runs):
            with self._residency_sampling(scenario, run):
                leader = self._discover_leader() or self.initial_leader
                leader_url = self.urls[leader]

                result: dict = {}

                def _gen(result: dict = result, leader_url: str = leader_url) -> None:
                    t0 = time.monotonic()
                    try:
                        requests.post(
                            f"{leader_url}/generate",
                            json={"prompt": GEN_PROMPT, "max_new_tokens": FAILOVER_TOKENS},
                            timeout=FAILOVER_TOKENS * 5,
                        )
                        result["completed"] = True
                    except requests.RequestException as exc:
                        result["error"] = str(exc)
                        result["completed"] = False
                    finally:
                        result["in_flight_seconds"] = round(time.monotonic() - t0, 3)

                t = threading.Thread(target=_gen, daemon=True)
                t.start()
                time.sleep(MID_GEN_DELAY)
                t_kill = time.monotonic()
                self._stop(expert)
                death_time = self._poll_expert_experts(expert, want="zero", start=t_kill)
            record = {
                "scenario": scenario,
                "run": run,
                "killed_expert": expert,
                "expert_death_seconds": round(death_time, 3),
                "generation_error": result.get("error"),
                "in_flight_completed": result.get("completed"),
                "in_flight_seconds": result.get("in_flight_seconds"),
            }
            self._finish_run(record, scenario, run)
            t_rejoin = time.monotonic()
            self._start(expert)
            rejoin_time = self._poll_expert_experts(expert, want="some", start=t_rejoin)
            self._state["scenarios"][scenario][f"rejoin_seconds_run_{run}"] = round(rejoin_time, 3)
            self.state_path.write_text(json.dumps(self._state, indent=2))
            self._wait_converged()

    def run_rejoin(self, expert: str, runs: int) -> None:
        scenario = f"rejoin-{expert}"
        self._announce(scenario, runs)
        for run in range(runs):
            with self._residency_sampling(scenario, run):
                leader = self._discover_leader() or self.initial_leader
                leader_url = self.urls[leader]

                result: dict = {}

                def _gen(result: dict = result, leader_url: str = leader_url) -> None:
                    t0 = time.monotonic()
                    try:
                        requests.post(
                            f"{leader_url}/generate",
                            json={"prompt": GEN_PROMPT, "max_new_tokens": FAILOVER_TOKENS},
                            timeout=FAILOVER_TOKENS * 5,
                        )
                        result["completed"] = True
                    except requests.RequestException as exc:
                        result["error"] = str(exc)
                        result["completed"] = False
                    finally:
                        result["in_flight_seconds"] = round(time.monotonic() - t0, 3)

                t = threading.Thread(target=_gen, daemon=True)
                t.start()
                time.sleep(MID_GEN_DELAY)
                t_kill = time.monotonic()
                self._stop(expert)
                self._poll_expert_experts(expert, want="zero", start=t_kill)
                t_rejoin = time.monotonic()
                self._start(expert)
                rejoin_time = self._poll_expert_experts(expert, want="some", start=t_rejoin)
            record = {
                "scenario": scenario,
                "run": run,
                "expert": expert,
                "rejoin_seconds": round(rejoin_time, 3),
                "generation_error": result.get("error"),
                "in_flight_completed": result.get("completed"),
                "in_flight_seconds": result.get("in_flight_seconds"),
            }
            self._finish_run(record, scenario, run)
            self._wait_converged()

    def run_kill_all_experts(self, runs: int) -> None:
        scenario = "kill-all-experts"
        self._announce(scenario, runs)
        experts = [n for n in self.nodes if n != self.initial_leader]
        for run in range(runs):
            with self._residency_sampling(scenario, run):
                leader = self._discover_leader() or self.initial_leader
                leader_url = self.urls[leader]

                result: dict = {}

                def _gen(result: dict = result, leader_url: str = leader_url) -> None:
                    t0 = time.monotonic()
                    try:
                        requests.post(
                            f"{leader_url}/generate",
                            json={"prompt": GEN_PROMPT, "max_new_tokens": FAILOVER_TOKENS},
                            timeout=600,
                        )
                        result["completed"] = True
                    except requests.RequestException as exc:
                        result["error"] = str(exc)
                        result["completed"] = False
                    finally:
                        result["in_flight_seconds"] = round(time.monotonic() - t0, 3)

                t = threading.Thread(target=_gen, daemon=True)
                t.start()
                time.sleep(MID_GEN_DELAY)
                t_kill = time.monotonic()
                for expert in experts:
                    self._stop(expert)
                # leader should run solo; measure time until routing has only the leader
                self._poll_expert_experts(experts[0], want="zero", start=t_kill)
                solo_time = time.monotonic() - t_kill
            record = {
                "scenario": scenario,
                "run": run,
                "killed": experts,
                "solo_seconds": round(solo_time, 3),
                "generation_error": result.get("error"),
                "in_flight_completed": result.get("completed"),
                "in_flight_seconds": result.get("in_flight_seconds"),
            }
            self._finish_run(record, scenario, run)
            for expert in experts:
                self._start(expert)
            self._wait_converged()

    # -- orchestration -------------------------------------------------------

    def run_all(
        self, scenarios: list[str] | None = None, failover_runs: int = FAILOVER_RUNS
    ) -> None:
        order = scenarios or [
            "generation-small",
            "generation-medium",
            "generation-large",
            *FAILOVER_SCENARIOS,
        ]
        for scenario in order:
            logger.info("=== starting scenario: %s ===", scenario)
            if scenario == "generation-small":
                self.run_generation("small", GENERATION_SIZES["small"], GENERATION_RUNS["small"])
            elif scenario == "generation-medium":
                self.run_generation("medium", GENERATION_SIZES["medium"], GENERATION_RUNS["medium"])
            elif scenario == "generation-large":
                self.run_generation("large", GENERATION_SIZES["large"], GENERATION_RUNS["large"])
            elif scenario == "leader-failover":
                self.run_leader_failover(failover_runs)
            elif scenario.startswith("expert-failover-"):
                self.run_expert_failover(scenario.split("-", 2)[2], failover_runs)
            elif scenario.startswith("rejoin-"):
                self.run_rejoin(scenario.split("-", 1)[1], failover_runs)
            elif scenario == "kill-all-experts":
                self.run_kill_all_experts(failover_runs)
            else:
                logger.warning("unknown scenario: %s", scenario)


def start_cluster(lab: LabConfig) -> None:
    """Bring the lab up (reusing the deploy planner/executor)."""
    from . import targets
    from .deploy import plan_run_specs
    from .network import get_or_create_network

    specs = plan_run_specs(lab, GEN_PROMPT, FAILOVER_TOKENS)
    if any(s.network == NETWORK_NAME for s in specs.values()):
        get_or_create_network(targets.get_client("local"))
    clients: dict[str, docker.DockerClient] = {}
    for spec in specs.values():
        client = clients.setdefault(spec.docker_host, targets.get_client(spec.docker_host))
        targets.ensure_image(client, spec)
        targets.ensure_model(client, spec)
        targets.ensure_ledger(client, spec)
        targets.start(client, spec)


def stop_cluster(lab: LabConfig) -> None:
    from . import targets
    from .deploy import plan_run_specs

    specs = plan_run_specs(lab, GEN_PROMPT, FAILOVER_TOKENS)
    clients: dict[str, docker.DockerClient] = {}
    for spec in specs.values():
        client = clients.setdefault(spec.docker_host, targets.get_client(spec.docker_host))
        targets.remove(client, spec)


def load_bench_config(path: str | Path) -> LabConfig:
    return LabConfig.model_validate_json(Path(path).read_text())


def status() -> int:
    """Print the current benchmark progress from ``bench/results/state.json``."""
    state_path = RESULTS_ROOT / "state.json"
    if not state_path.exists():
        print("No benchmark in progress (no bench/results/state.json).")
        return 1
    state = json.loads(state_path.read_text())
    print("=== mixup benchmark status ===")
    print(f"started:   {state.get('started_at')}")
    print(f"results:   {state.get('results_dir')}")
    print(f"current:   {state.get('current_scenario') or '(idle)'}")
    print(f"progress:  {state.get('completed_runs')}/{state.get('total_runs')} runs")
    print()
    for scenario, info in state.get("scenarios", {}).items():
        completed = info.get("completed", 0)
        runs = info.get("runs", "?")
        print(f"  {scenario:34s} {completed}/{runs}")
    print()
    print(f"last run:  {state.get('last_run_at') or '(none yet)'}")
    return 0


def main(argv: list[str] | None = None) -> int:
    from mixup_core.logging_config import configure_logging

    configure_logging()
    parser = argparse.ArgumentParser(description="Run the mixup benchmark suite.")
    parser.add_argument("config", help="path to a bench config (bench_config.json).")
    parser.add_argument("--scenario", action="append", help="run only this scenario (repeatable).")
    parser.add_argument("--failover-only", action="store_true",
                        help="skip generation scenarios; run only the fault-injection suite.")
    parser.add_argument("--failover-runs", type=int, default=FAILOVER_RUNS,
                        help="runs per fault-injection scenario (default %(default)s).")
    parser.add_argument("--no-start", action="store_true", help="assume the cluster is already up.")
    parser.add_argument("--no-stop", action="store_true", help="leave the cluster running after.")
    args = parser.parse_args(argv)

    lab = load_bench_config(args.config)
    runner = BenchRunner(lab)
    if not args.no_start:
        logger.info("starting cluster")
        start_cluster(lab)
        time.sleep(30)
    scenarios = list(FAILOVER_SCENARIOS) if args.failover_only else args.scenario
    try:
        runner.run_all(scenarios, failover_runs=args.failover_runs)
    finally:
        if not args.no_stop:
            logger.info("stopping cluster")
            stop_cluster(lab)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
