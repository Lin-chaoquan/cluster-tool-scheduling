"""逐场景、逐策略启动独立解释器，按输入顺序输出 JSON Lines。"""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from evaluation.task1_profiles import default_device


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", action="append", required=True)
    parser.add_argument("--policy", action="append", required=True)
    parser.add_argument("--config")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=10000)
    args = parser.parse_args(argv)
    runner = Path(__file__).resolve().parents[1] / "run_simulation.py"
    failed = False
    for scenario in args.scenario:
        config = args.config or str(default_device(scenario))
        for policy in args.policy:
            command = [sys.executable, str(runner), "--scenario", scenario,
                       "--policy", policy, "--seed", str(args.seed),
                       "--max-steps", str(args.max_steps)]
            if args.config is not None:
                command.extend(["--config", args.config])
            proc = subprocess.run(command, stdout=subprocess.PIPE)
            try:
                result = json.loads(proc.stdout)
                if result["status"] not in ("finished", "blocked", "step_limit") or proc.returncode not in (0, 1):
                    raise ValueError
            except (ValueError, KeyError, TypeError):
                result = dict(status="error", exit_code=proc.returncode)
            failed |= result["status"] != "finished"
            record = dict(scenario=scenario, policy=policy, config=config, seed=args.seed,
                          max_steps=args.max_steps, result=result)
            print(json.dumps(record, ensure_ascii=True), flush=True)
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
