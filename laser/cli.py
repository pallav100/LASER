"""Commands that need only the laser package: run, list, compare. Called by `python -m laser ...` (used on Colab) and run.py."""
import argparse


def add_commands(sub):
    r = sub.add_parser("run", help="run an experiment, or parts of it")
    r.add_argument("name")
    r.add_argument("--run_id")
    r.add_argument("--set", action="append", default=[], metavar="STAGE.PARAM=VALUE")
    r.add_argument("--stages", help="comma-separated: base, <stage> (train + evaluate), train:<stage>, eval:<stage>; default everything")
    r.add_argument("--smoke", action="store_true")
    r.add_argument("--skip_eval", action="store_true")
    sub.add_parser("list", help="experiments and the plugins available")
    c = sub.add_parser("compare", help="table of every run and stage, with deltas and paired tests")
    c.add_argument("name")
    c.add_argument("--runs", nargs="*")
    c.add_argument("--baseline", help="stage label to compute deltas against (default: base)")


def dispatch(args) -> bool:
    """Run the command if it is one of these; False otherwise."""
    from . import runner
    from .registry import EVALUATORS, METHODS, REWARDS
    if args.cmd == "list":
        print("experiments:", ", ".join(runner.list_experiments()) or "-")
        print("methods:    ", ", ".join(METHODS.names()))
        print("rewards:    ", ", ".join(REWARDS.names()))
        print("evaluators: ", ", ".join(EVALUATORS.names()))
    elif args.cmd == "run":
        runner.run_experiment(runner.load_experiment(args.name), args.run_id, args.set, args.smoke,
                              args.stages.split(",") if args.stages else None, args.skip_eval)
    elif args.cmd == "compare":
        from .compare import comparison_table
        runner.load_experiment(args.name)
        print(comparison_table(args.name, args.runs, args.baseline))
    else:
        return False
    return True


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m laser")
    add_commands(ap.add_subparsers(dest="cmd", required=True))
    dispatch(ap.parse_args(argv))
