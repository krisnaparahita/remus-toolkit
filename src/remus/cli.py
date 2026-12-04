"""Command-line entry point: ``remus <command> ...`` (installed by ``pip install -e .``).

Every command takes ``--project-root`` (default: the current directory); relative paths inside configs
are resolved against it. Run ``remus <command> --help`` for the arguments of one command.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .config import load_config
from .experiments import load_experiment_matrix


def _add_common(parser: argparse.ArgumentParser, matrix_required: bool = True) -> None:
    parser.add_argument("--config", required=True, type=Path, help="base config YAML")
    parser.add_argument("--matrix", required=matrix_required, type=Path, default=None, help="matrix YAML of named runs")
    parser.add_argument("--project-root", type=Path, default=Path("."), help="folder that relative config paths are taken from")


def cmd_validate(args: argparse.Namespace) -> int:
    from .runner import preflight

    preflight(args.config, args.matrix, args.project_root)
    if args.matrix:
        for config in load_experiment_matrix(args.config, args.matrix):
            print(f"  {config.experiment.name}: {config.rag.architecture} / {config.retriever.type} / "
                  f"{config.corpus.retrieval_setting} / translate_queries={config.corpus.translate_queries}")
    print("Config OK.")
    return 0


def cmd_env(args: argparse.Namespace) -> int:
    from .environment import inspect_environment, print_environment_report

    parameters = quantization = None
    if args.config:
        config = load_config(args.config)
        parameters, quantization = config.model.parameter_count_billions, config.model.quantization
    print_environment_report(inspect_environment(parameters, quantization or "none"))
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    from .runner import run_experiment_matrix, run_named_experiment

    if args.run:
        for name in args.run:
            run_named_experiment(name, args.config, args.matrix, args.project_root, force=args.force, resume=not args.no_resume)
    else:
        paths = run_experiment_matrix(args.config, args.matrix, args.project_root, force=args.force, resume=not args.no_resume)
        print(f"{len(paths)} run(s) written.")
    return 0


def cmd_rescore(args: argparse.Namespace) -> int:
    from .runner import matrix_configs, reevaluate_answers

    names = args.run or sorted(matrix_configs(args.config, args.matrix))
    for name in names:
        reevaluate_answers(
            name, args.config, args.matrix, args.project_root,
            languages=args.languages, answers_dir=args.answers_dir, output_dir=args.output_dir, force=args.force,
        )
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    import pandas as pd

    from .runner import summarize_run_status

    with pd.option_context("display.max_rows", None, "display.max_columns", None, "display.width", 200):
        print(summarize_run_status(args.config, args.matrix, args.project_root).to_string(index=False))
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    import pandas as pd

    from .runner import compare_completed_runs

    thresholds = load_config(args.thresholds_from).evaluation.thresholds if args.thresholds_from else None
    frame, summary, regressions, figure = compare_completed_runs(args.run_dirs, thresholds, plot=args.figure is not None)
    if not len(frame):
        print("No completed runs found.")
        return 1
    key_metrics = [m for m in ("answer_choice_accuracy", "hit_at_k", "mrr", "faithfulness", "hallucination_rate", "source_support") if m in frame]
    grouped = frame.groupby(["dataset", "model", "architecture", "retrieval_setting", "language"], dropna=False)
    rollup = grouped[key_metrics].mean().round(3)
    rollup.insert(0, "n_items", grouped.size())
    with pd.option_context("display.max_rows", None, "display.max_columns", None, "display.width", 250):
        print(rollup.to_string())
    if args.csv:
        summary.to_csv(args.csv, index=False)
        print(f"Aggregate table written to {args.csv}")
    if args.figure is not None and figure is not None:
        figure.savefig(args.figure, dpi=150, bbox_inches="tight")
        print(f"Figure written to {args.figure}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="remus", description="Configuration-driven bilingual medical RAG benchmark runner.")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("validate", help="load a base config (and matrix), print what would run")
    _add_common(p, matrix_required=False)
    p.set_defaults(func=cmd_validate)

    p = sub.add_parser("env", help="read-only environment report (GPU, CUDA, packages, VRAM estimate)")
    p.add_argument("--config", type=Path, default=None, help="base config, for the VRAM estimate of its model")
    p.set_defaults(func=cmd_env)

    p = sub.add_parser("run", help="generate and evaluate matrix runs (resumable)")
    _add_common(p)
    p.add_argument("--run", action="append", help="run name from the matrix; repeatable; default: every pending run")
    p.add_argument("--force", action="store_true", help="re-run even if a completed report exists")
    p.add_argument("--no-resume", action="store_true", help="ignore saved answers checkpoints and regenerate")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("rescore", help="re-score saved answers with the evaluation block of --config (judging pass)")
    _add_common(p)
    p.add_argument("--run", action="append", help="run name; repeatable; default: every run in the matrix")
    p.add_argument("--answers-dir", type=Path, default=None, help="folder holding the saved answers (default: <output_dir>/answers of --config)")
    p.add_argument("--output-dir", type=Path, default=None, help="where the new reports go (default: output_dir of --config)")
    p.add_argument("--languages", nargs="+", default=None, help="subset of languages, e.g. en id")
    p.add_argument("--force", action="store_true", help="re-score even if a report already exists in --output-dir")
    p.set_defaults(func=cmd_rescore)

    p = sub.add_parser("status", help="which matrix runs are completed or checkpointed")
    _add_common(p)
    p.set_defaults(func=cmd_status)

    p = sub.add_parser("compare", help="aggregate completed reports from one or more run folders")
    p.add_argument("run_dirs", nargs="+", type=Path)
    p.add_argument("--thresholds-from", type=Path, default=None, help="base config whose evaluation.thresholds to use")
    p.add_argument("--csv", type=Path, default=None, help="write the full aggregate table here")
    p.add_argument("--figure", type=Path, default=None, help="write the comparison figure here (PNG)")
    p.set_defaults(func=cmd_compare)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
