import json
from pathlib import Path

from remus.cli import main

REPO = Path(__file__).resolve().parents[1]


def test_validate_shipped_configs(capsys):
    assert main(["validate", "--config", str(REPO / "configs/experiment.yaml"), "--matrix", str(REPO / "configs/experiment-matrix.yaml"), "--project-root", str(REPO)]) == 0
    out = capsys.readouterr().out
    assert "reranked_bilingual: reranked_rag / hybrid / bilingual" in out and "Config OK." in out


def test_cli_run_status_rescore_compare(project, capsys):
    root, base, judge, matrix = project["root"], project["base"], project["judge"], project["matrix"]
    common = ["--matrix", str(matrix), "--project-root", str(root)]
    assert main(["run", "--config", str(base), *common, "--run", "no_rag_baseline", "--run", "bm25_bilingual"]) == 0
    assert main(["status", "--config", str(base), *common]) == 0
    status = capsys.readouterr().out
    assert "bm25_bilingual" in status and "en, id" in status
    assert main(["rescore", "--config", str(judge), *common, "--run", "bm25_bilingual", "--answers-dir", "artifacts/runs", "--output-dir", "artifacts/runs/judge"]) == 0
    judged = list((root / "artifacts/runs/judge").glob("*.json"))
    assert len(judged) == 1 and json.loads(judged[0].read_text())["metrics"][0]["faithfulness"] == 0.8
    csv_out = root / "summary.csv"
    assert main(["compare", str(root / "artifacts/runs"), str(root / "artifacts/runs/judge"), "--thresholds-from", str(base), "--csv", str(csv_out)]) == 0
    assert csv_out.exists() and "answer_choice_accuracy" in capsys.readouterr().out
    assert main(["env"]) == 0
