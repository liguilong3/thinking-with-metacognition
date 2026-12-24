import importlib.util
import json
import re
from pathlib import Path

import pandas as pd
import pytest

from metacog_bench.cli import main
from metacog_bench.constants import FOUR_ARM


def test_mock_validate_summary_cli(tmp_path):
    trials, summary = tmp_path / "trials.csv", tmp_path / "summary.csv"
    main(
        [
            "run-mock",
            "--setting",
            FOUR_ARM,
            "--prompt",
            "native",
            "--blocks",
            "1",
            "--output",
            str(trials),
        ]
    )
    main(["validate", "--input", str(trials)])
    main(["summarize", "--input", str(trials), "--output", str(summary)])
    assert len(pd.read_csv(trials)) == 50
    assert len(pd.read_csv(summary)) == 1
    before = trials.read_bytes()
    with pytest.raises(SystemExit):
        main(["run-mock", "--setting", FOUR_ARM, "--prompt", "native", "--output", str(trials)])
    assert trials.read_bytes() == before


def test_fitting_cli_end_to_end(tmp_path):
    rows = []
    for block in range(1, 9):
        for trial in range(1, 11):
            rows.append(
                {
                    "setting": "setting1",
                    "agent_id": "synthetic",
                    "prompt": "human",
                    "block": block,
                    "trial": trial,
                    "choice": 1 if (trial + block) % 3 else 2,
                    "reward": ((trial * block) % 7) - 3,
                    "RT": 1000,
                }
            )
    human, reference, params = [
        tmp_path / name for name in ("human.csv", "reference.json", "params.csv")
    ]
    pd.DataFrame(rows).to_csv(human, index=False)
    main(["calibrate", "--input", str(human), "--apply-paper-filters", "--output", str(reference)])
    artifact = json.loads(reference.read_text())
    assert artifact["source"] == "human"
    main(["fit", "--input", str(human), "--reference", str(reference), "--output", str(params)])
    assert set(pd.read_csv(params).feature) == {"VTU", "RU"}


def release_module():
    path = Path(__file__).resolve().parents[1] / "tools" / "check_release.py"
    spec = importlib.util.spec_from_file_location("release_checker", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_release_checker_locations_not_secret_values(tmp_path):
    fake = "sk" + "-" + "x" * 30
    (tmp_path / "bad.txt").write_text(fake, encoding="utf-8")
    _, findings = release_module().scan(tmp_path)
    assert findings and fake not in str(findings)


def test_release_has_clean_scan():
    root = Path(__file__).resolve().parents[1]
    # Readers may add their own data after checkout; empty data are checked
    # separately by the default release command, not an invariant of analysis.
    _, findings = release_module().scan(root, allow_data=True)
    assert findings == []


def test_git_metadata_does_not_break_clone_tests(tmp_path):
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "config").write_text("private history is not this scanner's scope")
    _, findings = release_module().scan(tmp_path)
    assert findings == []


def test_validate_requires_complete_blocks_unless_requested(tmp_path, capsys):
    path = tmp_path / "trials.csv"
    main(
        [
            "run-mock",
            "--setting",
            FOUR_ARM,
            "--prompt",
            "native",
            "--blocks",
            "2",
            "--output",
            str(path),
        ]
    )
    full = pd.read_csv(path)
    command = ["validate", "--input", str(path)]
    main(command)
    assert "Complete blocks: 2 | Partial blocks: 0" in capsys.readouterr().out
    full.iloc[:51].to_csv(path, index=False)
    with pytest.raises(SystemExit) as error:
        main(command)
    assert error.value.code == 2
    assert "--allow-partial" in capsys.readouterr().err
    main([*command, "--allow-partial"])
    assert "Complete blocks: 1 | Partial blocks: 1" in capsys.readouterr().out
    # A gap inside an unfinished trajectory must still be rejected.
    full.drop(index=1).to_csv(path, index=False)
    with pytest.raises(SystemExit):
        main([*command, "--allow-partial"])
    assert "unbroken prefix" in capsys.readouterr().err


def test_release_checks_the_exact_approved_video(tmp_path):
    check = release_module()
    root = Path(__file__).resolve().parents[1]
    path = Path("docs/assets/strategy-12s.mp4")
    video = tmp_path / path
    video.parent.mkdir(parents=True)
    original = (root / path).read_bytes()
    video.write_bytes(original)
    (video.parent / ".DS_Store").write_bytes(b"\xff\x00")
    assert check.scan(tmp_path) == (1, [])
    video.write_bytes(original + b"changed")
    assert check.scan(tmp_path)[1][0][0] == path.as_posix()
    video.rename(video.with_name("another.mp4"))
    assert check.scan(tmp_path)[1][0][0] == "docs/assets/another.mp4"


def test_release_flags_private_paths_without_printing_them(tmp_path):
    paths = ["/" + "Users/" + "sample/", "/" + "home/" + "sample/"]
    (tmp_path / "notes.txt").write_text("\n".join(paths), encoding="utf-8")
    _, findings = release_module().scan(tmp_path)
    assert len(findings) == 2
    assert all("sample" not in str(f) for f in findings)


def test_readme_media_are_in_the_release():
    root = Path(__file__).resolve().parents[1]
    readme = (root / "README.md").read_text(encoding="utf-8")
    media = set(re.findall(r'(?:src|srcset|href)="([^"]+\.(?:svg|mp4))"', readme))
    files = {path.relative_to(root).as_posix() for path in release_module().release_files(root)}
    assert media and media <= files
    assert all((root / path).is_file() for path in media)
