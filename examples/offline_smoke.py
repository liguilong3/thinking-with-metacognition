"""Exercise all task families in memory, with no API access or data files.

The tiny two-arm templates below are synthetic software fixtures, not the
paper's task instances, human data, or proposed demonstration trajectories.
"""

import pandas as pd

from metacog_bench import run_task
from metacog_bench.adapters import MockAgent
from metacog_bench.analysis import summarize_conditions
from metacog_bench.constants import SETTINGS


def main():
    for setting in SETTINGS:
        template = (
            pd.DataFrame(
                [
                    {"subject": 1, "block": 1, "mu1": 1.0, "mu2": 0.0, "cond": 1},
                    {"subject": 1, "block": 2, "mu1": -1.0, "mu2": 0.0, "cond": 2},
                ]
            )
            if setting.startswith("setting")
            else None
        )
        trials = run_task(
            setting,
            "meta_mc",
            MockAgent(setting, "meta_mc"),
            agent_id="OFFLINE_MOCK",
            templates=template,
            blocks=2,
        )
        summary = summarize_conditions(trials)
        assert len(summary) == 1
        print(f"{setting}: {len(trials)} mock decisions; validation and summaries OK")


if __name__ == "__main__":
    main()
