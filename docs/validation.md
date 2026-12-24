# Testing the toolkit

The default tests run offline using small fixtures. No model access or paper result files are required.

```bash
python -m pip install -e ".[test]"
python -m pytest -q
python examples/offline_smoke.py
python tools/check_release.py
```

The tests check prompt text, reward sequences, history resets, paired designs, fit diagnostics and report generation. A simulated client exercises the request and response contract without a network call. To refresh the copyable examples after an intentional prompt change, run <code>python tools/render_prompts.py</code> and review the resulting text.

## Check recorded trials

Use a different run ID for each experiment and record the model version and inference settings. To inspect a CSV produced with <code>--save-trials</code>, run the following command with the path to the exported file.

```bash
python -m metacog_bench validate --input outputs/my-run/trials.csv
```

By default, every block present in the file must contain its full trial sequence. Add <code>--allow-partial</code> to inspect a run in progress. Each observed block must still start at trial 1 and have no gaps or duplicate trials. Five-arm rewards must be 0 or 1. Check the expected block count and prompt conditions against the run manifest separately.

## Check publication files

In a Git checkout, the release checker scans tracked files and untracked files that Git would include. In an unpacked source tree it skips build products, caches and local outputs. It checks for likely credentials and private paths. The README video is recognized by its path and SHA-256 digest. After intentionally replacing the video, review the new export before updating its digest in [the checker](../tools/check_release.py).

The [offline workflow](../.github/workflows/tests.yml) checks the package, tests and demo on Python 3.10 and 3.13. It uses no model credentials.
