# Reproduce the committed results

Replays retrieval and the saved RAG runs from the cache and complete logs, recomputes the evaluation summary from the returned blind grades, and optionally re-executes the notebook and rebuilds the PDF. The workflow makes zero model API calls and needs no `GEMINI_API_KEY`.

## Prerequisites and context

- Context: the [devcontainer](../devcontainer.md) (Python 3.12), or a virtual environment with `pip install -r requirements.txt -r .devcontainer/requirements-dev.txt`. Run every command from the repository root.
- The development dependencies `matplotlib` and `reportlab` (plus `nbconvert` and `ipykernel` for the notebook) are listed in `.devcontainer/requirements-dev.txt`. The devcontainer installs them only when it is created, so rebuild a devcontainer that was created earlier.
- Check the dependencies: `python -c "import matplotlib, reportlab"` prints nothing on success. A `ModuleNotFoundError` means the environment is missing them: stop and rebuild the container or install the requirements.
- Work in a disposable clone, because the steps below can rewrite tracked files. `data/` is mounted read-only in the devcontainer, and a clone has a writable copy. From the repository root run `git clone --no-hardlinks . /tmp/repro && cd /tmp/repro` (`--no-hardlinks` avoids a failure when `/tmp` is on another filesystem). Use a virtual environment in the clone if the dependencies are not installed in the container. Delete the clone when done.

## Steps

1. Run the tests with `python -m pytest`. Stop if any test fails.
2. Check the frozen corpus with `python src/build_dataset.py check`. It prints nothing and exits 0 when `data/` matches `data/MANIFEST.json`. Stop on any error.
3. Rank the chunks with `python src/retrieve.py`. Validate: the last line is `embedding API calls this run: 0`, and `git status --short runs/` prints nothing.
4. Replay the RAG runner for the committed models with `python src/rag.py --model gemini-3.5-flash-lite,gemini-3.1-flash-lite,gemma-4-26b-a4b-it,llama3.1:8b,qwen3:8b,gemma4:e4b,llama3.2:3b`. Validate: each of the seven lines ends with `API calls this run: 0`, and `git status --short runs/` prints nothing.
5. Recompute the evaluation summary with `python src/evaluate.py`. Validate: it prints `70 blind grades across 7 models` and ends with `Wrote runs/m4_evaluation_summary.json from saved artifacts (0 API calls).`, and `git diff --exit-code runs/m4_evaluation_summary.json` exits 0. Any other exit code means the summary was not reproduced: stop and do not commit.
6. Optional, notebook. Run `python -m nbconvert --to notebook --execute --inplace notebooks/rag_evaluation.ipynb` (about 5 seconds). It rewrites the tracked notebook and regenerates `report/figures/*.png`. The committed notebook was executed with Python 3.14 and the devcontainer has 3.12, so `git diff notebooks/` can show differences in metadata and outputs; these are not failures. Validate: the command exits 0 (it stops on the first failing cell). Then run `git restore notebooks/ report/figures/ runs/` unless you are deliberately updating the notebook.
7. Optional, PDF. Run `python src/build_report.py` (the [report source](../../report/report.md)). It overwrites `report/report.pdf` and is not byte-reproducible, so do not compare bytes ([why](../data-and-run-outputs.md)). Validate: the output is `Wrote <path>/report/report.pdf (2 pages, font=DejaVuSans).` A missing `matplotlib` fails with a `RuntimeError` asking to install `.devcontainer/requirements-dev.txt`. Exceeding the limit instead fails with `error: rendered PDF has N pages, exceeding --max-pages=2`. Then run `git restore report/report.pdf`.

## Stop conditions

- `python -m pytest` or `build_dataset.py check` fails: the checkout is not the committed one. Compare with `git status` and `git log`.
- `retrieve.py` asks for `GEMINI_API_KEY`: the cache lacks entries, so the checkout or `data/` is not the committed one. Stop.
- `rag.py` refuses a model because of a different prompt, settings or input files, or reports calls above 0: stop; see [rag-runner.md](../rag-runner.md) (rerun rules).
- `git status --short runs/` prints a file after step 3 or 4, or `git diff --exit-code` fails in step 5: the results were not reproduced. Do not commit.
- `evaluate.py` rejects a file whose hash, paired jobs or grades fail validation: compare the named file with the committed one.

## Expected result

- All tests pass and the corpus check exits 0.
- Retrieval and the seven RAG replays make 0 API calls and leave `runs/` unchanged.
- The evaluation reports 70 blind grades across seven models: 66 Correct, 4 Partial, 0 Wrong, matching the table in [report/report.md](../../report/report.md). `runs/m4_evaluation_summary.json` is unchanged.

## Recovery

- Restore the files the optional steps rewrite: `git restore notebooks/ report/figures/ runs/ report/report.pdf`.
- If anything else differs, delete the clone and repeat from a fresh `git clone`.

## References

[Retrieval](../retrieval.md) · [RAG runner](../rag-runner.md) · [Grading](../grading.md) · [Executed notebook](../../notebooks/rag_evaluation.ipynb)
