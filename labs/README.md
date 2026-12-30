# Labs

Each module has one notebook. Run them on your GPU machine, not on the machine
that serves the course site.

## What you need

- One NVIDIA A10G (24 GB) or larger, with bf16 support
- About 40 GB of free disk for models and cached data
- Python 3.12 or newer and [uv](https://docs.astral.sh/uv/)

## Set up (once)

On the GPU machine, check the GPU is visible. You should see one A10G with
about 24 GB:

```bash
nvidia-smi
```

Then, in the repo folder:

```bash
make install-labs
```

## Start Jupyter

On the GPU machine, inside `tmux` or `screen` so a dropped SSH connection does
not stop a long lab:

```bash
uv run --group labs jupyter lab --no-browser --port 8888
```

On your own computer, forward the port over SSH:

```bash
ssh -N -L 8888:localhost:8888 <user>@<gpu-host>
```

Then open the address Jupyter printed (it starts with `http://localhost:8888`).
To make the course site's lab buttons open notebooks for you, save
`http://localhost:8888` on the site's Settings page.

## Models

The labs download models from Hugging Face on first use. If the GPU machine
cannot reach Hugging Face, download the models elsewhere, copy them over, and
point the labs at the folder:

```bash
export KD_COURSE_MODEL_DIR=/data/models
```

The labs look for `<folder>/<model name>`, for example
`/data/models/Qwen2.5-7B-Instruct` and `/data/models/Qwen2.5-0.5B-Instruct`.

## Data

The labs download the Banking77 dataset from Hugging Face on first use. To use
a local copy, put `train.parquet` and `test.parquet` in a folder named
`banking77` and point the labs at its parent:

```bash
export KD_COURSE_DATA_DIR=/data/datasets
```

## Using an API teacher (optional)

Lab 4 runs with the local teacher by default. To use a teacher behind an
OpenAI-style chat completions API instead, set these on the GPU machine and
change the one line in the notebook that creates the teacher:

```bash
export KD_COURSE_API_BASE=https://your-provider.example/v1
```

```bash
export KD_COURSE_API_KEY=your-key
```

```bash
export KD_COURSE_API_MODEL=model-name
```

Check the provider's terms before training on its outputs (lesson 1.5), and
never commit the key.

## Serving a student (Module 7)

Lab 7 saves a student to `results/students/classifier` and asks you to start a
small web service for it in a terminal:

```bash
uv run --group labs kd-student-serve
```

Settings, all optional: `KD_STUDENT_DIR` (folder holding the saved student),
`KD_STUDENT_DEVICE` (`cuda` or `cpu`), `KD_STUDENT_QUANTIZE=1` (serve the 8-bit
version on the CPU), `HOST` (default `127.0.0.1`) and `PORT` (default `8100`).
The service has no authentication; keep it on `127.0.0.1` unless you put it
behind something that does.

Lab 8 uses the Oxford-IIIT Pet images (`timm/oxford-iiit-pet`). For a local
copy, put its `train.parquet` and `test.parquet` in a folder named
`oxford-iiit-pet` under the same `KD_COURSE_DATA_DIR`.

## Postgres with pgvector (optional, Module 9)

Lab 9 stores embeddings in Postgres if you give it a database, and in memory if
you do not. To use Postgres, the server needs the
[pgvector](https://github.com/pgvector/pgvector) extension installed. On
Debian or Ubuntu with Postgres 16 that is the `postgresql-16-pgvector` package.
Then create a database and a user for the course, and set the address before
starting Jupyter:

```bash
export KD_COURSE_DATABASE_URL=postgresql+psycopg://user:password@localhost/dbname
```

The lab creates the extension in that database if it is not there yet, which
needs a user allowed to do so. It creates and drops its own tables, whose names
start with `kd_`. Do not point it at a database where that could clash.

## Results

Labs save scores and predictions to a `results` folder at the top of the repo
(set `KD_COURSE_RESULTS_DIR` to put it elsewhere). Later labs read them, so keep
that folder. It is not committed to git.

## What is checked without a GPU

Every notebook's own code cells are run on CPU by the test suite, with tiny
models and toy data swapped in for the real ones
(`tests/labs/test_notebook_smoke.py`). The lab code is also run against toy-size
copies of the real model designs, Qwen2 and ModernBERT
(`tests/kd_course/test_real_architectures.py`).

These checks catch mistakes in the notebooks and the code. They cannot tell you
how fast a lab runs, how much memory it needs, or how good the real models are.
For that, each lab still has to be run once on a GPU.

## Notebooks

| Module | Notebook | Time |
|---|---|---|
| 1. Foundations, exercises | `01_foundations/00_exercises.ipynb` | about 15 min; no GPU; stands alone |
| 1. Foundations | `01_foundations/01_setup_check.ipynb` | 5 to 10 min after download |
| 2. Baselines and evaluation, exercises | `02_baselines/00_exercises.ipynb` | about 25 min; no GPU; stands alone |
| 2. Baselines and evaluation | `02_baselines/01_baselines.ipynb` | 20 to 30 min |
| 3. White-box distillation, exercises | `03_white_box/00_exercises.ipynb` | about 20 min; no GPU; stands alone |
| 3. White-box distillation | `03_white_box/01_white_box.ipynb` | about 45 min, not yet timed on an A10G (110 min on an L4, 90 of them teacher scoring); needs the Module 2 results |
| 4. Black-box distillation, exercises | `04_black_box/00_exercises.ipynb` | about 20 min; no GPU; stands alone |
| 4. Black-box distillation | `04_black_box/01_black_box.ipynb` | about 45 min; needs the Module 2 results |
| 5. LoRA and QLoRA, exercises | `05_lora/00_exercises.ipynb` | about 20 min; no GPU; stands alone |
| 5. LoRA and QLoRA | `05_lora/01_lora.ipynb` | about 40 min; needs the Module 2 and 3 results |
| 6. Distilling generative models, exercises | `06_generative/00_exercises.ipynb` | about 25 min; no GPU; stands alone |
| 6. Distilling generative models | `06_generative/01_generative.ipynb` | about 50 min; stands alone |
| 7. Compress and serve, exercises | `07_serve/00_exercises.ipynb` | about 25 min; no GPU; stands alone |
| 7. Compress and serve | `07_serve/01_serve.ipynb` | about 45 min; needs the Module 2 and 3 results |
| 8. Distilling vision models, exercises | `08_vision/00_exercises.ipynb` | about 20 min; no GPU; stands alone |
| 8. Distilling vision models | `08_vision/01_vision.ipynb` | about 40 min; stands alone; downloads about 800 MB of images |
| 9. Embedding distillation and search, exercises | `09_embeddings/00_exercises.ipynb` | about 25 min; no GPU; stands alone |
| 9. Embedding distillation and search | `09_embeddings/01_embeddings.ipynb` | about 30 min; stands alone; Postgres optional |

Clear all outputs before committing a notebook.

## Standalone examples

These need none of the other labs. Run one on its own to see a single idea end
to end.

| Example | Notebook | Time |
|---|---|---|
| Build training data with an LLM, then train a small model on it | `examples/llm_training_data.ipynb` | roughly 20 min on one A10G, not yet timed; downloads about 16 GB of models |

The example labels 1,500 unlabelled Banking77 messages with an open-weight LLM,
cleans up the result, has the LLM write extra messages for the hardest types,
trains a small classifier, and compares it with one trained on human labels
alone. It saves the training data it built to
`results/datasets/banking77_llm_built.jsonl`.

## Exercises

Some modules have an exercise notebook as well as a lab. In an exercise notebook
you write a few short functions yourself, and a check cell tells you whether
each is right or what looks wrong. They need no GPU and run in seconds.

- An unanswered exercise does not stop the notebook: "Run All" reaches the end
  and says which exercises are still to do.
- Worked answers are in `labs/solutions/`. They are in the repository on
  purpose, so anyone can check their work. Try the check's hint first.
- The last cell prints a short code that records which exercises pass. On a
  course site that records progress, paste it into the box on that module's lab
  lesson and your instructor can see it. Nothing is sent from the notebook
  itself. The code is your own report, not a grade.

For lesson authors: an exercise cell carries the tag `exercise:<function name>`
and holds only the function's signature, its docstring and
`raise NotImplementedError`. The cell after it calls `check(<function>)`.

Each module's exercises are also listed, in order, in
`src/kd_course/exercises/codes.py`. A code stores one bit per exercise in that
order, so add new exercises only to the end of a module's list.

Each exercise is described once in `src/kd_course/exercises/`: some inputs, a
reference answer, and the common mistakes with the hint each should get. Add
the notebook and its answers file to `EXERCISES` in
`tests/labs/test_exercise_notebooks.py`. The tests then run the notebook
unanswered and with the answers swapped in, and check that every listed
mistake produces its hint.

## Running every lab in one sitting

Use this to check a new GPU machine, or after changing the labs. Allow about
five and a half hours. On an L4 the labs and the example took about four and a half
hours in all, unattended.

1. Run the lab notebooks (the files named `01_...`) in this order: 1, 2, 3, 4, 5, 7, then 6, 8 and 9. Labs 3,
   4, 5 and 7 read results that earlier labs saved; Labs 6, 8 and 9 stand
   alone. If Lab 1 fails, stop and fix the machine first.
2. In each notebook, choose "Restart Kernel and Run All Cells".
3. Shut down each notebook's kernel before starting the next. A kernel left
   running keeps its GPU memory.
4. Lab 7 is the exception to "Run All". It first saves a student, then asks
   you to start the student service in a second terminal (see "Serving a
   student" above), and waits only a minute for it. Run its cells in order by
   hand, start the service when asked, then carry on.
5. To check the Postgres path in Lab 9, set `KD_COURSE_DATABASE_URL` before
   starting Jupyter.

For each lab, write down:

- how long it took, against the time in the table;
- the highest GPU memory use, which you can watch in another terminal:

  ```bash
  watch -n 5 nvidia-smi
  ```

- any error, with the full traceback and the cell it came from;
- any result that contradicts what the lesson predicted.

Keep the `results` folder afterwards: it holds every score the labs saved.

The last full run is recorded in
[docs/gpu-test-2026-12-30.md](../docs/gpu-test-2026-12-30.md).
