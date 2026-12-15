# Predicting polymer stress from microscopic simulations

ENM 5310 final project. [Read the report](report/viscoelastic_report.pdf).

We prescribe a flow and follow many polymer springs in a simulation. From the
positions of the springs we calculate the polymer stress. Our question is how
well we can predict this stress for a new flow, without following each spring
again.

We fit three constitutive equations (UCM, exponential PTT and FENE-P) and one
neural ordinary differential equation. The neural model starts from UCM. Its
network gives a correction to the rate of change of stress. The current stress
carries information about the previous flow.

## Reproduce the figures and tables on a laptop

Use Python 3.11 and run the commands from the repository folder. The saved
results are included. Leave the ZIP file closed.

```bash
git clone https://github.com/Simbatheba/viscoelastic-fene.git
cd viscoelastic-fene
python -m venv .venv
source .venv/bin/activate
python -m pip install numpy==2.4.6 matplotlib==3.11.2
python reproduce.py
```

On Windows PowerShell use `py -3.11 -m venv .venv` and
`.\.venv\Scripts\Activate.ps1` for the two environment commands.
On Linux the first Python command may be `python3 -m venv .venv`.

The script reads the simulated and predicted stress tensors from
[`data/expanded_results.zip`](data/expanded_results.zip). It recalculates the
1,800 test errors and checks them against `errors.csv` inside the ZIP. It also
compares the numbers in the five tables with [`report/main.tex`](report/main.tex)
at the precision used in the paper. The separate PTT check uses
[`data/ptt_verification.json`](data/ptt_verification.json).

The files below appear in `build/`. The copies of the figures in `report/`
are the ones used in the report PDF.

| In the paper | File in `build/` | What it shows |
| --- | --- | --- |
| Figure 1 | `flow_geometry.pdf` | Velocities in shear and extension, drawn from the flow equations |
| Figure 2 | `validation_expanded.pdf` | Validation error during training and the effect of keeping the best weights |
| Figure 3 | `extension_expanded.pdf` | Normal stress at the highest extension rate and errors at all three rates |
| Figure 4 | `memory_expanded.pdf` | Shear stress after stopping and reversing the flow |
| Figure 5 | `coverage_expanded.pdf` | Effect of fewer training flows and added noise |
| Table 1 | `table_1_coefficients.csv` | Mean fitted coefficients for UCM, PTT and FENE-P |
| Table 2 | `table_2_flows.csv` | Rates and frequencies used in validation and testing |
| Table 3 | `table_3_test_errors.csv` | Mean error and sample standard deviation for two ways of averaging |
| Table 4 | `table_4_families.csv` | Error for each of the eight types of flow |
| Table 5 | `table_5_training.csv` | Error with nine, nine noisy or five training flows |

For the values discussed in the text, see `findings.csv`. It includes the
time step check, stress at selected times and the PTT results. The error for
each test is in `by_flow.csv`. In `leave_one_out.csv` we omit one test at a
time and calculate the mean again, using the same fitted models.

To compile the paper, install pdfLaTeX with Latin Modern, AMS fonts,
`geometry`, `graphicx`, `booktabs`, `array` and `hyperref`. Then run

```bash
python reproduce.py --pdf
```

This runs pdfLaTeX twice and makes `build/main.pdf`. The paper uses the
original text and typeset tables. The figures are drawn again from the data.

## How to read the result

For one flow we take the norm of the stress error over all times and all
tensor components. We divide it by the norm of the simulated stress and
multiply by 100. A smaller value means a closer prediction.

| Training on nine flows | UCM | PTT | FENE-P | Neural ODE |
| --- | ---: | ---: | ---: | ---: |
| Each test has equal weight | 16.52% | 7.10% | 4.00% | 3.68% |
| All stresses pooled | 14.28% | 15.27% | 10.79% | 4.92% |

The mean difference depends on which flows we test. In the strongest
extension (`test_extension_3`, rate 0.825), FENE-P gives too small a normal
stress. Its error is 18.87% and the neural error is 7.62%. If we omit this
one flow, the mean errors for the other 23 become 3.36% for FENE-P and
3.50% for the neural model. Pooling gives more weight to flows with large
stress. This explains why the second row gives a larger difference.

For each data seed we average the two neural scores from different initial
weights. We then use the five data seeds to calculate the mean and sample
standard deviation. The ± values in the report describe variation between
these five simulations.

## Run the simulations and fitting again

Use the full Python environment for this part. The versions in
[`requirements.txt`](requirements.txt) are the ones we checked locally on CPU.
Run the first two commands in the active environment. The last two give
the experiment settings and a short test of the whole calculation.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python -m viscoelastic.expanded plan --run runs/expanded
python -m viscoelastic.expanded all --smoke --run runs/smoke
```

The small run uses 64 springs, two data seeds and at most four epochs.
Its errors have little physical meaning. The report script accepts a full
run only.

### Separate check with a known equation

```bash
python -m viscoelastic.verify_ptt
```

Here the exact equation is exponential PTT with epsilon 0.1. We use nine
training and four test histories, width 8 and 60 epochs. Look in
`runs/ptt-check/ptt/full/verification.json`. The PTT fit gives epsilon
about 0.0999996. The network has 7.76% test error for the stress history
and 14.24% for the correction term in the equation. These are different
measurements. A good stress prediction alone does not establish that the
network recovered the equation.

### Full FENE run

For this calculation we used a CPU cluster. On a single machine or inside
an interactive CPU allocation the command is

```bash
python -m viscoelastic.expanded all --run runs/expanded
```

On a Slurm cluster use the following commands instead. Activate the Python
environment on the cluster first. The environment and project folder must
be accessible from the compute nodes.

```bash
export PYTHON="$(command -v python)"
bash submit_expanded.sh --dry-run
bash submit_expanded.sh
squeue -u "$USER"
```

For our GPC2 setup the following variables can be set **before** the two
`bash` commands. On another cluster use the settings for your account.

```bash
export SBATCH_ACCOUNT=gpc2_group
export SBATCH_PARTITION=gpc2_compute
export SBATCH_QOS=normal
```

The script requests two CPU cores and 8 GB per task. It prints the job IDs.
Each stage starts after all tasks of the previous stage finish successfully.

1. `train` runs one task per data seed. It generates the training and validation histories and fits the models.
2. `select` chooses the network width using validation errors on the full training condition.
3. `test` generates the 24 unseen histories for each seed and evaluates the saved models.
4. `collect` checks the files and writes `runs/expanded/expanded_results.zip`.

Use `bash submit_expanded.sh --smoke` for a short Slurm run in a separate
folder. The full run logs are in `runs/expanded/logs/`. Check the last lines
of `collect-*.log` and the ZIP. For the original run there were zero
nonfinite tests and zero stability flags. To inspect completed jobs use
`sacct -j JOB_ID --format=JobID,State,ExitCode,Elapsed` with the printed ID.

For an interrupted run, use the same settings and folder to reuse completed
fits. If you change a setting or source file, use a new folder. For example,
use `RUN_DIR=runs/second bash submit_expanded.sh` on Slurm.

### Calculate the tables and plots with the new data

After the full FENE run and the PTT check, run this command where both
outputs are available. You can also copy just the ZIP and JSON to a laptop.

```bash
python reproduce.py --archive runs/expanded/expanded_results.zip --ptt runs/ptt-check/ptt/full/verification.json --out build/repeat
```

Compare `build/repeat/` with `build/`. Training can differ a little with
the computer and Python packages. For a new run the script checks the
scores against its own archive and leaves the paper unchanged. The text in
the paper refers to the original run.

## Settings used in the report

- We follow 16,384 FENE springs per flow for 1,536 steps. We store stress at 49 times from 0 to 8. From time 8 to 24 we only check numerical stability of the fitted equations.
- The data seeds are 3101 to 3105. Each has 9 training, 8 validation and 24 test flows. In `reduced` we keep five training flows. In `noisy` we add Gaussian noise to the nine training histories with standard deviation 5% of the training stress RMS.
- Both hidden layers have the same width. We try 8, 16 and 32 with initial seeds 701 and 702. This gives 90 neural fits over all seeds and training conditions. The selected width was 32. We used it for all three test comparisons.
- We check validation error every 10 epochs. After epoch 200 we stop when 20 consecutive checks give less than 0.01 percentage points of cumulative improvement. We keep the weights with the lowest validation error. All 90 fits stopped before the limit of 2,000 epochs.
- The ZIP contains `study.json` with the settings and source file hashes, `protocols.csv` with the flow definitions, `selection.json` with the width decision, and `validation.csv` and `stopping.csv` with the training records. Each `seed-*/` folder contains reference histories, model parameters and predictions. `summary.csv`, `paired_differences.csv`, `diagnostics.csv` and `closure_pairs.csv` contain the error statistics, paired comparisons, stability checks and stress history comparisons.

## Code files

| File | Purpose |
| --- | --- |
| [`reproduce.py`](reproduce.py) | Reads the data and runs the calculations and plotting for the paper. |
| [`submit_expanded.sh`](submit_expanded.sh) | Submits the four stages to Slurm. |
| [`viscoelastic/protocols.py`](viscoelastic/protocols.py) | Defines the flow histories, velocity gradients and times of rate changes. |
| [`viscoelastic/reference.py`](viscoelastic/reference.py) | Simulates Brownian motion of FENE springs and computes stress. Also solves the known PTT equation. |
| [`viscoelastic/convergence.py`](viscoelastic/convergence.py) | Repeats the strongest extension with half the time step using the same Brownian path. |
| [`viscoelastic/models.py`](viscoelastic/models.py) | Defines the four equations and integrates them for a given flow. |
| [`viscoelastic/fitting.py`](viscoelastic/fitting.py) | Computes the loss, updates parameters and implements early stopping. |
| [`viscoelastic/experiment.py`](viscoelastic/experiment.py) | Prepares the training histories and integration grids. Contains the routines used in the PTT check. |
| [`viscoelastic/verify_ptt.py`](viscoelastic/verify_ptt.py) | Runs the separate experiment with known PTT coefficients. |
| [`viscoelastic/evaluation.py`](viscoelastic/evaluation.py) | Measures stress errors, checks long runs and finds similar stresses reached under different histories. |
| [`viscoelastic/expanded.py`](viscoelastic/expanded.py) | Sets the study parameters, fits each model and saves the width choice before testing. |
| [`viscoelastic/expanded_results.py`](viscoelastic/expanded_results.py) | Runs the test flows and collects the results in a ZIP. |
| [`viscoelastic/expanded_stats.py`](viscoelastic/expanded_stats.py) | Averages errors over flows, initial weights and data seeds. Computes paired differences. |
| [`report/expanded_summary.py`](report/expanded_summary.py) | Reads stress arrays, checks the errors and repeats the average with one flow omitted. |
| [`report/tables.py`](report/tables.py) | Calculates Tables 1 to 5 and the quantities used in the discussion. |
| [`report/flow_geometry.py`](report/flow_geometry.py) | Draws Figure 1. |
| [`report/final_figures.py`](report/final_figures.py) | Draws Figures 2 to 5. |

The two `__init__.py` files mark the Python packages. The tests are in
[`tests/`](tests/).

| Test file | What is checked |
| --- | --- |
| `test_physics.py` | Spring forces, stress, rotation of coordinates, exact UCM solution and error measures |
| `test_stopping.py` | Stopping rule and recovery of the weights with smallest validation error |
| `test_expanded.py` | Study settings, width selection and separation of training and testing |
| `test_expanded_protocols.py` | Flow definitions, data split and sampling at rate changes |
| `test_expanded_stats.py` | Order of averaging, pooled errors and missing runs |
| `test_report.py` | Agreement between the saved settings, stress histories and report tables |
| `test_submit_expanded.py` | Slurm arguments and job dependencies using a local imitation of `sbatch` |

`.gitignore` leaves out local environments, new runs and build files.
`.gitattributes` keeps Unix line endings for the cluster and treats PDFs
and ZIP files as binary files.
