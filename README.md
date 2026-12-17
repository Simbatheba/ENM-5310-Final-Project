# Predicting polymer stress from microscopic simulations

**Fang Xu and Xinbo Li**

ENM 5310 Final Project

[Read the report (PDF)](report/viscoelastic_report.pdf) · [LaTeX source](latex/main.tex)

We study how well we can predict polymer stress when the flow changes.
For example, if we suddenly reverse the shear rate, how long does it take
the shear stress to change sign?

We prescribe the velocity gradient and use simulations of 16,384 FENE
springs per flow as the reference. We compare three standard models
(UCM, exponential PTT and FENE-P) with a neural ordinary differential
equation (ODE). The network uses the current stress and deformation rate
to correct the UCM stress rate. The ODE solver advances the stress in time.
During testing, the network uses its own predicted stress at each step.

The neural model had a mean error of **3.68%** over 24 test flows, compared
with **4.00%** for FENE-P. The difference depended on one test at the
highest extension rate. FENE-P had the lower mean error on the other 23 flows.

## How the code works

Start with Figure 4(b), the double reversal. Search for `test_double_reversal_3`
in the saved data. The upper graph is the motion we impose. The lower graph is
the stress we want to predict.

1. **Set the flow.** In [protocols.py](viscoelastic/protocols.py),
   `expanded_protocols` sets the rates and `gradient` gives the velocity
   gradient `K` at any time. Here `K[0, 1]` is the shear rate. It starts at
   −2.65, changes to +2.65 at time 2 and returns to −2.65 at time 6.
   We prescribe this motion, so we only solve for how the stress changes in time.
2. **Find the reference stress.** In [reference.py](viscoelastic/reference.py),
   `fene_step` updates 16,384 three-dimensional spring vectors. The flow
   stretches and rotates each spring, its tension pulls it back, and Brownian
   motion adds a random displacement. `kramers_stress` averages the spring
   contributions. For shear, each contribution is proportional to the product
   of the spring's x and y components, weighted by its tension factor.
3. **Fit on other flows.** [experiment.py](viscoelastic/experiment.py) prepares
   the nine training histories. In [fitting.py](viscoelastic/fitting.py),
   `_loss` compares the predicted and simulated stress along each history.
   Adam changes the parameters to reduce this error. `fit_early` keeps the
   network weights with the smallest error on eight validation flows.
   In [expanded.py](viscoelastic/expanded.py), `choose_width` uses those
   validation scores to select the width before testing.
4. **Predict the reversal.** In [models.py](viscoelastic/models.py), `_rhs`
   gives the rate of change of stress for the neural model. The network in
   `neural_correction` takes five scalar quantities calculated from the current
   stress and deformation rate. Its five outputs set the coefficients of the
   matrices used to correct the UCM equation. Starting at zero stress, `predict` uses fourth-order Runge–Kutta
   to take one step and passes the new stress to the next step. At time 2 the
   shear rate changes, but the stress carries over. The solver never reads the
   simulated test stresses to make the next prediction.
5. **Compare the two curves.** [evaluation.py](viscoelastic/evaluation.py)
   measures the error over the whole stress tensor and all 49 saved times.
   For this flow the neural error is 2.18% and the FENE-P error is 3.82%.
   The `memory` function in [final_figures.py](analysis/final_figures.py)
   plots just the shear component so we can see the delay.

The table gives the mean shear stress just after the first reversal. The
shear rate is +2.65 throughout this interval.

| Time | FENE springs | Neural ODE | FENE-P |
| ---: | ---: | ---: | ---: |
| 2.00 | −1.90 | −1.88 | −1.90 |
| 2.17 | −0.83 | −0.86 | −0.90 |
| 2.33 | −0.26 | −0.25 | −0.31 |
| 2.50 | +0.18 | +0.19 | +0.12 |

The springs are still tilted in the old direction when the flow reverses.
It takes time to reorient them. The model can predict this delay because
the current stress still reflects the earlier motion. This example alone
cannot tell us whether the current stress captures all the history we need.

<details>
<summary>Read these four rows directly from the saved arrays</summary>

Run this Python example from the repository root. It only needs NumPy.
The four columns are time, FENE springs, neural ODE and FENE-P.

```python
from zipfile import ZipFile
from analysis.expanded_summary import load

with ZipFile("data/expanded_results.zip") as data:
    settings, tests, t, reference, predictions, errors = load(data)

flow = [p["name"] for p in tests].index("test_double_reversal_3")

def shear(stress):
    # Average over datasets and starting weights. Entry [0, 1] is xy.
    return stress[:, :, flow, :, 0, 1].mean(axis=(0, 1))

springs = shear(reference)
neural = shear(predictions["full", "neural"])
fene_p = shear(predictions["full", "fene_p"])
for i in range(12, 16):
    print(f"{t[i]:.2f}  {springs[i]:+.2f}  {neural[i]:+.2f}  {fene_p[i]:+.2f}")
```

</details>

See the [file list](#code-files) for the other scripts and tests.

## Reproduce the figures and tables on a laptop

The repository includes the saved results. You can rebuild the figures and
tables with Python 3.11, NumPy and Matplotlib without running the simulations
or training the models again. Leave the ZIP file closed.

```bash
git clone https://github.com/Simbatheba/ENM-5310-Final-Project.git
cd ENM-5310-Final-Project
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
compares the numbers in the five tables with [`latex/main.tex`](latex/main.tex)
at the precision used in the paper. The separate PTT check uses
[`data/ptt_verification.json`](data/ptt_verification.json).

The script writes the following files to `build/`. We keep only the finished
paper in `report/`.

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

This draws the figures from the saved data, copies `latex/main.tex` into
`build/` and runs pdfLaTeX twice to produce `build/main.pdf`.
The published PDF stays unchanged.

## How to read the result

For one flow we take the norm of the stress error over all times and all
tensor components. We divide it by the norm of the simulated stress and
multiply by 100. A smaller value means a closer prediction.

| Training on nine flows | UCM | PTT | FENE-P | Neural ODE |
| --- | ---: | ---: | ---: | ---: |
| Each test has equal weight | 16.52% | 7.10% | 4.00% | 3.68% |
| All stresses pooled | 14.28% | 15.27% | 10.79% | 4.92% |

FENE-P gave a smaller error on 13 of the 24 flows. In the fastest extension
(`test_extension_3`, rate 0.825), FENE-P predicted an almost constant
normal stress while the simulated stress was still increasing. Its error
was 18.87% and the neural error was 7.62%. If we omit this
one flow, the mean errors for the other 23 become 3.36% for FENE-P and
3.50% for the neural model. Pooling gives more weight to flows with large
stress. This explains why the second row gives a larger difference.

For each data seed we average the two neural scores from different initial
weights. We then use the five data seeds to calculate the mean and sample
standard deviation. The ± values in the report describe variation between
these five datasets.

With five training flows, FENE-P had a smaller mean error (5.69%) than
the neural model (6.56%). The smaller set also lost the higher extension
rate, so we cannot separate the effects of the number and range of flows.

### Does the current stress contain enough information about earlier motion?

Sections 5 and 6 examine whether two samples with similar stresses can
respond differently to the same subsequent flow. We compared seven pairs
of flow histories in each of five datasets. In 30 of the 35 comparisons,
shear had already stopped. All differences in stress increments were below
the estimated sampling uncertainty. The data leave open whether adding a
tensor to track recent deformation would improve predictions. The report
proposes this as a future experiment.

## Run the simulations and fitting again

Use a compute node for this part. The full test suite includes small
simulations and fits. [requirements.txt](requirements.txt) lists the CPU
packages. The `plan` command prints the settings, and `--smoke` runs a
small version of the study.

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

We used a CPU cluster for this calculation. Inside an interactive CPU
allocation run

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
Each stage waits for the previous stage to finish successfully.

1. `train` runs one task per data seed. It generates the training and validation histories and fits the models.
2. `select` chooses the network width using validation errors on the full training condition.
3. `test` generates the 24 unseen histories for each seed and evaluates the saved models.
4. `collect` checks the files and writes `runs/expanded/expanded_results.zip`.

Use `bash submit_expanded.sh --smoke` for a short Slurm run in a separate
folder. The full run logs are in `runs/expanded/logs/`. Check the last lines
of `collect-*.log` and the ZIP. All 1,800 predictions remained
finite through time 24, although some UCM stresses continued to grow.
The reference simulations ended at time 8, so we checked accuracy only
up to that time. To inspect completed jobs use
`sacct -j JOB_ID --format=JobID,State,ExitCode,Elapsed` with the printed ID.

The saved data come from [the code used for the original run](https://github.com/Simbatheba/ENM-5310-Final-Project/tree/8b6559838ce8742b2f0f95b0caacd848a4466aa5/viscoelastic).
The source files have since been simplified. Use a fresh directory when
changing code or settings, for example `RUN_DIR=runs/second bash submit_expanded.sh`.
For an interrupted run with the same code and settings, use the same folder
to reuse completed fits.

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

The files under `viscoelastic/` run the experiments. The files under
`analysis/` read the saved results and produce the figures and tables.

| File | Purpose |
| --- | --- |
| [`reproduce.py`](reproduce.py) | Reads the data and runs the calculations and plotting for the paper. |
| [`submit_expanded.sh`](submit_expanded.sh) | Submits the four stages to Slurm. |
| [`viscoelastic/protocols.py`](viscoelastic/protocols.py) | Defines the flow histories, velocity gradients and times of rate changes. |
| [`viscoelastic/reference.py`](viscoelastic/reference.py) | Simulates Brownian motion of FENE springs and computes stress. Also solves the known PTT equation. |
| [`viscoelastic/convergence.py`](viscoelastic/convergence.py) | Repeats the strongest extension with half the time step using the same Brownian path. |
| [`viscoelastic/models.py`](viscoelastic/models.py) | Defines the four equations. FENE-P evolves the average spring configuration tensor. The other three evolve stress directly. |
| [`viscoelastic/fitting.py`](viscoelastic/fitting.py) | Updates parameters with Adam, refines the conventional models with L-BFGS-B and stops neural training using validation error. |
| [`viscoelastic/experiment.py`](viscoelastic/experiment.py) | Selects the training flows, adds noise for the noisy case and prepares the gradients for the time steps. |
| [`viscoelastic/verify_ptt.py`](viscoelastic/verify_ptt.py) | Checks whether the solver and the fitted models can reproduce a known PTT equation. Writes `verification.json`. |
| [`viscoelastic/evaluation.py`](viscoelastic/evaluation.py) | Measures stress errors, checks long runs and finds similar stresses reached under different histories. |
| [`viscoelastic/expanded.py`](viscoelastic/expanded.py) | Sets the study parameters, fits each model and saves the width choice before testing. |
| [`viscoelastic/expanded_results.py`](viscoelastic/expanded_results.py) | Runs the test flows and collects the results in a ZIP. |
| [`viscoelastic/expanded_stats.py`](viscoelastic/expanded_stats.py) | Averages errors over flows, initial weights and data seeds. Computes paired differences. |
| [`analysis/expanded_summary.py`](analysis/expanded_summary.py) | Reads stress arrays, checks the errors and repeats the average with one flow omitted. |
| [`analysis/tables.py`](analysis/tables.py) | Calculates Tables 1 to 5 and the quantities used in the discussion. |
| [`analysis/flow_geometry.py`](analysis/flow_geometry.py) | Draws Figure 1. |
| [`analysis/final_figures.py`](analysis/final_figures.py) | Draws Figures 2 to 5. |

The two `__init__.py` files mark the Python packages. The checks in
[`tests/`](tests/) are separate from the calculations.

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
