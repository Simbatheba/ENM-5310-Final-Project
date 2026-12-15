"""Test the Slurm dependencies and worker arguments without submitting jobs."""

import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


GIT_BASH = Path(os.environ.get("ProgramFiles", "C:/Program Files")) / "Git/bin/bash.exe"
BASH = str(GIT_BASH) if os.name == "nt" and GIT_BASH.exists() else shutil.which("bash")
LAUNCHER = Path(__file__).resolve().parents[1] / "submit_expanded.sh"


@unittest.skipUnless(BASH, "The Slurm launcher needs Bash")
class LauncherTest(unittest.TestCase):
    def test_pipeline(self):
        with tempfile.TemporaryDirectory(prefix="slurm mock ") as tmp:
            root = Path(tmp)
            shutil.copyfile(LAUNCHER, root / LAUNCHER.name)
            # The fake scheduler runs one task per array, using a copy of the
            # worker script and an interpreter that records its arguments.
            script = r"""
set -eu
unset PYTHON RUN_DIR PARTITION ACCOUNT QOS MEMORY CPUS_PER_TASK
unset SBATCH_PARTITION SBATCH_ACCOUNT SBATCH_QOS SBATCH_CPUS_PER_TASK SBATCH_MEM_PER_NODE
unset TRAIN_TIME TEST_TIME SELECT_TIME COLLECT_TIME
bash -n submit_expanded.sh
mkdir -p "mock bin" spool
cat > "mock bin/python" <<'STUB'
#!/usr/bin/env bash
set -eu
[[ "$OMP_NUM_THREADS" == "$SLURM_CPUS_PER_TASK" && "$JAX_PLATFORMS" == cpu ]]
printf '%s\n' "$*" >> calls
STUB
cat > "mock bin/sbatch" <<'STUB'
#!/usr/bin/env bash
set -eu
printf '%s\n' "$*" >> jobs
while [[ $1 == --* ]]; do
    case "$1" in
        --chdir=*) cd "${1#*=}" ;;
        --cpus-per-task=*) export SLURM_CPUS_PER_TASK="${1#*=}" ;;
        --array=*) export SLURM_ARRAY_TASK_ID=1 ;;
        --job-name=ve-train) id=101 ;;
        --job-name=ve-select) id=102 ;;
        --job-name=ve-test) id=103 ;;
        --job-name=ve-collect) id=104 ;;
    esac
    shift
done
cp "$1" spool/worker
shift
bash spool/worker "$@"
echo "$id;mock"
STUB
chmod +x "mock bin/sbatch" "mock bin/python"
export PATH="$PWD/mock bin:$PATH"
[[ $(command -v sbatch) == "$PWD/mock bin/sbatch" ]]
[[ $(command -v python) == "$PWD/mock bin/python" ]]
bash submit_expanded.sh --dry-run --smoke > dry
if bash submit_expanded.sh --max-epochs; then exit 1; fi
[[ ! -e calls && ! -e jobs && ! -e runs ]]
bash submit_expanded.sh
export PYTHON="$PWD/mock bin/python" RUN_DIR="custom run"
export PARTITION=short ACCOUNT=lab QOS=regular SBATCH_QOS=fast
export CPUS_PER_TASK=3 MEMORY=4G TRAIN_TIME=00:25:00
(cd spool && bash ../submit_expanded.sh --smoke --max-epochs 500 --min-epochs 50 \
    --check-every 10 --patience 5 --min-delta=1e-6)
"""
            result = subprocess.run([BASH, "-c", script], cwd=root, capture_output=True, text=True)
            if os.name == "nt" and "NtCreateDirectoryObject" in result.stderr:
                self.skipTest("Windows blocked Git Bash during startup")
            self.assertEqual(result.returncode, 0, result.stderr)
            dry = (root / "dry").read_text()
            self.assertEqual(dry.count("--array=0-1"), 2)
            self.assertIn("runs/expanded-smoke/expanded_results.zip", dry)
            self.assertTrue((root / "runs/expanded/logs").is_dir())
            self.assertTrue((root / "custom run/logs").is_dir())
            jobs = (root / "jobs").read_text().splitlines()
            calls = (root / "calls").read_text().splitlines()
            self.assertEqual((len(jobs), len(calls)), (8, 8))
            for i, stage in enumerate(("train", "select", "test", "collect")):
                array = stage in ("train", "test")
                for j in (i, i+4):
                    self.assertEqual("--array=" in jobs[j], array)
                    if array:
                        self.assertIn("--array=0-4" if j < 4 else "--array=0-1", jobs[j])
                    if i:
                        self.assertIn(f"--dependency=afterok:{100+i} ", jobs[j])
                    else:
                        self.assertNotIn("--dependency=", jobs[j])
                    index = " --index 1" if array else ""
                    self.assertTrue(calls[j].startswith(f"-u -m viscoelastic.expanded {stage}{index} "))
                for flag in ("--partition=", "--account=", "--qos="):
                    self.assertNotIn(flag, jobs[i])
                self.assertIn("--cpus-per-task=2 --mem=8G", jobs[i])
                self.assertTrue(calls[i].endswith("/runs/expanded"))
                self.assertIn("--cpus-per-task=3 --mem=4G", jobs[i+4])
                self.assertIn("--partition=short --account=lab --qos=fast", jobs[i+4])
                self.assertIn("--smoke --max-epochs 500 --min-epochs 50 --check-every 10 "
                              "--patience 5 --min-delta=1e-6 --run ", calls[i+4])
                self.assertTrue(calls[i+4].endswith("/custom run"))
            self.assertIn("--time=00:25:00", jobs[4])


if __name__ == "__main__":
    unittest.main()
