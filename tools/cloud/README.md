# Heavy runs on Google Colab

Long simulations (magnet tolerance Monte Carlo, resonator field solves, Bloch simulations) can run
on a rented Colab machine instead of your own computer. `nvcloud.py` sends the repository, runs one
command there, shows its output and brings the result files back.

It needs Google's [`colab` command-line program](https://github.com/googlecolab/colab-cli), signed
in to an account with compute units. Nothing else in this repository depends on it.

```bash
python tools/cloud/nvcloud.py up                      # one machine: 8 threads, about 50 GB, no graphics card
python tools/cloud/nvcloud.py run --out studies/x/out -- python studies/x/run.py
python tools/cloud/nvcloud.py status                  # machines, jobs, unit balance
python tools/cloud/nvcloud.py down                    # stop it, and check that it is gone
```

- `run` starts a machine if none is on. It sends tracked files and untracked files that Git does
  not ignore, and only those that changed since the last run.
- The command runs in the repository root (or the same subfolder you called it from) with `src` on
  `PYTHONPATH`. `python` means the machine's Python 3.
- Only files the command wrote below an `--out` folder come back. Give `--out` once per folder.
- `--threads` (default 4) sets the thread count for NumPy, Numba and friends; the machine has 8.
  `--timeout` (default 3600 s) ends the job. `--gpu T4` asks for a graphics card when `up` or the
  first `run` starts the machine.
- The exit code of `run` is the exit code of the command.

> [!WARNING]
> A machine uses compute units until it is stopped. Run `down` when you finish, or keep
> `python tools/cloud/nvcloud.py reaper --idle 30` running: it stops the machine whenever it has
> been idle for 30 minutes.

State (the session list and the list of sent files) is kept outside the repository, in the folder
named by `NVCLOUD_HOME` (default: `.nvcloud` next to the repository). Check that the runner works
with `python tools/cloud/nvcloud.py run --out tools/cloud/_selftest_out -- python tools/cloud/selftest.py`.

## Known behaviour

- The connection to the machine sometimes drops and the `colab` program then waits forever. Every
  call therefore has a hard time limit and is repeated; a job that already started is not started
  twice.
- A fresh Colab machine has its own NumPy and SciPy versions (2.4 and 1.18 in December 2026). A
  result that must match your local numbers to the last digit should be compared with a tolerance.
- Colab's command-line program states that it supports Linux and macOS only. This runner works on
  Windows by ending the whole process tree when a call passes its time limit.
