## Environment setup

Follow the "Installation / Set up the environment" instructions in the [DQ_WBC repository README](https://github.com/YoungYNG/DQ_WBC) to configure the conda environment and dependencies.

## Running evaluations

After completing the setup, activate the conda environment and enter the code directory:

```bash
conda activate dqwbc
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH
cd path/to/code
```

Copy and run the commands in [eval_cmd/5d_0.10_0.20_44000_eval.txt](eval_cmd/5d_0.10_0.20_44000_eval.txt) as needed. The file contains teacher and student evaluations for Level01–Level04. Set `--rl_device` and `--sim_device` to the GPU devices you want to use.
