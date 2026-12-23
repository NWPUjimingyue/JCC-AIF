# JCC-AIF: code and data

Code and simulation data for "Joint Chance-Constrained Active Inference for Safe Exploration
Around Uncertain Capture Zones".

| Folder | Content |
|---|---|
| `sim/` | planner and scenarios (`ccaif.py`), Monte Carlo drivers (`q*.py`, `run3.py`; `q23_besttuned.py` adds the best-tuned Soft-AIF and CE-CZ to the engineering loop), baselines, engineering loop (`hifi.py`) and ArduPilot SITL loop (`sitl_loop.py`, see `README_SITL.md`) |
| `results/` | Monte Carlo results (`q*.json`), logged missions (`show/`) and SITL missions (`sitl/`) |
| `results_sitl/` | SITL job lists and raw results |
| `analysis/` | Table 3 (`gen_tab_main.py`), numbers quoted in the text (`summ_all.py`) and checks of Theorem 3 (`thm3_check.py`) |
| `figures/` | scripts of Figs. 2 to 6, see `figures/README.md` |

Requirements: Python 3.9+, numpy, scipy, matplotlib (see `requirements.txt`); jax for training the CPO
baseline; pymavlink and an ArduPlane SITL build for the software-in-the-loop runs.

## License

MIT License, see `LICENSE`.
