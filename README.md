# Fuel-Optimal Vehicle Trajectories

Ekene Azubuko · Minerva University

## Code provenance

Recovered original optimization code, with a missing runtime timer initialized. Requires GLPK_MI (provided via CVXOPT). The model minimizes control effort; segment constraints protect straight chords, not general continuous accelerated motion.

Original course reports disclosed Grammarly sentence-level editing. ChatGPT assisted with code recovery, documented repairs, notebook preparation, and technical verification. These are undergraduate course projects.

## Run

1. Create a Python environment.
2. Install dependencies: `pip install -r requirements.txt`.
3. Open `trajectory_optimization.ipynb` in Jupyter or VS Code and run the cells in order.

Notebook outputs are cleared for version control. The prepared notebooks were executed successfully before packaging; historical timing experiments were not rerun. This repository contains code and execution instructions only.
