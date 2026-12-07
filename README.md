# Scenario Tree Optimization

University coursework on scenario generation and scenario reduction for stochastic optimization. The examples compare aggregation and Wasserstein-based reduction for Newsvendor and assemble-to-order models, using synthetic demand.

## Run

```bash
python -m pip install -r requirements.txt
jupyter notebook
```

Open `NewsVendor.ipynb` or `ATO.ipynb` from the repository root. The optimization examples use Gurobi and require access to a license suitable for the problem size. The scenario models and stability experiments are in the Python modules alongside the notebooks.

## Authorship

Developed by Riccardo Kiefer.
