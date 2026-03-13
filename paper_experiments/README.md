# Paper Experiments

This directory contains scripts to reproduce the experiments from the accompanying paper on analytical occlusion判定.

## Structure

- `run_all.py`: Run all experiments
- `fig_accuracy.py`: Generate accuracy comparison figure
- `fig_speed.py`: Generate speed comparison figure
- `fig_scenario.py`: Generate scenario illustration figure

## Usage

```bash
# Run all experiments
python run_all.py

# Generate individual figures
python fig_accuracy.py
python fig_speed.py
python fig_scenario.py
```

## Output

Figures are saved to the `figures/` directory in PDF format for inclusion in the paper.
