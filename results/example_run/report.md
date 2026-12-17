# Coupled Oscillator Simulation Report

## Model

- Number of masses: 6
- Boundary condition: `fixed`
- Masses (kg): [1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
- Coupling springs (N/m): [1.0, 1.0, 1.0, 1.0, 1.0]
- Left and right wall springs (N/m): 1.0, 1.0
- Time integrator: `verlet`
- Eigensolver: `dense`
- Initial condition: pure mode 2, amplitude 0.1 m
- Final time: 20 s; actual step: 0.01 s; steps: 2000

## Normal-mode frequencies

| mode n | omega_rad_s | frequency_Hz | period_s |
|---|---|---|---|
| 1 | 0.445042 | 0.070831 | 14.118189 |
| 2 | 0.867767 | 0.138109 | 7.240632 |
| 3 | 1.24698 | 0.198463 | 5.038723 |
| 4 | 1.563663 | 0.248865 | 4.018248 |
| 5 | 1.801938 | 0.286787 | 3.486905 |
| 6 | 1.949856 | 0.310329 | 3.222385 |

## Energy diagnostics

- Initial total energy: 0.003765101981 J
- Final total energy: 0.003765031517 J
- Maximum relative energy deviation: 1.8826e-05
- Signed relative energy drift: -1.8715e-05
- Maximum eigenpair residual: 7.3196e-16

## Generated files

- `simulation_data.npz`: full numerical arrays (NPZ)
- `observables.csv`: time series and energy observables (CSV)
- `summary.json`: summary metrics (JSON)
- `mode_shapes.png`: normal-mode shapes
- `time_series.png`: selected displacements
- `energy.png`: energy balance
- `dispersion.png`: eigenfrequency/dispersion plot
- `dashboard.png`: four-panel dashboard
- `dashboard.html`: interactive HTML dashboard

The interactive HTML dashboard uses Plotly. If it was written with the CDN
option, an internet connection is needed to display it.
