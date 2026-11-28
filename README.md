# Squirrel Search Algorithm (SSA): baseline and proposed BMOSSA-TV

Baseline reference: Jain, Singh & Rani, *Swarm and Evolutionary Computation* 44 (2019) 148-175,
doi:10.1016/j.swevo.2018.02.013. This is an independent from-scratch implementation; the equations
follow the description in Zheng & Luo, *Complexity* (2019), doi:10.1155/2019/6291968.

## Layout
    src/ssa.py                  base SSA (Algorithm 1)
    src/benchmarks.py           Sphere, Rosenbrock, Rastrigin, Ackley, Griewank
    src/bmossa_tv.py            proposed BMOSSA-TV (Algorithm 2)
    experiments/run_baseline.py D=30, N=50, T=500, 30 runs, original and shifted functions
    experiments/run_long.py     D=30, N=50, T=10000, 10 runs, seasonal-condition counts
    experiments/smoke_bmossa.py checks BMOSSA-TV runs (RBF-SVM tuning); NOT a performance study
    results/                    CSV tables, figures, library versions

## Run (Python 3.13)
    pip install -r requirements.txt
    python experiments/run_baseline.py
    python experiments/run_long.py
    python experiments/smoke_bmossa.py

Seeds are fixed (0..29 baseline, 0..9 long run, 0 smoke test).

## Implementation choices where sources leave room
* Each normal-tree squirrel heads to an acorn tree or the hickory tree with probability 0.5.
* The seasonal condition fires if any of the three acorn squirrels satisfies S_c < S_min.
* S_min = 10e-6 / 365^(t / (T/2.5)), with 10e-6 read as 1e-5.
* On firing, normal-tree squirrels are relocated with a Levy step (beta = 1.5; r_a, r_b normal).
* Positions are clipped to the bounds.

## Main results (best value, global optimum 0; mean over 30 runs, D=30, N=50, T=500)
| function | original | shifted optimum |
|---|---|---|
| Sphere | 2.09e-4 | 7.91e-4 |
| Rosenbrock | 7.20e1 | 6.12e1 |
| Rastrigin | 1.25e2 | 1.42e2 |
| Ackley | 8.66 | 1.12e1 |
| Griewank | 1.92e-2 | 2.87e-2 |

The result tables of the original paper were not accessible, so no comparison with them is claimed.

## For the ablation study (next step)
Baseline binary MOSSA = `bmossa_tv(..., tau_max=1, tau_min=1, mu=0)`.
`bmossa_tv` uses a simple (not "fast") non-dominated sort.
