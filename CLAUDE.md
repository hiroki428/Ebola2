# CLAUDE.md — Ebola SVEIRDPX Multiplex Simulation

## Project Overview

This project implements a node-level ODE-based epidemic simulation of Ebola on a
multiplex scale-free network, coupling disease dynamics with information diffusion,
risk perception, and behavioral vaccination adoption.

**Authors:** Akhil Kumar Srivastav, Kato Hiroki, Jun Tanimoto (Tani Lab, Kyushu University)  
**Language:** Python (prototype / visualization); C++ planned for sensitivity sweeps  
**Key libraries:** numpy, networkx, scipy.integrate.odeint, matplotlib, seaborn

---

## Model: SVEIRDPX

8 compartments per node per layer:

| Symbol | Meaning                     |
|--------|-----------------------------|
| S      | Susceptible                 |
| V      | Vaccinated                  |
| E      | Exposed (latent)            |
| I      | Infectious                  |
| R      | Recovered / Removed         |
| D      | Infectious dead body        |
| P      | Risk perception ∈ [0, 1]    |
| X      | Behavioral adoption ∈ [0, 1]|

P and X are not epidemiological compartments but continuous behavioral state
variables evolving alongside the epidemic dynamics.

---

## Network Structure

- **Layers (L = 5):** Household (H), Healthcare (M), Funeral (F), Community (C), Mobility/Transportation (T)
- **Nodes per layer:** N = 200 → N_total = 1000
- **Intra-layer topology:** Barabasi-Albert scale-free graph with m = 3 (seed = 42)
- **Inter-layer coupling:** Random sparse edges with probability p_inter = 0.0005
- **Information layer (G):** Set equal to A_supra + C (same structure as physical network)

Adjacency matrices built once at initialization; reused across all scenarios and sweeps.

---

## Key Equations

### Effective transmission matrix (per entry)
```
B_ij(t) = Σ_ℓ β_ℓ A^(ℓ)_ij + Σ_ℓ β_D,ℓ F^(ℓ)_ij + ω C_ij
```

### Behaviour-modified force of infection
```
λ_i = (1 - θ X_i) · [Σ_j (A_w · I + F_w · D + ω C · (I+D))_ij / deg_base_i]
```
Degree normalization by `deg_base = sum(A_supra + C, axis=1)`.

### Information intensity
```
L_i = σ₁ · I_i + σ₂ · (G · P)_i / deg_G_i
```
Combines local prevalence and social diffusion of risk awareness.

### Risk perception dynamics
```
dP_i/dt = (α I_i + η L_i)(1 - P_i) - δ_P P_i
```
Logistic growth driven by prevalence and information; decays at rate δ_P.

### Behavioral adoption dynamics
```
dX_i/dt = X_i(1 - X_i)(-c_v + κ P_i) - ρ X_i(1 - P_i)
```
Adoption grows when κP > c_v (benefit exceeds cost); relaxes when P ≈ 0.  
Note: X_i stays at 0 if initialized exactly at 0 (logistic dead zone) → initialize at 0.01.

### Epidemiological ODEs
```
dS/dt = -λ S - ν X S
dV/dt =  ν X S - ε λ V
dE/dt =  λ S + ε λ V - σ E
dI/dt =  σ E - (γ + μ) I
dR/dt =  γ I + δ D
dD/dt =  μ I - δ D
```

---

## State Vector Layout

`y` is a flat 1D array of length `8 * N_total`.
Reshape as `y.reshape((8, N_total))` to get `[S, V, E, I, R, D, P, X]`.

Slicing for plotting:
```python
sol[:, k*N_total : (k+1)*N_total]   # k=0:S, 1:V, 2:E, 3:I, 4:R, 5:D, 6:P, 7:X
```

---

## Parameters

### Epidemiological (per-layer arrays where relevant)

| Name     | Value                          | Meaning                                      |
|----------|--------------------------------|----------------------------------------------|
| betas    | [0.6, 0.4, 0.8, 0.3, 0.2]     | Intra-layer transmission rates (H,M,F,C,T)   |
| beta_Ds  | [0.1, 0.2, 0.5, 0.05, 0.0]    | Funeral-contact transmission rates           |
| omega    | 0.4                            | Inter-layer transmission strength            |
| sigma    | 1/7                            | Latency rate (E → I)                         |
| gamma    | 1/12                           | Recovery rate (I → R)                        |
| mu       | 0.3                            | Death rate (I → D)                           |
| delta    | 1/2                            | Burial rate (D removed)                      |
| p_inter  | 0.0005                         | Inter-layer edge probability                 |

### Behavioral / Information

| Name    | Value | Meaning                                           |
|---------|-------|---------------------------------------------------|
| theta   | 0.3   | Protective effectiveness of behavior (0–1)        |
| nu      | 0.05  | Vaccination rate                                  |
| epsilon | 0.3   | Vaccine breakthrough rate (1 - efficacy)          |
| sigma_1 | 0.3   | Weight: local prevalence → information L          |
| sigma_2 | 0.5   | Weight: social network diffusion → information L  |
| alpha   | 0.6   | Prevalence → risk perception P sensitivity        |
| eta     | 0.6   | Information L → risk perception P sensitivity     |
| delta_p | 0.05  | Risk perception decay (forgetting)                |
| c_v     | 0.2   | Perceived cost of vaccination / protection        |
| kappa   | 0.5   | Behavioral benefit per unit of risk perception    |
| rho     | 0.1   | Behavioral relaxation rate when P is low          |

---

## Initial Conditions

```python
y0[0, :] = 1.0      # S = 1.0 (normalized, all nodes)
y0[0, :5] -= 0.01   # Remove a small fraction from S in first 5 nodes
y0[3, :5] = 0.01    # Seed I = 0.01 in first 5 nodes (index 3 = I)
y0[6, :] = 0.01     # P initial (must be > 0 for dynamics to start)
y0[7, :] = 0.01     # X initial (must be > 0; logistic dead zone at 0)
```

Population is normalized: each node-layer has total population = 1.

---

## Matrix Construction

`generate_multiplex_matrices(n, layers, p_inter)` returns:
- `A_supra` — block-diagonal adjacency (intra-layer only), shape (N_total, N_total)
- `A_weighted` — A_supra weighted by betas per layer
- `F_weighted` — A_supra weighted by beta_Ds per layer (funeral transmission)
- `C_matrix` — sparse inter-layer coupling matrix
- `G_matrix` — information diffusion matrix = A_supra + C_matrix

Degree normalization vectors:
```python
deg_base = np.sum(A_supra + C_matrix, axis=1)   # for force of infection
deg_G    = np.sum(G_matrix, axis=1)              # for social info term
```
Both clip zeros to 1 to avoid division errors.

---

## Sensitivity Analysis

4 heatmaps sweeping pairs of behavioral parameters (grid_size = 32):

| Panel | X-axis | Y-axis | Interpretation |
|-------|--------|--------|----------------|
| 1 | κ (risk reactivity) | c_v (vaccine cost) | Decision boundary |
| 2 | c_v | η (info sensitivity) | Information vs cost |
| 3 | ρ (behavioral relaxation) | δ_P (perception decay) | Pandemic fatigue |
| 4 | σ₂ (social info weight) | σ₁ (epidemic info weight) | Hybrid info source |

Outcome metric: `(final R + final D) / N_total` — total infected ratio at t=150.

C++ outputs `sweep_{1..4}.csv`; Python reads and plots via seaborn heatmap.

---

## Scenario Analysis (5 Transmission Scenarios)

Scenarios incrementally raise each layer's β to 0.8:

| Scenario | betas (H, M, F, C, T) |
|----------|------------------------|
| ①        | 0.6, 0.4, 0.8, 0.3, 0.2 |
| ②        | 0.8, 0.4, 0.8, 0.3, 0.2 |
| ③        | 0.8, 0.8, 0.8, 0.3, 0.2 |
| ④        | 0.8, 0.8, 0.8, 0.8, 0.2 |
| ⑤        | 0.8, 0.8, 0.8, 0.8, 0.8 |

Network structure is fixed (same seed); only A_weighted changes per scenario.

---

## Design Decisions and Known Issues

- **ODE not ABM:** This is a mean-field node-level ODE on a fixed network, not a
  stochastic agent-based model. Randomness appears only in network generation
  (BA graph, inter-layer edges), not in simulation dynamics.
- **G = A + C assumption:** The information layer currently mirrors the physical
  network. This is a simplification; in reality, information diffusion (e.g., via
  social media) may have a different topology.
- **P, X initialization:** Both must be > 0 due to logistic structure.
  Starting at exactly 0 creates a fixed point; use 0.01.
- **Degree normalization:** Applied differently for λ (uses A+C degree) and L
  (uses G degree). These are identical in current implementation since G = A+C.
- **Population normalization:** Node populations are normalized to 1.0; S, V, E,
  I, R, D represent fractions, not integer counts.
- **Vaccine interaction with X:** Vaccination rate ν·X·S couples the behavioral
  adoption variable directly into the S→V flow, creating a three-way feedback.
- **R₀ approximation:** The paper defines R₀ ∝ ρ(B(t)), but the current code
  does not compute R₀ explicitly. This would require spectral radius computation
  of the transmission matrix at t=0.

---

## Feedback Loop Summary

```
I (prevalence) → L (information) → P (risk perception)
     ↓                                      ↓
λ (force of infection) ← X (behavior) ← P (risk perception)
     ↓
S → E → I (epidemic dynamics)
```

The key novelty is the three-way coupling:
**Disease prevalence → Information diffusion → Behavioral vaccination → Transmission reduction**
