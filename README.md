# Thermal PDE Acceleration Pipeline (DTU 02613)

2D Laplace PDE solver and high-performance computing pipeline simulating steady-state heat diffusion across 4,571 floorplans from the *Modified Swiss Dwellings* dataset. This repository progresses from a single-core NumPy baseline to dynamic CPU multiprocessing, Numba JIT compilation, custom CUDA kernels, and fused CuPy operations on the DTU DCC cluster.

*Developed for **DTU Course 02613: Python and High-Performance Computing** at the Technical University of Denmark (DTU). Baseline problem formulation and dataset are credited to the course faculty.*

---

## Problem Formulation

This project models an experimental building heating strategy (wall heating) across 4,571 floorplans ($514 \times 514$ grids), evaluating whether radiant interior walls alone can maintain indoor thermal comfort ($\ge 18^\circ\text{C}$) without auxiliary heating.

* **Governing Equation:** 2D steady-state heat diffusion is modeled by Laplace's equation:
  $$\frac{\partial^{2}u}{\partial x^{2}} + \frac{\partial^{2}u}{\partial y^{2}} = 0$$
* **Boundary Conditions:** Interior non-structural walls are fixed at $25^\circ\text{C}$ (active radiators), exterior load-bearing walls are fixed at $5^\circ\text{C}$ (heat sinks), and interior room cells are unconstrained.
* **Numerical Solver:** Discretized on a uniform grid, temperature $u_{i,j}$ is updated iteratively via 4-point Jacobi relaxation until $\max|u^{(k+1)} - u^{(k)}| < \text{atol}$ or maximum iterations are reached:
  $$u_{i,j}^{(k+1)} = \frac{1}{4} \left( u_{i,j-1}^{(k)} + u_{i,j+1}^{(k)} + u_{i-1,j}^{(k)} + u_{i+1,j}^{(k)} \right)$$

---

## Optimization Summary

* **24.3x End-to-End Speedup:** Reduced total runtime across 4,571 floorplans from ~13.9 hours down to ~34 minutes.
* **GPU Profiling & Kernel Fusion:** Profiling with NVIDIA Nsys revealed that 88.7% of CUDA API time was spent in dynamic memory allocation (`cudaMalloc`). Fusing operations via `@cp.fuse()` and checking convergence every 10 iterations reduced kernel launch calls by 98.4%.
* **Cluster Batching:** Divided the 4,571 floorplans into LSF batch jobs to fit cluster wall-time limits before aggregating the final metrics.

---

## Performance Benchmark

*Timings measured across 20 representative floorplans ($514 \times 514$ grids) and extrapolated to the full dataset (4,571 floorplans):*

| Optimization Stage | Implementation Strategy | Time (20 Plans) | Speedup | Full Dataset Est. (4,571 Plans) |
| :--- | :--- | :---: | :---: | :---: |
| **CPU Baseline** | Pure NumPy slicing (single core) | 219.0 s | 1.0x | ~13.9 hours |
| **CPU Static Multi-Core** | Static scheduling (`multiprocessing`, 16 cores) | 125.6 s | 1.7x | ~3.19 hours |
| **CPU Dynamic Multi-Core** | Dynamic scheduling (`chunksize=1`, 16 cores) | 84.6 s | 2.6x | ~2.15 hours |
| **CPU JIT** | Numba `@njit` (row-major C-contiguous loops) | 63.0 s | 3.5x | ~4.00 hours |
| **GPU Array Baseline** | High-level CuPy array operations | 55.0 s | 4.0x | ~3.49 hours |
| **GPU Custom Kernel** | Custom Numba `@cuda.jit` kernel | 27.0 s | 8.1x | ~1.70 hours |
| **GPU Fused Kernel (Final)** | **CuPy `@cp.fuse()` + pipelined convergence (every 10 iter)** | **9.0 s** | **24.3x** | **~34 minutes** |

---

## Implementation & Profiling Notes

### 1. Dynamic Task Dispatch
Different floorplans require vastly different iteration counts to converge, causing core idling under static batch allocation. Switching to a dynamic worker pool (`multiprocessing.Pool(chunksize=1)`) reduced execution time by 32.7% compared to static scheduling on 16 cores.

### 2. Cache-Friendly JIT Loops (`@njit`)
Replaced high-level NumPy slicing with explicit nested loops ordered in **row-major layout** (outer loop `i` over rows, inner loop `j` over columns). Aligning memory access with C-contiguous storage minimized L1/L2 cache misses and achieved a 3.48x speedup over the CPU baseline.

### 3. Profiling-Guided Kernel Fusion & Pipelining
Using `line_profiler` on CPU and `NVIDIA Nsys` on GPU showed that the initial CuPy version triggered 2,177 `cuLaunchKernel` calls and spent 88.7% of CUDA API time in `cudaMalloc` due to evaluating convergence (`delta < atol`) on every iteration:
1. Combined the 4-point stencil update and boundary mask application into a single GPU kernel via `@cp.fuse()`.
2. Evaluated convergence on the host once every 10 iterations, reducing kernel launch calls from 2,177 to 35 (a 98.4% reduction).

---

## Simulation Results

Evaluating steady-state thermal equilibrium across all 4,571 floorplans highlights the structural limits of radiant wall heating alone:

<p align="center">
  <img src="docs/images/task3_heatmaps.jpg" width="60%" alt="Steady-State Thermal Equilibrium Solutions">
  <br>
  <em>Steady-state temperature distribution solved via 2D Jacobi relaxation across representative floorplans.</em>
</p>

* **Temperature Distribution:** Mean room temperature across the dataset is centered around $14.69^\circ\text{C}$ ($\sigma \approx 6.80^\circ\text{C}$).
* **Thermal Comfort ($\ge 18^\circ\text{C}$):** Only 17.6% (804 buildings) meet the comfort threshold over more than 50% of the room area.
* **Cold Deficit ($< 15^\circ\text{C}$):** 54.1% (2,471 buildings) remain below $15^\circ\text{C}$, indicating that wall heating requires supplementary insulation or auxiliary heating.

---

## Quickstart

### 1. Environment Setup
```bash
git clone https://github.com/KitkatMatSt/thermal-hpc-acceleration.git
cd thermal-hpc-acceleration
pip install -r requirements.txt
```

### 2. Run Local Benchmarks
```bash
# Run the fused CuPy GPU solver on sample floorplans
python src/gpu_acceleration/simu_cupy_fused_mask.py --input data/sample_floorplans/

# Run the dynamic multi-core CPU solver
python src/cpu_optimization/simu_para_dynamic.py --cores 16 --chunksize 1
```

### 3. Cluster Batch Submission
```bash
# Submit GPU job on DTU DCC cluster
bsub < hpc_scripts/sub_cupy_fused_mask.sh
```

---

## Repository Structure

```text
thermal-hpc-acceleration/
├── data/sample_floorplans/     # Sample floorplans for local testing
├── docs/images/                # Heatmaps and result visualizations
├── hpc_scripts/                # LSF cluster batch submission and profiling scripts
├── src/
│   ├── baseline/               # Pure NumPy single-core reference solver
│   ├── cpu_optimization/      # Multiprocessing and Numba JIT implementations
│   ├── gpu_acceleration/      # Numba CUDA kernel and fused CuPy solvers
│   └── visualization/         # Plotting and result aggregation scripts
├── .gitignore
├── requirements.txt
└── README.md
```