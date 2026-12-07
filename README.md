# Thermal PDE Acceleration Pipeline (DTU 02613)

2D Laplace PDE solver and high-performance computing pipeline simulating steady-state heat diffusion across 4,571 floorplans from the *Modified Swiss Dwellings* dataset. This repository progresses from a single-core NumPy baseline to dynamic CPU multiprocessing, Numba JIT compilation, custom CUDA kernels, and fused CuPy operations on the DTU DCC cluster.

*Course project for **DTU Course 02613: Python and High-Performance Computing** at the Technical University of Denmark (DTU). Baseline problem formulation and dataset are credited to the course faculty.*

---

## Problem & Numerical Setup

This project evaluates whether radiant interior wall heating alone can maintain indoor thermal comfort ($\ge 18^\circ\text{C}$) across 4,571 floorplans ($514 \times 514$ grids) without auxiliary heating.

Steady-state heat diffusion is modeled by the 2D Laplace equation:
$$\frac{\partial^{2}u}{\partial x^{2}} + \frac{\partial^{2}u}{\partial y^{2}} = 0$$

On the grid, interior non-structural walls are fixed at $25^\circ\text{C}$ (active radiators) and exterior load-bearing walls are fixed at $5^\circ\text{C}$ (heat sinks). All remaining interior room cells are updated iteratively via 4-point Jacobi relaxation until $\max|u^{(k+1)} - u^{(k)}| < \text{atol}$ or maximum iterations are reached:
$$u_{i,j}^{(k+1)} = \frac{1}{4} \left( u_{i,j-1}^{(k)} + u_{i,j+1}^{(k)} + u_{i-1,j}^{(k)} + u_{i+1,j}^{(k)} \right)$$

---

## Performance Benchmark

Timings were benchmarked on representative subsets ($514 \times 514$ grids) to guide optimization, then scaled to the full 4,571-floorplan dataset via LSF batch jobs on the DCC cluster:

| Optimization Stage | Implementation Strategy | Benchmark Run | Avg / Plan | Speedup (vs. Baseline) | Full Dataset (4,571 Plans) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **CPU Baseline** | Pure NumPy slicing (1 core) | 219.0 s *(20 plans)* | 10.95 s | 1.0x | ~13.9 hours *(est.)* |
| **CPU Static Multi-Core** | Static scheduling (`multiprocessing`, 16 cores) | 125.6 s *(50 plans)* | 2.51 s | 4.4x | ~3.19 hours *(est.)* |
| **CPU Dynamic Multi-Core** | Dynamic scheduling (`chunksize=1`, 16 cores) | 84.6 s *(50 plans)* | 1.69 s | 6.5x | ~2.15 hours *(est.)* |
| **CPU JIT** | Numba `@njit` (row-major C-contiguous loops) | 63.0 s *(20 plans)* | 3.15 s | 3.5x | ~4.00 hours *(est.)* |
| **GPU Array Baseline** | High-level CuPy array operations | 55.0 s *(20 plans)* | 2.75 s | 4.0x | ~3.49 hours *(est.)* |
| **GPU Custom Kernel** | Custom Numba `@cuda.jit` stencil kernel | 27.0 s *(20 plans)* | 1.35 s | 8.1x | ~1.70 hours *(est.)* |
| **GPU Fused Kernel (Final)** | **CuPy `@cp.fuse()` + convergence check every 10 iter** | **9.0 s** *(20 plans)* | **0.45 s** | **24.3x** | **~34 minutes** *(actual)* |

---

## Implementation & Profiling Notes

### 1. Parallel Scaling & Dynamic Workload Scheduling

Under static partitioning on 50 floorplans, 16 workers reached a 4.13x speedup over the 1-core baseline (518.3 s -> 125.6 s). Fitting Amdahl's Law gives a parallelizable fraction of $f \approx 0.81$ and a theoretical limit of $S_{\text{max}} \approx 5.26$. The main bottleneck was load imbalance, because different floorplans take different numbers of iterations to converge. Switching to dynamic scheduling (`multiprocessing.Pool(chunksize=1)`) removed worker idle time. This raised the 16-core speedup to 6.87x (580.5 s -> 84.6 s) and cut runtime by 32.7%.

### 2. Cache-Friendly JIT Loops (`@njit`)

Profiling the reference solver with `kernprof` showed that 60.8% of runtime went to the 4-point stencil update and 17.5% to convergence checks (`delta < atol`). Replaced NumPy slicing with explicit nested loops in Numba (`@njit`), iterating in **row-major layout** (outer loop `i` over rows, inner loop `j` over columns). Matching the C-contiguous memory layout reduced L1/L2 cache misses and gave a 3.48x speedup over the baseline.

### 3. Custom CUDA Kernel & Static Device Allocation

Moving the stencil computation to an NVIDIA V100 GPU with a custom 2D `@cuda.jit` kernel (`16x16` thread blocks) cut 20-plan runtime to 27.0 s (8.1x speedup). Device arrays (`d_u`, `d_u_new`, `d_mask`) were pre-allocated once outside the simulation loop. Swapping device pointers between iterations (`d_u, d_u_new = d_u_new, d_u`) avoided redundant host-device PCIe transfers.

### 4. GPU Kernel Fusion & Convergence Pipelining

Profiling the initial CuPy implementation (55.0 s) with `NVIDIA Nsys` showed 2,177 `cuLaunchKernel` calls, 443 `cudaMemcpyAsync` transfers, and 88.7% of CUDA API time spent in `cudaMalloc` from checking `delta < atol` on every iteration:

1. Fused the 4-point stencil update and interior boundary mask into a single GPU kernel via `@cp.fuse()`. Replacing boolean indexing (`u_new[interior_mask]`) with `cp.where` removed `cupy_getitem_mask` overhead (previously 21.0% of GPU kernel time).
2. Checked convergence on the host once every 10 iterations. This reduced `cuLaunchKernel` calls from 2,177 to 35 (-98.4%) and `cudaMemcpyAsync` calls from 443 to 5 (-99.1%). Runtime for 20 plans dropped to 9.0 s (3x faster than the custom CUDA kernel), and the full 4,571-floorplan dataset finished in ~34 minutes via LSF batch jobs.


---

## Simulation Results

Steady-state thermal results across all 4,571 floorplans:

<p align="center">
  <img src="docs/images/task3_heatmaps.jpg" width="60%" alt="Steady-State Thermal Equilibrium Solutions">
  <br>
  <em>Steady-state temperature distribution solved via 2D Jacobi relaxation across representative floorplans.</em>
</p>

* Mean room temperature across the dataset follows an approximately normal distribution centered at $14.69^\circ\text{C}$ ($\sigma \approx 6.80^\circ\text{C}$).
* Only 17.6% (804 buildings) meet the comfort threshold ($\ge 18^\circ\text{C}$) over more than 50% of the room area.
* 54.1% (2,471 buildings) remain below $15^\circ\text{C}$, indicating that wall heating requires supplementary insulation or auxiliary heating.

---

## Usage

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
│   ├── gpu_acceleration/      # Custom CUDA and fused CuPy solvers
│   └── visualization/         # Plotting and result aggregation scripts
├── .gitignore
├── requirements.txt
└── README.md
```