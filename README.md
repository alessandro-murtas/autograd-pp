# NeuralNets
Matrix multiplication and dense neural networks

## Usage
From inside the apptainer and after having loaded `gcc-glibc` and `openblas` mk modules
```shell
cmake -B build
cd build
make
OMP_WAIT_POLICY=passive ./matmul m n k [reps]
```
Where $m$, $n$ and $k$ represent respectively the number of rows of $A$, the number of cols of $A$ (equal to the number of rows of $B$) and the number of cols of $B$, while reps is the number of times the functions are called to measure the performances (default value is 10). After 5 warm-up calls, the best time among the reps is reported.

`OMP_WAIT_POLICY=passive` puts idle OpenMP threads to sleep instead of keeping them busy-waiting: otherwise they compete with the OpenBLAS threads for the cores and the timings are wrong. Alternatively, `make run` sets it automatically.

For scalability tests, set `OPENBLAS_NUM_THREADS` equal to `OMP_NUM_THREADS`, so that OpenBLAS uses the same number of threads as our code.

## Scalability tests (OpenMP)
`matmul::parallel::mult(kernel, A, B, res)` runs any serial kernel on `OMP_NUM_THREADS` threads without modifying it: serial for small products, one block of rows per thread if $B$ fits in cache, otherwise tiles taken dynamically by the threads.

From the repository root, after building in `build/`:
```shell
scripts/scaling.sh build results         # writes results/strong.csv and results/weak.csv
```
On the cluster, `qsub scripts/cluster_job.pbs` does the same on a whole compute node.

- **Strong scaling**: fixed $2048 \times 2048$ product, growing number of threads. Ideally $T(p) = T(1)/p$.
- **Weak scaling**: fixed work per thread ($256p \times 1024 \times 1024$). Ideally $T(p) = T(1)$.

"ours" is `matmul::optimized::SIMD` parallelized with `parallel::mult`, OpenBLAS is the reference with the same number of threads. Every result is checked against OpenBLAS.

### Results (one node of the cluster: 2 × Xeon Gold 6238R, 28 cores each)
Threads spread over both sockets (`qsub -v OMP_PLACES=cores scripts/cluster_job.pbs`):
![strong scaling](docs/scaling/strong.png)
![weak scaling](docs/scaling/weak.png)

Our code scales almost ideally up to 16 threads (efficiency 99%) and reaches 31× on 56 cores. OpenBLAS is 10× faster on 1 thread (still 3× faster on 56), so it runs out of work at this size and stops scaling around 16 threads.

Efficiency depends on how many cores are busy **on the same socket**, not on the total. Filling socket 0 first (`qsub scripts/cluster_job.pbs`, the default), it drops to 57% at 28 threads and then stays flat when socket 1 joins: the limit is not NUMA but what the cores of one socket share (most likely turbo frequency, L3, memory bandwidth).
![strong scaling, socket 0 first](docs/scaling/strong_socket_first.png)

### All kernels (socket 0 first)
`simd` and `unrolled` run with `parallel::mult`, `simd_blocked` and `unrolled_blocked` with `parallel::mult_blocked` (each thread packs its own blocks of $B$). Strong scaling, $2048^3$:

| kernel | type | GFLOP/s, 1 thread | GFLOP/s, 56 threads | speedup 56 | efficiency 28 / 56 |
|---|---|---:|---:|---:|---:|
| simd | double | 11.1 | 312 | 28.0× | 60% / 50% |
| unrolled | double | 18.9 | 511 | 27.0× | 64% / 48% |
| simd_blocked | double | 9.1 | 315 | 34.6× | 69% / 62% |
| unrolled_blocked | double | 16.9 | 601 | 35.5× | 71% / 63% |
| OpenBLAS | double | 94.6 | 823 | 8.7× | 28% / 16% |
| simd | float | 17.1 | 532 | 31.0× | 65% / 55% |
| unrolled | float | 38.4 | 1012 | 26.4× | 61% / 47% |
| simd_blocked | float | 18.5 | 620 | 33.5× | 66% / 60% |
| unrolled_blocked | float | 35.0 | 1150 | 32.8× | 66% / 59% |
| OpenBLAS | float | 181.3 | 1328 | 7.3× | 34% / 13% |

![strong scaling, all kernels](docs/scaling/strong_kernels.png)
![weak scaling, all kernels](docs/scaling/weak_kernels.png)

Blocking makes a kernel slightly slower on 1 thread (part of why its efficiency looks higher) but faster on many: on 56 threads `unrolled_blocked` is the fastest of ours (601 GFLOP/s in double, +18% over `unrolled`), 1.4× slower than OpenBLAS instead of 10× on 1 thread. In weak scaling it even passes OpenBLAS on 56 threads (1306 vs 1109 GFLOP/s in float, 585 vs 472 in double): OpenBLAS stops scaling at these sizes ($256p \times 1024 \times 1024$).

One job per configuration: across repeated jobs the 1-thread time varied by up to 15% (the 56-thread time by ~5%), so differences smaller than that are not significant (e.g. `simd` vs `simd_blocked` in double on 56 threads).

Don't set `OMP_PROC_BIND` when measuring OpenBLAS: its threads inherit the binding of the main thread and all run on one core (`scaling.sh` already handles it).
