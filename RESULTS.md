# Batched spline benchmark: results

`BatchedSplineBenchmark` evaluates the Overworld splines of the
[Terralith](https://modrinth.com/datapack/terralith) 26.3 data pack (v2.6.5) on a prefilled
sampling region of 1225 samples, four roots: `offset`, `factor`, `jaggedness` and
`final_density`. Every implementation below is checked against Minecraft's own evaluator before
it is timed, bit for bit on every sample; every number here passed that check.

Measured 2026-12-05.

## The implementations

| name | what it is | runs on |
|---|---|---|
| Java | Minecraft's recursive `Spline` evaluator, the baseline | anywhere |
| C generic | `batched_spline.c`: AVX2 intrinsics, one kernel walking a node table (`-Dc2me.dfc.benchmark.specialize=false`) | x86-64 with AVX2 |
| C static-data | the same kernel compiled with the graph's tables as constants (`=data`) | x86-64 with AVX2 |
| C specialized | C generated per graph and compiled by clang `-O3 -march=x86-64-v3` at run time (`=true`) | x86-64 with AVX2 |
| generated | `AsmSplineKernel`: machine code generated per graph at run time with [portable-asm](https://github.com/liachmodded/portable-asm); nothing native is shipped (`=asm`, the default when the C library is not built) | x86-64 (AVX2, AVX-512), AArch64 (SVE), RISC-V (V) |

For the generated kernel, *width* is the vector length in bits and *×n* how many vectors are in
flight at once (`-Dc2me.dfc.asm.width`, `-Dc2me.dfc.asm.unroll`). The default is the widest
vectors up to 512 bits and ×2; a platform without the registers for two (AVX2) gets one.

There is no Vector API implementation.

## Results

Times are microseconds per fill of the region; in brackets, how many times faster than Java.

### x86-64: AMD Ryzen AI Max+ 395 (Zen 5), pinned to cores 8–11

| implementation | offset | factor | jaggedness | final_density |
|---|---|---|---|---|
| Java | 66.3 | 34.4 | 31.1 | 0.141 |
| C generic (AVX2) | 13.50 (4.9×) | 8.26 (4.2×) | 11.04 (2.8×) | 0.107 (1.3×) |
| C static-data (AVX2) | 13.52 (4.9×) | 8.27 (4.2×) | 11.07 (2.8×) | 0.097 (1.5×) |
| C specialized (clang, AVX2) | 9.33 (7.1×) | 5.51 (6.2×) | 6.15 (5.1×) | 0.047 (3.0×) |
| generated, AVX2 only, 256 ×1 | 9.29 (7.1×) | 6.03 (5.7×) | 6.51 (4.8×) | **0.043 (3.3×)** |
| generated, AVX-512 host, 256 ×1 | 9.31 | 6.23 | 6.75 | 0.044 |
| generated, AVX-512, 512 ×1 | 8.02 (8.3×) | 5.48 (6.3×) | 6.31 (4.9×) | 0.053 (2.7×) |
| **generated, AVX-512, 512 ×2 (default)** | **7.09 (9.4×)** | **4.76 (7.2×)** | **5.37 (5.8×)** | 0.046 (3.1×) |

Java measured 66 µs on `offset` in most runs and about 97 µs in two of eight, depending on how
its JIT warmed up in that server; those two are left out of the ratios. The native times barely
move between runs.

### AArch64: Google Pixel 11 Pro (Tensor G6), mid cores (Arm C1-Pro, cpus 2–5), SVE at 128 bits

Run over `adb` from a Linux JDK 25. The cluster held its top clock, 3.379 GHz, through the run.

| implementation | offset | factor | jaggedness | final_density |
|---|---|---|---|---|
| Java | 116.3 | 91.3 | 19.7 | 0.288 |
| generated, 128 ×1 | 58.8 | 42.6 | 12.8 | 0.134 |
| **generated, 128 ×2 (default)** | **45.1 (2.6×)** | **36.5 (2.5×)** | **10.9 (1.8×)** | **0.132 (2.2×)** |

### RISC-V: SpacemiT K3 (CoM260), X100 cores (cpus 4–7) at 2.0 GHz, RVV at 256 bits

| implementation | offset | factor | jaggedness | final_density |
|---|---|---|---|---|
| Java | 519 | 335 | 168 | 1.41 |
| generated, 256 ×1 | 156.2 | 154.1 | 84.1 | 0.750 |
| **generated, 256 ×2 (default)** | **130.4 (4.0×)** | **131.2 (2.6×)** | **70.9 (2.4×)** | **0.647 (2.2×)** |

The C kernels are written with AVX2 intrinsics and do not run on the Pixel or the K3.

## How it was measured

- One dedicated server per row (`gradle runServer`), timing Java and one native implementation
  side by side on the same inputs: 5 warmup and 3 to 5 measured iterations of one second each
  (`-Dc2me.dfc.benchmark.warmupIterations=5 -Dc2me.dfc.benchmark.measurementIterations=5
  -Dc2me.dfc.benchmark.warmupIterationMillis=1000 -Dc2me.dfc.benchmark.measurementIterationMillis=1000`).
  The spread between iterations was under 1.5% in every row.
- The whole server process is pinned to the cores named above (`taskset`), with nothing else
  running on them. JDK 25 on all three machines.
- Inputs are cache-line aligned native segments; the generated kernel reads them in place, the
  C kernels from one cache-line aligned block.
- `run/server.properties` needs `max-tick-time=-1`: the benchmark runs on the server thread.
  On the K3, build with `-PserverOnly=true` (Minecraft's client libraries have no RISC-V natives).

Code: this branch at `2e3881c` for the C rows; the generated rows at `b628e19` (x86-64, Pixel)
and `bdb188e` (K3), whose generated code for those machines is the same as at `2e3881c`.
portable-asm at `48a3347`.

## Reproducing

```bash
mvn install                               # in portable-asm, or pass -PportableAsmJar=/path/to/portable-asm.jar
gradle test                               # generated kernels against a Java model, every shape, bit for bit
gradle runServer                          # with Terralith in run/world/datapacks and eula.txt accepted
JAVA_TOOL_OPTIONS=-Dc2me.dfc.benchmark.specialize=true gradle runServer -PnativeSpline=true   # clang's (x86-64)
```

System properties reach the server through `JAVA_TOOL_OPTIONS`, for example
`JAVA_TOOL_OPTIONS="-Dc2me.dfc.benchmark.specialize=asm -Dc2me.dfc.asm.width=512 -Dc2me.dfc.asm.unroll=2"`.
