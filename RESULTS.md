# Batched spline benchmark: results

`BatchedSplineBenchmark` evaluates the Overworld splines of a data pack on a prefilled sampling
region, once with Minecraft's own evaluator and once with a native implementation. Before it is
timed, every native implementation is checked against Minecraft's result bit for bit on every
sample; every number here passed that check.

Two packs, two worlds (`level-name` in `run/server.properties` picks one):

| pack | roots | samples per fill | what the region is |
|---|---|---|---|
| [Terralith](https://modrinth.com/datapack/terralith) 2.6.5 for 26.3 | `offset`, `factor`, `jaggedness`, `final_density` | 1,225 (25 for `final_density`) | a chunk's noise cells, 5 x 49 x 5 |
| [JJThunder To The Max](https://modrinth.com/datapack/jjthunder-to-the-max) 0.9.0 for 26.2, converted to 26.3 | `unfixed_old`, `cave_small` | 13,125 | a chunk's cells at the pack's 4-block interpolation, 5 x 525 x 5 |

JJThunder has no 26.3 release; its 26.2 zip was converted with a migration script and loads
in 26.3 (checked: every density-function type and field in the output is one 26.3 reads).
Whether the conversion reproduces the 26.2 terrain exactly does not matter here: every
implementation is compared with Minecraft running the same converted pack.

The graphs, as the benchmark compiles them (nodes are splines; a node with children reads
other splines' results):

| root | nodes | knots per node | nodes with children | coordinates |
|---|---|---|---|---|
| Terralith offset | 48 | mostly 3–5, a few 11–20 | 8 | 4 |
| Terralith factor | 22 | mostly 3 and 7 | 11 | 4 |
| Terralith jaggedness | 31 | mostly 2 and 5–10 | 12 | 4 |
| Terralith final_density | 6 | 3 and 5 | 4 | 4 |
| JJThunder unfixed_old | 18 | 8 of one knot, 8 of two, 2 of four | 10 | 12 |
| JJThunder cave_small | 1 | 165 | 0 | 1 |

Measured 2026-12-05 and 06.

## The implementations

| name | what it is | runs on |
|---|---|---|
| Java | Minecraft's recursive `Spline.Implementation.sample`, the baseline | anywhere |
| C generic | `batched_spline.c`: AVX2 intrinsics, one kernel interpreting a node table (`-Dc2me.dfc.benchmark.specialize=false`) | x86-64 with AVX2 |
| C static-data | the same kernel compiled with the graph's tables as constants (`=data`) | x86-64 with AVX2 |
| C specialized | C generated per graph and compiled by clang `-O3 -march=x86-64-v3` at run time (`=true`) | x86-64 with AVX2 |
| generated | `AsmSplineKernel`: machine code generated per graph at run time with [portable-asm](https://github.com/liachmodded/portable-asm); nothing native is shipped (`=asm`, the default when the C library is not built) | x86-64 (AVX2, AVX-512), AArch64 (SVE), RISC-V (V) |

Every implementation works the same way: samples across the lanes of the vectors, a batch of
64 samples at a time, node by node, children before parents; a child is evaluated for a batch
only if some sample in it reads the child.

The generated kernel, for each graph, emits code with every node's knot count, table and
children fixed. Nodes of two knots compare against their knots directly, with their
arithmetic folded into constants (as clang's specializer does). Nodes whose tables exceed
two vectors are read by gathers; on RISC-V each knot's six values are also stored side by
side and read with one load per lane (portable-asm's `gatherFields`). *Width* is the
vector length in bits and *xn* how many vectors are in flight at once
(`-Dc2me.dfc.asm.width`, `-Dc2me.dfc.asm.unroll`); the default is the widest vectors up to
512 bits and x2, falling back to x1 where the registers do not hold two (AVX2).

There is no Vector API implementation.

## How it was measured

- One dedicated server per row (`gradle runServer`), timing Java and one native
  implementation side by side on the same inputs: 5 warmup and 5 measured iterations of one
  second each. The spread between iterations was under 1.5% in every row.
- The whole server process is pinned to the cores named for each machine (`taskset`), with
  nothing else running on them. JDK 25 on all three machines.
- **The clock is measured live**: between batches of operations the timed thread reads the
  clock of the core it is on (`/proc/thread-self/stat`, then cpufreq's `scaling_cur_freq`,
  which on x86 is the effective clock from APERF/MPERF), and each row reports the mean.
- **Fraction of peak**, for the generated kernel: the vector arithmetic instructions a fill
  executes per second, against the measured clock times the vector instructions a core issues
  per cycle. The generator counts the instructions of each node's step; Java replays the
  kernel's requests on the same inputs, so each node is counted for the batches it runs in.
  Loads, stores and gathers are not counted as arithmetic. Issue rates: Zen 5, 4 pipes; Arm
  C1-Pro, 2 (its `fmla` measured at 1.9 per cycle); SpacemiT X100, 1 (measured). The large
  problem is JJThunder's 13,125 samples; Terralith's `final_density` (25 samples) is not one.
- Inputs are cache-line aligned native segments, read in place by the generated kernel; the C
  kernels read one cache-line aligned block.

## Results

Times are microseconds per fill of the region; *% peak* is the fraction of vector issue peak
defined above.

### x86-64: AMD Ryzen AI Max+ 395 (Zen 5), cores 8–11, measured at 4.81–4.94 GHz

| implementation | offset | factor | jaggedness | final_density | unfixed_old | cave_small |
|---|---|---|---|---|---|---|
| Java | 66.6 | 34.6 | 31.1 | 0.169 | 444–456 | 164–194 |
| C generic (AVX2) | 13.66 | 8.30 | 11.11 | 0.129 | 182.8 | 96.9 |
| C static-data (AVX2) | 13.71 | 8.33 | 11.28 | 0.125 | 182.5 | 95.8 |
| C specialized (clang, AVX2) | 9.39 | 5.59 | 6.21 | 0.074 | 33.2 | 96.1 |
| generated, AVX2 only, 256 x1 | 9.25 · 42% | 6.02 · 41% | 6.50 · 42% | **0.070** · 22% | 35.0 · 49% | 103.7 · 8% |
| generated, AVX-512 host, 256 x1 | 9.25 · 42% | 6.01 · 41% | 6.50 · 42% | **0.070** · 22% | 35.1 · 49% | 104.1 · 8% |
| generated, AVX-512, 512 x1 | 7.86 · 27% | 5.31 · 26% | 6.11 · 25% | 0.077 · 12% | 33.1 · 32% | 86.4 · 5% |
| **generated, AVX-512, 512 x2 (default)** | **7.06** · 31% | **4.70** · 30% | **5.33** · 29% | 0.074 · 13% | **28.8** · 37% | **52.7** · 9% |
| **+ children by loads (`8f34f2c`)** | 7.14 · 31% | **4.53** · 32% | **4.45** · 35% | **0.052** · 16% | **24.7** · 46% | 53.0 · 9% |

Java measured as above in most runs and about 40% slower in some (offset 92–95 µs,
unfixed_old 578–594, cave_small 239–259), depending on how its JIT warmed up in that server;
the native times barely move between runs. The fraction of issue peak falls as vectors widen
while the time improves: at 512 bits each instruction covers twice the samples and its
divides and permutes cost more cycles; compare widths by time.

### AArch64: Google Pixel 11 Pro (Tensor G6), mid cores (Arm C1-Pro, cpus 2–5), SVE at 128 bits

Run over `adb` from a Linux JDK 25. Measured at 3.379 GHz, except the JJThunder x2 run, during
which the cluster dropped to 3.148 GHz; its peak is computed at the measured clock.

| implementation | offset | factor | jaggedness | final_density | unfixed_old | cave_small |
|---|---|---|---|---|---|---|
| Java | 112–132 | 89–97 | 18.8–22.3 | 0.30–0.33 | 739–773 | 324–360 |
| generated, 128 x1 | 58.7 · 55% | 32.4 · 45% | 12.8 · 46% | 0.188 · 44% | 130.7 · 69% | 206.6 · 20% |
| **generated, 128 x2 (default)** | **45.2** · 71% | **28.1** · 53% | **11.0** · 54% | **0.188** · 50% | **124.0** · 79% | **133.8** · 32% |
| **+ children by loads (`8f34f2c`)** | 45.2 · 71% | **27.3** · 54% | **10.8** · 54% | **0.166** · 48% | **119.9** · 81% | 135.3 · 32% |

### RISC-V: SpacemiT K3 (CoM260), X100 cores (cpus 4–7), RVV at 256 bits, measured at 2.000 GHz

| implementation | offset | factor | jaggedness | final_density | unfixed_old | cave_small |
|---|---|---|---|---|---|---|
| Java | 594–653 | 394–404 | 189–193 | 1.75–1.83 | 1859–3342 | 1253–2686 |
| generated, 256 x1 | 156.7 · 31% | 147.1 · 31% | 84.5 · 32% | 1.014 · 20% | 510.8 · 23% | 462.6 · 22% |
| **generated, 256 x2 (default)** | **131.2** · 37% | **125.4** · 36% | **71.3** · 38% | **0.919** · 22% | **416.1** · 29% | **377.0** · 27% |
| **+ children by loads (`8f34f2c`)** | 131.0 · 37% | 125.9 · 36% | **69.6** · 39% | **0.804** · 21% | 418.6 · 30% | **376.6** · 27% |

Java is unstable on the K3 with JJThunder (one run's iterations alone ranged over 30%); the
generated kernel's spread stayed under 0.5%.

The C kernels are written with AVX2 intrinsics and do not run on the Pixel or the K3.

The last row of each table loads a node's children with plain loads and an integer select
when it has at most four distinct ones, instead of gathering them
(`-Dc2me.dfc.asm.loadedChildren`, default 4). It helps where small nodes dominate: on the
Zen 5 jaggedness gains 17%, unfixed_old 14% and final_density 30%. On the Pixel and the K3
final_density gains 12–13%, and the large roots move by 3% or less.

### What the fractions of peak say

- `cave_small` is bound by its gathers (9% of issue peak on the Zen 5): its one 165-knot node
  gathers once per bisection step (8) and six times for the knot's values, per vector. On the
  K3 the knot records (one six-field load instead of six gathers) cut it only 7.6%, because
  the X100's indexed loads cost per element loaded. Fewer elements loaded is the remaining
  lever: a two-level search (a coarse level in registers, then 4 gathered steps instead of 8),
  or a fast path for vectors whose samples all fall in one interval.
- The Pixel is closest to its ceiling, 71–79% on the large roots; the K3 and the Zen 5 have
  the most room, 26–37%.

## The whole of world generation

The benchmark times splines alone. What swapping implementations does to world generation
depends on how much of it is spline evaluation. To find out, 1,024 fresh chunks were
generated in each world on the Zen 5 (cores 8–15) under Java Flight Recorder, with Minecraft's
own evaluator, and the CPU samples of world generation were split by what they were doing:

| world | spline arithmetic | noise sampling for the splines' coordinates | everything else in world generation |
|---|---|---|---|
| Terralith | **1.5%** | 2.8% | 95.7% |
| JJThunder | **9.0%** | 21.8% | 69.2% |

(About 2,400 and 5,200 samples: each share is within ±0.4 points.) Terralith's splines are
cached per column, 25 points a chunk; JJThunder's vary with height and run at every cell,
13,125 points a chunk. The noise column is listed apart because Minecraft fills a spline's
coordinates lazily, inside the spline's call stack; any kernel needs those values too, so
only the first column is what a kernel replaces.

World generation time, applying the measured spline speedups on the Zen 5 to that share
(JJThunder's speedups from its two roots together):

| implementation | spline speedup over Java (JJThunder) | JJThunder world generation | Terralith world generation |
|---|---|---|---|
| Java | 1x | 100% | 100% |
| C generic | 2.3x | 95.0% | about 98.8% |
| C specialized (clang) | 4.9x | 92.9% | about 98.7% |
| generated | 7.7x | 92.2% | about 98.6% |

So on x86-64:

- Replacing Java with either native kernel saves about 7–8% of world generation with
  JJThunder and about 1.4% with Terralith; the C kernels already capture most of it.
- Replacing clang's specialized C with the generated kernel saves about 0.7% with JJThunder and
  under 0.1% with Terralith: negligible end to end. Against the generic C kernel, about 3% with
  JJThunder.
- The generated kernel's value is not x86 speed: it matches or beats clang without a compiler
  at run time and with nothing native to ship, and it runs where the C kernels do not (2–4x
  over Java on the Pixel and the K3).
- In JJThunder the larger cost is the coordinates' noise, 2.4 times the spline arithmetic.
  [C2ME](https://github.com/RelativityMC/C2ME-fabric)'s `c2me-opts-natives-math` already
  samples Perlin noise a whole area at a time in native SIMD code (one library per x86 ISA
  level and a generic aarch64 one); generating such kernels with portable-asm would bring it to
  every platform with nothing native to ship.

These are estimates: the kernels are not wired into the game. Doing so has costs of its own;
in particular, a kernel needs every coordinate filled before it runs, while Minecraft fills
only those it reads.

## Code

This branch at `21d2155` for the x86-64 and Pixel rows and the C rows, and at `8af2a61`
(knot records, which only RISC-V uses) for the K3 rows; the children-by-loads rows at
`8f34f2c`. portable-asm at `48a3347` (x86-64,
Pixel) and `9cd30b0` (K3, with `gatherFields`).

## Reproducing

```bash
mvn install                               # in portable-asm, or pass -PportableAsmJar=/path/to/portable-asm.jar
gradle test                               # generated kernels against a Java model, every shape, bit for bit
gradle runServer                          # with the pack in run/<level-name>/datapacks and eula.txt accepted
JAVA_TOOL_OPTIONS=-Dc2me.dfc.benchmark.specialize=true gradle runServer -PnativeSpline=true   # clang's (x86-64)
```

`run/server.properties` needs `max-tick-time=-1` (the benchmark runs on the server thread). On
the K3, build with `-PserverOnly=true` (Minecraft's client libraries have no RISC-V natives).
System properties reach the server through `JAVA_TOOL_OPTIONS`, for example
`JAVA_TOOL_OPTIONS="-Dc2me.dfc.asm.width=512 -Dc2me.dfc.asm.unroll=2 -Dc2me.dfc.benchmark.vectorPipes=4"`.
