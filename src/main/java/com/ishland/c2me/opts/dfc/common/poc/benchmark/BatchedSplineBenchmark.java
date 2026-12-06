package com.ishland.c2me.opts.dfc.common.poc.benchmark;

import com.ishland.c2me.opts.dfc.common.poc.BatchedSpline;
import com.ishland.c2me.opts.dfc.mixin.accessor.SampleBufferAccessor;
import net.minecraft.registry.Registry;
import net.minecraft.registry.RegistryKeys;
import net.minecraft.server.MinecraftServer;
import net.minecraft.server.world.ServerWorld;
import net.minecraft.util.function.ToFloatFunction;
import net.minecraft.util.math.Interval;
import net.minecraft.util.math.Spline;
import net.minecraft.util.math.noise.SamplingRegion;
import net.minecraft.world.gen.densityfunction.DensityFunction;
import net.minecraft.world.gen.sampler.SampleBuffer;
import org.apache.logging.log4j.LogManager;
import org.apache.logging.log4j.Logger;

import java.io.IOException;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.lang.invoke.VarHandle;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.SplittableRandom;
import java.util.concurrent.ConcurrentHashMap;
import java.util.function.Consumer;

/** In-process spline comparison; each invocation fills one complete prefilled region. */
public final class BatchedSplineBenchmark {

    private static final Logger LOGGER = LogManager.getLogger(BatchedSplineBenchmark.class);
    private static final Map<MinecraftServer, ContinuousRun> CONTINUOUS_RUNS = new ConcurrentHashMap<>();

    private BatchedSplineBenchmark() {
    }

    /** Run the configured fixtures using the loaded Overworld. */
    public static void runConfigured(ServerWorld world) {
        final Suite suite = selectSuite(world);
        if (suite == null) return;

        final String prefix = BenchmarkRunner.PROPERTY_PREFIX;
        final long originSeed = Long.parseLong(System.getProperty(prefix + "seed", "42"));
        final String roots = System.getProperty(prefix + "roots", suite.defaultRoots);
        if (Boolean.getBoolean(prefix + "continuous")) {
            startContinuous(world, suite, roots.split(",", 2)[0].strip(), originSeed);
            return;
        }

        final BenchmarkRunner.Config config = BenchmarkRunner.Config.fromSystemProperties();
        LOGGER.info("Running {} spline benchmarks: {}", suite.packName, roots);
        for (String root : roots.split(",", -1)) run(world, suite, root.strip(), originSeed, config);
    }

    public static List<BenchmarkRunner.Result> run(ServerWorld world, String root, long originSeed, BenchmarkRunner.Config config) {
        final Suite suite = selectSuite(world);
        if (suite == null) {
            throw new IllegalStateException("The spline benchmark requires exactly one of Terralith and JJThunder to the Max");
        }
        return run(world, suite, root, originSeed, config);
    }

    private static Suite selectSuite(ServerWorld world) {
        final Registry<DensityFunction> functions = world.getRegistryManager().getOrThrow(RegistryKeys.DENSITY_FUNCTION);
        final boolean terralith = TerralithSplineFixtures.isLoaded(functions);
        final boolean jjThunder = JJThunderSplineFixtures.isLoaded(functions);
        if (terralith && jjThunder) {
            LOGGER.warn("Skipping spline benchmarks because Terralith and JJThunder to the Max are both enabled");
            return null;
        }
        if (terralith) return Suite.TERRALITH;
        if (jjThunder) return Suite.JJTHUNDER;
        LOGGER.info("Skipping spline benchmarks. Enable Terralith or JJThunder to the Max in the benchmark world.");
        return null;
    }

    private static synchronized List<BenchmarkRunner.Result> run(ServerWorld world, Suite suite, String root, long originSeed,
                                                                 BenchmarkRunner.Config config) {
        LOGGER.info("Spline root={}, world seed={}, origin seed={}", root, world.getSeed(), originSeed);
        final Variant variant = Variant.configured();
        Path dir = Path.of(".", "report", root);
        final Workload[] workloadHolder = new Workload[1];
        final List<BenchmarkRunner.Result> results = BenchmarkRunner.run(config.withDir(dir), () -> {
            final Workload workload = new Workload(world, suite, root, originSeed);
            workloadHolder[0] = workload;
            workload.setup(variant);
            LOGGER.info("Prefilled region: {}", workload.region);
            return List.of(
                    new BenchmarkRunner.Benchmark<>("vanilla", workload.vanillaOperation()),
                    new BenchmarkRunner.Benchmark<>(variant.benchmarkName, workload.batchedOperation()));
        }, LOGGER);
        LOGGER.info("{}: vanilla/{} time ratio {}", root, variant.benchmarkName,
                results.getFirst().nanosPerOperation() / results.get(1).nanosPerOperation());
        reportPeak(root, results.get(1), workloadHolder[0]);
        return results;
    }

    /**
     * The generated kernel's speed as a fraction of the machine's vector peak: its executed
     * vector arithmetic instructions per second against the clock measured while it ran times
     * the vector instructions a core issues per cycle ({@code -Dc2me.dfc.benchmark.vectorPipes}).
     */
    private static void reportPeak(String root, BenchmarkRunner.Result result, Workload workload) {
        final long[] work = workload.batched.generatedWork(workload.inputValues, workload.output.count());
        if (work == null) {
            LOGGER.info("{}: {} at a measured clock of {} GHz", root, result.name(),
                    String.format(Locale.ROOT, "%.3f", result.meanKhz() / 1e6));
            return;
        }
        final StringBuilder pruning = new StringBuilder();
        for (int lanes : new int[] {4, 8, 16}) {
            final long[] p = workload.batched.generatedPruningWork(workload.inputValues, workload.output.count(), lanes);
            pruning.append(String.format(Locale.ROOT, " %d lanes: %.1f%%;", lanes, 100.0 * (p[0] - p[1]) / p[0]));
        }
        LOGGER.info("{}: evaluation work requesting children per vector rather than per batch saves{}", root, pruning);
        final double seconds = result.nanosPerOperation() * 1e-9;
        final double ghz = result.meanKhz() / 1e6;
        final int pipes = Integer.getInteger(BenchmarkRunner.PROPERTY_PREFIX + "vectorPipes", defaultVectorPipes());
        final double achieved = work[0] / seconds / 1e9;
        final double peak = ghz * pipes;
        LOGGER.info("{}", String.format(Locale.ROOT,
                "%s: shape %s, %d samples; %d vector arithmetic + %d vector memory instructions per fill (%.1f + %.1f per sample); "
                        + "%.2f G arithmetic/s at a measured %.3f GHz x %d pipes = %.2f G/s peak: %.1f%% of peak",
                root, workload.batched.generatedShape(), workload.output.count(), work[0], work[1],
                (double) work[0] / workload.output.count(), (double) work[1] / workload.output.count(),
                achieved, ghz, pipes, peak, 100 * achieved / peak));
    }

    /** Vector instructions a core issues per cycle, measured or documented (see RESULTS.md). */
    private static int defaultVectorPipes() {
        return switch (System.getProperty("os.arch")) {
            case "amd64", "x86_64" -> 4;   // Zen 5: four vector pipes
            case "aarch64" -> 2;           // Arm C1-Pro: two 128-bit pipes (fmla measured at 1.9/cycle)
            case "riscv64" -> 1;           // SpacemiT X100: one 256-bit vector pipe (measured)
            default -> 1;
        };
    }

    private static void startContinuous(ServerWorld world, Suite suite, String root, long originSeed) {
        final MinecraftServer server = world.getServer();
        final Variant variant = Variant.configured();
        final Workload workload = new Workload(world, suite, root, originSeed);
        workload.setup(variant);
        LOGGER.info("Prefilled region: {}", workload.region);
        workload.batchedOperation().verify(workload.vanillaOperation().captureReference());

        final ContinuousRun run = new ContinuousRun(server, workload.batchedFill, variant.benchmarkName, root);
        if (CONTINUOUS_RUNS.putIfAbsent(server, run) != null) return;
        try {
            if (run.start()) return;
        } catch (RuntimeException | Error cause) {
            CONTINUOUS_RUNS.remove(server, run);
            throw cause;
        }
        CONTINUOUS_RUNS.remove(server, run);
    }

    static void stopContinuous(MinecraftServer server) {
        final ContinuousRun run = CONTINUOUS_RUNS.get(server);
        if (run != null) run.stopAndWait();
    }

    private static final class ContinuousRun {
        private static final VarHandle STOP = ValueLayout.JAVA_INT.varHandle();

        private final MemorySegment stop = Arena.ofAuto().allocate(ValueLayout.JAVA_INT);
        private final Thread worker;
        private final Thread shutdownHook;

        private ContinuousRun(MinecraftServer server, BatchedSpline.NativeFill fill, String variant, String root) {
            shutdownHook = new Thread(this::stopAndWait, "C2ME Spline Profiling Shutdown");
            worker = Thread.ofPlatform().daemon().name("C2ME Spline").unstarted(() -> run(server, fill, variant, root));
        }

        private synchronized boolean start() {
            if ((int) STOP.getVolatile(stop, 0L) != 0) return false;
            try {
                Runtime.getRuntime().addShutdownHook(shutdownHook);
            } catch (IllegalStateException shuttingDown) {
                return false;
            }
            try {
                worker.start();
            } catch (RuntimeException | Error cause) {
                removeShutdownHook();
                throw cause;
            }
            return true;
        }

        private void run(MinecraftServer server, BatchedSpline.NativeFill fill, String variant, String root) {
            try {
                LOGGER.info("Continuous {} spline {} ready for profiling (PID {}, TID {})",
                        variant, root, ProcessHandle.current().pid(), nativeThreadId());
                final long completed = fill.runContinuously(stop);
                LOGGER.info("Continuous {} spline {} stopped after {} fills", variant, root, completed);
            } catch (RuntimeException | Error cause) {
                LOGGER.error("Continuous {} spline {} failed", variant, root, cause);
            } finally {
                removeShutdownHook();
                CONTINUOUS_RUNS.remove(server, this);
            }
        }

        private void stopAndWait() {
            synchronized (this) {
                STOP.setVolatile(stop, 0L, 1);
            }
            boolean interrupted = false;
            while (worker.isAlive()) {
                try {
                    worker.join();
                } catch (InterruptedException ignored) {
                    interrupted = true;
                }
            }
            if (interrupted) Thread.currentThread().interrupt();
        }

        private void removeShutdownHook() {
            try {
                Runtime.getRuntime().removeShutdownHook(shutdownHook);
            } catch (IllegalStateException shuttingDown) {
                // The JVM already owns the hook during shutdown.
            }
        }

        private static String nativeThreadId() {
            try {
                return Files.readSymbolicLink(Path.of("/proc/thread-self")).getFileName().toString();
            } catch (IOException missingProcfs) {
                return "unavailable";
            }
        }
    }

    private enum Variant {
        GENERIC("batched"), STATIC_DATA("static-data"), SPECIALIZED("specialized"), GENERATED("portable-asm");

        private final String benchmarkName;

        Variant(String benchmarkName) {
            this.benchmarkName = benchmarkName;
        }

        private static Variant configured() {
            // Without the C library in the jar (built with -PnativeSpline=true), the generated kernel.
            final String fallback = BatchedSplineBenchmark.class.getResource("/native/linux-x86_64/libc2me_batched_spline.so") == null
                    ? "asm" : "false";
            final String value = System.getProperty(BenchmarkRunner.PROPERTY_PREFIX + "specialize", fallback);
            if (value.equalsIgnoreCase("asm")) return GENERATED;
            if (value.equalsIgnoreCase("data")) return STATIC_DATA;
            return Boolean.parseBoolean(value) ? SPECIALIZED : GENERIC;
        }
    }

    private enum Suite {
        TERRALITH("Terralith", "offset,factor,jaggedness," + TerralithSplineFixtures.FINAL_DENSITY),
        JJTHUNDER("JJThunder to the Max", JJThunderSplineFixtures.UNFIXED_OLD + "," + JJThunderSplineFixtures.CAVE_SMALL);

        private final String packName;
        private final String defaultRoots;

        Suite(String packName, String defaultRoots) {
            this.packName = packName;
            this.defaultRoots = defaultRoots;
        }
    }

    private record SplineOperation(Runnable fill, MemorySegment output) implements BenchmarkRunner.Operation<float[]> {
        @Override
        public void run() {
            fill.run();
        }

        @Override
        public float[] captureReference() {
            run();
            return output.toArray(ValueLayout.JAVA_FLOAT);
        }

        @Override
        public void verify(float[] reference) {
            final long count = output.byteSize() / Float.BYTES;
            if (count != reference.length) {
                throw new IllegalStateException("Expected " + reference.length + " samples, got " + count);
            }
            // Catch any sample the fill leaves untouched.
            for (int i = 0; i < reference.length; i++) {
                output.setAtIndex(ValueLayout.JAVA_FLOAT, i, Float.isNaN(reference[i]) ? 0.0F : Float.NaN);
            }
            run();
            for (int i = 0; i < reference.length; i++) {
                final float actual = output.getAtIndex(ValueLayout.JAVA_FLOAT, i);
                if (Float.floatToIntBits(actual) != Float.floatToIntBits(reference[i])) {
                    throw new IllegalStateException("Sample " + i + ": expected " + reference[i] + ", got " + actual);
                }
            }
        }
    }

    private static final class Workload {
        private final ServerWorld world;
        private final Suite suite;
        private final String root;
        private final long originSeed;
        private SamplingRegion region;
        private SampleBuffer output;
        private ToFloatFunction<BatchInput> evaluator;
        private BatchedSpline.NativeFill batchedFill;
        private BatchedSpline batched;
        private float[][] inputValues;
        private final BatchInput input = new BatchInput();

        private Workload(ServerWorld world, Suite suite, String root, long originSeed) {
            this.world = world;
            this.suite = suite;
            this.root = root;
            this.originSeed = originSeed;
        }

        private void setup(Variant variant) {
            final SplittableRandom random = new SplittableRandom(originSeed);
            final int originX = random.nextInt(-7_499_996, 7_499_997) * 4;
            final int originZ = random.nextInt(-7_499_996, 7_499_997) * 4;
            final var registries = world.getRegistryManager();
            final var source = switch (suite) {
                case TERRALITH -> TerralithSplineFixtures.load(registries, root);
                case JJTHUNDER -> JJThunderSplineFixtures.load(registries, root);
            };
            region = switch (suite) {
                case TERRALITH -> TerralithSplineFixtures.samplingRegion(root, originX, originZ);
                case JJTHUNDER -> JJThunderSplineFixtures.samplingRegion(world, originX, originZ);
            };
            output = SampleBuffer.withCount(region.getVolume());
            final SplineDensityInputs densityInputs = new SplineDensityInputs(world.getChunkManager().getNoiseConfig());
            final Map<DensityFunction, Coordinate> coordinates = new HashMap<>();
            final Spline<Coordinate> spline = source
                    .mapLocation(wrapper -> coordinates.computeIfAbsent(wrapper.function(), function ->
                            new Coordinate(function.getRange(), densityInputs.sample(function, region))));
            evaluator = Spline.toFunction(spline);
            final ArrayList<MemorySegment> compiledInputs = new ArrayList<>();
            final ArrayList<float[]> compiledValues = new ArrayList<>();
            final Consumer<Coordinate> collectInput = coordinate -> {
                compiledInputs.add(coordinate.samples.segment());
                compiledValues.add(coordinate.values);
            };
            final BatchedSpline batched = switch (variant) {
                case GENERIC -> new BatchedSpline(spline, collectInput);
                case STATIC_DATA -> BatchedSpline.withStaticData(spline, collectInput);
                case SPECIALIZED -> BatchedSpline.specialized(spline, collectInput);
                case GENERATED -> BatchedSpline.generated(spline, collectInput);
            };
            batchedFill = batched.prepareNativeFill(output.count(), compiledInputs.toArray(MemorySegment[]::new));
            this.batched = batched;
            this.inputValues = compiledValues.toArray(float[][]::new);

        }

        private SplineOperation vanillaOperation() {
            final float[] elements = ((SampleBufferAccessor) output).c2me$dfc$getElements();
            return new SplineOperation(this::fillVanilla,
                    MemorySegment.ofArray(elements).asSlice(0, (long) output.count() * Float.BYTES));
        }

        private SplineOperation batchedOperation() {
            return new SplineOperation(this::fillBatched, batchedFill.output());
        }

        private void fillVanilla() {
            // Minecraft's recursive evaluator, with each coordinate bound to a prefilled array.
            for (int i = 0; i < output.count(); i++) {
                input.index = i;
                output.set(i, evaluator.apply(input));
            }
        }

        private void fillBatched() {
            batchedFill.run();
        }
    }

    private static final class Coordinate implements ToFloatFunction<BatchInput> {
        private final SplineDensityInputs.Samples samples;
        private final float[] values;
        private final Interval range;

        private Coordinate(Interval range, SplineDensityInputs.Samples samples) {
            this.range = range;
            this.samples = samples;
            this.values = samples.values();
        }

        @Override
        public float apply(BatchInput input) {
            return values[input.index];
        }

        @Override
        public Interval getRange() {
            return range;
        }

    }

    private static final class BatchInput {
        private int index;
    }
}
