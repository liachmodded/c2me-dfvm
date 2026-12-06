package com.ishland.c2me.opts.dfc.common.poc.benchmark;

import com.sun.management.ThreadMXBean;
import one.profiler.AsyncProfiler;
import org.apache.logging.log4j.Logger;

import java.io.IOException;
import java.io.UncheckedIOException;
import java.lang.management.GarbageCollectorMXBean;
import java.lang.management.ManagementFactory;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.Duration;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Locale;
import java.util.Objects;
import java.util.concurrent.CancellationException;
import java.util.function.Supplier;

/** Single-threaded, in-process benchmarking without launchers or annotation processing. */
public final class BenchmarkRunner {

    public static final String PROPERTY_PREFIX = "c2me.dfc.benchmark.";

    /** Loaded on first use: async-profiler has no library for some platforms (RISC-V). */
    private static final class Profiler {
        private static final AsyncProfiler INSTANCE = AsyncProfiler.getInstance();
    }

    private BenchmarkRunner() {
    }

    public interface Operation<R> {
        /** Execute one timed invocation. */
        void run();

        /** Execute once and capture the result independently of any reusable output storage. */
        R captureReference();

        /** Execute once and throw IllegalStateException if the result differs from the reference. */
        void verify(R reference);
    }

    public record Benchmark<R>(String name, Operation<R> operation) {
        public Benchmark {
            if (Objects.requireNonNull(name).isBlank()) throw new IllegalArgumentException("Empty benchmark name");
            Objects.requireNonNull(operation);
        }
    }

    public record Config(Path reportDir, int warmupIterations, int measurementIterations,
                         Duration warmupIterationTime, Duration measurementIterationTime,
                         int operationsPerBatch) {
        public Config {
            if (reportDir == null) throw new IllegalArgumentException("reportDir is null");
            if (warmupIterations < 0) throw new IllegalArgumentException("Warmup iterations must be nonnegative");
            if (measurementIterations <= 0) throw new IllegalArgumentException("Measurement iterations must be positive");
            if (Objects.requireNonNull(warmupIterationTime).toNanos() <= 0) throw new IllegalArgumentException("Warmup iteration time must be positive");
            if (Objects.requireNonNull(measurementIterationTime).toNanos() <= 0) throw new IllegalArgumentException("Measurement iteration time must be positive");
            if (operationsPerBatch <= 0) throw new IllegalArgumentException("Operations per batch must be positive");
        }

        public static Config defaults() {
            return new Config(Path.of("."), 10, 5, Duration.ofSeconds(2), Duration.ofSeconds(2), 256);
        }

        public static Config fromSystemProperties() {
            final Config defaults = defaults();
            return new Config(
                    Path.of(System.getProperty(PROPERTY_PREFIX + "reportDir", defaults.reportDir.toString())),
                    Integer.parseInt(System.getProperty(PROPERTY_PREFIX + "warmupIterations", Integer.toString(defaults.warmupIterations))),
                    Integer.parseInt(System.getProperty(PROPERTY_PREFIX + "measurementIterations", Integer.toString(defaults.measurementIterations))),
                    Duration.ofMillis(Long.parseLong(System.getProperty(PROPERTY_PREFIX + "warmupIterationMillis", Long.toString(defaults.warmupIterationTime.toMillis())))),
                    Duration.ofMillis(Long.parseLong(System.getProperty(PROPERTY_PREFIX + "measurementIterationMillis", Long.toString(defaults.measurementIterationTime.toMillis())))),
                    Integer.parseInt(System.getProperty(PROPERTY_PREFIX + "operationsPerBatch", Integer.toString(defaults.operationsPerBatch)))
            );
        }

        public Config withDir(Path configDir) {
            return new Config(configDir,  warmupIterations, measurementIterations, warmupIterationTime, measurementIterationTime, operationsPerBatch);
        }
    }

    /** Allocation is local to this thread; GC counts/time are JVM-wide observations. */
    /**
     * {@code meanKhz}: the clock of the core the timed thread ran on, sampled while it ran
     * (every batch of operations), or NaN where the host does not say.
     */
    public record Iteration(long operations, long elapsedNanos, long allocatedBytes, long gcCount, long gcMillis,
                            double meanKhz) {
        public double nanosPerOperation() {
            return (double) elapsedNanos / operations;
        }

        public double bytesPerOperation() {
            return allocatedBytes < 0 ? Double.NaN : (double) allocatedBytes / operations;
        }
    }

    public record Result(String name, List<Iteration> measurements) {
        public Result {
            measurements = List.copyOf(measurements);
            if (measurements.isEmpty()) throw new IllegalArgumentException("No measurements");
        }

        public double nanosPerOperation() {
            long nanos = 0;
            long operations = 0;
            for (Iteration iteration : measurements) {
                nanos += iteration.elapsedNanos;
                operations += iteration.operations;
            }
            return (double) nanos / operations;
        }

        /** The mean sampled clock over the measured iterations, in kHz; NaN where unknown. */
        public double meanKhz() {
            double sum = 0;
            for (Iteration iteration : measurements) sum += iteration.meanKhz;
            return sum / measurements.size();
        }

        public double bytesPerOperation() {
            long bytes = 0;
            long operations = 0;
            for (Iteration iteration : measurements) {
                if (iteration.allocatedBytes < 0) return Double.NaN;
                bytes += iteration.allocatedBytes;
                operations += iteration.operations;
            }
            return (double) bytes / operations;
        }
    }

    /** Set up once, then warm up, verify, and measure each variant consecutively. */
    public static <R> List<Result> run(Config config, Supplier<List<Benchmark<R>>> setup, Logger logger) {
        Objects.requireNonNull(config);
        Objects.requireNonNull(logger);
        final List<Benchmark<R>> benchmarks = List.copyOf(setup.get());
        if (benchmarks.isEmpty()) throw new IllegalArgumentException("No benchmarks");
        final HashSet<String> names = new HashSet<>();
        for (Benchmark<R> benchmark : benchmarks) {
            if (!names.add(benchmark.name)) throw new IllegalArgumentException("Duplicate benchmark: " + benchmark.name);
        }
        final Counters counters = new Counters();
        try {
            Files.createDirectories(config.reportDir);
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
        String directory = config.reportDir.toAbsolutePath().toString();
        logger.info("Java {}; warmup: {} iterations, {} ms/iteration; measurement: {} iterations, {} ms/iteration; {} operations/clock check; dump at {}",
                System.getProperty("java.version"), config.warmupIterations,
                config.warmupIterationTime.toMillis(), config.measurementIterations,
                config.measurementIterationTime.toMillis(), config.operationsPerBatch,
                directory);
        logger.info("Requesting GC before warmup");
        System.gc(); // Release setup garbage before warmup; the JVM decides whether and when to collect.
        final List<Result> results = new ArrayList<>();
        final Benchmark<R> reference = benchmarks.getFirst();
        R expected = null;
        for (Benchmark<R> benchmark : benchmarks) {
            final List<Iteration> measurements = new ArrayList<>(config.measurementIterations);
            for (int round = 0; round < config.warmupIterations; round++) {
                runAndLogIteration("warmup", round, config.warmupIterations, benchmark,
                        config.warmupIterationTime, config.operationsPerBatch, counters, logger);
            }
            if (benchmarks.size() > 1) {
                if (benchmark == reference) {
                    expected = reference.operation.captureReference();
                } else {
                    verify(benchmark, reference.name, expected, logger);
                }
            }
            /*
            try {
                Profiler.INSTANCE.execute("start,event=cpu");
            } catch (IOException e) {
                throw new UncheckedIOException(e);
            }
            */
            for (int round = 0; round < config.measurementIterations; round++) {
                measurements.add(runAndLogIteration("measurement", round, config.measurementIterations, benchmark,
                        config.measurementIterationTime, config.operationsPerBatch, counters, logger));
            }
            /*
            try {
                String result = Profiler.INSTANCE.execute("dump,flat=25");
                Files.writeString(config.reportDir.resolve(benchmark.name), result);
                Profiler.INSTANCE.stop();
            } catch (IOException e) {
                throw new RuntimeException(e);
            }
             */
            final Result result = new Result(benchmark.name, measurements);
            double min = Double.POSITIVE_INFINITY;
            double max = 0;
            for (Iteration iteration : result.measurements) {
                min = Math.min(min, iteration.nanosPerOperation());
                max = Math.max(max, iteration.nanosPerOperation());
            }
            logger.info("{}", String.format(Locale.ROOT, "%s: %.3f us/op (iteration range %.3f–%.3f), %.1f B/op, clock %.3f GHz",
                    result.name, result.nanosPerOperation() / 1000.0, min / 1000.0, max / 1000.0, result.bytesPerOperation(),
                    result.meanKhz() / 1e6));
            results.add(result);
        }
        return List.copyOf(results);
    }

    private static <R> void verify(Benchmark<R> benchmark, String referenceName, R expected, Logger logger) {
        try {
            benchmark.operation.verify(expected);
        } catch (IllegalStateException e) {
            throw new IllegalStateException("Verification failed for " + benchmark.name
                    + " against " + referenceName + ": " + e.getMessage(), e);
        }
        logger.info("Verified {} against {}", benchmark.name, referenceName);
    }

    private static Iteration runAndLogIteration(String phase, int round, int rounds, Benchmark<?> benchmark,
                                                Duration iterationTime, int operationsPerBatch,
                                                Counters counters, Logger logger) {
        final Iteration iteration = runIteration(benchmark.operation, iterationTime, operationsPerBatch, counters);
        logger.info("{}", String.format(Locale.ROOT, "%s %d/%d %s: %.3f us/op, %d ops, %.1f B/op, %d GC / %d ms, %.3f GHz",
                phase, round + 1, rounds, benchmark.name, iteration.nanosPerOperation() / 1000.0,
                iteration.operations, iteration.bytesPerOperation(), iteration.gcCount, iteration.gcMillis,
                iteration.meanKhz / 1e6));
        return iteration;
    }

    private static Iteration runIteration(Operation<?> operation, Duration iterationTime, int operationsPerBatch, Counters counters) {
        final long duration = iterationTime.toNanos();
        final long gcCountBefore = counters.gcCount();
        final long gcMillisBefore = counters.gcMillis();
        final long bytesBefore = counters.allocatedBytes();
        long operations = 0;
        double khzSum = 0;
        int khzSamples = 0;
        final long start = System.nanoTime();
        long elapsed;
        do {
            if (Thread.currentThread().isInterrupted()) throw new CancellationException("Benchmark interrupted");
            for (int i = 0; i < operationsPerBatch; i++) {
                operation.run();
            }
            operations += operationsPerBatch;
            // The clock of the core this thread is on now, between batches of operations.
            final long khz = Clock.currentKhz();
            if (khz > 0) {
                khzSum += khz;
                khzSamples++;
            }
            elapsed = System.nanoTime() - start;
        } while (elapsed < duration);
        final long bytesAfter = counters.allocatedBytes();
        return new Iteration(operations, elapsed, bytesBefore < 0 || bytesAfter < 0 ? -1 : bytesAfter - bytesBefore,
                counters.gcCount() - gcCountBefore, counters.gcMillis() - gcMillisBefore,
                khzSamples == 0 ? Double.NaN : khzSum / khzSamples);
    }

    /**
     * The current clock of the core the calling thread runs on, from Linux's cpufreq
     * ({@code scaling_cur_freq}: on x86 the effective clock from APERF/MPERF, elsewhere the
     * clock the governor set), or -1 where it cannot be read.
     */
    static final class Clock {
        private Clock() {
        }

        static long currentKhz() {
            try {
                // Field 39 of /proc/thread-self/stat is the CPU the thread last ran on; the
                // command name (field 2) is in parentheses and may contain spaces.
                final String stat = Files.readString(Path.of("/proc/thread-self/stat"));
                final String[] fields = stat.substring(stat.lastIndexOf(')') + 2).split(" ");
                final int cpu = Integer.parseInt(fields[39 - 3]);
                return Long.parseLong(Files.readString(
                        Path.of("/sys/devices/system/cpu/cpu" + cpu + "/cpufreq/scaling_cur_freq")).strip());
            } catch (IOException | RuntimeException e) {
                return -1;
            }
        }
    }

    private static final class Counters {
        private final List<GarbageCollectorMXBean> collectors = ManagementFactory.getGarbageCollectorMXBeans();
        private final ThreadMXBean allocationBean;
        private final long threadId = Thread.currentThread().threadId();

        private Counters() {
            ThreadMXBean allocationBean = null;
            if (ManagementFactory.getThreadMXBean() instanceof ThreadMXBean bean && bean.isThreadAllocatedMemorySupported()) {
                try {
                    if (!bean.isThreadAllocatedMemoryEnabled()) bean.setThreadAllocatedMemoryEnabled(true);
                    allocationBean = bean;
                } catch (SecurityException | UnsupportedOperationException ignored) {
                    // Allocation accounting is optional; time and operation counts remain available.
                }
            }
            this.allocationBean = allocationBean;
        }

        private long allocatedBytes() {
            return allocationBean == null ? -1 : allocationBean.getThreadAllocatedBytes(threadId);
        }

        private long gcCount() {
            long total = 0;
            for (GarbageCollectorMXBean collector : collectors) total += Math.max(0, collector.getCollectionCount());
            return total;
        }

        private long gcMillis() {
            long total = 0;
            for (GarbageCollectorMXBean collector : collectors) total += Math.max(0, collector.getCollectionTime());
            return total;
        }
    }
}
