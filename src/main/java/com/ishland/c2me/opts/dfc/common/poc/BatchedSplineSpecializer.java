package com.ishland.c2me.opts.dfc.common.poc;

import com.ishland.c2me.opts.dfc.common.poc.BatchedSpline.Node;

import java.io.IOException;
import java.io.InputStream;
import java.io.UncheckedIOException;
import java.lang.foreign.Arena;
import java.lang.foreign.FunctionDescriptor;
import java.lang.foreign.Linker;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.SymbolLookup;
import java.lang.foreign.ValueLayout;
import java.lang.invoke.MethodHandle;
import java.net.http.HttpClient;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Locale;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;

import static com.ishland.c2me.opts.dfc.common.poc.BatchedSpline.LANES;
import static com.ishland.c2me.opts.dfc.common.poc.BatchedSpline.knotTableStride;

/** Compiles and caches Linux x86-64-v3 kernels outside the fill path. */
final class BatchedSplineSpecializer {

    private static final String HEADER = "batched_spline_kernel.h";
    private static final String GRAPH_HEADER = "batched_spline_graph.h";
    private static final String TARGET = "x86-64-v3";
    // The generated source includes the full graph and scratch schedule. The target is fixed.
    private static final Map<String, Kernel> KERNELS = new ConcurrentHashMap<>();

    record Kernel(MemorySegment entryPoint, MethodHandle fill) {}

    private BatchedSplineSpecializer() {
    }

    static Kernel compile(Node[] executionOrder, int slotCount, int batchCount, boolean staticData, Linker linker) {
        final String source = staticData ? generateStaticDataSource(executionOrder, slotCount, batchCount)
                : generateSwitchSource(executionOrder, slotCount, batchCount);
        return KERNELS.computeIfAbsent(source, code -> compileKernel(code, staticData, linker));
    }

    private static String generateStaticDataSource(Node[] executionOrder, int slotCount, int batchCount) {
        final StringBuilder source = new StringBuilder("#include \"" + GRAPH_HEADER + "\"\n\n");
        source.append("_Alignas(32) static const float tables[] = {\n");
        final StringBuilder nodes = new StringBuilder("static const struct spline_node nodes[] = {\n");
        int tableOffset = 0;
        int bucketCount = 0;
        long prepareMask = 0L;
        for (Node node : executionOrder) {
            final int knots = node.locations().length;
            final int stride = knotTableStride(knots);
            appendValues(source, node.locations(), stride);
            appendValues(source, node.derivatives(), stride);
            appendValues(source, node.endpointValues(), stride);

            if (node.hasChildren()) prepareMask |= 1L << node.id();
            final int bucketRow = node.hasChildren() && knots > 1 ? bucketCount++ : 0;
            nodes.append(cFormat("""
                        { .coordinate = %d, .knot_count = %d, .result_slot = %d,
                          .table_offset = %d, .has_children = %d, .bucket_row = %d },
                    """, node.coordinate(), knots, node.resultSlot(), tableOffset, node.hasChildren() ? 1 : 0, bucketRow));
            tableOffset += 3 * stride;
        }
        source.append("};\n\n").append(nodes).append("};\n\n");
        source.append(cFormat("""
                __attribute__((visibility("default")))
                void c2me_batched_spline_specialized(const float *coordinates, uint32_t group_count,
                                                     uint64_t coordinate_stride, float *output) {
                    fill_spline_graph(nodes, tables, %d, %d, %d, %d, %s, coordinates, group_count,
                                      coordinate_stride, output);
                }
                """, executionOrder.length, bucketCount, slotCount, batchCount, cBits(prepareMask)));
        return source.toString();
    }

    private static String generateSwitchSource(Node[] executionOrder, int slotCount, int batchCount) {
        final StringBuilder source = new StringBuilder("#include \"" + HEADER + "\"\n\n");
        final int bucketStride = batchCount * LANES;
        int bucketCount = 0;
        long prepareMask = 0L;
        for (Node node : executionOrder) {
            appendTable(source, "locations_" + node.id(), node.locations());
            appendTable(source, "derivatives_" + node.id(), node.derivatives());
            appendTable(source, "endpoints_" + node.id(), node.endpointValues());
            if (node.hasChildren()) {
                prepareMask |= 1L << node.id();
                if (node.locations().length > 2) bucketCount++;
            }
        }

        final String mask = cBits(prepareMask);
        final long rootMask = 1L << (executionOrder.length - 1);
        source.append(cFormat("""
                __attribute__((visibility("default")))
                void c2me_batched_spline_specialized(const float *coordinates, uint32_t group_count,
                                                     uint64_t coordinate_stride, float *output) {
                %s
                    _Alignas(32) float results[%d * RESULT_STRIDE];
                    for (size_t base_group = 0; base_group < group_count; base_group += %d) {
                        const size_t remaining = group_count - base_group;
                        const size_t groups = remaining < %d ? remaining : %d;
                        const size_t base = base_group * LANES;
                        uint64_t requested = %s;
                        uint64_t pending = requested & %s;
                        while (pending) {
                            const unsigned id = 63u - (unsigned)__builtin_clzll(pending);
                            switch (id) {
                """, bucketCount == 0 ? "" : cFormat("    uint8_t buckets[%d];", bucketCount * bucketStride),
                slotCount, batchCount, batchCount, batchCount, cBits(rootMask), mask));
        appendPrepareCases(source, executionOrder, bucketStride);
        source.append(cFormat("""
                                default: __builtin_unreachable();
                                }
                                pending = requested & %s & ((UINT64_C(1) << id) - 1);
                            }
                            while (requested) {
                                const unsigned id = (unsigned)__builtin_ctzll(requested);
                                requested &= requested - 1;
                                switch (id) {
                """, mask));
        appendEvaluateCases(source, executionOrder, bucketStride);
        source.append("""
                                default: __builtin_unreachable();
                                }
                            }
                        }
                    }
                """);
        return source.toString();
    }

    private static void appendPrepareCases(StringBuilder source, Node[] executionOrder, int bucketStride) {
        int bucketRow = 0;
        for (Node node : executionOrder) {
            if (!node.hasChildren()) continue;
            final int id = node.id();
            final int knots = node.locations().length;
            final String request;
            if (knots == 1) {
                final int child = Float.floatToRawIntBits(node.endpointValues()[0]) & (Long.SIZE - 1);
                request = cBits(1L << child);
            } else if (knots == 2) {
                request = cFormat("prepare_two_knots(locations_%d, endpoints_%d, %s, groups)", id, id, inputAt(node));
            } else {
                request = cFormat("prepare_knots(%d, locations_%d, endpoints_%d, %s, buckets + %d, groups, %d, %d)",
                        knots, id, id, inputAt(node), bucketRow++ * bucketStride, tableVectors(knots), searchSteps(knots));
            }
            source.append(cFormat("                case %d: requested |= %s; break;\n", id, request));
        }
    }

    private static void appendEvaluateCases(StringBuilder source, Node[] executionOrder, int bucketStride) {
        int bucketRow = 0;
        for (Node node : executionOrder) {
            final int id = node.id();
            final int knots = node.locations().length;
            final String output = id == executionOrder.length - 1 ? "output + base"
                    : cFormat("results + %d * RESULT_STRIDE", node.resultSlot());
            final String evaluate;
            if (knots == 1) {
                evaluate = cFormat("evaluate_one_knot(%s, locations_%d[0], derivatives_%d[0], endpoints_%d[0], %s, results, %s, groups)",
                        node.hasChildren(), id, id, id, inputAt(node), output);
            } else if (knots == 2 && node.hasChildren()) {
                evaluate = cFormat("evaluate_two_knots(locations_%d, derivatives_%d, endpoints_%d, %s, results, %s, groups)",
                        id, id, id, inputAt(node), output);
            } else {
                final boolean hasChildren = node.hasChildren();
                final boolean gatherPairs = knots > 2 * LANES;
                final String row = hasChildren ? cFormat("buckets + %d", bucketRow++ * bucketStride) : "NULL";
                evaluate = cFormat("evaluate_knots(%d, locations_%d, derivatives_%d, endpoints_%d, %s, %s, results, %s, groups, %s, %s, %d, %d)",
                        knots, id, id, id, inputAt(node), row, output,
                        hasChildren, gatherPairs, tableVectors(knots), hasChildren ? 0 : searchSteps(knots));
            }
            source.append(cFormat("                case %d: %s; break;\n", id, evaluate));
        }
    }

    private static void appendTable(StringBuilder source, String name, float[] values) {
        source.append(cFormat("_Alignas(32) static const float %s[%d] = {\n", name, knotTableStride(values.length)));
        appendValues(source, values, values.length);
        source.append("};\n");
    }

    private static void appendValues(StringBuilder source, float[] values, int count) {
        for (int i = 0; i < count; i++) {
            if (i % LANES == 0) source.append("    ");
            source.append(i < values.length ? cFloat(values[i]) : "0.0f").append(',');
            source.append(i % LANES == LANES - 1 || i == count - 1 ? '\n' : ' ');
        }
    }

    private static String inputAt(Node node) {
        return cFormat("coordinates + %d * coordinate_stride + base", node.coordinate());
    }

    private static int tableVectors(int knots) {
        if (knots <= LANES) return 1;
        if (knots <= 2 * LANES) return 2;
        return 0;
    }

    private static int searchSteps(int knots) {
        return Integer.SIZE - Integer.numberOfLeadingZeros(knots - 1);
    }

    private static String cBits(long value) {
        return "UINT64_C(0x" + Long.toHexString(value) + ")";
    }

    private static String cFloat(float value) {
        if (Float.isNaN(value)) {
            // Clang supplies the quiet bit and takes the remaining bits from this payload.
            final int payload = Float.floatToRawIntBits(value) & 0x003f_ffff;
            return "__builtin_nanf(\"0x" + Integer.toHexString(payload) + "\")";
        }
        if (value == Float.POSITIVE_INFINITY) return "INFINITY";
        if (value == Float.NEGATIVE_INFINITY) return "-INFINITY";
        return Float.toHexString(value) + "f";
    }

    private static String cFormat(String format, Object... args) {
        return String.format(Locale.ROOT, format, args);
    }

    private static void copyHeader(Path directory, String header) throws IOException {
        try (InputStream resource = BatchedSplineSpecializer.class.getResourceAsStream("/native/linux-x86_64/" + header)) {
            if (resource == null) throw new IOException("Missing native resource " + header);
            Files.copy(resource, directory.resolve(header));
        }
    }

    private static Kernel compileKernel(String source, boolean staticData, Linker linker) {
        try {
            final Path directory = Files.createTempDirectory("c2me-spline-kernel-");
            final Path input = directory.resolve("kernel.c");
            final Path output = directory.resolve("kernel.so");
            final Path log = directory.resolve("clang.log");
            try {
                copyHeader(directory, HEADER);
                if (staticData) copyHeader(directory, GRAPH_HEADER);
                Files.writeString(input, source);
                final Process clang = new ProcessBuilder("clang", "--target=x86_64-linux-gnu", "-march=" + TARGET,
                        "-std=c17", "-O3", "-ffp-contract=off", "-fPIC", "-fvisibility=hidden", "-shared",
                        "-Wl,-z,defs", "-o", output.toString(), input.toString())
                        .redirectErrorStream(true).redirectOutput(ProcessBuilder.Redirect.INHERIT).start();
                final int status;
                try {
                    status = clang.waitFor();
                } catch (InterruptedException cause) {
                    clang.destroyForcibly();
                    Thread.currentThread().interrupt();
                    throw new IllegalStateException("Interrupted while compiling the spline kernel", cause);
                }
                if (status != 0) {
                    throw new IllegalStateException("Clang failed to compile the spline kernel (" + status + ")\n");
                }

                final SymbolLookup library = SymbolLookup.libraryLookup(output, Arena.global());
                final MemorySegment entryPoint = library.findOrThrow("c2me_batched_spline_specialized");
                return new Kernel(entryPoint, linker.downcallHandle(entryPoint,
                        FunctionDescriptor.ofVoid(ValueLayout.ADDRESS, ValueLayout.JAVA_INT, ValueLayout.JAVA_LONG,
                                ValueLayout.ADDRESS)));
            } finally {
//                Files.deleteIfExists(log);
//                Files.deleteIfExists(input);
//                Files.deleteIfExists(directory.resolve(HEADER));
//                Files.deleteIfExists(directory.resolve(GRAPH_HEADER));
//                Files.deleteIfExists(output);
//                Files.deleteIfExists(directory);
            }
        } catch (IOException cause) {
            throw new UncheckedIOException("Could not compile native spline kernel with clang", cause);
        }
    }
}
