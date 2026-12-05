package com.ishland.c2me.opts.dfc.common.poc;

import com.ishland.c2me.opts.dfc.common.poc.BatchedSpline.Node;
import org.junit.jupiter.api.Test;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.SplittableRandom;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.fail;

/** Random spline graphs through the generated kernel, against {@link SplineModel}, bit for bit. */
class AsmSplineKernelTest {

    private static final int[] KNOTS = {1, 2, 3, 4, 5, 7, 8, 9, 12, 16, 17, 23, 31, 32, 33, 40, 64, 65, 100};

    @Test
    void leaves() {
        for (int knots : KNOTS) {
            for (int seed = 0; seed < 4; seed++) {
                check(portableasm.Platform.host(), new SplittableRandom(seed * 31L + knots), 1, knots, 1 + seed * 37, 8);
            }
        }
    }

    @Test
    void graphs() {
        graphs(portableasm.Platform.host());
    }

    /** On an x86-64 host, the code for AVX2 without AVX-512 too: its masks are vectors, gathers included. */
    @Test
    void graphsAvx2() {
        final portableasm.Platform host = portableasm.Platform.host();
        if (!host.has(portableasm.x86.X86.AVX2)) return;
        graphs(portableasm.Platform.of(portableasm.Isa.X86_64, portableasm.Os.LINUX,
                portableasm.x86.X86.AVX, portableasm.x86.X86.AVX2, portableasm.x86.X86.FMA));
    }

    private static void graphs(portableasm.Platform platform) {
        for (int seed = 0; seed < 300; seed++) {
            final SplittableRandom random = new SplittableRandom(seed);
            final int nodes = 1 + random.nextInt(12);
            final int count = 1 + random.nextInt(300);
            final int batch = 1 + random.nextInt(8);
            check(platform, random, nodes, -1, count, batch);
        }
    }

    /** Generates (without running) for the targets the kernel is meant for. */
    @Test
    void generatesForTargets() {
        final List<portableasm.Platform> targets = new ArrayList<>(portableasm.Platform.all().stream()
                .filter(p -> p.os() == portableasm.Os.LINUX)
                .filter(p -> switch (p.toString()) {
                    case "AARCH64/LINUX[neon, sve=128, sve2]", "RISCV64/LINUX[v=256]", "RISCV64/LINUX[v=128]" -> true;
                    default -> false;
                }).toList());
        // x86-64 with AVX2 and nothing of AVX-512.
        targets.add(portableasm.Platform.of(portableasm.Isa.X86_64, portableasm.Os.LINUX,
                portableasm.x86.X86.AVX, portableasm.x86.X86.AVX2, portableasm.x86.X86.FMA));
        final List<String> failures = new ArrayList<>();
        for (portableasm.Platform platform : targets) {
            for (int seed = 0; seed < 100; seed++) {
                final SplittableRandom random = new SplittableRandom(seed);
                final Node[] nodes = randomNodes(random, 1 + random.nextInt(12), -1);
                try {
                    AsmSplineKernel.generate(platform, nodes, nodes.length, 8, false);
                } catch (RuntimeException e) {
                    failures.add(platform + ": " + e);
                    break;
                }
            }
        }
        System.out.println("generated for " + targets);
        if (!failures.isEmpty()) fail(String.join("\n", failures));
        assertEquals(4, targets.size(), targets.toString());
    }

    private static Node[] randomNodes(SplittableRandom random, int nodeCount, int fixedKnots) {
        final int coordinateCount = 1 + random.nextInt(3);
        final Node[] nodes = new Node[nodeCount];
        for (int id = 0; id < nodeCount; id++) {
            final int knots = fixedKnots > 0 ? fixedKnots : KNOTS[random.nextInt(KNOTS.length)];
            final float[] locations = new float[knots];
            float x = (float) (random.nextDouble() * 2 - 1.5);
            for (int k = 0; k < knots; k++) {
                locations[k] = x;
                x += (float) (0.01 + random.nextDouble() * 0.2);
            }
            final float[] derivatives = new float[knots];
            final float[] endpoints = new float[knots];
            boolean hasChildren = false;
            for (int k = 0; k < knots; k++) {
                derivatives[k] = random.nextInt(4) == 0 ? 0.0f : (float) (random.nextDouble() * 4 - 2);
                if (id > 0 && random.nextInt(3) == 0) {
                    final int child = random.nextInt(id);
                    endpoints[k] = Float.intBitsToFloat(0x7fc00000 | (child << 16) | child);
                    hasChildren = true;
                } else {
                    endpoints[k] = (float) (random.nextDouble() * 2 - 1);
                }
            }
            nodes[id] = new Node(id, id, random.nextInt(coordinateCount), locations, derivatives, endpoints, hasChildren);
        }
        return nodes;
    }

    private static void check(portableasm.Platform platform, SplittableRandom random, int nodeCount, int fixedKnots, int count, int batchCount) {
        final Node[] nodes = randomNodes(random, nodeCount, fixedKnots);
        int coordinateCount = 0;
        for (Node node : nodes) coordinateCount = Math.max(coordinateCount, node.coordinate() + 1);
        final int padded = BatchedSpline.paddedCoordinateLength(count);
        final float[][] coordinates = new float[coordinateCount][padded];
        for (float[] values : coordinates) {
            Arrays.fill(values, Float.NaN);
            for (int i = 0; i < count; i++) values[i] = (float) (random.nextDouble() * 6 - 3);
        }

        final AsmSplineKernel.Kernel kernel = AsmSplineKernel.generate(platform, nodes, nodeCount, batchCount, true);
        try (Arena arena = Arena.ofConfined()) {
            // One cache-line aligned segment per coordinate, as the benchmark makes them.
            final MemorySegment in = arena.allocate(ValueLayout.ADDRESS, coordinateCount);
            for (int c = 0; c < coordinateCount; c++) {
                final MemorySegment segment = arena.allocate(BatchedSpline.coordinateBytes(count), 64);
                MemorySegment.copy(coordinates[c], 0, segment, ValueLayout.JAVA_FLOAT, 0, padded);
                in.setAtIndex(ValueLayout.ADDRESS, c, segment);
            }
            final MemorySegment out = arena.allocate((long) padded * Float.BYTES, 64);
            final MemorySegment scratch = arena.allocate(kernel.scratchBytes(), 64);
            kernel.fill().fill(in, padded / 8, out, kernel.tables(), scratch);
            final List<String> errors = new ArrayList<>();
            for (int i = 0; i < count; i++) {
                final float expected = SplineModel.evaluate(nodes, nodes[nodeCount - 1], coordinates, i);
                final float actual = out.getAtIndex(ValueLayout.JAVA_FLOAT, i);
                if (Float.floatToIntBits(expected) != Float.floatToIntBits(actual)) {
                    errors.add("sample " + i + " (x=" + coordinates[nodes[nodeCount - 1].coordinate()][i] + "): expected "
                            + expected + ", got " + actual);
                }
            }
            if (!errors.isEmpty()) {
                fail(errors.size() + " of " + count + " samples differ, nodes " + nodeCount + " knots "
                        + Arrays.stream(nodes).map(n -> n.locations().length + (n.hasChildren() ? "c" : "")).toList()
                        + " batch " + batchCount + ": " + errors.subList(0, Math.min(5, errors.size())));
            }
        }
        assertEquals(0, 0);
    }
}
