package com.ishland.c2me.opts.dfc.common.poc;

import com.ishland.c2me.opts.dfc.common.poc.BatchedSpline.Node;
import portableasm.Abi;
import portableasm.Assembler;
import portableasm.DataType;
import portableasm.Imm;
import portableasm.Label;
import portableasm.Mem;
import portableasm.NativeCode;
import portableasm.Op;
import portableasm.Operand;
import portableasm.Ops;
import portableasm.Platform;
import portableasm.Register;
import portableasm.RegisterClass;

import java.lang.foreign.Arena;
import java.lang.foreign.FunctionDescriptor;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.lang.invoke.MethodHandle;
import java.lang.invoke.MethodHandles;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Deque;
import java.util.List;

import static portableasm.DataType.F32_V;
import static portableasm.DataType.I32_V;
import static portableasm.DataType.I64_S;

/**
 * Generates the batched spline evaluator for one scheduled graph with portable-asm, for the
 * host it runs on: x86-64 with AVX2 or AVX-512, AArch64 with SVE, or RISC-V with the vector
 * extension.
 *
 * <p>The code computes what {@code fill_spline_graph} in {@code batched_spline_graph.h}
 * does, with every node's knot count, table layout and children fixed when it is
 * generated, and the same floating-point operations in the same order (no fused
 * multiply-add), so its results are the C kernel's bit for bit. Differences from the C
 * kernel that do not change results: buckets are kept as 32-bit integers with -1 for
 * "below the first knot", children are requested through a bit per knot rather than per
 * child, and a table of more than two vectors is read by a gather for every lookup.
 *
 * <p>The samples are taken in batches of {@value #BATCH}, node by node as the C kernel does, and
 * within a batch in steps of {@link Shape#width} bits times {@link Shape#unroll}: that many vectors
 * are in flight at once, each of their operations emitted side by side, so the chains of
 * dependent instructions (the bisection, the division) of different vectors overlap.
 *
 * <p>The generated function is
 * {@code void fill(const float **coordinates, long count, float *output, const void *tables, void *scratch)},
 * with one pointer per coordinate: each its own segment, read where it is. Coordinates and
 * output must have room for {@code count} rounded up to {@value #BATCH}. The tables are made by
 * {@link #tables}; the scratch area must hold {@link Kernel#scratchBytes} bytes.
 */
final class AsmSplineKernel {

    /** Samples in a batch: the stride of a result slot and of a bucket row. */
    static final int BATCH = 64;

    // Shared constants at the start of the tables, one 32-bit word each.
    private static final int C_ONE = 0, C_MINUS_ONE = 1, C_ONE_F = 2, C_SIGN = 3, C_ZERO = 4,
            C_SLOT_BITS = 5, C_31 = 6, C_STEP = 7, C_LANES = 8, C_ONES = 9, C_TWO = 10;
    /** {@code u * lanes} for each vector {@code u} of a step. */
    private static final int C_LANE_OFFSET = 12;
    private static final int C_IOTA = 16;
    private static final int CONSTANT_WORDS = 32;
    // Per node, before its three tables: the last knot as an int, and the first location
    // (minus infinity for a node of 256 knots, as first_location() has it).
    private static final int K_LAST = 0, K_FIRST = 1;
    // Two-knot nodes, computed here with the C kernel's float operations so results stay
    // bit-exact: the knots, the width x1 - x0, d0 * width and -d1 * width, and where both
    // endpoints are constants delta = y1 - y0, a = d0 * width - delta and b - a.
    private static final int K_X0 = 2, K_X1 = 3, K_WIDTH = 4, K_DW0 = 5, K_NDW1 = 6, K_DELTA = 7, K_A = 8,
            K_B_MINUS_A = 9, K_D0 = 10, K_D1 = 11, K_Y0 = 12, K_Y1 = 13;
    // Nodes of more than two knots reading few children: each child's endpoint bits, from word 2.
    private static final int K_CHILDREN = 2;
    /** Up to this many distinct children, a node reads them by plain loads rather than gathers. */
    static final int MAX_LOADED_CHILDREN = Integer.getInteger("c2me.dfc.asm.loadedChildren", 4);
    private static final int NODE_HEADER_WORDS = 16;
    /**
     * A knot record: loc[k], loc[k + 1], d[k], d[k + 1], y[k], y[k + 1], and two words of
     * padding, so one load of six fields per lane takes every value a sample needs after the
     * search, at a byte offset of k << 5.
     */
    private static final int RECORD_WORDS = 8;
    /** Every table is padded to whole vectors of the widest width, 16 floats. */
    private static final int TABLE_ALIGN = 16;

    static final FunctionDescriptor DESCRIPTOR = FunctionDescriptor.ofVoid(ValueLayout.ADDRESS, ValueLayout.JAVA_LONG,
            ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS);

    /**
     * How the samples are walked: vectors of {@code width} bits, {@code unroll} of them at once.
     * Their product, in floats, divides {@value #BATCH}.
     */
    record Shape(int width, int unroll) {
        Shape {
            if (width != 128 && width != 256 && width != 512) throw new IllegalArgumentException("width " + width);
            if (unroll != 1 && unroll != 2 && unroll != 4) throw new IllegalArgumentException("unroll " + unroll);
        }

        int lanes() {
            return width / 32;
        }

        int step() {
            return lanes() * unroll;
        }

        /**
         * The shape for this platform: {@code -Dc2me.dfc.asm.width} (128, 256 or 512) or else the
         * widest vectors up to 512 bits, and {@code -Dc2me.dfc.asm.unroll} (1, 2 or 4) or else 2:
         * two vectors in flight were fastest on the Zen 5 at 512 bits, the Pixel's SVE and the
         * K3's RVV (2026-12-05), and a platform with too few registers for two falls back to one.
         */
        static Shape configured(Platform platform) {
            final String w = System.getProperty("c2me.dfc.asm.width");
            int width;
            if (w != null) {
                width = Integer.parseInt(w);
            } else {
                width = 0;
                for (int candidate : platform.widths(RegisterClass.VECTOR)) {
                    if (candidate >= 128 && candidate <= 512 && candidate > width) width = candidate;
                }
                if (width == 0) throw new UnsupportedOperationException(platform + " has no vector registers of 128 to 512 bits");
            }
            return new Shape(width, Integer.getInteger("c2me.dfc.asm.unroll", 2));
        }
    }

    /** How a generated kernel is called; made by {@link NativeCode#bind}, so its handle is a constant. */
    interface Fill {
        void fill(MemorySegment coordinates, long count, MemorySegment output, MemorySegment tables,
                  MemorySegment scratch);
    }

    /** The template {@link NativeCode#bind} copies for each kernel. */
    static final class FillCall implements Fill {
        private static final MethodHandle KERNEL = NativeCode.constant(MethodHandles.lookup());

        @Override
        public void fill(MemorySegment coordinates, long count, MemorySegment output, MemorySegment tables,
                         MemorySegment scratch) {
            try {
                KERNEL.invokeExact(coordinates, count, output, tables, scratch);
            } catch (Throwable cause) {
                throw new AssertionError("Generated spline fill failed", cause);
            }
        }
    }

    /** A generated kernel with its tables. */
    /**
     * A generated kernel with its tables. {@code work[node]} counts the node's vector
     * instructions as emitted ({@link Work}): what one batch costs it, apart from its steps,
     * and what each step costs, to prepare and to evaluate.
     */
    record Kernel(Fill fill, MemorySegment tables, long scratchBytes, Shape shape, byte[] code, String listing,
                  int[][] work) {}

    /** Indexes into {@link Kernel#work}: arithmetic (no memory operand) and memory vector instructions. */
    static final class Work {
        static final int PREPARE_ONCE_ALU = 0, PREPARE_ONCE_MEM = 1, PREPARE_STEP_ALU = 2, PREPARE_STEP_MEM = 3,
                EVALUATE_ONCE_ALU = 4, EVALUATE_ONCE_MEM = 5, EVALUATE_STEP_ALU = 6, EVALUATE_STEP_MEM = 7;

        private Work() {
        }
    }

    /** Values of a step: one register per vector in flight, or one shared by all (a constant, a table). */
    private static final class V {
        final Register[] r;

        V(Register... r) {
            this.r = r;
        }

        Register at(int u) {
            return r[r.length == 1 ? 0 : u];
        }
    }

    private final Platform platform;
    private final Node[] nodes;
    private final int slotCount;
    private final Shape shape;
    private final Assembler asm;
    private final int width;
    private final int lanes;
    private final int unroll;
    private final int step;
    private final boolean vectorMasks;
    private final DataType permuteType;
    private final int[] nodeOffsets;
    /** Per node, where its knot records start (see {@link #RECORD_WORDS}), or -1 where it has none. */
    private final int[] recordWords;
    /** Whether one load per lane brings a knot record's six fields ({@code gatherFields}, RISC-V). */
    private final boolean records;
    private final int[] bucketRows;
    private final int bucketRowCount;
    private final int tableWords;

    // Integer registers.
    private Register coordinates, sampleCount, output, tables, scratch;
    private Register done, requested, steps, count, in, out, aux, t0, t1;
    private Register clobber;        // for constants that do not encode, where registers allow
    // Vector registers.
    private final Deque<Register> freeVectors = new ArrayDeque<>();
    private Register maskReg;        // the governing mask on platforms whose masks are not vectors
    private Register ones, zeros;    // resident on platforms whose masks are not vectors
    private List<Register> savedGprs = List.of();
    private List<Register> savedVectors = List.of();
    // Vector instructions emitted so far, and in the last step loop's body.
    private final int[][] work;
    private int aluCount, memCount, stepAlu, stepMem;

    private AsmSplineKernel(Platform platform, Node[] nodes, int slotCount, Shape shape) {
        this.platform = platform;
        this.nodes = nodes;
        this.slotCount = slotCount;
        this.shape = shape;
        this.asm = Assembler.of(platform);
        this.width = shape.width();
        this.lanes = shape.lanes();
        this.unroll = shape.unroll();
        this.step = shape.step();
        if (!platform.widths(RegisterClass.VECTOR).contains(width)) {
            throw new UnsupportedOperationException(platform + " has no vector registers of " + width + " bits");
        }

        allocateRegisters();
        // Where the lane width is machine state (RISC-V), everything below works on 32-bit lanes.
        asm.lanes(F32_V, t0);
        chooseMask();
        final Register[] probe = freeVectors.toArray(Register[]::new);
        final Register v0 = probe[0], v1 = probe[1], v2 = probe[2];
        this.vectorMasks = asm.can(Ops.cmpGt(F32_V), v0, v1, v2) && asm.can(Ops.select(F32_V), v0, v1, v2, v0);
        if (!vectorMasks) {
            if (maskReg == null) throw new UnsupportedOperationException(platform + " has no mask to select with");
            ones = takeVector();
            zeros = takeVector();
        }
        if (asm.can(Ops.permute(F32_V), v0, v1, v2)) permuteType = F32_V;
        else if (asm.can(Ops.permute(I32_V), v0, v1, v2)) permuteType = I32_V;
        else throw new UnsupportedOperationException(platform + " cannot permute 32-bit lanes at " + width + " bits");

        this.records = canGatherRecords();
        // Tables: the constants, then for each node a header and three tables, and for a node
        // read by gathers, its knot records where the platform loads them whole.
        nodeOffsets = new int[nodes.length];
        recordWords = new int[nodes.length];
        bucketRows = new int[nodes.length];
        int words = CONSTANT_WORDS;
        int rows = 0;
        for (Node node : nodes) {
            nodeOffsets[node.id()] = words;
            words += NODE_HEADER_WORDS + 3 * tableStride(node.locations().length);
            recordWords[node.id()] = -1;
            if (records && node.locations().length > 2 * lanes) {
                recordWords[node.id()] = words;
                words += RECORD_WORDS * node.locations().length;
            }
            // Two-knot nodes compare against their knots directly and keep no bucket.
            bucketRows[node.id()] = node.hasChildren() && node.locations().length > 2 ? rows++ : -1;
        }
        this.tableWords = words;
        this.bucketRowCount = rows;
        this.work = new int[nodes.length][8];
    }

    /**
     * The platform to generate for: the host, or with {@code -Dc2me.dfc.asm.platform=avx2} on an
     * x86-64 host, the host without AVX-512 (to compare the two).
     */
    static Platform target() {
        final Platform host = Platform.host();
        if ("avx2".equalsIgnoreCase(System.getProperty("c2me.dfc.asm.platform"))) {
            return Platform.of(portableasm.Isa.X86_64, host.os(), portableasm.x86.X86.AVX, portableasm.x86.X86.AVX2,
                    portableasm.x86.X86.FMA, portableasm.x86.X86.BMI2);
        }
        return host;
    }

    static Kernel generate(Node[] executionOrder, int slotCount) {
        final Platform platform = target();
        final Kernel kernel = generate(platform, executionOrder, slotCount, Shape.configured(platform), true);
        dump(kernel, "host", executionOrder.length);
        if (System.getProperty("c2me.dfc.asm.dump") != null && Platform.host().has(portableasm.x86.X86.AVX2)) {
            // The x86-64-v3 code clang is given, for comparing listings.
            final Platform avx2 = Platform.of(portableasm.Isa.X86_64, portableasm.Os.LINUX, portableasm.x86.X86.AVX,
                    portableasm.x86.X86.AVX2, portableasm.x86.X86.FMA, portableasm.x86.X86.BMI2);
            dump(generate(avx2, executionOrder, slotCount, new Shape(256, kernel.shape().unroll()), false), "avx2",
                    executionOrder.length);
        }
        return kernel;
    }

    /** With {@code -Dc2me.dfc.asm.dump=DIR}, writes the code and listing as DIR/spline-NODES-WHICH.{bin,lst}. */
    private static void dump(Kernel kernel, String which, int nodes) {
        final String dir = System.getProperty("c2me.dfc.asm.dump");
        if (dir == null) return;
        try {
            final java.nio.file.Path base = java.nio.file.Path.of(dir);
            java.nio.file.Files.createDirectories(base);
            java.nio.file.Files.write(base.resolve("spline-" + nodes + "-" + which + ".bin"), kernel.code());
            java.nio.file.Files.writeString(base.resolve("spline-" + nodes + "-" + which + ".lst"), kernel.listing());
        } catch (java.io.IOException e) {
            throw new java.io.UncheckedIOException(e);
        }
    }

    /**
     * Generates for {@code shape}, or with half its unroll where that many vectors in flight do
     * not fit the registers.
     */
    static Kernel generate(Platform platform, Node[] executionOrder, int slotCount, Shape shape, boolean link) {
        AsmSplineKernel generator;
        while (true) {
            try {
                generator = new AsmSplineKernel(platform, executionOrder, slotCount, shape);
                generator.emitFunction();
                break;
            } catch (OutOfRegisters e) {
                if (shape.unroll() == 1) throw e;
                shape = new Shape(shape.width(), shape.unroll() / 2);
            }
        }
        final byte[] code = generator.asm.toByteArray();
        final MemorySegment tables = generator.tables(Arena.ofAuto());
        Fill fill = null;
        if (link) {
            final MethodHandle handle = NativeCode.link(Arena.ofAuto(), code, "c2me_spline_" + executionOrder.length,
                    DESCRIPTOR);
            fill = NativeCode.bind(MethodHandles.lookup(), FillCall.class, handle);
        }
        return new Kernel(fill, tables, generator.scratchBytes(), shape, code, generator.asm.listing(), generator.work);
    }

    /** Too many vectors in flight for the registers. */
    static final class OutOfRegisters extends UnsupportedOperationException {
        OutOfRegisters(String message) {
            super(message);
        }
    }

    /**
     * The vector instructions a fill of {@code count} samples executes, {@code {arithmetic,
     * memory}}: the kernel's requests replayed in Java on the same inputs (in construction
     * order), so each node is counted for the batches it runs in.
     */
    static long[] executedWork(Kernel kernel, Node[] nodes, float[][] coordinates, int count) {
        final int step = kernel.shape().step();
        long alu = 0, mem = 0;
        for (int done = 0; done < count; done += BATCH) {
            final int samples = Math.min(BATCH, count - done);
            final long steps = (samples + step - 1) / step;
            long requested = 1L << (nodes.length - 1);
            for (int id = nodes.length - 1; id >= 0; id--) {
                final Node node = nodes[id];
                if (!node.hasChildren() || (requested >>> id & 1) == 0) continue;
                requested |= children(node, coordinates[node.coordinate()], done, samples);
                final int n = node.locations().length;
                if (n >= 2) {
                    final int[] w = kernel.work()[id];
                    alu += w[Work.PREPARE_ONCE_ALU] + steps * w[Work.PREPARE_STEP_ALU];
                    mem += w[Work.PREPARE_ONCE_MEM] + steps * w[Work.PREPARE_STEP_MEM];
                }
            }
            for (int id = 0; id < nodes.length; id++) {
                if ((requested >>> id & 1) == 0) continue;
                final int[] w = kernel.work()[id];
                alu += w[Work.EVALUATE_ONCE_ALU] + steps * w[Work.EVALUATE_STEP_ALU];
                mem += w[Work.EVALUATE_ONCE_MEM] + steps * w[Work.EVALUATE_STEP_MEM];
            }
        }
        return new long[] {alu, mem};
    }

    /**
     * What requesting children per vector rather than per batch would save: the evaluation
     * work (vector arithmetic instructions of each node's step, as this kernel's) of a fill
     * when a node runs for a batch if any of its 64 samples needs it, against when it runs
     * for a vector of {@code lanes} samples only if one of those needs it. {@code {batch, vector}}.
     */
    static long[] pruningWork(Kernel kernel, Node[] nodes, float[][] coordinates, int count, int lanes) {
        double batchWork = 0, vectorWork = 0;
        for (int done = 0; done < count; done += BATCH) {
            final int samples = Math.min(BATCH, count - done);
            final long vectors = (samples + lanes - 1) / lanes;
            final long batchRequested = requests(nodes, coordinates, done, samples);
            for (int id = 0; id < nodes.length; id++) {
                if ((batchRequested >>> id & 1) != 0) batchWork += vectors * stepCost(kernel, id, lanes);
            }
            for (int v = 0; v < vectors; v++) {
                final int from = done + v * lanes;
                final long vectorRequested = requests(nodes, coordinates, from, Math.min(lanes, done + samples - from));
                for (int id = 0; id < nodes.length; id++) {
                    if ((vectorRequested >>> id & 1) != 0) vectorWork += stepCost(kernel, id, lanes);
                }
            }
        }
        return new long[] {Math.round(batchWork), Math.round(vectorWork)};
    }

    /** A node's evaluation work for one vector of {@code lanes}: its step's work scaled to that many lanes. */
    private static double stepCost(Kernel kernel, int id, int lanes) {
        return (double) kernel.work()[id][Work.EVALUATE_STEP_ALU] * lanes / kernel.shape().step();
    }

    /** The nodes a group of samples needs, as the kernel's requests work out, as bits. */
    private static long requests(Node[] nodes, float[][] coordinates, int from, int samples) {
        long requested = 1L << (nodes.length - 1);
        for (int id = nodes.length - 1; id >= 0; id--) {
            final Node node = nodes[id];
            if (!node.hasChildren() || (requested >>> id & 1) == 0) continue;
            requested |= children(node, coordinates[node.coordinate()], from, samples);
        }
        return requested;
    }

    /** The children a batch of a node's samples reads, as bits, as the kernel requests them. */
    private static long children(Node node, float[] x, int from, int samples) {
        final float[] locations = node.locations();
        final float[] endpoints = node.endpointValues();
        final int n = locations.length;
        long bits = 0;
        if (n == 1) return isChild(endpoints[0]) ? 1L << childOf(endpoints[0]) : 0;
        for (int i = from; i < from + samples; i++) {
            final float v = x[i];
            if (Float.isNaN(v)) continue;
            final int left, next;
            if (n == 2) {
                if (v < locations[1] && isChild(endpoints[0])) bits |= 1L << childOf(endpoints[0]);
                if (v >= locations[0] && isChild(endpoints[1])) bits |= 1L << childOf(endpoints[1]);
                continue;
            }
            int l = 0, r = n - 1;
            for (int b = 32 - Integer.numberOfLeadingZeros(n - 1); b > 0; b--) {
                final int middle = (l + r + 1) >>> 1;
                if (v < locations[middle]) r = middle - 1;
                else l = middle;
            }
            final float first = n - 1 == 255 ? Float.NEGATIVE_INFINITY : locations[0];
            final boolean extrapolate = v < first || l == n - 1;
            left = l;
            next = extrapolate ? l : l + 1;
            if (isChild(endpoints[left])) bits |= 1L << childOf(endpoints[left]);
            if (isChild(endpoints[next])) bits |= 1L << childOf(endpoints[next]);
        }
        return bits;
    }

    // ---- layout ----

    private static int tableStride(int knots) {
        return Math.ceilDiv(knots, TABLE_ALIGN) * TABLE_ALIGN;
    }

    private long resultsBytes() {
        return (long) Math.max(1, slotCount) * BATCH * Float.BYTES;
    }

    private static long bucketStrideBytes() {
        return (long) BATCH * Integer.BYTES;
    }

    private long bucketsOffset() {
        return resultsBytes();
    }

    private long reduceOffset() {
        return bucketsOffset() + bucketRowCount * bucketStrideBytes();
    }

    private long scratchBytes() {
        return reduceOffset() + 16L * Integer.BYTES;
    }

    private MemorySegment tables(Arena arena) {
        final MemorySegment t = arena.allocate((long) tableWords * Float.BYTES, 64);
        t.setAtIndex(ValueLayout.JAVA_INT, C_ONE, 1);
        t.setAtIndex(ValueLayout.JAVA_INT, C_MINUS_ONE, -1);
        t.setAtIndex(ValueLayout.JAVA_FLOAT, C_ONE_F, 1.0f);
        t.setAtIndex(ValueLayout.JAVA_INT, C_SIGN, 0x8000_0000);
        t.setAtIndex(ValueLayout.JAVA_INT, C_ZERO, 0);
        t.setAtIndex(ValueLayout.JAVA_INT, C_SLOT_BITS, (BATCH - 1) << 6);
        t.setAtIndex(ValueLayout.JAVA_INT, C_31, 31);
        t.setAtIndex(ValueLayout.JAVA_INT, C_STEP, step);
        t.setAtIndex(ValueLayout.JAVA_INT, C_LANES, lanes);
        t.setAtIndex(ValueLayout.JAVA_INT, C_ONES, -1);
        t.setAtIndex(ValueLayout.JAVA_INT, C_TWO, 2);
        for (int u = 0; u < 4; u++) t.setAtIndex(ValueLayout.JAVA_INT, C_LANE_OFFSET + u, u * lanes);
        for (int i = 0; i < 16; i++) t.setAtIndex(ValueLayout.JAVA_INT, C_IOTA + i, i);
        for (Node node : nodes) {
            final int base = nodeOffsets[node.id()];
            final int n = node.locations().length;
            final int stride = tableStride(n);
            t.setAtIndex(ValueLayout.JAVA_INT, base + K_LAST, n - 1);
            t.setAtIndex(ValueLayout.JAVA_FLOAT, base + K_FIRST,
                    n - 1 == 255 ? Float.NEGATIVE_INFINITY : node.locations()[0]);
            if (n == 2) {
                final float x0 = node.locations()[0], x1 = node.locations()[1];
                final float d0 = node.derivatives()[0], d1 = node.derivatives()[1];
                final float y0 = node.endpointValues()[0], y1 = node.endpointValues()[1];
                final float width = x1 - x0;
                final float dw0 = d0 * width, ndw1 = -d1 * width;
                t.setAtIndex(ValueLayout.JAVA_FLOAT, base + K_X0, x0);
                t.setAtIndex(ValueLayout.JAVA_FLOAT, base + K_X1, x1);
                t.setAtIndex(ValueLayout.JAVA_FLOAT, base + K_WIDTH, width);
                t.setAtIndex(ValueLayout.JAVA_FLOAT, base + K_DW0, dw0);
                t.setAtIndex(ValueLayout.JAVA_FLOAT, base + K_NDW1, ndw1);
                t.setAtIndex(ValueLayout.JAVA_FLOAT, base + K_D0, d0);
                t.setAtIndex(ValueLayout.JAVA_FLOAT, base + K_D1, d1);
                t.setAtIndex(ValueLayout.JAVA_FLOAT, base + K_Y0, y0);
                t.setAtIndex(ValueLayout.JAVA_FLOAT, base + K_Y1, y1);
                if (!Float.isNaN(y0) && !Float.isNaN(y1)) {
                    final float delta = y1 - y0;
                    final float a = dw0 - delta;
                    final float b = ndw1 + delta;
                    t.setAtIndex(ValueLayout.JAVA_FLOAT, base + K_DELTA, delta);
                    t.setAtIndex(ValueLayout.JAVA_FLOAT, base + K_A, a);
                    t.setAtIndex(ValueLayout.JAVA_FLOAT, base + K_B_MINUS_A, b - a);
                }
            }
            if (n > 2) {
                final int[] kids = distinctChildren(node);
                if (kids.length <= MAX_LOADED_CHILDREN) {
                    for (int i = 0; i < kids.length; i++) t.setAtIndex(ValueLayout.JAVA_INT, base + K_CHILDREN + i, kids[i]);
                }
            }
            if (recordWords[node.id()] >= 0) {
                for (int k = 0; k < n; k++) {
                    final long r = recordWords[node.id()] + (long) RECORD_WORDS * k;
                    final boolean last = k == n - 1;    // its right side is never used: it extrapolates
                    t.setAtIndex(ValueLayout.JAVA_FLOAT, r, node.locations()[k]);
                    t.setAtIndex(ValueLayout.JAVA_FLOAT, r + 1, last ? 0 : node.locations()[k + 1]);
                    t.setAtIndex(ValueLayout.JAVA_FLOAT, r + 2, node.derivatives()[k]);
                    t.setAtIndex(ValueLayout.JAVA_FLOAT, r + 3, last ? 0 : node.derivatives()[k + 1]);
                    t.setAtIndex(ValueLayout.JAVA_FLOAT, r + 4, node.endpointValues()[k]);
                    t.setAtIndex(ValueLayout.JAVA_FLOAT, r + 5, last ? 0 : node.endpointValues()[k + 1]);
                }
            }
            final int tablesAt = base + NODE_HEADER_WORDS;
            for (int i = 0; i < n; i++) {
                t.setAtIndex(ValueLayout.JAVA_FLOAT, tablesAt + i, node.locations()[i]);
                t.setAtIndex(ValueLayout.JAVA_FLOAT, tablesAt + stride + i, node.derivatives()[i]);
                t.setAtIndex(ValueLayout.JAVA_FLOAT, tablesAt + 2L * stride + i, node.endpointValues()[i]);
            }
        }
        return t.asReadOnly();
    }

    private int locationsWord(Node node) {
        return nodeOffsets[node.id()] + NODE_HEADER_WORDS;
    }

    private int derivativesWord(Node node) {
        return locationsWord(node) + tableStride(node.locations().length);
    }

    private int endpointsWord(Node node) {
        return locationsWord(node) + 2 * tableStride(node.locations().length);
    }

    // ---- registers ----

    private void allocateRegisters() {
        final Abi abi = platform.abi();
        coordinates = abi.arg(0);
        sampleCount = abi.arg(1);
        output = abi.arg(2);
        tables = abi.arg(3);
        if (!(abi.argument(4) instanceof Register s)) {
            throw new UnsupportedOperationException(platform + " passes the fifth argument on the stack");
        }
        scratch = s;
        final List<Register> args = List.of(coordinates, sampleCount, output, tables, scratch);
        final List<Register> gprs = new ArrayList<>();
        for (Register r : abi.scratch(RegisterClass.GPR, 64)) {
            if (args.stream().noneMatch(r::aliases)) gprs.add(r);
        }
        final List<Register> preserved = new ArrayList<>();
        for (Register r : abi.saved(RegisterClass.GPR, 64)) {
            if (args.stream().noneMatch(r::aliases) && !r.aliases(platform.stackPointer())) preserved.add(r);
        }
        // Nine registers, and a tenth for constants that do not encode where there is one.
        final int needed = 9;
        final List<Register> candidates = new ArrayList<>(gprs);
        candidates.addAll(preserved);
        if (candidates.size() < needed) throw new UnsupportedOperationException(platform + " has too few integer registers");
        final List<Register> chosen = new ArrayList<>(candidates.subList(0, Math.min(needed + 1, candidates.size())));
        final List<Register> toSave = new ArrayList<>();
        for (Register r : chosen) if (preserved.contains(r)) toSave.add(r);
        savedGprs = toSave;
        done = chosen.get(0);
        requested = chosen.get(1);
        steps = chosen.get(2);
        count = chosen.get(3);
        in = chosen.get(4);
        out = chosen.get(5);
        aux = chosen.get(6);
        t0 = chosen.get(7);
        t1 = chosen.get(8);
        if (chosen.size() > needed) clobber = chosen.get(needed);

        // Vector registers: those the caller does not expect preserved first, then the others,
        // which the frame saves and restores (AArch64's v8-v15), so that several vectors can be
        // in flight.
        final List<Register> vectors = new ArrayList<>();
        final List<Register> preservedVectors = new ArrayList<>();
        for (Register r : platform.registers(RegisterClass.VECTOR, width)) {
            if (abi.preservedBits(r) == 0) vectors.add(r);
            else preservedVectors.add(r);
        }
        vectors.addAll(preservedVectors);
        savedVectors = preservedVectors;
        freeVectors.addAll(vectors);
    }

    /** The mask an instruction is governed by, chosen once the lane width is set. */
    private void chooseMask() {
        // A register of its own where masks have one, else (RISC-V) a vector register, taken
        // away from the vectors.
        final List<Integer> maskWidths = platform.widths(RegisterClass.MASK);
        if (maskWidths.isEmpty()) return;
        final List<Register> masks = platform.registers(RegisterClass.MASK, maskWidths.getFirst());
        final Register probe = freeVectors.toArray(Register[]::new)[1];
        Register m = null;
        for (Register candidate : masks) {
            if (asm.can(Ops.maskAll(F32_V), candidate) && asm.can(Ops.select(F32_V), probe, candidate, probe, probe)) {
                m = candidate;
                break;
            }
        }
        if (m == null) {
            for (Register candidate : masks) {
                if (asm.can(Ops.maskAll(F32_V), candidate)) {
                    m = candidate;
                    break;
                }
            }
        }
        maskReg = m;
        if (maskReg != null) {
            final Register mask = maskReg;
            freeVectors.removeIf(r -> r.aliases(mask));
        }
    }

    private Register takeVector() {
        final Register r = freeVectors.pollFirst();
        if (r == null) throw new OutOfRegisters(platform + ": out of vector registers at " + shape);
        return r;
    }

    /** A value for every vector in flight. */
    private V take() {
        final Register[] r = new Register[unroll];
        for (int u = 0; u < unroll; u++) r[u] = takeVector();
        return new V(r);
    }

    /** Registers held for a whole node (the record runs): releasing them does nothing. */
    private final java.util.Set<Register> reserved = new java.util.HashSet<>();

    private void release(V... values) {
        for (V v : values) {
            if (v == null) continue;
            for (Register r : v.r) release(r);
        }
    }

    private void release(Register r) {
        if (!reserved.contains(r)) freeVectors.addFirst(r);
    }

    // ---- small helpers over the assembler ----

    private void emit(Op op, Operand... operands) {
        asm.emit(op, operands);
        boolean vector = false, memory = false;
        for (Operand operand : operands) {
            if (operand instanceof Register r && r.regClass() == RegisterClass.VECTOR) vector = true;
            if (operand instanceof Mem m) {
                memory = true;
                if (m.index() != null && m.index().regClass() == RegisterClass.VECTOR) vector = true;
            }
        }
        if (vector) {
            if (memory) memCount++;
            else aluCount++;
        }
    }

    /** One 32-bit word of the tables in every lane. */
    private void broadcastWord(Register dst, int word) {
        final Mem m = Mem.of(tables, (long) word * Float.BYTES);
        if (asm.can(Ops.broadcastLoad(F32_V), dst, m)) {
            emit(Ops.broadcastLoad(F32_V), dst, m);
        } else {
            addImm(t1, tables, (long) word * Float.BYTES);
            emit(Ops.broadcastLoad(F32_V), dst, Mem.of(t1));
        }
    }

    /** A constant, one register shared by every vector in flight. */
    private V constant(int word) {
        final Register r = takeVector();
        broadcastWord(r, word);
        return new V(r);
    }

    private void loadVector(Register dst, Register base, long disp) {
        final Mem m = Mem.of(base, disp);
        if (disp == 0 || asm.can(Ops.load(F32_V), dst, m)) {
            emit(Ops.load(F32_V), dst, m);
        } else {
            addImm(t1, base, disp);
            emit(Ops.load(F32_V), dst, Mem.of(t1));
        }
    }

    private void storeVector(Register base, long disp, Register src) {
        final Mem m = Mem.of(base, disp);
        if (disp == 0 || asm.can(Ops.store(F32_V), m, src)) {
            emit(Ops.store(F32_V), m, src);
        } else {
            addImm(t1, base, disp);
            emit(Ops.store(F32_V), Mem.of(t1), src);
        }
    }

    /** Each vector in flight from its place in the step: {@code base + disp + u * vector bytes}. */
    private void load(V dst, Register base, long disp) {
        for (int u = 0; u < unroll; u++) loadVector(dst.at(u), base, disp + (long) u * lanes * Float.BYTES);
    }

    private void store(Register base, long disp, V src) {
        for (int u = 0; u < unroll; u++) storeVector(base, disp + (long) u * lanes * Float.BYTES, src.at(u));
    }

    /** {@code dst = src + imm}, with a register for the constant where it does not encode. */
    private void addImm(Register dst, Register src, long imm) {
        if (asm.can(Ops.addImm(I64_S), dst, src, Imm.of(imm)) || clobber == null) {
            asm.addImm(dst, src, imm);
        } else {
            asm.using(clobber).emit(Ops.addImm(I64_S), dst, src, Imm.of(imm));
        }
    }

    private void each(Op op, V d, V a, V b) {
        for (int u = 0; u < unroll; u++) emit(op, d.at(u), a.at(u), b.at(u));
    }

    private void fadd(V d, V a, V b) { each(Ops.add(F32_V), d, a, b); }
    private void fsub(V d, V a, V b) { each(Ops.sub(F32_V), d, a, b); }
    private void fmul(V d, V a, V b) { each(Ops.mul(F32_V), d, a, b); }
    private void fdiv(V d, V a, V b) { each(Ops.div(F32_V), d, a, b); }
    private void iadd(V d, V a, V b) { each(Ops.add(I32_V), d, a, b); }
    private void isub(V d, V a, V b) { each(Ops.sub(I32_V), d, a, b); }
    private void iand(V d, V a, V b) { each(Ops.and(I32_V), d, a, b); }
    private void ior(V d, V a, V b) { each(Ops.or(I32_V), d, a, b); }
    private void ixor(V d, V a, V b) { each(Ops.xor(I32_V), d, a, b); }

    private void ishr(V d, V a, int bits) {
        for (int u = 0; u < unroll; u++) emit(Ops.shrImm(I32_V), d.at(u), a.at(u), Imm.of(bits));
    }

    private void ishl(V d, V a, V count) { each(Ops.shl(I32_V), d, a, count); }

    /** {@code d = a & ~b}. */
    private void iandNot(V d, V a, V b) {
        if (asm.can(Ops.andNot(I32_V), d.at(0), a.at(0), b.at(0))) {
            each(Ops.andNot(I32_V), d, a, b);
        } else {
            final V nb = take();
            ixor(nb, b, new V(ones));
            iand(d, a, nb);
            release(nb);
        }
    }

    /** A compare whose result is a vector: all ones where it holds. */
    private void compare(Op op, V d, V a, V b) {
        if (vectorMasks) {
            each(op, d, a, b);
        } else {
            for (int u = 0; u < unroll; u++) {
                emit(op, maskReg, a.at(u), b.at(u));
                emit(Ops.select(F32_V), d.at(u), maskReg, ones, zeros);
            }
        }
    }

    /** {@code d = a < b} on floats, false with a NaN. */
    private void fless(V d, V a, V b) { compare(Ops.cmpGt(F32_V), d, b, a); }

    private void fequal(V d, V a, V b) { compare(Ops.cmpEq(F32_V), d, a, b); }

    /** {@code d = a >= b} on floats, false with a NaN. */
    private void fgreaterEq(V d, V a, V b) { compare(Ops.cmpGe(F32_V), d, a, b); }

    private void iequal(V d, V a, V b) { compare(Ops.cmpEq(I32_V), d, a, b); }

    private void igreater(V d, V a, V b) { compare(Ops.cmpGt(I32_V), d, a, b); }

    /** {@code d = mask ? a : b} with a mask made by {@link #compare}. */
    private void select(V d, V mask, V a, V b) {
        for (int u = 0; u < unroll; u++) {
            if (vectorMasks) {
                emit(Ops.select(F32_V), d.at(u), mask.at(u), a.at(u), b.at(u));
            } else {
                emit(Ops.cmpGt(I32_V), maskReg, zeros, mask.at(u));
                emit(Ops.select(F32_V), d.at(u), maskReg, a.at(u), b.at(u));
            }
        }
    }

    private void move(V d, V s) {
        for (int u = 0; u < unroll; u++) emit(Ops.mov(F32_V), d.at(u), s.at(u));
    }

    // ---- table lookups ----

    /** A node's table as {@link #lookup} reads it: resident registers, or memory. */
    private final class Table {
        final int word;
        final int knots;
        final Register[] resident;

        Table(int word, int knots, boolean keep) {
            this.word = word;
            this.knots = knots;
            final int vectors = knots <= lanes ? 1 : knots <= 2 * lanes ? 2 : 0;
            if (keep && vectors > 0) {
                resident = new Register[vectors];
                for (int v = 0; v < vectors; v++) {
                    resident[v] = takeVector();
                    loadVector(resident[v], tables, (long) (word + v * lanes) * Float.BYTES);
                }
            } else {
                resident = null;
            }
        }

        void close() {
            if (resident != null) for (Register r : resident) release(r);
        }
    }

    /** {@code d = table[index]}, for the lanes' indexes in {@code index}. {@code d} is not {@code index}. */
    private void lookup(V d, Table table, V index) {
        if (table.knots <= lanes) {
            permuteFrom(d, table, 0, index);
        } else if (table.knots <= 2 * lanes) {
            final V half = constant(C_LANES), shifted = take(), low = take();
            // Lanes whose index is in the first vector: index < lanes.
            igreater(low, half, index);
            isub(shifted, index, half);
            release(half);
            final V high = take();
            permuteFrom(high, table, 1, shifted);
            permuteFrom(d, table, 0, index);
            select(d, low, d, high);
            release(high, shifted, low);
        } else {
            gatherFrom(d, tables, (long) table.word * Float.BYTES, index);
        }
    }

    private void permuteFrom(V d, Table table, int vector, V index) {
        if (table.resident != null) {
            for (int u = 0; u < unroll; u++) emit(Ops.permute(permuteType), d.at(u), table.resident[vector], index.at(u));
            return;
        }
        final long disp = (long) (table.word + vector * lanes) * Float.BYTES;
        final Mem m = Mem.of(tables, disp);
        if (asm.can(Ops.permute(permuteType), d.at(0), m, index.at(0))) {
            for (int u = 0; u < unroll; u++) emit(Ops.permute(permuteType), d.at(u), m, index.at(u));
        } else {
            // The table in a register of its own, loaded once for every vector in flight.
            final Register t = takeVector();
            loadVector(t, tables, disp);
            for (int u = 0; u < unroll; u++) emit(Ops.permute(permuteType), d.at(u), t, index.at(u));
            release(t);
        }
    }

    /** {@code d[i] = *(float *)(base + byteOffset + index[i] * 4)}; {@code d} is not {@code index}. */
    private void gatherFrom(V d, Register base, long byteOffset, V index) {
        final Register probe = d.at(0);
        // The mask register where the gather takes one at this width, else a vector (AVX2).
        final boolean maskRegister = maskReg != null && asm.can(Ops.maskAll(F32_V), maskReg)
                && (asm.can(Ops.gather(F32_V), probe, maskReg, Mem.of(t1, index.at(0), 4))
                    || asm.can(Ops.gather(F32_V), probe, maskReg, Mem.of(t1, index.at(0), 1)));
        final Register mask = maskRegister ? maskReg : takeVector();
        V offsets = index;
        int scale = 4;
        if (!asm.can(Ops.gather(F32_V), probe, mask, Mem.of(t1, index.at(0), 4))) {
            // Byte offsets, where the gather does not scale its index (RISC-V).
            offsets = take();
            // A constant is one register for every vector in flight: never update it in place.
            final V two = constant(C_TWO);
            ishl(offsets, index, two);
            release(two);
            scale = 1;
            if (!asm.can(Ops.gather(F32_V), probe, mask, Mem.of(t1, offsets.at(0), 1))) {
                throw new UnsupportedOperationException(platform + " cannot gather 32-bit lanes");
            }
        }
        addImm(t1, base, byteOffset);
        for (int u = 0; u < unroll; u++) {
            emit(Ops.maskAll(F32_V), mask);
            emit(Ops.gather(F32_V), d.at(u), mask, Mem.of(t1, offsets.at(u), scale));
        }
        if (offsets != index) release(offsets);
        if (!maskRegister) release(mask);
    }

    /** Whether {@code gatherFields(F32_V, 6)} encodes here with the registers this kernel would give it. */
    private boolean canGatherRecords() {
        if (maskReg == null) return false;
        final Register[] free = freeVectors.toArray(Register[]::new);
        final Register[] run = findRun(6);
        if (run == null) return false;
        Register index = null;
        for (Register r : free) {
            boolean inRun = false;
            for (Register x : run) inRun |= x.aliases(r);
            if (!inRun) {
                index = r;
                break;
            }
        }
        return index != null && asm.can(Ops.gatherFields(F32_V, 6), run[0], maskReg, Mem.of(t1, index, 1));
    }

    /** Free vector registers with consecutive numbers, lowest first; null if there is no such run. */
    private Register[] findRun(int count) {
        final List<Register> all = platform.registers(RegisterClass.VECTOR, width);
        for (int start = 0; start + count <= all.size(); start++) {
            final Register[] run = new Register[count];
            boolean ok = true;
            for (int i = 0; i < count && ok; i++) {
                final Register r = all.get(start + i);
                ok = r.index() == all.get(start).index() + i && freeVectors.contains(r);
                run[i] = r;
            }
            if (ok) return run;
        }
        return null;
    }

    private Register[] takeRun(int count) {
        final Register[] run = findRun(count);
        if (run == null) throw new OutOfRegisters(platform + ": no run of " + count + " vector registers at " + shape);
        for (Register r : run) freeVectors.remove(r);
        return run;
    }

    /**
     * The six values of each lane's knot {@code left}: loc, d and y at {@code left} and at
     * {@code left + 1}, by one record load per vector.
     */
    private V[] gatherRecord(int word, V left, Register[][] runs) {
        final V offsets = take();
        for (int u = 0; u < unroll; u++) emit(Ops.shlImm(I32_V), offsets.at(u), left.at(u), Imm.of(5));
        addImm(t1, tables, (long) word * Float.BYTES);
        for (int u = 0; u < unroll; u++) {
            emit(Ops.maskAll(F32_V), maskReg);
            emit(Ops.gatherFields(F32_V, 6), runs[u][0], maskReg, Mem.of(t1, offsets.at(u), 1));
        }
        release(offsets);
        final V[] fields = new V[6];
        for (int f = 0; f < 6; f++) {
            final Register[] r = new Register[unroll];
            for (int u = 0; u < unroll; u++) r[u] = runs[u][f];
            fields[f] = new V(r);
        }
        return fields;
    }

    // ---- the function ----

    private void emitFunction() {
        final Register sp = platform.stackPointer();
        final int vectorBytes = width / 8;
        final long vectorsAt = (savedGprs.size() * 8L + vectorBytes - 1) / vectorBytes * vectorBytes;
        final int frame = (int) ((vectorsAt + (long) savedVectors.size() * vectorBytes + 15) & ~15);
        if (frame > 0) {
            asm.subImm(sp, sp, frame);
            for (int i = 0; i < savedGprs.size(); i++) asm.store(Mem.of(sp, 8L * i), savedGprs.get(i));
            for (int i = 0; i < savedVectors.size(); i++) storeVector(sp, vectorsAt + (long) i * vectorBytes, savedVectors.get(i));
        }
        if (!vectorMasks) {
            broadcastWord(ones, C_ONES);
            broadcastWord(zeros, C_ZERO);
        }

        asm.loadImm(done, 0);
        final Label batch = asm.label(), exit = asm.label();
        asm.brNonZero(sampleCount, batch);
        asm.jump(exit);
        asm.bind(batch);
        // steps = ceil(min(BATCH, count - done) / step)
        asm.sub(steps, sampleCount, done);
        asm.loadImm(t0, BATCH);
        final Label fewer = asm.label();
        asm.branch(Ops.BR_LT, steps, t0, fewer);
        asm.mov(steps, t0);
        asm.bind(fewer);
        addImm(steps, steps, step - 1);
        asm.shrImm(steps, steps, Integer.numberOfTrailingZeros(step));

        asm.loadImm(requested, 1L << (nodes.length - 1));
        for (int id = nodes.length - 1; id >= 0; id--) {
            final Node node = nodes[id];
            if (!node.hasChildren()) continue;
            final Label skip = asm.label();
            testBit(id, skip);
            final int alu = aluCount, mem = memCount;
            stepAlu = stepMem = 0;
            prepare(node);
            final int[] w = work[node.id()];
            w[Work.PREPARE_STEP_ALU] = stepAlu;
            w[Work.PREPARE_STEP_MEM] = stepMem;
            w[Work.PREPARE_ONCE_ALU] = aluCount - alu - stepAlu;
            w[Work.PREPARE_ONCE_MEM] = memCount - mem - stepMem;
            asm.bind(skip);
        }
        for (int id = 0; id < nodes.length; id++) {
            final Node node = nodes[id];
            final Label skip = asm.label();
            testBit(id, skip);
            final int alu = aluCount, mem = memCount;
            stepAlu = stepMem = 0;
            evaluate(node);
            final int[] w = work[node.id()];
            w[Work.EVALUATE_STEP_ALU] = stepAlu;
            w[Work.EVALUATE_STEP_MEM] = stepMem;
            w[Work.EVALUATE_ONCE_ALU] = aluCount - alu - stepAlu;
            w[Work.EVALUATE_ONCE_MEM] = memCount - mem - stepMem;
            asm.bind(skip);
        }

        addImm(done, done, BATCH);
        // The node code is long: a short branch over a jump of any distance.
        asm.branch(Ops.BR_GE, done, sampleCount, exit);
        asm.jump(batch);
        asm.bind(exit);

        if (frame > 0) {
            for (int i = 0; i < savedVectors.size(); i++) loadVector(savedVectors.get(i), sp, vectorsAt + (long) i * vectorBytes);
            for (int i = 0; i < savedGprs.size(); i++) asm.load(savedGprs.get(i), Mem.of(sp, 8L * i));
            addImm(sp, sp, frame);
        }
        if (asm.can(Ops.ZERO_UPPER)) asm.emit(Ops.ZERO_UPPER);
        asm.ret();
    }

    /** Jumps to {@code skip} unless bit {@code id} of {@code requested} is set. */
    private void testBit(int id, Label skip) {
        asm.shrImm(t0, requested, id);
        asm.andImm(t0, t0, 1);
        final Label run = asm.label();
        asm.brNonZero(t0, run);
        asm.jump(skip);
        asm.bind(run);
    }

    /** Sets {@code in} to the node's coordinates for this batch: its pointer, then the batch's offset. */
    private void coordinatePointer(Node node) {
        final Mem pointer = Mem.of(coordinates, 8L * node.coordinate());
        if (asm.can(Ops.load(I64_S), in, pointer)) {
            asm.load(in, pointer);
        } else {
            addImm(t1, coordinates, 8L * node.coordinate());
            asm.load(in, Mem.of(t1));
        }
        asm.shlImm(t0, done, 2);
        asm.add(in, in, t0);
    }

    private void bucketPointer(Node node) {
        addImm(aux, scratch, bucketsOffset() + bucketRows[node.id()] * bucketStrideBytes());
    }

    private void resultPointer(Node node, Register dst) {
        addImm(dst, scratch, (long) node.resultSlot() * BATCH * Float.BYTES);
    }

    /** The loop over the batch's steps, {@code body} once per step, the pointers advanced by a step. */
    private void stepLoop(Runnable body, Register... pointers) {
        asm.mov(count, steps);
        final Label loop = asm.label();
        asm.bind(loop);
        final int alu = aluCount, mem = memCount;
        body.run();
        stepAlu += aluCount - alu;
        stepMem += memCount - mem;
        for (Register p : pointers) addImm(p, p, (long) step * Float.BYTES);
        asm.subImm(count, count, 1);
        asm.brNonZero(count, loop);
    }

    // ---- preparation ----

    private void prepare(Node node) {
        final int n = node.locations().length;
        if (n == 1) {
            final int child = Float.floatToRawIntBits(node.endpointValues()[0]) & (Long.SIZE - 1);
            asm.loadImm(t0, 1L << child);
            asm.or(requested, requested, t0);
            return;
        }
        if (n == 2) {
            prepareTwoKnots(node);
            return;
        }
        coordinatePointer(node);
        bucketPointer(node);
        final int words = (n + 31) / 32;
        final Table locations = new Table(locationsWord(node), n, true);
        final Register[] acc = new Register[words];
        for (int w = 0; w < words; w++) {
            acc[w] = takeVector();
            broadcastWord(acc[w], C_ZERO);
        }

        stepLoop(() -> {
            final V input = take();
            load(input, in, 0);
            final V left = findLeft(node, locations, input);
            final V below = take(), first = constant(nodeOffsets[node.id()] + K_FIRST);
            fless(below, input, first);
            release(first);
            // The bucket: -1 below the first knot, else the knot to the left.
            final V bucket = take(), minusOne = constant(C_MINUS_ONE);
            select(bucket, below, minusOne, left);
            release(minusOne);
            store(aux, 0, bucket);
            release(bucket);

            final V next = interval(node, left, below);
            final V valid = take();
            fequal(valid, input, input);
            release(input, below);
            // A bit for the knot of each endpoint a lane reads, in the word that holds it.
            final V one = constant(C_ONE);
            final V bit = take(), bits = take();
            if (words == 1) {
                ishl(bits, one, left);
                ishl(bit, one, next);
                ior(bits, bits, bit);
                iand(bits, bits, valid);
                for (int u = 0; u < unroll; u++) emit(Ops.or(I32_V), acc[0], acc[0], bits.at(u));
            } else {
                final V thirtyOne = constant(C_31), low = take(), word = take(), w32 = constant(C_ZERO);
                for (V knot : new V[] {left, next}) {
                    iand(low, knot, thirtyOne);
                    ishl(bit, one, low);
                    iand(bit, bit, valid);
                    ishr(word, knot, 5);
                    broadcastWord(w32.at(0), C_ZERO);
                    for (int w = 0; w < words; w++) {
                        if (w > 0) emit(Ops.add(I32_V), w32.at(0), w32.at(0), one.at(0));
                        iequal(bits, word, w32);
                        iand(bits, bits, bit);
                        for (int u = 0; u < unroll; u++) emit(Ops.or(I32_V), acc[w], acc[w], bits.at(u));
                    }
                }
                release(thirtyOne, low, word, w32);
            }
            release(one, bit, bits, valid, left, next);
        }, in, aux);
        locations.close();

        // Every lane's bits into one integer per word, then a request per child knot.
        for (int w = 0; w < words; w++) {
            storeVector(scratch, reduceOffset(), acc[w]);
            release(acc[w]);
            final Register bits = aux;
            asm.loadImm(bits, 0);
            addImm(t1, scratch, reduceOffset());
            for (int lane = 0; lane < lanes; lane++) {
                asm.load(t0.as(32), Mem.of(t1, 4L * lane));
                asm.or(bits, bits, t0);
            }
            for (int knot = 32 * w; knot < Math.min(n, 32 * w + 32); knot++) {
                final float endpoint = node.endpointValues()[knot];
                if (!Float.isNaN(endpoint)) continue;
                final int child = Float.floatToRawIntBits(endpoint) & (Long.SIZE - 1);
                asm.shrImm(t0, bits, knot - 32 * w);
                asm.andImm(t0, t0, 1);
                asm.shlImm(t0, t0, child);
                asm.or(requested, requested, t0);
            }
        }
    }

    /** The knot to the left of each lane's input, as find_left() bisects for it. */
    private V findLeft(Node node, Table locations, V input) {
        final int n = node.locations().length;
        final int bisections = 32 - Integer.numberOfLeadingZeros(n - 1);
        final V left = take(), right = take();
        for (int u = 0; u < unroll; u++) {
            broadcastWord(left.at(u), C_ZERO);
            broadcastWord(right.at(u), nodeOffsets[node.id()] + K_LAST);
        }
        final V one = constant(C_ONE), middle = take(), pivot = take(), goLeft = take();
        for (int b = 0; b < bisections; b++) {
            iadd(middle, left, right);
            iadd(middle, middle, one);
            ishr(middle, middle, 1);
            lookup(pivot, locations, middle);
            fless(goLeft, input, pivot);
            select(left, goLeft, left, middle);
            isub(middle, middle, one);
            select(right, goLeft, middle, right);
        }
        release(right, one, middle, pivot, goLeft);
        return left;
    }

    /**
     * Turns {@code below} into the lanes that extrapolate, and returns the knot to the right
     * (the left one where a lane extrapolates), as interval() does.
     */
    private V interval(Node node, V left, V below) {
        final V last = constant(nodeOffsets[node.id()] + K_LAST), atLast = take();
        iequal(atLast, left, last);
        ior(below, below, atLast);
        release(last, atLast);
        final V next = take(), one = constant(C_ONE);
        iandNot(next, one, below);
        iadd(next, left, next);
        release(one);
        return next;
    }

    // ---- evaluation ----

    private void evaluate(Node node) {
        final int n = node.locations().length;
        coordinatePointer(node);
        final boolean root = node.id() == nodes.length - 1;
        if (root) {
            asm.shlImm(out, done, 2);
            asm.add(out, out, output);
        } else {
            resultPointer(node, out);
        }
        if (n == 1) {
            evaluateOneKnot(node);
            return;
        }
        if (n == 2) {
            evaluateTwoKnots(node);
            return;
        }
        if (node.hasChildren()) bucketPointer(node);
        final Table locations = new Table(locationsWord(node), n, !node.hasChildren());
        final Table derivatives = new Table(derivativesWord(node), n, false);
        final Table endpoints = new Table(endpointsWord(node), n, false);
        // The position in the batch of each lane of the step's first vector.
        Register position = null;
        if (node.hasChildren() && !loadsChildren(node)) {
            position = takeVector();
            loadVector(position, tables, (long) C_IOTA * Float.BYTES);
        }
        final Register stepPosition = position;
        // The runs the record loads write, one per vector in flight, held for the whole node.
        final Register[][] recordRuns = recordWords[node.id()] >= 0 ? new Register[unroll][] : null;
        if (recordRuns != null) {
            for (int u = 0; u < unroll; u++) {
                recordRuns[u] = takeRun(6);
                reserved.addAll(List.of(recordRuns[u]));
            }
        }

        stepLoop(() -> {
            final V input = take();
            load(input, in, 0);
            // Which lanes are samples rather than padding, for reading children's results.
            final V valid = node.hasChildren() && !loadsChildren(node) ? take() : null;
            if (valid != null) fequal(valid, input, input);
            final V left, below;
            if (node.hasChildren()) {
                left = take();
                below = take();
                load(left, aux, 0);
                final V minusOne = constant(C_MINUS_ONE);
                iequal(below, left, minusOne);
                release(minusOne);
                iandNot(left, left, below);
            } else {
                left = findLeft(node, locations, input);
                below = take();
                final V first = constant(nodeOffsets[node.id()] + K_FIRST);
                fless(below, input, first);
                release(first);
            }
            final V extrapolate = below;
            final V next = interval(node, left, extrapolate);

            // Locations: the width, then the distance, after which the input is done with.
            final V xl, xr, yl, yr, dl, dr, width, distance;
            if (recordWords[node.id()] >= 0) {
                // One load per lane of knot left's record. Where a lane extrapolates, its right
                // side is the next knot's rather than the left one's, as the general path has it:
                // only the interpolation reads it, and the select below drops that for the lane.
                final V[] fields = gatherRecord(recordWords[node.id()], left, recordRuns);
                release(left, next);
                xl = fields[0];
                xr = fields[1];
                dl = fields[2];
                dr = fields[3];
                yl = fields[4];
                yr = fields[5];
                width = xr;
                fsub(width, xr, xl);
                distance = xl;
                fsub(distance, input, xl);
                release(input);
                if (loadsChildren(node)) {
                    resolveByLoads(node, yl, yr);
                    release(valid);
                } else if (valid != null) {
                    resolve(yl, valid, stepPosition);
                    resolve(yr, valid, stepPosition);
                    release(valid);
                }
            } else {
                xl = take();
                xr = take();
                lookup(xl, locations, left);
                lookup(xr, locations, next);
                width = xr;
                fsub(width, xr, xl);
                distance = xl;
                fsub(distance, input, xl);
                release(input);

                yl = take();
                yr = take();
                lookup(yl, endpoints, left);
                lookup(yr, endpoints, next);
                if (loadsChildren(node)) {
                    resolveByLoads(node, yl, yr);
                    release(valid);
                } else if (valid != null) {
                    resolve(yl, valid, stepPosition);
                    resolve(yr, valid, stepPosition);
                    release(valid);
                }
                dl = take();
                dr = take();
                lookup(dl, derivatives, left);
                lookup(dr, derivatives, next);
                release(left, next);
            }

            final V inside = interpolate(distance, width, dl, dr, yl, yr);
            release(width, dr);
            final V outside = extrapolate(distance, dl, yl);
            release(distance, dl, yl, yr);
            select(inside, extrapolate, outside, inside);
            store(out, 0, inside);
            release(inside, outside, extrapolate);
            if (stepPosition != null) {
                final Register stepSize = takeVector();
                broadcastWord(stepSize, C_STEP);
                emit(Ops.add(I32_V), stepPosition, stepPosition, stepSize);
                release(stepSize);
            }
        }, node.hasChildren() ? new Register[] {in, out, aux} : new Register[] {in, out});

        if (recordRuns != null) {
            for (Register[] run : recordRuns) {
                reserved.removeAll(List.of(run));
                for (Register r : run) release(r);
            }
        }
        if (position != null) release(position);
        locations.close();
        derivatives.close();
        endpoints.close();
    }

    /**
     * Endpoints that are a child's result read from its slot, as resolve_endpoints() does.
     * {@code position} is the batch position of the step's first lane; vector {@code u} is
     * {@code u * lanes} further on.
     */
    private void resolve(V y, V valid, Register position) {
        final V children = take(), index = take(), bits = take();
        fequal(children, y, y);
        iandNot(children, valid, children);
        // slot * 64 = (bits >> 16 & 63) << 6 = bits >> 10 & (63 << 6)
        ishr(index, y, 10);
        final V slotBits = constant(C_SLOT_BITS);
        iand(index, index, slotBits);
        release(slotBits);
        for (int u = 0; u < unroll; u++) emit(Ops.add(I32_V), index.at(u), index.at(u), position);
        if (unroll > 1) {
            final Register offset = takeVector();
            for (int u = 1; u < unroll; u++) {
                broadcastWord(offset, C_LANE_OFFSET + u);
                emit(Ops.add(I32_V), index.at(u), index.at(u), offset);
            }
            release(offset);
        }
        // Lanes that are not children read slot 0, which is always there.
        iand(index, index, children);
        gatherFrom(bits, scratch, 0, index);
        select(y, children, bits, y);
        release(children, index, bits);
    }

    /** interpolate() in batched_spline_kernel.h, operation for operation. */
    private V interpolate(V distance, V width, V dl, V dr, V yl, V yr) {
        final V t = take(), delta = take(), a = take(), b = take();
        fdiv(t, distance, width);
        fsub(delta, yr, yl);
        fmul(a, dl, width);
        fsub(a, a, delta);
        final V sign = constant(C_SIGN);
        ixor(b, dr, sign);
        release(sign);
        fmul(b, b, width);
        fadd(b, b, delta);
        final V linear = take();
        fmul(linear, t, delta);
        fadd(linear, yl, linear);
        release(delta);
        final V oneF = constant(C_ONE_F), product = take();
        fsub(product, oneF, t);
        release(oneF);
        fmul(product, t, product);  // t * (1 - t)
        fsub(b, b, a);
        fmul(b, t, b);
        fadd(b, a, b);              // a + t * (b - a)
        fmul(product, product, b);
        fadd(linear, linear, product);
        release(t, a, b, product);
        return linear;
    }

    /** extrapolate() in batched_spline_kernel.h. */
    private V extrapolate(V distance, V derivative, V endpoint) {
        final V zero = constant(C_ZERO), flat = take(), result = take();
        fequal(flat, derivative, zero);
        fmul(result, derivative, distance);
        fadd(result, endpoint, result);
        select(result, flat, endpoint, result);
        release(zero, flat);
        return result;
    }

    /** The node's children as the bits of their endpoints, each once, in knot order. */
    private static int[] distinctChildren(Node node) {
        return java.util.Arrays.stream(toBits(node.endpointValues())).filter(b -> isChild(Float.intBitsToFloat(b)))
                .distinct().toArray();
    }

    private static int[] toBits(float[] values) {
        final int[] bits = new int[values.length];
        for (int i = 0; i < values.length; i++) bits[i] = Float.floatToRawIntBits(values[i]);
        return bits;
    }

    /** Whether a node reads its children by plain loads ({@link #resolveByLoads}). */
    private static boolean loadsChildren(Node node) {
        return node.hasChildren() && node.locations().length > 2 && distinctChildren(node).length <= MAX_LOADED_CHILDREN;
    }

    /**
     * Endpoints that are a child's result, read by one plain load per child: a lane's value
     * in a child's slot is at its own position, so the load at the step's place in the slot
     * holds every lane's, and each lane whose endpoint is that child takes it. {@code aux}
     * walks the node's bucket row, 4 bytes a sample as a slot does, so each child is at a
     * fixed displacement from it.
     */
    private void resolveByLoads(Node node, V yl, V yr) {
        final int[] kids = distinctChildren(node);
        final long row = bucketsOffset() + bucketRows[node.id()] * bucketStrideBytes();
        final V loaded = take(), match = take();
        for (int i = 0; i < kids.length; i++) {
            final long slot = (long) slotOf(Float.intBitsToFloat(kids[i])) * BATCH * Float.BYTES;
            final V bits = constant(nodeOffsets[node.id()] + K_CHILDREN + i);
            load(loaded, aux, slot - row);
            iequal(match, yl, bits);
            select(yl, match, loaded, yl);
            iequal(match, yr, bits);
            select(yr, match, loaded, yr);
            release(bits);
        }
        release(loaded, match);
    }

    // ---- two knots: prepare_two_knots() and evaluate_two_knots() ----

    private static boolean isChild(float endpoint) {
        return Float.isNaN(endpoint);
    }

    private static int childOf(float endpoint) {
        return Float.floatToRawIntBits(endpoint) & (Long.SIZE - 1);
    }

    private static int slotOf(float endpoint) {
        return (Float.floatToRawIntBits(endpoint) >>> 16) & (BATCH - 1);
    }

    /**
     * A child endpoint is needed where some sample reads it: the left one below the second knot,
     * the right one from the first knot on. Ordered compares leave NaN padding out.
     */
    private void prepareTwoKnots(Node node) {
        final float y0 = node.endpointValues()[0], y1 = node.endpointValues()[1];
        final boolean left = isChild(y0), right = isChild(y1);
        coordinatePointer(node);
        final int base = nodeOffsets[node.id()];
        final Register accLeft = left ? takeVector() : null, accRight = right ? takeVector() : null;
        if (left) broadcastWord(accLeft, C_ZERO);
        if (right) broadcastWord(accRight, C_ZERO);
        final V x0 = right ? constant(base + K_X0) : null, x1 = left ? constant(base + K_X1) : null;
        stepLoop(() -> {
            final V x = take(), need = take();
            load(x, in, 0);
            if (left) {
                fless(need, x, x1);
                for (int u = 0; u < unroll; u++) emit(Ops.or(I32_V), accLeft, accLeft, need.at(u));
            }
            if (right) {
                fgreaterEq(need, x, x0);
                for (int u = 0; u < unroll; u++) emit(Ops.or(I32_V), accRight, accRight, need.at(u));
            }
            release(x, need);
        }, in);
        release(x0, x1);
        if (left) requestIfAny(accLeft, childOf(y0));
        if (right) requestIfAny(accRight, childOf(y1));
    }

    /** {@code requested |= 1 << child} if any lane of {@code acc} is nonzero. */
    private void requestIfAny(Register acc, int child) {
        storeVector(scratch, reduceOffset(), acc);
        release(acc);
        asm.loadImm(aux, 0);
        addImm(t1, scratch, reduceOffset());
        for (int lane = 0; lane < lanes; lane++) {
            asm.load(t0.as(32), Mem.of(t1, 4L * lane));
            asm.or(aux, aux, t0);
        }
        final Label none = asm.label();
        asm.brZero(aux, none);
        asm.loadImm(t0, 1L << child);
        asm.or(requested, requested, t0);
        asm.bind(none);
    }

    /**
     * evaluate_two_knots(): the interval comes from two compares, children's results from plain
     * loads of their slots, and everything known when the code is made is a constant: the
     * width, d0 * width, -d1 * width, a zero derivative's extrapolation, and with two constant
     * endpoints delta, a and b - a.
     */
    private void evaluateTwoKnots(Node node) {
        final int base = nodeOffsets[node.id()];
        final float y0 = node.endpointValues()[0], y1 = node.endpointValues()[1];
        final float d0 = node.derivatives()[0], d1 = node.derivatives()[1];
        final boolean child0 = isChild(y0), child1 = isChild(y1), constants = !child0 && !child1;
        // One pointer for the children: the first child's slot, the other at a fixed distance.
        final long slotBytes = (long) BATCH * Float.BYTES;
        final int anchorSlot = child0 ? slotOf(y0) : child1 ? slotOf(y1) : -1;
        if (anchorSlot >= 0) addImm(aux, scratch, anchorSlot * slotBytes);
        final long disp0 = child0 ? (slotOf(y0) - anchorSlot) * slotBytes : 0;
        final long disp1 = child1 ? (slotOf(y1) - anchorSlot) * slotBytes : 0;

        stepLoop(() -> {
            final V x = take();
            load(x, in, 0);
            // Read both endpoints before the output, which may be a child's slot.
            final V v0 = child0 ? take() : constant(base + K_Y0);
            final V v1 = child1 ? take() : constant(base + K_Y1);
            if (child0) load(v0, aux, disp0);
            if (child1) load(v1, aux, disp1);

            final V distance = take(), x0 = constant(base + K_X0);
            fsub(distance, x, x0);
            final V width = constant(base + K_WIDTH), t = take();
            fdiv(t, distance, width);
            release(width);
            final V inside = take(), correction = take(), ab = take();
            if (constants) {
                // linear = y0 + t * delta; correction = t (1 - t) (a + t (b - a))
                final V delta = constant(base + K_DELTA);
                fmul(inside, t, delta);
                release(delta);
                fadd(inside, v0, inside);
                final V bMinusA = constant(base + K_B_MINUS_A);
                fmul(ab, t, bMinusA);
                release(bMinusA);
                final V a = constant(base + K_A);
                fadd(ab, a, ab);
                release(a);
            } else {
                final V delta = take(), a = take(), b = take();
                fsub(delta, v1, v0);
                final V dw0 = constant(base + K_DW0);
                fsub(a, dw0, delta);
                release(dw0);
                final V ndw1 = constant(base + K_NDW1);
                fadd(b, ndw1, delta);
                release(ndw1);
                fmul(inside, t, delta);
                fadd(inside, v0, inside);
                fsub(b, b, a);
                fmul(b, t, b);
                fadd(ab, a, b);
                release(delta, a, b);
            }
            final V oneF = constant(C_ONE_F);
            fsub(correction, oneF, t);
            release(oneF);
            fmul(correction, t, correction);
            fmul(correction, correction, ab);
            fadd(inside, inside, correction);
            release(t, correction, ab);

            // Below the first knot and from the second on: the extrapolations, folded where flat.
            final V below = d0 == 0.0f ? v0 : take();
            if (d0 != 0.0f) {
                final V d = constant(base + K_D0);
                fmul(below, d, distance);
                fadd(below, v0, below);
                release(d);
            }
            final V above = d1 == 0.0f ? v1 : take();
            if (d1 != 0.0f) {
                final V x1 = constant(base + K_X1), d = constant(base + K_D1);
                fsub(above, x, x1);
                fmul(above, d, above);
                fadd(above, v1, above);
                release(x1, d);
            }
            release(distance);
            final V mask = take();
            fgreaterEq(mask, x, x0);
            select(inside, mask, inside, below);
            final V x1 = constant(base + K_X1);
            fless(mask, x, x1);
            select(inside, mask, inside, above);
            release(x1, x0, mask, x);
            store(out, 0, inside);
            release(inside);
            if (below != v0) release(below);
            if (above != v1) release(above);
            release(v0, v1);
        }, anchorSlot >= 0 ? new Register[] {in, out, aux} : new Register[] {in, out});
    }

    private void evaluateOneKnot(Node node) {
        final float derivative = node.derivatives()[0];
        final float endpoint = node.endpointValues()[0];
        if (node.hasChildren()) {
            final int slot = (Float.floatToRawIntBits(endpoint) >>> 16) & (BATCH - 1);
            addImm(aux, scratch, (long) slot * BATCH * Float.BYTES);
        }
        stepLoop(() -> {
            final V result = take();
            if (node.hasChildren()) {
                load(result, aux, 0);
            } else {
                for (int u = 0; u < unroll; u++) broadcastWord(result.at(u), endpointsWord(node));
            }
            if (derivative != 0.0f) {
                final V distance = take(), x = constant(locationsWord(node)), d = constant(derivativesWord(node));
                load(distance, in, 0);
                fsub(distance, distance, x);
                fmul(distance, d, distance);
                fadd(result, result, distance);
                release(distance, x, d);
            }
            store(out, 0, result);
            release(result);
        }, node.hasChildren() ? new Register[] {in, out, aux} : new Register[] {in, out});
    }
}
