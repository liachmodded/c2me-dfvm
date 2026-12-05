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
import static portableasm.DataType.I32_S;
import static portableasm.DataType.I32_V;
import static portableasm.DataType.I64_S;

/**
 * Generates the batched spline evaluator for one scheduled graph with portable-asm, for the
 * host it runs on: x86-64 with AVX2, AArch64 with SVE, or RISC-V with the vector extension.
 *
 * <p>The code computes what {@code fill_spline_graph} in {@code batched_spline_graph.h}
 * does, with every node's knot count, table layout and children fixed when it is
 * generated, and the same floating-point operations in the same order (no fused
 * multiply-add), so its results are the C kernel's bit for bit. Differences from the C
 * kernel that do not change results: buckets are kept as 32-bit integers with -1 for
 * "below the first knot", children are requested through a bit per knot rather than per
 * child, and a table of more than two vectors is read by a gather for every lookup.
 *
 * <p>The generated function is
 * {@code void fill(const float **coordinates, long groupCount, float *output, const void *tables, void *scratch)},
 * with one pointer per coordinate: each its own segment, read where it is.
 * The tables are made by {@link #tables}; the scratch area must hold {@link #scratchBytes} bytes.
 */
final class AsmSplineKernel {

    static final int LANES = BatchedSpline.LANES;
    private static final int RESULT_STRIDE = 64;
    private static final int GROUP_BYTES = LANES * Float.BYTES;

    // Shared constants at the start of the tables, one 32-bit word each.
    private static final int C_ONE = 0, C_MINUS_ONE = 1, C_ONE_F = 2, C_SIGN = 3, C_ZERO = 4,
            C_SLOT_BITS = 5, C_31 = 6, C_LANES = 7, C_HALF = 8, C_ONES = 9;
    private static final int C_IOTA = 16;
    private static final int CONSTANT_WORDS = 24;
    // Per node, before its three tables: the last knot as an int, and the first location
    // (minus infinity for a node of 256 knots, as first_location() has it).
    private static final int K_LAST = 0, K_FIRST = 1;
    private static final int NODE_HEADER_WORDS = LANES;

    static final FunctionDescriptor DESCRIPTOR = FunctionDescriptor.ofVoid(ValueLayout.ADDRESS, ValueLayout.JAVA_LONG,
            ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS);

    /** How a generated kernel is called; made by {@link NativeCode#bind}, so its handle is a constant. */
    interface Fill {
        void fill(MemorySegment coordinates, long groupCount, MemorySegment output, MemorySegment tables,
                  MemorySegment scratch);
    }

    /** The template {@link NativeCode#bind} copies for each kernel. */
    static final class FillCall implements Fill {
        private static final MethodHandle KERNEL = NativeCode.constant(MethodHandles.lookup());

        @Override
        public void fill(MemorySegment coordinates, long groupCount, MemorySegment output, MemorySegment tables,
                         MemorySegment scratch) {
            try {
                KERNEL.invokeExact(coordinates, groupCount, output, tables, scratch);
            } catch (Throwable cause) {
                throw new AssertionError("Generated spline fill failed", cause);
            }
        }
    }

    /** A generated kernel with its tables. */
    record Kernel(Fill fill, MemorySegment tables, long scratchBytes, byte[] code, String listing) {}

    private final Platform platform;
    private final Node[] nodes;
    private final int slotCount;
    private final int batchCount;
    private final Assembler asm;
    private final int width;
    private final int lanes;
    private final int parts;
    private final boolean vectorMasks;
    private final DataType permuteType;
    private final int[] nodeOffsets;
    private final int[] bucketRows;
    private final int bucketRowCount;
    private final int tableWords;

    // Integer registers.
    private Register coordinates, groupCount, output, tables, scratch;
    private Register done, stride, requested, groups, count, in, out, aux, t0, t1;
    private Register clobber;        // for constants that do not encode, where registers allow
    // Vector registers.
    private final Deque<Register> freeVectors = new ArrayDeque<>();
    private final List<Register> usedVectors = new ArrayList<>();
    private Register maskReg;        // the governing mask on platforms whose masks are not vectors
    private Register gatherMask;     // all lanes, for gathers
    private Register ones, zeros;    // resident on platforms whose masks are not vectors
    private int frame;
    private List<Register> savedGprs = List.of();

    private AsmSplineKernel(Platform platform, Node[] nodes, int slotCount, int batchCount) {
        this.platform = platform;
        this.nodes = nodes;
        this.slotCount = slotCount;
        this.batchCount = batchCount;
        this.asm = Assembler.of(platform);

        // The vector width: at most 256 bits, so one register holds at most a group of eight.
        int chosen = 0;
        for (int w : platform.widths(RegisterClass.VECTOR)) {
            if (w <= 256 && w >= 128 && w > chosen) chosen = w;
        }
        if (chosen == 0) throw new UnsupportedOperationException(platform + " has no vector registers of 128 or 256 bits");
        this.width = chosen;
        this.lanes = chosen / 32;
        this.parts = LANES / lanes;

        allocateRegisters();
        // Where the lane width is machine state (RISC-V), everything below works on 32-bit lanes.
        asm.lanes(F32_V, t0);
        chooseMask();
        final Register v0 = freeVectors.toArray(Register[]::new)[0], v1 = freeVectors.toArray(Register[]::new)[1],
                v2 = freeVectors.toArray(Register[]::new)[2];
        this.vectorMasks = asm.can(Ops.cmpGt(F32_V), v0, v1, v2) && asm.can(Ops.select(F32_V), v0, v1, v2, v0);
        if (!vectorMasks) {
            if (maskReg == null) throw new UnsupportedOperationException(platform + " has no mask to select with");
            ones = takeVector();
            zeros = takeVector();
        }
        if (asm.can(Ops.permute(F32_V), v0, v1, v2)) permuteType = F32_V;
        else if (asm.can(Ops.permute(I32_V), v0, v1, v2)) permuteType = I32_V;
        else throw new UnsupportedOperationException(platform + " cannot permute 32-bit lanes");

        // Tables: the constants, then for each node a header and three tables.
        nodeOffsets = new int[nodes.length];
        bucketRows = new int[nodes.length];
        int words = CONSTANT_WORDS;
        int rows = 0;
        for (Node node : nodes) {
            nodeOffsets[node.id()] = words;
            words += NODE_HEADER_WORDS + 3 * BatchedSpline.knotTableStride(node.locations().length);
            bucketRows[node.id()] = node.hasChildren() && node.locations().length > 1 ? rows++ : -1;
        }
        this.tableWords = words;
        this.bucketRowCount = rows;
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

    static Kernel generate(Node[] executionOrder, int slotCount, int batchCount) {
        final Kernel kernel = generate(target(), executionOrder, slotCount, batchCount, true);
        dump(kernel, "host", executionOrder.length);
        final Platform host = Platform.host();
        if (System.getProperty("c2me.dfc.asm.dump") != null && host.has(portableasm.x86.X86.AVX2)) {
            // The x86-64-v3 code clang is given, for comparing listings.
            final Platform avx2 = Platform.of(portableasm.Isa.X86_64, portableasm.Os.LINUX, portableasm.x86.X86.AVX,
                    portableasm.x86.X86.AVX2, portableasm.x86.X86.FMA, portableasm.x86.X86.BMI2);
            dump(generate(avx2, executionOrder, slotCount, batchCount, false), "avx2", executionOrder.length);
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

    static Kernel generate(Platform platform, Node[] executionOrder, int slotCount, int batchCount, boolean link) {
        final AsmSplineKernel generator = new AsmSplineKernel(platform, executionOrder, slotCount, batchCount);
        generator.emitFunction();
        final byte[] code = generator.asm.toByteArray();
        final MemorySegment tables = generator.tables(Arena.ofAuto());
        Fill fill = null;
        if (link) {
            final MethodHandle handle = NativeCode.link(Arena.ofAuto(), code, "c2me_spline_" + executionOrder.length,
                    DESCRIPTOR);
            fill = NativeCode.bind(MethodHandles.lookup(), FillCall.class, handle);
        }
        return new Kernel(fill, tables, generator.scratchBytes(), code, generator.asm.listing());
    }

    // ---- layout ----

    private long resultsBytes() {
        return (long) Math.max(1, slotCount) * RESULT_STRIDE * Float.BYTES;
    }

    private long bucketStrideBytes() {
        return (long) batchCount * GROUP_BYTES;
    }

    private long bucketsOffset() {
        return resultsBytes();
    }

    private long reduceOffset() {
        return bucketsOffset() + bucketRowCount * bucketStrideBytes();
    }

    private long scratchBytes() {
        return reduceOffset() + 8L * LANES * Integer.BYTES;
    }

    private MemorySegment tables(Arena arena) {
        final MemorySegment t = arena.allocate((long) tableWords * Float.BYTES, 64);
        t.setAtIndex(ValueLayout.JAVA_INT, C_ONE, 1);
        t.setAtIndex(ValueLayout.JAVA_INT, C_MINUS_ONE, -1);
        t.setAtIndex(ValueLayout.JAVA_FLOAT, C_ONE_F, 1.0f);
        t.setAtIndex(ValueLayout.JAVA_INT, C_SIGN, 0x8000_0000);
        t.setAtIndex(ValueLayout.JAVA_INT, C_ZERO, 0);
        t.setAtIndex(ValueLayout.JAVA_INT, C_SLOT_BITS, (RESULT_STRIDE - 1) << 6);
        t.setAtIndex(ValueLayout.JAVA_INT, C_31, 31);
        t.setAtIndex(ValueLayout.JAVA_INT, C_LANES, LANES);
        t.setAtIndex(ValueLayout.JAVA_INT, C_HALF, lanes);
        t.setAtIndex(ValueLayout.JAVA_INT, C_ONES, -1);
        for (int i = 0; i < LANES; i++) t.setAtIndex(ValueLayout.JAVA_INT, C_IOTA + i, i);
        for (Node node : nodes) {
            final int base = nodeOffsets[node.id()];
            final int n = node.locations().length;
            final int stride = BatchedSpline.knotTableStride(n);
            t.setAtIndex(ValueLayout.JAVA_INT, base + K_LAST, n - 1);
            t.setAtIndex(ValueLayout.JAVA_FLOAT, base + K_FIRST,
                    n - 1 == 255 ? Float.NEGATIVE_INFINITY : node.locations()[0]);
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
        return locationsWord(node) + BatchedSpline.knotTableStride(node.locations().length);
    }

    private int endpointsWord(Node node) {
        return locationsWord(node) + 2 * BatchedSpline.knotTableStride(node.locations().length);
    }

    // ---- registers ----

    private void allocateRegisters() {
        final Abi abi = platform.abi();
        coordinates = abi.arg(0);
        groupCount = abi.arg(1);
        output = abi.arg(2);
        tables = abi.arg(3);
        if (!(abi.argument(4) instanceof Register s)) {
            throw new UnsupportedOperationException(platform + " passes the fifth argument on the stack");
        }
        scratch = s;
        final List<Register> args = List.of(coordinates, groupCount, output, tables, scratch);
        final List<Register> gprs = new ArrayList<>();
        for (Register r : abi.scratch(RegisterClass.GPR, 64)) {
            if (args.stream().noneMatch(r::aliases)) gprs.add(r);
        }
        final List<Register> preserved = new ArrayList<>();
        for (Register r : abi.saved(RegisterClass.GPR, 64)) {
            if (args.stream().noneMatch(r::aliases) && !r.aliases(platform.stackPointer())) preserved.add(r);
        }
        // Ten registers, and an eleventh for constants that do not encode where there is one.
        final int needed = 10;
        final List<Register> candidates = new ArrayList<>(gprs);
        candidates.addAll(preserved);
        if (candidates.size() < needed) throw new UnsupportedOperationException(platform + " has too few integer registers");
        final List<Register> chosen = new ArrayList<>(candidates.subList(0, Math.min(needed + 1, candidates.size())));
        final List<Register> toSave = new ArrayList<>();
        for (Register r : chosen) if (preserved.contains(r)) toSave.add(r);
        savedGprs = toSave;
        done = chosen.get(0);
        stride = chosen.get(1);
        requested = chosen.get(2);
        groups = chosen.get(3);
        count = chosen.get(4);
        in = chosen.get(5);
        out = chosen.get(6);
        aux = chosen.get(7);
        t0 = chosen.get(8);
        t1 = chosen.get(9);
        if (chosen.size() > needed) clobber = chosen.get(needed);

        // Vector registers: only those the caller does not expect preserved.
        final List<Register> vectors = new ArrayList<>(abi.scratch(RegisterClass.VECTOR, width));
        if (vectors.isEmpty()) {
            for (Register r : platform.registers(RegisterClass.VECTOR, width)) {
                if (abi.preservedBits(r) == 0) vectors.add(r);
            }
        }
        freeVectors.addAll(vectors);
    }

    /** The mask an instruction is governed by, chosen once the lane width is set. */
    private void chooseMask() {
        // The mask an instruction is governed by: a register of its own where masks have one,
        // else (RISC-V) a vector register, taken away from the vectors.
        final List<Register> masks = platform.registers(RegisterClass.MASK, platform.widths(RegisterClass.MASK).isEmpty()
                ? 0 : platform.widths(RegisterClass.MASK).getFirst());
        if (!masks.isEmpty()) {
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
        }
        if (maskReg != null) {
            final Register m = maskReg;
            freeVectors.removeIf(r -> r.aliases(m));
        }
    }

    private Register takeVector() {
        final Register r = freeVectors.pollFirst();
        if (r == null) throw new UnsupportedOperationException(platform + ": out of vector registers");
        usedVectors.add(r);
        return r;
    }

    private void release(Register... registers) {
        for (Register r : registers) {
            if (r != null) {
                usedVectors.remove(r);
                freeVectors.addFirst(r);
            }
        }
    }

    // ---- small helpers over the assembler ----

    private void emit(Op op, Operand... operands) {
        asm.emit(op, operands);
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

    private Register constant(int word) {
        final Register r = takeVector();
        broadcastWord(r, word);
        return r;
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

    /** {@code dst = src + imm}, with a register for the constant where it does not encode. */
    private void addImm(Register dst, Register src, long imm) {
        if (asm.can(Ops.addImm(I64_S), dst, src, Imm.of(imm)) || clobber == null) {
            asm.addImm(dst, src, imm);
        } else {
            asm.using(clobber).emit(Ops.addImm(I64_S), dst, src, Imm.of(imm));
        }
    }

    private void fadd(Register d, Register a, Register b) { emit(Ops.add(F32_V), d, a, b); }
    private void fsub(Register d, Register a, Register b) { emit(Ops.sub(F32_V), d, a, b); }
    private void fmul(Register d, Register a, Register b) { emit(Ops.mul(F32_V), d, a, b); }
    private void fdiv(Register d, Register a, Register b) { emit(Ops.div(F32_V), d, a, b); }
    private void iadd(Register d, Register a, Register b) { emit(Ops.add(I32_V), d, a, b); }
    private void isub(Register d, Register a, Register b) { emit(Ops.sub(I32_V), d, a, b); }
    private void iand(Register d, Register a, Register b) { emit(Ops.and(I32_V), d, a, b); }
    private void ior(Register d, Register a, Register b) { emit(Ops.or(I32_V), d, a, b); }
    private void ixor(Register d, Register a, Register b) { emit(Ops.xor(I32_V), d, a, b); }

    private void ishr(Register d, Register a, int bits) { emit(Ops.shrImm(I32_V), d, a, Imm.of(bits)); }

    private void ishl(Register d, Register a, Register count) { emit(Ops.shl(I32_V), d, a, count); }

    /** {@code d = a & ~b}. {@code d} may be {@code a} but not {@code b} where it is emulated. */
    private void iandNot(Register d, Register a, Register b) {
        if (asm.can(Ops.andNot(I32_V), d, a, b)) {
            emit(Ops.andNot(I32_V), d, a, b);
        } else {
            final Register nb = takeVector();
            ixor(nb, b, ones);
            iand(d, a, nb);
            release(nb);
        }
    }

    /** A compare whose result is a vector: all ones where it holds. */
    private void compare(Op op, Register d, Register a, Register b) {
        if (vectorMasks || asm.can(op, d, a, b)) {
            emit(op, d, a, b);
        } else {
            emit(op, maskReg, a, b);
            emit(Ops.select(F32_V), d, maskReg, ones, zeros);
        }
    }

    /** {@code d = a < b} on floats, false with a NaN. */
    private void fless(Register d, Register a, Register b) { compare(Ops.cmpGt(F32_V), d, b, a); }

    private void fequal(Register d, Register a, Register b) { compare(Ops.cmpEq(F32_V), d, a, b); }

    private void iequal(Register d, Register a, Register b) { compare(Ops.cmpEq(I32_V), d, a, b); }

    private void igreater(Register d, Register a, Register b) { compare(Ops.cmpGt(I32_V), d, a, b); }

    /** {@code d = mask ? a : b} with a mask made by {@link #compare}. */
    private void select(Register d, Register mask, Register a, Register b) {
        if (vectorMasks) {
            emit(Ops.select(F32_V), d, mask, a, b);
        } else {
            emit(Ops.cmpGt(I32_V), maskReg, zeros, mask);
            emit(Ops.select(F32_V), d, maskReg, a, b);
        }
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
            if (resident != null) release(resident);
        }
    }

    /** {@code d = table[index]}, for the lanes' indexes in {@code index}. {@code d} is not {@code index}. */
    private void lookup(Register d, Table table, Register index) {
        if (table.knots <= lanes) {
            permuteFrom(d, table, 0, index);
        } else if (table.knots <= 2 * lanes) {
            final Register half = constant(C_HALF), shifted = takeVector(), low = takeVector();
            // Lanes whose index is in the first vector: index < lanes.
            igreater(low, half, index);
            isub(shifted, index, half);
            release(half);
            final Register high = takeVector();
            permuteFrom(high, table, 1, shifted);
            permuteFrom(d, table, 0, index);
            select(d, low, d, high);
            release(high, shifted, low);
        } else {
            gatherFrom(d, tables, (long) table.word * Float.BYTES, index);
        }
    }

    private void permuteFrom(Register d, Table table, int vector, Register index) {
        if (table.resident != null) {
            emit(Ops.permute(permuteType), d, table.resident[vector], index);
            return;
        }
        final long disp = (long) (table.word + vector * lanes) * Float.BYTES;
        final Mem m = Mem.of(tables, disp);
        if (asm.can(Ops.permute(permuteType), d, m, index)) {
            emit(Ops.permute(permuteType), d, m, index);
        } else {
            // The table goes through d where the permute may overwrite its source (not RISC-V's vrgather).
            final Register t = d == index || !asm.can(Ops.permute(permuteType), d, d, index) ? takeVector() : d;
            loadVector(t, tables, disp);
            emit(Ops.permute(permuteType), d, t, index);
            if (t != d) release(t);
        }
    }

    /** {@code d[i] = *(float *)(base + byteOffset + index[i] * 4)}; {@code d} is not {@code index}. */
    private void gatherFrom(Register d, Register base, long byteOffset, Register index) {
        // The mask register where the gather takes one at this width, else a vector (AVX2).
        final boolean maskRegister = maskReg != null && asm.can(Ops.maskAll(F32_V), maskReg)
                && (asm.can(Ops.gather(F32_V), d, maskReg, Mem.of(t1, index, 4))
                    || asm.can(Ops.gather(F32_V), d, maskReg, Mem.of(t1, index, 1)));
        final Register mask = maskRegister ? maskReg : takeVector();
        Register offsets = index;
        int scale = 4;
        if (!asm.can(Ops.gather(F32_V), d, mask, Mem.of(t1, index, 4))) {
            // Byte offsets, where the gather does not scale its index (RISC-V).
            offsets = takeVector();
            final Register two = constant(C_ONE);
            iadd(two, two, two);
            ishl(offsets, index, two);
            release(two);
            scale = 1;
            if (!asm.can(Ops.gather(F32_V), d, mask, Mem.of(t1, offsets, 1))) {
                throw new UnsupportedOperationException(platform + " cannot gather 32-bit lanes");
            }
        }
        emit(Ops.maskAll(F32_V), mask);
        addImm(t1, base, byteOffset);
        emit(Ops.gather(F32_V), d, mask, Mem.of(t1, offsets, scale));
        if (offsets != index) release(offsets);
        if (!maskRegister) release(mask);
    }

    // ---- the function ----

    private void emitFunction() {

        final Register sp = platform.stackPointer();
        frame = (savedGprs.size() * 8 + 15) & ~15;
        if (frame > 0) {
            asm.subImm(sp, sp, frame);
            for (int i = 0; i < savedGprs.size(); i++) asm.store(Mem.of(sp, 8L * i), savedGprs.get(i));
        }
        if (!vectorMasks) {
            broadcastWord(ones, C_ONES);
            broadcastWord(zeros, C_ZERO);
        }

        asm.loadImm(done, 0);
        final Label batch = asm.label(), exit = asm.label();
        asm.brNonZero(groupCount, batch);
        asm.jump(exit);
        asm.bind(batch);
        // groups = min(batchCount, groupCount - done)
        asm.sub(groups, groupCount, done);
        asm.loadImm(t0, batchCount);
        final Label fewer = asm.label();
        asm.branch(Ops.BR_LT, groups, t0, fewer);
        asm.mov(groups, t0);
        asm.bind(fewer);

        asm.loadImm(requested, 1L << (nodes.length - 1));
        for (int id = nodes.length - 1; id >= 0; id--) {
            final Node node = nodes[id];
            if (!node.hasChildren()) continue;
            final Label skip = asm.label();
            testBit(id, skip);
            prepare(node);
            asm.bind(skip);
        }
        for (int id = 0; id < nodes.length; id++) {
            final Node node = nodes[id];
            final Label skip = asm.label();
            testBit(id, skip);
            evaluate(node);
            asm.bind(skip);
        }

        addImm(done, done, batchCount);
        // The node code is long: a short branch over a jump of any distance.
        asm.branch(Ops.BR_GE, done, groupCount, exit);
        asm.jump(batch);
        asm.bind(exit);

        if (frame > 0) {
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
        asm.shlImm(t0, done, 5);
        asm.add(in, in, t0);
    }

    private void bucketPointer(Node node) {
        addImm(aux, scratch, bucketsOffset() + bucketRows[node.id()] * bucketStrideBytes());
    }

    private void resultPointer(Node node, Register dst) {
        addImm(dst, scratch, (long) node.resultSlot() * RESULT_STRIDE * Float.BYTES);
    }

    /** The loop over the batch's groups: {@code body} once per part of each group. */
    private void groupLoop(PartBody body, Register... pointers) {
        asm.mov(count, groups);
        final Label loop = asm.label();
        asm.bind(loop);
        for (int part = 0; part < parts; part++) body.emit((long) part * lanes * Float.BYTES, part);
        for (Register p : pointers) addImm(p, p, GROUP_BYTES);
        asm.subImm(count, count, 1);
        asm.brNonZero(count, loop);
    }

    @FunctionalInterface
    private interface PartBody {
        void emit(long offset, int part);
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
        coordinatePointer(node);
        bucketPointer(node);
        final int words = (n + 31) / 32;
        final Table locations = new Table(locationsWord(node), n, true);
        final Register[] acc = new Register[words];
        for (int w = 0; w < words; w++) {
            acc[w] = takeVector();
            broadcastWord(acc[w], C_ZERO);
        }

        groupLoop((offset, part) -> {
            final Register input = takeVector();
            loadVector(input, in, offset);
            final Register left = findLeft(node, locations, input);
            final Register below = takeVector(), first = constant(nodeOffsets[node.id()] + K_FIRST);
            fless(below, input, first);
            release(first);
            // The bucket: -1 below the first knot, else the knot to the left.
            final Register bucket = takeVector(), minusOne = constant(C_MINUS_ONE);
            select(bucket, below, minusOne, left);
            release(minusOne);
            storeVector(aux, offset, bucket);
            release(bucket);

            final Register next = interval(node, left, below);
            final Register valid = takeVector();
            fequal(valid, input, input);
            release(input, below);
            // A bit for the knot of each endpoint a lane reads, in the word that holds it.
            final Register one = constant(C_ONE);
            final Register bit = takeVector(), bits = takeVector();
            if (words == 1) {
                ishl(bits, one, left);
                ishl(bit, one, next);
                ior(bits, bits, bit);
                iand(bits, bits, valid);
                ior(acc[0], acc[0], bits);
            } else {
                final Register thirtyOne = constant(C_31), low = takeVector(), word = takeVector(), w32 = takeVector();
                for (Register knot : new Register[] {left, next}) {
                    iand(low, knot, thirtyOne);
                    ishl(bit, one, low);
                    iand(bit, bit, valid);
                    ishr(word, knot, 5);
                    for (int w = 0; w < words; w++) {
                        // w32 = w in every lane, built from ones: w = sum of one.
                        broadcastWord(w32, C_ZERO);
                        for (int k = 0; k < w; k++) iadd(w32, w32, one);
                        iequal(bits, word, w32);
                        iand(bits, bits, bit);
                        ior(acc[w], acc[w], bits);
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
    private Register findLeft(Node node, Table locations, Register input) {
        final int n = node.locations().length;
        final int steps = 32 - Integer.numberOfLeadingZeros(n - 1);
        final Register left = takeVector(), right = takeVector();
        broadcastWord(left, C_ZERO);
        broadcastWord(right, nodeOffsets[node.id()] + K_LAST);
        final Register one = constant(C_ONE), middle = takeVector(), pivot = takeVector(), goLeft = takeVector();
        for (int step = 0; step < steps; step++) {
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
    private Register interval(Node node, Register left, Register below) {
        final Register last = constant(nodeOffsets[node.id()] + K_LAST), atLast = takeVector();
        iequal(atLast, left, last);
        ior(below, below, atLast);
        release(last, atLast);
        final Register next = takeVector(), one = constant(C_ONE);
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
            asm.shlImm(out, done, 5);
            asm.add(out, out, output);
        } else {
            resultPointer(node, out);
        }
        if (n == 1) {
            evaluateOneKnot(node);
            return;
        }
        if (node.hasChildren()) bucketPointer(node);
        final Table locations = new Table(locationsWord(node), n, !node.hasChildren());
        final Table derivatives = new Table(derivativesWord(node), n, false);
        final Table endpoints = new Table(endpointsWord(node), n, false);
        final Register position = node.hasChildren() ? constantIota() : null;

        groupLoop((offset, part) -> {
            final Register input = takeVector();
            loadVector(input, in, offset);
            final Register left, below;
            if (node.hasChildren()) {
                left = takeVector();
                below = takeVector();
                loadVector(left, aux, offset);
                final Register minusOne = constant(C_MINUS_ONE);
                iequal(below, left, minusOne);
                release(minusOne);
                iandNot(left, left, below);
            } else {
                left = findLeft(node, locations, input);
                below = takeVector();
                final Register first = constant(nodeOffsets[node.id()] + K_FIRST);
                fless(below, input, first);
                release(first);
            }
            final Register extrapolate = below;
            final Register next = interval(node, left, extrapolate);

            // Locations: the distance and the width.
            final Register xl = takeVector(), xr = takeVector();
            lookup(xl, locations, left);
            lookup(xr, locations, next);
            final Register width = xr;
            fsub(width, xr, xl);
            final Register distance = xl;
            fsub(distance, input, xl);

            final Register yl = takeVector(), yr = takeVector();
            lookup(yl, endpoints, left);
            lookup(yr, endpoints, next);
            if (node.hasChildren()) {
                final Register valid = takeVector();
                fequal(valid, input, input);
                final Register lanePosition = takeVector();
                if (part == 0) {
                    emit(Ops.mov(F32_V), lanePosition, position);
                } else {
                    final Register half = constant(C_HALF);
                    iadd(lanePosition, position, half);
                    release(half);
                }
                resolve(yl, valid, lanePosition);
                resolve(yr, valid, lanePosition);
                release(valid, lanePosition);
            }
            release(input);
            final Register dl = takeVector(), dr = takeVector();
            lookup(dl, derivatives, left);
            lookup(dr, derivatives, next);
            release(left, next);

            final Register inside = interpolate(distance, width, dl, dr, yl, yr);
            release(width, dr);
            final Register outside = extrapolate(distance, dl, yl);
            release(distance, dl, yl, yr);
            select(inside, extrapolate, outside, inside);
            storeVector(out, offset, inside);
            release(inside, outside, extrapolate);
            if (part == parts - 1 && position != null) {
                final Register eight = constant(C_LANES);
                iadd(position, position, eight);
                release(eight);
            }
        }, node.hasChildren() ? new Register[] {in, out, aux} : new Register[] {in, out});

        if (position != null) release(position);
        locations.close();
        derivatives.close();
        endpoints.close();
    }

    private Register constantIota() {
        final Register r = takeVector();
        loadVector(r, tables, (long) C_IOTA * Float.BYTES);
        return r;
    }

    /** Endpoints that are a child's result read from its slot, as resolve_endpoints() does. */
    private void resolve(Register y, Register valid, Register position) {
        final Register children = takeVector(), index = takeVector(), bits = takeVector();
        fequal(children, y, y);
        iandNot(children, valid, children);
        // slot * 64 = (bits >> 16 & 63) << 6 = bits >> 10 & (63 << 6)
        ishr(index, y, 10);
        final Register slotBits = constant(C_SLOT_BITS);
        iand(index, index, slotBits);
        release(slotBits);
        iadd(index, index, position);
        // Lanes that are not children read slot 0, which is always there.
        iand(index, index, children);
        gatherFrom(bits, scratch, 0, index);
        select(y, children, bits, y);
        release(children, index, bits);
    }

    /** interpolate() in batched_spline_kernel.h, operation for operation. */
    private Register interpolate(Register distance, Register width, Register dl, Register dr, Register yl, Register yr) {
        final Register t = takeVector(), delta = takeVector(), a = takeVector(), b = takeVector();
        fdiv(t, distance, width);
        fsub(delta, yr, yl);
        fmul(a, dl, width);
        fsub(a, a, delta);
        final Register sign = constant(C_SIGN);
        ixor(b, dr, sign);
        release(sign);
        fmul(b, b, width);
        fadd(b, b, delta);
        final Register linear = takeVector();
        fmul(linear, t, delta);
        fadd(linear, yl, linear);
        release(delta);
        final Register one = constant(C_ONE_F);
        fsub(one, one, t);
        fmul(one, t, one);          // t * (1 - t)
        fsub(b, b, a);
        fmul(b, t, b);
        fadd(b, a, b);              // a + t * (b - a)
        fmul(one, one, b);
        fadd(linear, linear, one);
        release(t, a, b, one);
        return linear;
    }

    /** extrapolate() in batched_spline_kernel.h. */
    private Register extrapolate(Register distance, Register derivative, Register endpoint) {
        final Register zero = constant(C_ZERO), flat = takeVector(), result = takeVector();
        fequal(flat, derivative, zero);
        fmul(result, derivative, distance);
        fadd(result, endpoint, result);
        select(result, flat, endpoint, result);
        release(zero, flat);
        return result;
    }

    private void evaluateOneKnot(Node node) {
        final float location = node.locations()[0];
        final float derivative = node.derivatives()[0];
        final float endpoint = node.endpointValues()[0];
        if (node.hasChildren()) {
            final int slot = (Float.floatToRawIntBits(endpoint) >>> 16) & (RESULT_STRIDE - 1);
            addImm(aux, scratch, (long) slot * RESULT_STRIDE * Float.BYTES);
        }
        groupLoop((offset, part) -> {
            final Register result = takeVector();
            if (node.hasChildren()) {
                loadVector(result, aux, offset);
            } else {
                broadcastWord(result, endpointsWord(node));
            }
            if (derivative != 0.0f) {
                final Register distance = takeVector(), x = constant(locationsWord(node)),
                        d = constant(derivativesWord(node));
                loadVector(distance, in, offset);
                fsub(distance, distance, x);
                fmul(distance, d, distance);
                fadd(result, result, distance);
                release(distance, x, d);
            }
            storeVector(out, offset, result);
            release(result);
        }, node.hasChildren() ? new Register[] {in, out, aux} : new Register[] {in, out});
    }

}
