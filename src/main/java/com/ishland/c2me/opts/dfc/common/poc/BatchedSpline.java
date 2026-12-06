package com.ishland.c2me.opts.dfc.common.poc;

import com.ishland.c2me.opts.dfc.mixin.accessor.SampleBufferAccessor;
import net.minecraft.util.function.ToFloatFunction;
import net.minecraft.util.math.Interval;
import net.minecraft.util.math.Spline;
import net.minecraft.world.gen.sampler.SampleBuffer;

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
import java.lang.invoke.VarHandle;
import java.math.BigInteger;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Objects;
import java.util.function.Consumer;

/**
 * Compiles Minecraft splines into a fixed schedule for a native evaluator: the AVX2 C kernel, or
 * one generated with portable-asm for the host ({@link #generated}).
 * The root must be a {@link Spline.Implementation}. Constant endpoints are inlined.
 * A node has at most 256 knots and reserves bucket 255 if it can extrapolate left.
 * A program has at most 64 nodes and 64 reusable result slots.
 */
public final class BatchedSpline {

    private static final int MAX_LOCATIONS = 1 << Byte.SIZE;
    private static final int MAX_NODES = Long.SIZE;
    private static final int MAX_RESULT_SLOTS = 1 << 6;
    private static final int QUIET_NAN_BITS = 0x7fc00000;
    static final int LANES = 8;
    private static final int VECTOR_ALIGNMENT = LANES * Float.BYTES;
    /** Native buffers made for the kernels start on a cache line and take whole cache lines. */
    static final int CACHE_LINE = 64;

    /** Number of vector groups in the default batch. */
    public static final int DEFAULT_BATCH_SIZE = Long.SIZE / LANES;

    private final Program program;
    private final int coordinateCount;
    private final Node[] executionOrder;

    /** Reports each coordinate in the order used by the prefilled input arrays. */
    public <I extends ToFloatFunction<?>> BatchedSpline(Spline<I> spline, Consumer<? super I> coordinateConsumer) {
        this(spline, coordinateConsumer, DEFAULT_BATCH_SIZE);
    }

    /**
     * @param batchCount number of eight-lane vector groups per batch, from 1 to 8
     */
    public <I extends ToFloatFunction<?>> BatchedSpline(
            Spline<I> spline, Consumer<? super I> coordinateConsumer, int batchCount) {
        this(spline, coordinateConsumer, batchCount, ProgramMode.GENERIC);
    }

    /** Compiles the scheduled node and knot tables into C and uses the generic execution loop. */
    public static <I extends ToFloatFunction<?>> BatchedSpline withStaticData(
            Spline<I> spline, Consumer<? super I> coordinateConsumer) {
        return withStaticData(spline, coordinateConsumer, DEFAULT_BATCH_SIZE);
    }

    public static <I extends ToFloatFunction<?>> BatchedSpline withStaticData(
            Spline<I> spline, Consumer<? super I> coordinateConsumer, int batchCount) {
        return new BatchedSpline(spline, coordinateConsumer, batchCount, ProgramMode.STATIC_DATA);
    }

    /** Generates a kernel for the scheduled graph with portable-asm, for the host, using the default batch size. */
    public static <I extends ToFloatFunction<?>> BatchedSpline generated(
            Spline<I> spline, Consumer<? super I> coordinateConsumer) {
        return generated(spline, coordinateConsumer, DEFAULT_BATCH_SIZE);
    }

    public static <I extends ToFloatFunction<?>> BatchedSpline generated(
            Spline<I> spline, Consumer<? super I> coordinateConsumer, int batchCount) {
        return new BatchedSpline(spline, coordinateConsumer, batchCount, ProgramMode.GENERATED);
    }

    /** Compiles a Clang kernel for the scheduled graph using the default batch size. */
    public static <I extends ToFloatFunction<?>> BatchedSpline specialized(
            Spline<I> spline, Consumer<? super I> coordinateConsumer) {
        return specialized(spline, coordinateConsumer, DEFAULT_BATCH_SIZE);
    }

    public static <I extends ToFloatFunction<?>> BatchedSpline specialized(
            Spline<I> spline, Consumer<? super I> coordinateConsumer, int batchCount) {
        return new BatchedSpline(spline, coordinateConsumer, batchCount, ProgramMode.SWITCH);
    }

    private <I extends ToFloatFunction<?>> BatchedSpline(
            Spline<I> spline, Consumer<? super I> coordinateConsumer, int batchCount, ProgramMode mode) {
        if (batchCount <= 0 || batchCount > DEFAULT_BATCH_SIZE) {
            throw new IllegalArgumentException("Vector group count must be between 1 and " + DEFAULT_BATCH_SIZE);
        }
        final Builder<I> builder = new Builder<>(Objects.requireNonNull(coordinateConsumer));
        final int rootId = builder.compile(Objects.requireNonNull(spline));
        final Node[] executionOrder = new Node[builder.compiledNodes.size()];
        final int slotCount = builder.schedule(rootId, executionOrder);
        this.program = switch (mode) {
            case GENERIC -> NativeProgram.create(executionOrder, slotCount, batchCount);
            case STATIC_DATA, SWITCH -> new SpecializedProgram(BatchedSplineSpecializer.compile(
                    executionOrder, slotCount, batchCount, mode == ProgramMode.STATIC_DATA, Native.LINKER));
            case GENERATED -> new GeneratedProgram(AsmSplineKernel.generate(executionOrder, slotCount));
        };
        this.coordinateCount = builder.coordinateIndices.size();
        this.executionOrder = executionOrder;
    }

    /**
     * For a generated kernel, the vector instructions one fill of these coordinates executes,
     * {@code {arithmetic, memory}}; null for the C kernels. The arrays are in construction
     * order, as for {@link #prepareNativeFill}.
     */
    public long[] generatedWork(float[][] coordinates, int count) {
        if (!(program instanceof GeneratedProgram(AsmSplineKernel.Kernel kernel))) return null;
        return AsmSplineKernel.executedWork(kernel, executionOrder, coordinates, count);
    }

    /** For a generated kernel, {@link AsmSplineKernel#pruningWork}; null otherwise. */
    public long[] generatedPruningWork(float[][] coordinates, int count, int lanes) {
        if (!(program instanceof GeneratedProgram(AsmSplineKernel.Kernel kernel))) return null;
        return AsmSplineKernel.pruningWork(kernel, executionOrder, coordinates, count, lanes);
    }

    /** For a generated kernel, its shape ({@code width x unroll}); null otherwise. */
    public String generatedShape() {
        return program instanceof GeneratedProgram(AsmSplineKernel.Kernel kernel)
                ? kernel.shape().width() + "x" + kernel.shape().unroll() : null;
    }

    private static float encodeEndpoint(int id, int slot) {
        return Float.intBitsToFloat(QUIET_NAN_BITS | (slot << Short.SIZE) | id);
    }

    /**
     * Evaluates a snapshot of the supplied coordinates. Arrays follow their construction order
     * and contain at least {@code output.count()} positions. Samples must be non-NaN and their declared
     * ranges must cover any input below the first knot.
     */
    public void fillPrefilled(SampleBuffer output, float[][] coordinateInputs) {
        fillPrefilled(output, coordinateInputs, createWorkspace());
    }

    /** Creates caller-owned input staging storage for repeated fills. */
    public Workspace createWorkspace() {
        return new Workspace(this);
    }

    public void fillPrefilled(SampleBuffer output, float[][] coordinateInputs, Workspace workspace) {
        if (workspace.owner != this) {
            throw new IllegalArgumentException("Workspace belongs to a different spline");
        }
        final int count = output.count();
        final MemorySegment outputElements = outputSegment(output, count);
        workspace.ensureCapacity(count);
        copyCoordinates(count, coordinateInputs, workspace.coordinates);
        fill(count, outputElements, workspace);
    }

    /**
     * A native segment for one coordinate's samples, made for the kernels: cache-line aligned,
     * whole cache lines, NaN beyond the samples. Fill the first {@code count} floats.
     */
    public static MemorySegment allocateCoordinate(Arena arena, int count) {
        final MemorySegment segment = arena.allocate(coordinateBytes(count), CACHE_LINE);
        segment.fill((byte) 0);
        for (long i = 0; i < segment.byteSize() / Float.BYTES; i++) segment.setAtIndex(ValueLayout.JAVA_FLOAT, i, Float.NaN);
        return segment;
    }

    /** The bytes {@link #allocateCoordinate} takes for {@code count} samples. */
    public static long coordinateBytes(int count) {
        return Math.ceilDiv((long) paddedCoordinateLength(count) * Float.BYTES, CACHE_LINE) * CACHE_LINE;
    }

    /**
     * Prepares repeated fills that read the coordinates where they are, without copying, and
     * write native memory. Each segment is one coordinate, in construction order, made by
     * {@link #allocateCoordinate} or laid out the same way. The C kernels need one block, so for
     * them the coordinates are copied once, here.
     */
    public NativeFill prepareNativeFill(int count, MemorySegment[] coordinates) {
        if (count < 0) {
            throw new IllegalArgumentException("Sample count must be nonnegative");
        }
        if (coordinates.length != coordinateCount) {
            throw new IllegalArgumentException("Expected " + coordinateCount + " coordinate segments");
        }
        for (MemorySegment segment : coordinates) {
            if (!segment.isNative() || segment.byteSize() < (long) paddedCoordinateLength(count) * Float.BYTES
                    || (segment.address() & (CACHE_LINE - 1)) != 0) {
                throw new IllegalArgumentException("A coordinate segment must be native, cache-line aligned and padded");
            }
        }
        final Arena arena = Arena.ofAuto();
        final MemorySegment output = arena.allocate(Math.max(CACHE_LINE, coordinateBytes(count)), CACHE_LINE);
        return new NativeFill(program.bind(coordinates.clone(), count, output), output, count);
    }

    /**
     * Copies coordinates once and binds an output for repeated fills.
     * The returned operation borrows the output array and writes it on each invocation.
     */
    public Runnable prepareFill(SampleBuffer output, float[][] coordinateInputs) {
        final int count = output.count();
        final MemorySegment outputElements = outputSegment(output, count);
        final Workspace workspace = prepareWorkspace(count, coordinateInputs);
        return () -> fill(count, outputElements, workspace);
    }

    /** Prepares repeated fills whose results stay in native memory. */
    public NativeFill prepareNativeFill(int count, float[][] coordinateInputs) {
        if (count < 0) {
            throw new IllegalArgumentException("Sample count must be nonnegative");
        }
        final Workspace workspace = prepareWorkspace(count, coordinateInputs);
        return new NativeFill(workspace.bound(count), workspace.output, count);
    }

    private Workspace prepareWorkspace(int count, float[][] coordinateInputs) {
        final Workspace workspace = createWorkspace();
        workspace.ensureCapacity(count);
        copyCoordinates(count, coordinateInputs, workspace.coordinates);
        return workspace;
    }

    /**
     * Samples a coordinate or output buffer has room for: whole batches of the generated kernel
     * ({@value AsmSplineKernel#BATCH}), which also covers the C kernels' groups of {@value #LANES}.
     */
    public static int paddedCoordinateLength(int count) {
        return Math.multiplyExact(Math.ceilDiv(count, AsmSplineKernel.BATCH), AsmSplineKernel.BATCH);
    }

    static int knotTableStride(int knotCount) {
        // A NodeMulti gather at the last knot also reads the adjacent padding float.
        final int knots = knotCount + (knotCount > 2 * LANES ? 1 : 0);
        return Math.ceilDiv(knots, LANES) * LANES;
    }

    private void fill(int count, MemorySegment output, Workspace workspace) {
        if (count == 0) return;
        fillNative(workspace, count);
        MemorySegment.copy(workspace.output, 0, output, 0, (long) count * Float.BYTES);
    }

    private void fillNative(Workspace workspace, int count) {
        if (count != 0) {
            workspace.bound(count).fill();
        }
    }

    private static MemorySegment outputSegment(SampleBuffer output, int count) {
        final float[] elements = ((SampleBufferAccessor) output).c2me$dfc$getElements();
        Objects.checkFromIndexSize(0, count, elements.length);
        return MemorySegment.ofArray(elements);
    }

    private void copyCoordinates(int count, float[][] inputs, MemorySegment target) {
        if (inputs.length != coordinateCount) {
            throw new IllegalArgumentException("Expected " + coordinateCount + " coordinate arrays");
        }
        // The workspace's stride, which is its capacity's and may exceed this count's.
        final int stride = coordinateCount == 0 ? 0 : (int) (target.byteSize() / Float.BYTES / coordinateCount);
        for (int coordinate = 0; coordinate < inputs.length; coordinate++) {
            final float[] values = inputs[coordinate];
            if (values == null || values.length < count) {
                throw new IllegalArgumentException("Coordinate " + coordinate + " does not cover the output");
            }
            if (count == 0) continue;
            final long offset = (long) coordinate * stride * Float.BYTES;
            MemorySegment.copy(values, 0, target, ValueLayout.JAVA_FLOAT, offset, count);
            for (int position = count; position < stride; position++) {
                target.setAtIndex(ValueLayout.JAVA_FLOAT, (long) coordinate * stride + position, Float.NaN);
            }
        }
    }

    record Node(int id, int resultSlot, int coordinate, float[] locations, float[] derivatives,
                float[] endpointValues, boolean hasChildren) {}

    private enum ProgramMode {
        GENERIC, STATIC_DATA, SWITCH, GENERATED
    }

    /** A compiled spline; bound to its inputs and output once, then filled any number of times. */
    private interface Program {
        /** {@code count} samples of the coordinates into the output. */
        Bound bind(MemorySegment[] coordinates, int count, MemorySegment output);
    }

    /** One program with its inputs and output. Use from one thread at a time. */
    private interface Bound {
        void fill();

        /** Fills until the native int flag becomes nonzero; returns how many fills completed. */
        long repeat(MemorySegment stop);
    }

    /**
     * The coordinates as the C kernels take them: a base, and a stride in floats from one
     * coordinate to the next. Each coordinate starts on a cache line.
     */
    private record Block(MemorySegment base, long stride) {}

    /**
     * The segments themselves where they are evenly spaced on cache lines, each with room for
     * {@code groupCount} groups (the workspace's are); else a copy made now, each coordinate on a
     * cache line of its own.
     */
    private static Block contiguous(MemorySegment[] coordinates, int groupCount) {
        final long needed = (long) groupCount * LANES * Float.BYTES;
        if (coordinates.length == 0) return new Block(Arena.ofAuto().allocate(CACHE_LINE, CACHE_LINE), 0);
        final long spacing = coordinates.length > 1 ? coordinates[1].address() - coordinates[0].address()
                : Math.ceilDiv(needed, CACHE_LINE) * CACHE_LINE;
        boolean inPlace = spacing >= needed && spacing % CACHE_LINE == 0
                && (coordinates[0].address() & (CACHE_LINE - 1)) == 0;
        for (int i = 0; i < coordinates.length && inPlace; i++) {
            inPlace = coordinates[i].address() == coordinates[0].address() + i * spacing && coordinates[i].byteSize() >= needed;
        }
        if (inPlace) {
            return new Block(coordinates[0].reinterpret(spacing * (coordinates.length - 1) + needed), spacing / Float.BYTES);
        }
        final long stride = Math.ceilDiv(needed, CACHE_LINE) * CACHE_LINE;
        final MemorySegment block = Arena.ofAuto().allocate(stride * coordinates.length, CACHE_LINE);
        for (int i = 0; i < coordinates.length; i++) MemorySegment.copy(coordinates[i], 0, block, i * stride, needed);
        return new Block(block, stride / Float.BYTES);
    }

    /** A kernel generated with portable-asm. It reads each coordinate where it is, through a table of pointers. */
    private record GeneratedProgram(AsmSplineKernel.Kernel kernel) implements Program {
        private static final VarHandle STOP = ValueLayout.JAVA_INT.varHandle();

        @Override
        public Bound bind(MemorySegment[] coordinates, int count, MemorySegment output) {
            final Arena arena = Arena.ofAuto();
            final MemorySegment pointers = arena.allocate(ValueLayout.ADDRESS, Math.max(1, coordinates.length));
            for (int i = 0; i < coordinates.length; i++) pointers.setAtIndex(ValueLayout.ADDRESS, i, coordinates[i]);
            final MemorySegment scratch = arena.allocate(kernel.scratchBytes(), CACHE_LINE);
            final AsmSplineKernel.Fill fill = kernel.fill();
            final MemorySegment tables = kernel.tables();
            // The segments stay reachable as long as the binding: the table holds bare addresses.
            final MemorySegment[] keep = coordinates.clone();
            return new Bound() {
                @Override
                public void fill() {
                    fill.fill(pointers, count, output, tables, scratch);
                }

                @Override
                public long repeat(MemorySegment stop) {
                    long completed = 0;
                    while ((int) STOP.getVolatile(stop, 0L) == 0) {
                        fill.fill(pointers, count, output, tables, scratch);
                        completed++;
                    }
                    java.lang.ref.Reference.reachabilityFence(keep);
                    return completed;
                }
            };
        }
    }

    private record SpecializedProgram(BatchedSplineSpecializer.Kernel kernel) implements Program {
        @Override
        public Bound bind(MemorySegment[] coordinateSegments, int count, MemorySegment output) {
            final int groupCount = Math.ceilDiv(count, LANES);
            final Block coordinates = contiguous(coordinateSegments, groupCount);
            return new Bound() {
                @Override
                public void fill() {
                    SpecializedProgram.this.fill(coordinates, groupCount, output);
                }

                @Override
                public long repeat(MemorySegment stop) {
                    return SpecializedProgram.this.repeat(coordinates, groupCount, output, stop);
                }
            };
        }

        private void fill(Block coordinates, int groupCount, MemorySegment output) {
            try {
                kernel.fill().invokeExact(coordinates.base(), groupCount, coordinates.stride(), output);
            } catch (Throwable cause) {
                throw new AssertionError("Native spline fill failed", cause);
            }
        }

        private long repeat(Block coordinates, int groupCount, MemorySegment output, MemorySegment stop) {
            final MethodHandle repeat = Native.Continuous.SPECIALIZED;
            try {
                return (long) repeat.invokeExact(kernel.entryPoint(), coordinates.base(), groupCount, coordinates.stride(),
                        output, stop);
            } catch (Throwable cause) {
                throw new AssertionError("Continuous native spline fill failed", cause);
            }
        }
    }

    /** Native descriptors and knot tables are shared by every fill of one compiled spline. */
    private record NativeProgram(MemorySegment nodes, MemorySegment tables, int nodeCount,
                                 int bucketCount, int slotCount, int batchCount, long prepareMask) implements Program {
        // Six uint32_t fields in struct spline_node in batched_spline_graph.h.
        private static final int COORDINATE = 0;
        private static final int KNOT_COUNT = 1;
        private static final int RESULT_SLOT = 2;
        private static final int TABLE_OFFSET = 3;
        private static final int HAS_CHILDREN = 4;
        private static final int BUCKET_ROW = 5;
        private static final int NODE_FIELDS = 6;

        private static NativeProgram create(Node[] executionOrder, int slotCount, int batchCount) {
            final Arena arena = Arena.ofAuto();
            final MemorySegment nodes = arena.allocate(ValueLayout.JAVA_INT, (long) executionOrder.length * NODE_FIELDS);
            int tableElements = 0;
            for (Node node : executionOrder) {
                tableElements += 3 * knotTableStride(node.locations.length);
            }
            final MemorySegment tables = arena.allocate((long) tableElements * Float.BYTES, VECTOR_ALIGNMENT);
            int tableOffset = 0;
            int bucketCount = 0;
            long prepareMask = 0L;
            for (Node node : executionOrder) {
                final int count = node.locations.length;
                final int stride = knotTableStride(count);
                final int field = node.id * NODE_FIELDS;
                nodes.setAtIndex(ValueLayout.JAVA_INT, field + COORDINATE, node.coordinate);
                nodes.setAtIndex(ValueLayout.JAVA_INT, field + KNOT_COUNT, count);
                nodes.setAtIndex(ValueLayout.JAVA_INT, field + RESULT_SLOT, node.resultSlot);
                nodes.setAtIndex(ValueLayout.JAVA_INT, field + TABLE_OFFSET, tableOffset);
                nodes.setAtIndex(ValueLayout.JAVA_INT, field + HAS_CHILDREN, node.hasChildren ? 1 : 0);
                if (node.hasChildren) {
                    prepareMask |= 1L << node.id;
                    if (count > 1) {
                        nodes.setAtIndex(ValueLayout.JAVA_INT, field + BUCKET_ROW, bucketCount++);
                    }
                }

                MemorySegment.copy(node.locations, 0, tables, ValueLayout.JAVA_FLOAT, (long) tableOffset * Float.BYTES, count);
                MemorySegment.copy(node.derivatives, 0, tables, ValueLayout.JAVA_FLOAT,
                        (long) (tableOffset + stride) * Float.BYTES, count);
                MemorySegment.copy(node.endpointValues, 0, tables, ValueLayout.JAVA_FLOAT,
                        (tableOffset + 2L * stride) * Float.BYTES, count);
                tableOffset += 3 * stride;
            }
            return new NativeProgram(nodes.asReadOnly(), tables.asReadOnly(), executionOrder.length,
                    bucketCount, slotCount, batchCount, prepareMask);
        }

        @Override
        public Bound bind(MemorySegment[] coordinateSegments, int count, MemorySegment output) {
            final int groupCount = Math.ceilDiv(count, LANES);
            final Block coordinates = contiguous(coordinateSegments, groupCount);
            return new Bound() {
                @Override
                public void fill() {
                    NativeProgram.this.fill(coordinates, groupCount, output);
                }

                @Override
                public long repeat(MemorySegment stop) {
                    return NativeProgram.this.repeat(coordinates, groupCount, output, stop);
                }
            };
        }

        private void fill(Block coordinates, int groupCount, MemorySegment output) {
            final MethodHandle fill = Native.Generic.FILL;
            try {
                fill.invokeExact(nodes, tables, nodeCount, bucketCount, slotCount, batchCount, prepareMask,
                        coordinates.base(), groupCount, coordinates.stride(), output);
            } catch (Throwable cause) {
                throw new AssertionError("Native spline fill failed", cause);
            }
        }

        private long repeat(Block coordinates, int groupCount, MemorySegment output, MemorySegment stop) {
            final MethodHandle repeat = Native.Continuous.GENERIC;
            try {
                return (long) repeat.invokeExact(nodes, tables, nodeCount, bucketCount, slotCount, batchCount, prepareMask,
                        coordinates.base(), groupCount, coordinates.stride(), output, stop);
            } catch (Throwable cause) {
                throw new AssertionError("Continuous native spline fill failed", cause);
            }
        }
    }

    private static final class Native {
        private static final String RESOURCE = "/native/linux-x86_64/libc2me_batched_spline.so";
        private static final Linker LINKER = Linker.nativeLinker();
        private static final SymbolLookup LIBRARY = load();

        private static SymbolLookup load() {
            final String architecture = System.getProperty("os.arch").toLowerCase(Locale.ROOT);
            if (!System.getProperty("os.name").equalsIgnoreCase("Linux")
                    || !(architecture.equals("amd64") || architecture.equals("x86_64"))) {
                throw new UnsupportedOperationException("BatchedSpline requires Linux x86-64-v3");
            }
            final SymbolLookup library;
            try (InputStream resource = BatchedSpline.class.getResourceAsStream(RESOURCE)) {
                if (resource == null) {
                    throw new IllegalStateException("Missing " + RESOURCE + ". Build the native resources with Gradle.");
                }
                final Path path = Files.createTempFile("c2me-batched-spline-", ".so");
                path.toFile().deleteOnExit();
                Files.copy(resource, path, StandardCopyOption.REPLACE_EXISTING);
                library = SymbolLookup.libraryLookup(path, Arena.global());
            } catch (IOException cause) {
                throw new UncheckedIOException("Could not load the native spline library", cause);
            }

            final MethodHandle supported = LINKER.downcallHandle(
                    library.findOrThrow("c2me_batched_spline_supported"),
                    FunctionDescriptor.of(ValueLayout.JAVA_INT));
            final int cpuSupported;
            try {
                cpuSupported = (int) supported.invokeExact();
            } catch (Throwable cause) {
                throw new AssertionError("Could not check the native spline CPU target", cause);
            }
            if (cpuSupported == 0) {
                throw new UnsupportedOperationException("BatchedSpline requires an x86-64-v3 CPU");
            }

            return library;
        }

        private static final FunctionDescriptor GENERIC_FILL = FunctionDescriptor.ofVoid(ValueLayout.ADDRESS, ValueLayout.ADDRESS,
                ValueLayout.JAVA_INT, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT,
                ValueLayout.JAVA_LONG, ValueLayout.ADDRESS, ValueLayout.JAVA_INT, ValueLayout.JAVA_LONG, ValueLayout.ADDRESS);

        private static final class Generic {
            private static final MethodHandle FILL = LINKER.downcallHandle(
                    LIBRARY.findOrThrow("c2me_batched_spline_fill"), GENERIC_FILL);
        }

        private static final class Continuous {
            private static final MethodHandle GENERIC = LINKER.downcallHandle(LIBRARY.findOrThrow("c2me_batched_spline_repeat"),
                    GENERIC_FILL.changeReturnLayout(ValueLayout.JAVA_LONG).appendArgumentLayouts(ValueLayout.ADDRESS));
            private static final MethodHandle SPECIALIZED = LINKER.downcallHandle(
                    LIBRARY.findOrThrow("c2me_batched_spline_repeat_specialized"),
                    FunctionDescriptor.of(ValueLayout.JAVA_LONG, ValueLayout.ADDRESS, ValueLayout.ADDRESS,
                            ValueLayout.JAVA_INT, ValueLayout.JAVA_LONG, ValueLayout.ADDRESS, ValueLayout.ADDRESS));
        }
    }

    /**
     * Construction-only state that deduplicates splines and coordinate functions, snapshots knot
     * tables, and collects dependencies using temporary IDs.
     */
    private static final class Builder<I extends ToFloatFunction<?>> {
        private record PendingNode<I extends ToFloatFunction<?>>(
                int coordinate, float[] locations, float[] derivatives, List<Spline<I>> values,
                int[] childIds, BigInteger inputs, float[] endpointValues) {}

        private final Consumer<? super I> coordinateConsumer;
        private final Map<I, Integer> coordinateIndices = new HashMap<>();
        private final Map<Spline<I>, Integer> nodeIds = new HashMap<>();
        private final ArrayList<PendingNode<I>> compiledNodes = new ArrayList<>();
        private final int[] remainingUses = new int[MAX_NODES];

        private Builder(Consumer<? super I> coordinateConsumer) {
            this.coordinateConsumer = coordinateConsumer;
        }

        private int compile(Spline<I> spline) {
            final Integer existing = nodeIds.get(spline);
            if (existing != null) return existing;
            final PendingNode<I> node = switch (spline) {
                case Spline.FixedFloatFunction<I> ignored ->
                        throw new IllegalArgumentException("FixedFloatFunction cannot be compiled as a spline node; constant endpoints must be inlined");
                case Spline.Implementation<I>(I coordinate, float[] locations, List<Spline<I>> values, float[] derivatives) -> {
                    Integer coordinateIndex = coordinateIndices.get(coordinate);
                    if (coordinateIndex == null) {
                        coordinateIndex = coordinateIndices.size();
                        coordinateConsumer.accept(coordinate);
                        coordinateIndices.put(coordinate, coordinateIndex);
                    }
                    final int count = values.size();
                    if (count == 0 || locations.length != count || derivatives.length != count) {
                        throw new IllegalArgumentException("Spline locations, derivatives, and values must describe the same knots");
                    }
                    final Interval inputRange = coordinate.getRange();
                    final float minimumInput = inputRange.isNaI() ? Float.NEGATIVE_INFINITY : inputRange.getMin();
                    final boolean mayExtrapolateLeft = minimumInput < locations[0];
                    final int maxLocations = mayExtrapolateLeft ? MAX_LOCATIONS - 1 : MAX_LOCATIONS;
                    if (count > maxLocations) {
                        throw new IllegalArgumentException("Spline exceeds " + maxLocations + " locations");
                    }
                    BigInteger inputs = BigInteger.ZERO;
                    int[] childIds = null;
                    for (int i = 0; i < count; i++) {
                        final Spline<I> value = values.get(i);
                        if (value instanceof Spline.FixedFloatFunction<I>) continue;
                        final int childId = compile(value);
                        if (childIds == null) childIds = new int[count];
                        childIds[i] = childId;
                        inputs = inputs.setBit(childId);
                        remainingUses[childId]++;
                    }
                    if (inputs.bitCount() > MAX_RESULT_SLOTS) {
                        throw new IllegalArgumentException("Spline node needs more than " + MAX_RESULT_SLOTS + " child result slots");
                    }
                    yield new PendingNode<>(coordinateIndex, locations.clone(), derivatives.clone(),
                            values, childIds, inputs, new float[count]);
                }
            };
            final int id = compiledNodes.size();
            if (id >= MAX_NODES) {
                throw new IllegalArgumentException("Spline exceeds " + MAX_NODES + " compiled nodes");
            }
            nodeIds.put(spline, id);
            compiledNodes.add(node);
            return id;
        }

        /** Fills endpoint tables with final node IDs and reuses result slots after their last use. */
        private int schedule(int rootId, Node[] executionOrder) {
            final int nodeCount = compiledNodes.size();
            final BigInteger[] operands = new BigInteger[nodeCount];
            for (int id = 0; id < nodeCount; id++) operands[id] = compiledNodes.get(id).inputs;

            final int[] order = new int[nodeCount];
            final int slotCount = RPAScheduler.schedule(operands, rootId, order);
            if (slotCount > MAX_RESULT_SLOTS) {
                throw new IllegalArgumentException("Spline needs " + slotCount + " result slots, exceeding " + MAX_RESULT_SLOTS);
            }

            final Node[] nodesByTemporaryId = new Node[nodeCount];
            long freeSlots = -1L >>> (Long.SIZE - slotCount);
            for (int id = 0; id < order.length; id++) {
                final int temporaryId = order[id];
                final PendingNode<I> pending = compiledNodes.get(temporaryId);
                // Evaluation reads the endpoints for each position before writing that position.
                for (int knot = 0; knot < pending.values.size(); knot++) {
                    if (pending.values.get(knot) instanceof Spline.FixedFloatFunction<I>(float value)) {
                        if (Float.isNaN(value)) {
                            throw new IllegalArgumentException("Spline constant endpoints must be non-NaN");
                        }
                        pending.endpointValues[knot] = value;
                    } else {
                        final int childId = pending.childIds[knot];
                        final Node child = nodesByTemporaryId[childId];
                        pending.endpointValues[knot] = encodeEndpoint(child.id, child.resultSlot);
                        if (--remainingUses[childId] == 0) freeSlots |= 1L << child.resultSlot;
                    }
                }
                final int resultSlot = Long.numberOfTrailingZeros(freeSlots);
                freeSlots &= freeSlots - 1L;
                final Node node = new Node(id, resultSlot, pending.coordinate, pending.locations, pending.derivatives,
                        pending.endpointValues, pending.childIds != null);
                nodesByTemporaryId[temporaryId] = node;
                executionOrder[id] = node;
            }
            return slotCount;
        }
    }

    /** A reusable fill with a native result buffer. Use from one thread at a time. */
    public static final class NativeFill implements Runnable {
        private final Bound bound;
        private final int groupCount;
        private final MemorySegment output;

        private NativeFill(Bound bound, MemorySegment output, int count) {
            this.bound = bound;
            this.groupCount = Math.ceilDiv(count, LANES);
            this.output = output.asSlice(0, (long) count * Float.BYTES);
        }

        /** The valid samples from the latest fill, excluding SIMD padding. */
        public MemorySegment output() {
            return output;
        }

        @Override
        public void run() {
            if (groupCount != 0) bound.fill();
        }

        /** Repeats fills until the shared native int flag becomes nonzero. Returns the completed fill count. */
        public long runContinuously(MemorySegment stop) {
            if (!stop.isNative() || stop.byteSize() < Integer.BYTES || (stop.address() & (Integer.BYTES - 1)) != 0) {
                throw new IllegalArgumentException("Stop flag must contain an aligned native int");
            }
            if (groupCount == 0) return 0;
            return bound.repeat(stop);
        }
    }

    /** Caller-owned native staging for one spline. Use from one thread at a time. */
    public static final class Workspace {
        private final BatchedSpline owner;
        private MemorySegment coordinates = MemorySegment.NULL;
        private MemorySegment output = MemorySegment.NULL;

        private Workspace(BatchedSpline owner) {
            this.owner = owner;
        }

        private Bound bound;
        private int boundCount = -1;

        /** The program bound to this workspace for fills of {@code count} samples. */
        private Bound bound(int count) {
            if (bound == null || boundCount != count) {
                final long stride = (long) paddedCoordinateLength(capacity) * Float.BYTES;
                final MemorySegment[] slices = new MemorySegment[owner.coordinateCount];
                for (int i = 0; i < slices.length; i++) slices[i] = coordinates.asSlice(i * stride, stride);
                bound = owner.program.bind(slices, count, output);
                boundCount = count;
            }
            return bound;
        }

        private int capacity;

        private void ensureCapacity(int count) {
            final long bytesPerCoordinate = (long) paddedCoordinateLength(count) * Float.BYTES;
            if (output.byteSize() < bytesPerCoordinate) {
                capacity = count;
                bound = null;
                final Arena arena = Arena.ofAuto();
                final MemorySegment newCoordinates = arena.allocate(bytesPerCoordinate * owner.coordinateCount,
                        CACHE_LINE);
                output = arena.allocate(bytesPerCoordinate, CACHE_LINE);
                coordinates = newCoordinates;
            }
        }
    }
}
