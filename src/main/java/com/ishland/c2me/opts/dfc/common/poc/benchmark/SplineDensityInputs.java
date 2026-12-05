package com.ishland.c2me.opts.dfc.common.poc.benchmark;

import com.ishland.c2me.opts.dfc.common.poc.BatchedSpline;
import net.minecraft.util.math.noise.SamplingRegion;
import net.minecraft.world.gen.densityfunction.DensityFunction;
import net.minecraft.world.gen.noise.NoiseConfig;
import net.minecraft.world.gen.sampler.SampleBuffer;
import net.minecraft.world.gen.sampler.SamplingContext;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;

/** Prefills coordinate samples using the Overworld's noise configuration. */
final class SplineDensityInputs {

    private final NoiseConfig noiseConfig;

    SplineDensityInputs(NoiseConfig noiseConfig) {
        this.noiseConfig = noiseConfig;
    }

    /**
     * One coordinate's samples twice: a Java array for Minecraft's evaluator, which reads arrays,
     * and a native segment made for the kernels (cache-line aligned, NaN padding).
     */
    record Samples(float[] values, MemorySegment segment) {}

    Samples sample(DensityFunction function, SamplingRegion region) {
        final int count = region.getVolume();
        final float[] values = new float[count];
        final MemorySegment segment = BatchedSpline.allocateCoordinate(Arena.ofAuto(), count);
        final SampleBuffer buffer = SampleBuffer.withCount(count);
        noiseConfig.getOrBake(function).fill(SamplingContext.EMPTY, buffer, region);
        for (int i = 0; i < count; i++) {
            final float value = buffer.get(i);
            if (!Float.isFinite(value)) {
                throw new IllegalStateException("Nonfinite measured input: coordinate=" + function + ", index=" + i);
            }
            values[i] = value;
        }
        MemorySegment.copy(values, 0, segment, ValueLayout.JAVA_FLOAT, 0, count);
        return new Samples(values, segment);
    }
}
