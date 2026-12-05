package com.ishland.c2me.opts.dfc.common.poc;

import com.ishland.c2me.opts.dfc.common.poc.BatchedSpline.Node;

/**
 * The batched spline evaluator in plain Java, one sample at a time: the same float operations,
 * in the same order, as {@code batched_spline_kernel.h}, so a correct kernel matches it bit for bit
 * on every sample that is not padding.
 */
final class SplineModel {
    private SplineModel() {
    }

    static float evaluate(Node[] nodes, Node node, float[][] coordinates, int sample) {
        final float x = coordinates[node.coordinate()][sample];
        final float[] locations = node.locations();
        final float[] derivatives = node.derivatives();
        final int n = locations.length;
        if (n == 1) {
            float result = endpoint(nodes, node.endpointValues()[0], coordinates, sample);
            if (derivatives[0] != 0.0f) result = result + derivatives[0] * (x - locations[0]);
            return result;
        }
        final float first = n - 1 == 255 ? Float.NEGATIVE_INFINITY : locations[0];
        int left = 0, right = n - 1;
        final int steps = 32 - Integer.numberOfLeadingZeros(n - 1);
        for (int step = 0; step < steps; step++) {
            final int middle = (left + right + 1) >>> 1;
            if (x < locations[middle]) {
                right = middle - 1;
            } else {
                left = middle;
            }
        }
        final boolean extrapolate = x < first || left == n - 1;
        if (x < first) left = 0;
        final int next = extrapolate ? left : left + 1;
        final float xl = locations[left], xr = locations[next];
        final float yl = endpoint(nodes, node.endpointValues()[left], coordinates, sample);
        final float yr = endpoint(nodes, node.endpointValues()[next], coordinates, sample);
        final float dl = derivatives[left], dr = derivatives[next];
        final float distance = x - xl;
        if (extrapolate) {
            return dl == 0.0f ? yl : yl + dl * distance;
        }
        final float width = xr - xl;
        final float t = distance / width;
        final float delta = yr - yl;
        final float a = dl * width - delta;
        final float b = -dr * width + delta;
        final float linear = yl + t * delta;
        final float correction = (t * (1.0f - t)) * (a + t * (b - a));
        return linear + correction;
    }

    private static float endpoint(Node[] nodes, float value, float[][] coordinates, int sample) {
        if (!Float.isNaN(value)) return value;
        final int child = Float.floatToRawIntBits(value) & 63;
        return evaluate(nodes, nodes[child], coordinates, sample);
    }
}
