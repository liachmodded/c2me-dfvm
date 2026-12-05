#ifndef C2ME_BATCHED_SPLINE_GRAPH_H
#define C2ME_BATCHED_SPLINE_GRAPH_H

#include "batched_spline_kernel.h"

// Layout shared with BatchedSpline.NativeProgram. Table offsets are in floats.
struct spline_node {
    uint32_t coordinate;
    uint32_t knot_count;
    uint32_t result_slot;
    uint32_t table_offset;
    uint32_t has_children;
    uint32_t bucket_row;
};

_Static_assert(sizeof(struct spline_node) == 6 * sizeof(uint32_t), "unexpected node layout");

static size_t knot_table_stride(size_t knot_count) {
    // The final 64-bit gather may straddle the last knot and its padding float.
    return padded_count(knot_count + (knot_count > 2 * LANES));
}

// Give the four-step Node16 loops their own register allocation.
static __attribute__((noinline)) uint64_t prepare_node16(unsigned knots, const float *locations,
                                                         const float *endpoints, const float *input,
                                                         uint8_t *row, size_t groups) {
    return prepare_knots(knots, locations, endpoints, input, row, groups, 2, 4);
}

static __attribute__((noinline)) void evaluate_leaf16(unsigned knots, const float *locations,
                                                      const float *derivatives, const float *endpoints,
                                                      const float *input, float *output, size_t groups) {
    evaluate_knots(knots, locations, derivatives, endpoints, input, NULL, NULL, output, groups, false, false, 2, 4);
}

static uint64_t prepare_node(unsigned knots, const float *locations, const float *endpoints,
                             const float *input, uint8_t *row, size_t groups) {
    if (knots == 1) {
        return UINT64_C(1) << (float_bits(endpoints[0]) & CHILD_ID_MASK);
    }
    if (knots <= 2) return prepare_knots(knots, locations, endpoints, input, row, groups, 1, 1);
    if (knots <= 4) return prepare_knots(knots, locations, endpoints, input, row, groups, 1, 2);
    if (knots <= 8) return prepare_knots(knots, locations, endpoints, input, row, groups, 1, 3);
    if (knots <= 16) return prepare_node16(knots, locations, endpoints, input, row, groups);
    return prepare_knots(knots, locations, endpoints, input, row, groups, 0, search_steps(knots));
}

static void evaluate_leaf(unsigned knots, const float *locations, const float *derivatives,
                          const float *endpoints, const float *input, float *output, size_t groups) {
    if (knots <= 2) {
        evaluate_knots(knots, locations, derivatives, endpoints, input, NULL, NULL, output, groups, false, false, 1, 1);
    } else if (knots <= 4) {
        evaluate_knots(knots, locations, derivatives, endpoints, input, NULL, NULL, output, groups, false, false, 1, 2);
    } else if (knots <= 8) {
        evaluate_knots(knots, locations, derivatives, endpoints, input, NULL, NULL, output, groups, false, false, 1, 3);
    } else if (knots <= 16) {
        evaluate_leaf16(knots, locations, derivatives, endpoints, input, output, groups);
    } else {
        evaluate_knots(knots, locations, derivatives, endpoints, input, NULL, NULL, output, groups, false, true, 0,
                       search_steps(knots));
    }
}

INLINE_KERNEL void fill_spline_graph(const struct spline_node *nodes, const float *tables, uint32_t node_count,
                                    uint32_t bucket_count, uint32_t slot_count, uint32_t batch_groups,
                                    uint64_t prepare_mask, const float *coordinates, uint32_t group_count,
                                    uint64_t coordinate_stride, float *output) {
    // coordinate_stride: floats from one coordinate to the next, at least group_count * LANES.
    const uint64_t root = UINT64_C(1) << (node_count - 1);
    const size_t bucket_stride = (size_t)batch_groups * LANES;
    const size_t bucket_bytes = bucket_count * bucket_stride;
    uint8_t buckets[bucket_bytes == 0 ? 1 : bucket_bytes];
    _Alignas(32) float results[(size_t)slot_count * RESULT_STRIDE];

    for (size_t base_group = 0; base_group < group_count; base_group += batch_groups) {
        const size_t remaining = group_count - base_group;
        const size_t groups = remaining < batch_groups ? remaining : batch_groups;
        const size_t base = base_group * LANES;
        uint64_t requested = root;
        uint64_t pending = requested & prepare_mask;

        // Only nodes that can request children need preparation.
        while (pending) {
            const unsigned id = 63u - (unsigned)__builtin_clzll(pending);
            const struct spline_node *node = nodes + id;
            const float *locations = tables + node->table_offset;
            const float *endpoints = locations + 2 * knot_table_stride(node->knot_count);
            const float *input = coordinates + node->coordinate * coordinate_stride + base;
            uint8_t *row = buckets + node->bucket_row * bucket_stride;
            requested |= prepare_node(node->knot_count, locations, endpoints, input, row, groups);
            pending = requested & prepare_mask & ((UINT64_C(1) << id) - 1);
        }

        while (requested) {
            const unsigned id = (unsigned)__builtin_ctzll(requested);
            requested &= requested - 1;
            const struct spline_node *node = nodes + id;
            const float *locations = tables + node->table_offset;
            const size_t stride = knot_table_stride(node->knot_count);
            const float *derivatives = locations + stride;
            const float *endpoints = derivatives + stride;
            const float *input = coordinates + node->coordinate * coordinate_stride + base;
            float *destination = id == node_count - 1 ? output + base : results + node->result_slot * RESULT_STRIDE;
            if (node->knot_count == 1) {
                evaluate_one_knot(node->has_children != 0, locations[0], derivatives[0], endpoints[0], input, results,
                                  destination, groups);
            } else if (node->has_children) {
                const uint8_t *row = buckets + node->bucket_row * bucket_stride;
                if (node->knot_count > 2 * LANES) {
                    evaluate_knots(node->knot_count, locations, derivatives, endpoints, input, row, results,
                                   destination, groups, true, true, 0, 0);
                } else {
                    evaluate_knots(node->knot_count, locations, derivatives, endpoints, input, row, results,
                                   destination, groups, true, false, 0, 0);
                }
            } else {
                evaluate_leaf(node->knot_count, locations, derivatives, endpoints, input, destination, groups);
            }
        }
    }
}

#endif
