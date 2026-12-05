#include "batched_spline_graph.h"

#include <stdatomic.h>

__attribute__((visibility("default"), target("arch=x86-64")))
int c2me_batched_spline_supported(void) {
    return __builtin_cpu_supports("x86-64-v3");
}

__attribute__((visibility("default"), noinline))
void c2me_batched_spline_fill(const struct spline_node *nodes, const float *tables, uint32_t node_count,
                             uint32_t bucket_count, uint32_t slot_count, uint32_t batch_groups,
                             uint64_t prepare_mask, const float *coordinates, uint32_t group_count,
                             uint64_t coordinate_stride, float *output) {
    fill_spline_graph(nodes, tables, node_count, bucket_count, slot_count, batch_groups, prepare_mask,
                      coordinates, group_count, coordinate_stride, output);
}

__attribute__((visibility("default")))
uint64_t c2me_batched_spline_repeat(const struct spline_node *nodes, const float *tables, uint32_t node_count,
                                   uint32_t bucket_count, uint32_t slot_count, uint32_t batch_groups,
                                   uint64_t prepare_mask, const float *coordinates, uint32_t group_count,
                                   uint64_t coordinate_stride, float *output, const _Atomic uint32_t *stop) {
    uint64_t completed = 0;
    while (atomic_load_explicit(stop, memory_order_relaxed) == 0) {
        c2me_batched_spline_fill(nodes, tables, node_count, bucket_count, slot_count, batch_groups, prepare_mask,
                                coordinates, group_count, coordinate_stride, output);
        ++completed;
    }
    return completed;
}

typedef void (*specialized_fill)(const float *coordinates, uint32_t group_count, uint64_t coordinate_stride,
                                 float *output);

__attribute__((visibility("default")))
uint64_t c2me_batched_spline_repeat_specialized(specialized_fill fill, const float *coordinates, uint32_t group_count,
                                               uint64_t coordinate_stride, float *output,
                                               const _Atomic uint32_t *stop) {
    uint64_t completed = 0;
    while (atomic_load_explicit(stop, memory_order_relaxed) == 0) {
        fill(coordinates, group_count, coordinate_stride, output);
        ++completed;
    }
    return completed;
}
