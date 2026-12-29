#pragma once
// exp1566: node order for the matrix-vector groups. Host code only, no D3D11 types, so that it can be tested on any machine.

#include "ggml-impl.h"

#include <algorithm>

// first tensor of a chain of views
static inline const ggml_tensor * ggml_d3d11_view_root(const ggml_tensor * t) {
    return t->view_src ? t->view_src : t;
}

static inline bool ggml_d3d11_is_leaf_weight(const ggml_tensor * t) {
    return t != nullptr && t->op == GGML_OP_NONE && t->view_src == nullptr;
}

// Moves every MUL_MAT that has the same src1 as an earlier MUL_MAT (and a plain weight as src0) up behind that one, together with a
// bias ADD that follows it. The products then share a dispatch (N_MATS) or at least run without a barrier in between: q / k / v, gate /
// up, and the four input projections of a gated delta net layer, which ggml orders by use and not by input.
// A product of an inactive branch (no COMPUTE flag) never joins a group of active ones, and the other way round.
// Runs before the graph is allocated. The search stops at a node that writes to the memory of src1.
// Returns the number of products moved.
static inline int ggml_d3d11_hoist_mul_mats(ggml_cgraph * cgraph, int window = 96) {
    ggml_tensor ** nodes   = cgraph->nodes;
    const int      n_nodes = cgraph->n_nodes;
    int            moved   = 0;
    // MUL_MAT at j, plus an ADD of a plain bias at j + 1: the length of the unit
    const auto unit = [&](int j) {
        const ggml_tensor * add = j + 1 < n_nodes ? nodes[j + 1] : nullptr;
        const bool bias = add && add->op == GGML_OP_ADD && add->view_src == nullptr &&
                          ((add->src[0] == nodes[j] && ggml_d3d11_is_leaf_weight(add->src[1])) ||
                           (add->src[1] == nodes[j] && ggml_d3d11_is_leaf_weight(add->src[0])));
        return bias ? 2 : 1;
    };
    for (int i = 0; i < n_nodes;) {
        const ggml_tensor * first = nodes[i];
        if (first->op != GGML_OP_MUL_MAT || !ggml_d3d11_is_leaf_weight(first->src[0])) {
            i++;
            continue;
        }
        const ggml_tensor * x    = first->src[1];
        const ggml_tensor * root = ggml_d3d11_view_root(x);
        int                 end  = i + unit(i);   // the group is nodes[i .. end)
        for (int j = end; j < n_nodes && j < end + window;) {
            const ggml_tensor * node = nodes[j];
            const bool noop = node->op == GGML_OP_NONE || node->op == GGML_OP_RESHAPE || node->op == GGML_OP_VIEW ||
                              node->op == GGML_OP_PERMUTE || node->op == GGML_OP_TRANSPOSE;
            if (!noop && ggml_d3d11_view_root(node) == root) {
                break;
            }
            if (node->op != GGML_OP_MUL_MAT || node->src[1] != x || (node->flags & GGML_TENSOR_FLAG_COMPUTE) != (first->flags & GGML_TENSOR_FLAG_COMPUTE) ||
                !ggml_d3d11_is_leaf_weight(node->src[0]) || node->view_src) {
                j++;
                continue;
            }
            const int len = unit(j);
            if (j != end) {
                std::rotate(nodes + end, nodes + j, nodes + j + len);
                moved++;
            }
            end += len;
            j += len;
        }
        i = end;
    }
    return moved;
}
