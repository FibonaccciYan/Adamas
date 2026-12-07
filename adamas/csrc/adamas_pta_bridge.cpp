/*
 * PyTorch-NPU (PTA) async OpCommand queue bridge for Adamas AscendC kernels.
 *
 * Enqueues custom AscendC launches onto PTA's OpCommand::RunOpApiV2 FIFO queue
 * so kernel execution is strictly ordered with surrounding aclnn operators
 * (F.linear, npu_add_rms_norm, etc.) in both eager mode and torch.npu.NPUGraph capture.
 */

#include <cstdint>
#include <string>
#include <ATen/ATen.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/framework/OpCommand.h"

extern "C" void launch_adamas_sparse_sublayer(
    void* stream,
    void* qkv_gm,
    void* cos_gm,
    void* sin_gm,
    void* q_rot_buf_gm,
    void* kv_layer_gm,
    void* kcode_gm,
    void* static_tables_gm,
    void* pos_gm,
    void* cand_d_gm,
    void* cand_i_gm,
    void* attn_out_gm,
    uint32_t alloc_seq_len,
    uint32_t max_tiles,
    uint32_t budget,
    float scale_val
);

extern "C" void launch_adamas_sparse_sublayer_ex(
    void* stream,
    void* qkv_gm,
    void* cos_gm,
    void* sin_gm,
    void* q_rot_buf_gm,
    void* kv_layer_gm,
    void* kcode_gm,
    void* static_tables_gm,
    void* state_gm,
    void* cand_d_gm,
    void* cand_i_gm,
    void* attn_out_gm,
    uint32_t alloc_seq_len,
    uint32_t max_tiles,
    uint32_t budget,
    uint32_t tail_base_tile,
    uint32_t include_cur,
    uint32_t is_bf16,
    float scale_val
);

extern "C" void launch_adamas_sparse_sublayer_qk(
    void* stream,
    void* qkv_gm,
    void* cos_gm,
    void* sin_gm,
    void* q_rot_buf_gm,
    void* kv_layer_gm,
    void* kcode_gm,
    void* static_tables_gm,
    void* state_gm,
    void* cand_d_gm,
    void* cand_i_gm,
    void* attn_out_gm,
    void* qk_norm_gm,
    uint32_t alloc_seq_len,
    uint32_t max_tiles,
    uint32_t budget,
    uint32_t tail_base_tile,
    uint32_t include_cur,
    uint32_t is_bf16,
    float scale_val,
    float qk_norm_eps
);

extern "C" void launch_adamas_append_kcode(
    void* stream,
    void* k_rot_gm,
    void* kcode_gm,
    void* static_tables_gm,
    void* pos_gm,
    uint32_t max_tiles
);

extern "C" void launch_adamas_append_kcode_ex(
    void* stream,
    void* k_rot_gm,
    void* kcode_gm,
    void* static_tables_gm,
    void* pos_gm,
    uint32_t max_tiles,
    uint32_t is_bf16
);

extern "C" void pta_launch_adamas_sparse_sublayer(
    int32_t device_idx,
    void* qkv_gm,
    void* cos_gm,
    void* sin_gm,
    void* q_rot_buf_gm,
    void* kv_layer_gm,
    void* kcode_gm,
    void* static_tables_gm,
    void* pos_gm,
    void* cand_d_gm,
    void* cand_i_gm,
    void* attn_out_gm,
    uint32_t alloc_seq_len,
    uint32_t max_tiles,
    uint32_t budget,
    float scale_val
) {
    auto acl_stream = c10_npu::getCurrentNPUStream(device_idx).stream(false);
    at_npu::native::OpCommand::RunOpApiV2("AdamasSparseSublayer", [=]() -> int {
        launch_adamas_sparse_sublayer(
            acl_stream,
            qkv_gm,
            cos_gm,
            sin_gm,
            q_rot_buf_gm,
            kv_layer_gm,
            kcode_gm,
            static_tables_gm,
            pos_gm,
            cand_d_gm,
            cand_i_gm,
            attn_out_gm,
            alloc_seq_len,
            max_tiles,
            budget,
            scale_val
        );
        return 0;
    });
}

extern "C" void pta_launch_adamas_sparse_sublayer_ex(
    int32_t device_idx,
    void* qkv_gm,
    void* cos_gm,
    void* sin_gm,
    void* q_rot_buf_gm,
    void* kv_layer_gm,
    void* kcode_gm,
    void* static_tables_gm,
    void* state_gm,
    void* cand_d_gm,
    void* cand_i_gm,
    void* attn_out_gm,
    uint32_t alloc_seq_len,
    uint32_t max_tiles,
    uint32_t budget,
    uint32_t tail_base_tile,
    uint32_t include_cur,
    uint32_t is_bf16,
    float scale_val
) {
    auto acl_stream = c10_npu::getCurrentNPUStream(device_idx).stream(false);
    at_npu::native::OpCommand::RunOpApiV2("AdamasSparseSublayerEx", [=]() -> int {
        launch_adamas_sparse_sublayer_ex(
            acl_stream,
            qkv_gm,
            cos_gm,
            sin_gm,
            q_rot_buf_gm,
            kv_layer_gm,
            kcode_gm,
            static_tables_gm,
            state_gm,
            cand_d_gm,
            cand_i_gm,
            attn_out_gm,
            alloc_seq_len,
            max_tiles,
            budget,
            tail_base_tile,
            include_cur,
            is_bf16,
            scale_val
        );
        return 0;
    });
}

extern "C" void pta_launch_adamas_sparse_sublayer_qk(
    int32_t device_idx,
    void* qkv_gm,
    void* cos_gm,
    void* sin_gm,
    void* q_rot_buf_gm,
    void* kv_layer_gm,
    void* kcode_gm,
    void* static_tables_gm,
    void* state_gm,
    void* cand_d_gm,
    void* cand_i_gm,
    void* attn_out_gm,
    void* qk_norm_gm,
    uint32_t alloc_seq_len,
    uint32_t max_tiles,
    uint32_t budget,
    uint32_t tail_base_tile,
    uint32_t include_cur,
    uint32_t is_bf16,
    float scale_val,
    float qk_norm_eps
) {
    auto acl_stream = c10_npu::getCurrentNPUStream(device_idx).stream(false);
    at_npu::native::OpCommand::RunOpApiV2("AdamasSparseSublayerQK", [=]() -> int {
        launch_adamas_sparse_sublayer_qk(
            acl_stream,
            qkv_gm,
            cos_gm,
            sin_gm,
            q_rot_buf_gm,
            kv_layer_gm,
            kcode_gm,
            static_tables_gm,
            state_gm,
            cand_d_gm,
            cand_i_gm,
            attn_out_gm,
            qk_norm_gm,
            alloc_seq_len,
            max_tiles,
            budget,
            tail_base_tile,
            include_cur,
            is_bf16,
            scale_val,
            qk_norm_eps
        );
        return 0;
    });
}

extern "C" void pta_launch_adamas_append_kcode(
    int32_t device_idx,
    void* k_rot_gm,
    void* kcode_gm,
    void* static_tables_gm,
    void* pos_gm,
    uint32_t max_tiles
) {
    auto acl_stream = c10_npu::getCurrentNPUStream(device_idx).stream(false);
    at_npu::native::OpCommand::RunOpApiV2("AdamasAppendKCode", [=]() -> int {
        launch_adamas_append_kcode(
            acl_stream,
            k_rot_gm,
            kcode_gm,
            static_tables_gm,
            pos_gm,
            max_tiles
        );
        return 0;
    });
}

extern "C" void pta_launch_adamas_append_kcode_ex(
    int32_t device_idx,
    void* k_rot_gm,
    void* kcode_gm,
    void* static_tables_gm,
    void* pos_gm,
    uint32_t max_tiles,
    uint32_t is_bf16
) {
    auto acl_stream = c10_npu::getCurrentNPUStream(device_idx).stream(false);
    at_npu::native::OpCommand::RunOpApiV2("AdamasAppendKCodeEx", [=]() -> int {
        launch_adamas_append_kcode_ex(
            acl_stream,
            k_rot_gm,
            kcode_gm,
            static_tables_gm,
            pos_gm,
            max_tiles,
            is_bf16
        );
        return 0;
    });
}
