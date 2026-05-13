
#include "dcn_v2.h"
#include <ATen/ATen.h>

// GPU-only build for the PyTorch 1.7 environment used by this project.
at::Tensor dcn_v2_cpu_forward(const at::Tensor& input, const at::Tensor& weight,
                               const at::Tensor& bias, const at::Tensor& offset,
                               const at::Tensor& mask, int kernel_h, int kernel_w,
                               int stride_h, int stride_w, int pad_h, int pad_w,
                               int dilation_h, int dilation_w, int deformable_group) {
    AT_ERROR("CPU implementation not available. Please use CUDA.");
}

std::vector<at::Tensor> dcn_v2_cpu_backward(const at::Tensor& input, const at::Tensor& weight,
                                             const at::Tensor& bias, const at::Tensor& offset,
                                             const at::Tensor& mask, const at::Tensor& grad_output,
                                             int kernel_h, int kernel_w, int stride_h, int stride_w,
                                             int pad_h, int pad_w, int dilation_h, int dilation_w,
                                             int deformable_group) {
    AT_ERROR("CPU implementation not available. Please use CUDA.");
}

std::tuple<at::Tensor, at::Tensor> dcn_v2_psroi_pooling_cpu_forward(
    const at::Tensor& input, const at::Tensor& bbox, const at::Tensor& trans,
    const int no_trans, const float spatial_scale, const int output_dim,
    const int group_size, const int pooled_size, const int part_size,
    const int sample_per_part, const float trans_std) {
    AT_ERROR("CPU implementation not available. Please use CUDA.");
}

std::tuple<at::Tensor, at::Tensor> dcn_v2_psroi_pooling_cpu_backward(
    const at::Tensor& out_grad, const at::Tensor& input, const at::Tensor& bbox,
    const at::Tensor& trans, const at::Tensor& top_count,
    const int no_trans, const float spatial_scale, const int output_dim,
    const int group_size, const int pooled_size, const int part_size,
    const int sample_per_part, const float trans_std) {
    AT_ERROR("CPU implementation not available. Please use CUDA.");
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("dcn_v2_forward", &dcn_v2_forward, "dcn_v2_forward");
  m.def("dcn_v2_backward", &dcn_v2_backward, "dcn_v2_backward");
  m.def("dcn_v2_psroi_pooling_forward", &dcn_v2_psroi_pooling_forward, "dcn_v2_psroi_pooling_forward");
  m.def("dcn_v2_psroi_pooling_backward", &dcn_v2_psroi_pooling_backward, "dcn_v2_psroi_pooling_backward");
}
