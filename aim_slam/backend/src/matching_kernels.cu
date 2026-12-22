#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <vector>
#include <cuda_fp16.h>
#include <cuda_runtime.h>


#include <ATen/ATen.h>
#include <ATen/NativeFunctions.h>
#include <ATen/Parallel.h>

#define BLOCK 16

__forceinline__ __device__ void clamp(float& x, const float min, const float max) {
  x = fmin(fmax(x, min), max);
}


__global__ void iter_proj_kernel(
    const torch::PackedTensorAccessor32<float,4,torch::RestrictPtrTraits> rays_img,
    const torch::PackedTensorAccessor32<float,3,torch::RestrictPtrTraits> pts_3d_norm,
    const torch::PackedTensorAccessor32<float,3,torch::RestrictPtrTraits> p_init,
    torch::PackedTensorAccessor32<float,3,torch::RestrictPtrTraits> p_new,
    torch::PackedTensorAccessor32<bool,2,torch::RestrictPtrTraits> converged,
    const int max_iter,
    const float lambda_init,
    const float cost_thresh
    )
{
    /*
      - rays_img: pointcloud X11 (query frame to match) normalized onto the unit sphere as a ray image (3 channels) + its x/y image gradients (3+3=6 channels)
      - pts_3d_norm: normalized 3D pointcloud X21 (reference target keyframe)
      - p_init: initial match (u,v) coordinates
      - p_new : final match (u,v) coordinates
      - converged: whether the match converged
    */

  // batch index: for indexing the tensors in each parallel thread
  //  - b: batch (1 in practice)
  //  - n: index over the h x w dimension flattened to 1D (N = h*w)
  //  => used as [b][n]
  const uint64_t n = blockIdx.x * blockDim.x + threadIdx.x;
  const uint64_t b = blockIdx.y;

  const int h = rays_img.size(1);
  const int w = rays_img.size(2);
  const int c = rays_img.size(3); // 9

  // Initial match pixel coordinates
  float u = p_init[b][n][0];
  float v = p_init[b][n][1];

  // Clamp init if outisde
  clamp(u, 1, w-2);
  clamp(v, 1, h-2);

  // Setup rays and gradients
  float r[3];
  float gx[3];
  float gy[3];
  float err[3];

  float lambda = lambda_init;

  // Main iteration loop
  for (int i=0; i<max_iter; i++) {

    // Bilinear interpolation
    //  => since u,v computed during optimization can be fractional

    // Integer pixel (rounded down)
    int u11 = static_cast<int>(floor(u));
    int v11 = static_cast<int>(floor(v));

    // Fractional offset from the integer pixel
    float du = u - static_cast<float>(u11);
    float dv = v - static_cast<float>(v11);

    // Weights for the weighted sum, computed from the offsets
    //  - Clamping always ensures full bilinear is fine to calculate
    float w11 = du * dv; // top left
    float w12 = (1.0-du) * dv; // top right
    float w21 = du * (1.0-dv); // bottom left
    float w22 = (1.0-du) * (1.0-dv); // bottom right

    // NOTE: Pixels are opposite the area calc!
    float const* r11 = &rays_img[b][v11+1][u11+1][0]; // bottom right
    float const* r12 = &rays_img[b][v11+1][u11][0]; // bottom left
    float const* r21 = &rays_img[b][v11][u11+1][0]; // top right
    float const* r22 = &rays_img[b][v11][u11][0]; // top left

    // Compute the ray and its x/y gradients via the weighted sum
    //  - weighted sum over the neighboring integer pixels
    //  - gx, gy: gradients (= Jacobian)
    #pragma unroll
    for (int j=0; j<3; j++) {
      r[j] = w11*r11[j] + w12*r12[j] + w21*r21[j] + w22*r22[j];
    }
    #pragma unroll
    for (int j=3; j<6; j++) {
      gx[j-3] = w11*r11[j] + w12*r12[j] + w21*r21[j] + w22*r22[j];
    }
    #pragma unroll
    for (int j=6; j<9; j++) {
      gy[j-6] = w11*r11[j] + w12*r12[j] + w21*r21[j] + w22*r22[j];
    }

    // Normalize the ray to unit length
    float r_norm = sqrtf(r[0]*r[0] + r[1]*r[1] + r[2]*r[2]);
    float r_norm_inv = 1.0/r_norm;
    #pragma unroll
    for (int j=0; j<3; j++) {
      r[j] *= r_norm_inv;
    }

    // Calculate error: for x, y, z
    #pragma unroll
    for (int j=0; j<3; j++) {
      // error residual = (interpolated ray) - (normalized point from the previous keyframe)
      err[j] = r[j] - pts_3d_norm[b][n][j];
    }
    
    // cost = squared norm of the error
    float cost = err[0]*err[0] + err[1]*err[1] + err[2]*err[2];
    // printf("err[0]: %f, err[1]: %f, err[2]: %f\n", err[0], err[1], err[2]);

    // Setup system
    //  J = dr/dp(u,v) 
    //    = [dr_x/du  dr_x/dv;
    //      [dr_y/du  dr_y/dv;
    //      [dr_z/du  dr_z/dv]
    //
    //    = [gx gy] (3x2)

    // J^T J = (2x3) x (3x2) = (2x2) matrix
    //  = [A00  A01;
    //     A01  A11]
    float A00 = gx[0]*gx[0] + gx[1]*gx[1] + gx[2]*gx[2];
    float A01 = gx[0]*gy[0] + gx[1]*gy[1] + gx[2]*gy[2];
    float A11 = gy[0]*gy[0] + gy[1]*gy[1] + gy[2]*gy[2];
    
    // - J^T r
    float b0 = - (err[0]*gx[0] + err[1]*gx[1] + err[2]*gx[2]);
    float b1 = - (err[0]*gy[0] + err[1]*gy[1] + err[2]*gy[2]);
    
    // LM diagonal
    //  => add lambda * I (diagonal only)
    A00 += lambda;
    A11 += lambda;

    // Solve system
    //  => solved analytically (closed form) instead of computing the inverse
    float det_inv = 1.0/(A00*A11 - A01*A01);
    float delta_u = det_inv * ( A11*b0 - A01*b1);
    float delta_v = det_inv * (-A01*b0 + A00*b1);


    // printf("delta u,v: %f, %f\n", (delta_u, delta_v));

    // Get new pixel
    float u_new = u + delta_u;
    float v_new = v + delta_v;
    clamp(u_new, 1, w-2);
    clamp(v_new, 1, h-2);


    // Test new cost
    u11 = static_cast<int>(floor(u_new));
    v11 = static_cast<int>(floor(v_new));
    du = u_new - u11;
    dv = v_new - v11;

    w11 = du * dv; // top left
    w12 = (1.0-du) * dv; // top right
    w21 = du * (1.0-dv); // bottom left
    w22 = (1.0-du) * (1.0-dv); // bottom right

    // NOTE: Pixels are opposite the area calc!
    r11 = &rays_img[b][v11+1][u11+1][0]; // bottom right
    r12 = &rays_img[b][v11+1][u11][0]; // bottom left
    r21 = &rays_img[b][v11][u11+1][0]; // top right
    r22 = &rays_img[b][v11][u11][0]; // top left

    #pragma unroll
    for (int j=0; j<3; j++) {
      r[j] = w11*r11[j] + w12*r12[j] + w21*r21[j] + w22*r22[j];
    }
    r_norm = sqrtf(r[0]*r[0] + r[1]*r[1] + r[2]*r[2]);
    r_norm_inv = 1.0/r_norm;
    #pragma unroll
    for (int j=0; j<3; j++) {
      r[j] *= r_norm_inv;
    }
    // Calculate error
    #pragma unroll
    for (int j=0; j<3; j++) {
      err[j] = r[j] - pts_3d_norm[b][n][j];
    }
    float new_cost = err[0]*err[0] + err[1]*err[1] + err[2]*err[2];

    // Update pixel and lambda
    if (new_cost < cost) {
      u = u_new;
      v = v_new;
      lambda *= 0.1;
      converged[b][n] = new_cost < cost_thresh;
    }
    else {
      lambda *= 10.0;
      converged[b][n] = cost < cost_thresh;
    }

  }

  p_new[b][n][0] = u;
  p_new[b][n][1] = v;


}



std::vector<torch::Tensor> iter_proj_cuda(
    torch::Tensor rays_img_with_grad,
    torch::Tensor pts_3d_norm,
    torch::Tensor p_init,
    const int max_iter,
    const float lambda_init,
    const float cost_thresh)
{
  // b = 1
  const auto batch_size = p_init.size(0);
  
  // h x w (total number of pixels)
  const auto n = p_init.size(1);

  const dim3 blocks((n + BLOCK - 1) / BLOCK, 
                    batch_size);
  
  const dim3 threads(BLOCK);

  auto opts = p_init.options();

  // New match result: uv in rays_with_grad_img => uv in pts3d_norm
  torch::Tensor p_new = torch::zeros(
    {batch_size, n, 2}, opts);

  auto opts_bool = opts.dtype(torch::kBool);

  // Validity of each match (converged or not)
  torch::Tensor converged = torch::zeros(
    {batch_size, n}, opts_bool);

  iter_proj_kernel<<<blocks, threads>>>(
    rays_img_with_grad.packed_accessor32<float,4,torch::RestrictPtrTraits>(),
    pts_3d_norm.packed_accessor32<float,3,torch::RestrictPtrTraits>(),
    p_init.packed_accessor32<float,3,torch::RestrictPtrTraits>(),
    p_new.packed_accessor32<float,3,torch::RestrictPtrTraits>(),
    converged.packed_accessor32<bool,2,torch::RestrictPtrTraits>(),
    max_iter,
    lambda_init,
    cost_thresh
  );

  return {p_new, converged};

}
