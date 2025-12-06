#pragma once
#include "cuda/include/Ops.h"
#include <torch/torch.h>
class FullyFusedProjection
    : public torch::autograd::Function<FullyFusedProjection> {

  public:
    // Projects Gaussians to 2D
    static std::tuple<
        torch::Tensor,
        torch::Tensor,
        torch::Tensor,
        torch::Tensor,
        torch::Tensor>
    forward(
        torch::autograd::AutogradContext *ctx,
        const torch::Tensor &means,    // [..., N, 3]
        const torch::Tensor &covars,   // [..., N, 6] or None
        const torch::Tensor &quats,    // [..., N, 4] or None
        const torch::Tensor &scales,   // [..., N, 3] or None
        const torch::Tensor &viewmats, // [..., C, 4, 4]
        const torch::Tensor &Ks,       // [..., C, 3, 3]
        int64_t width,
        int64_t height,
        float eps2d,
        float near_plane,
        float far_plane,
        float radius_clip,
        bool calc_compensations,
        const std::string &camera_model =
            "pinhole", // ["pinhole", "ortho", "fisheye", "ftheta"]
        const torch::optional<torch::Tensor> &opacities =
            torch::nullopt // [..., N] or None
    ) {
        TORCH_CHECK(
            camera_model != "ftheta",
            "ftheta camera is only supported via UT, please set with_ut=true "
            "in the rasterization()"
        );

        // Obtain camera model type
        gsplat::CameraModelType camera_model_type = gsplat::CameraModelType::PINHOLE;

        // "covars" and {"quats", "scales"} are mutually exclusive
        auto [radii, means2d, depths, conics, compensations] =
            gsplat::projection_ewa_3dgs_fused_fwd(
                means,
                covars,
                quats,
                scales,
                opacities.has_value() ? *opacities : torch::Tensor(),
                viewmats,
                Ks,
                width,
                height,
                eps2d,
                near_plane,
                far_plane,
                radius_clip,
                calc_compensations,
                camera_model_type
            );

        if (!calc_compensations) {
            compensations = torch::Tensor();
        }

        ctx->save_for_backward(
            {means,
             covars,
             quats,
             scales,
             viewmats,
             Ks,
             radii,
             conics,
             compensations}
        );
        ctx->saved_data["width"] = width;
        ctx->saved_data["height"] = height;
        ctx->saved_data["eps2d"] = eps2d;
        ctx->saved_data["camera_model_type"] = camera_model_type;

        return {radii, means2d, depths, conics, compensations};
    }

    static std::vector<torch::Tensor> backward(
        torch::autograd::AutogradContext *ctx,
        const std::vector<torch::Tensor> &grad_outputs
    ) {
        auto saved = ctx->get_saved_variables();
        auto means = saved[0], covars = saved[1], quats = saved[2];
        auto scales = saved[3], viewmats = saved[4], Ks = saved[5];
        auto radii = saved[6], conics = saved[7], compensations = saved[8];

        int64_t width = ctx->saved_data["width"].toInt();
        int64_t height = ctx->saved_data["height"].toInt();
        float eps2d = ctx->saved_data["eps2d"].toDouble();
        gsplat::CameraModelType camera_model_type = (gsplat::CameraModelType)ctx->saved_data["camera_model_type"].toInt();

        auto v_means2d = grad_outputs[1].contiguous();
        auto v_depths = grad_outputs[2].contiguous();
        auto v_conics = grad_outputs[3].contiguous();
        auto v_compensations = grad_outputs[4].defined()
                                   ? grad_outputs[4].contiguous()
                                   : torch::Tensor();

        auto [v_means, v_covars, v_quats, v_scales, v_viewmats] =
            gsplat::projection_ewa_3dgs_fused_bwd(
                means,
                covars,
                quats,
                scales,
                viewmats,
                Ks,
                width,
                height,
                eps2d,
                camera_model_type,
                radii,
                conics,
                compensations,
                v_means2d,
                v_depths,
                v_conics,
                v_compensations,
                ctx->needs_input_grad(4) // viewmats_requires_grad
            );

        if (!ctx->needs_input_grad(0))
            v_means = torch::Tensor();
        if (!ctx->needs_input_grad(1))
            v_covars = torch::Tensor();
        if (!ctx->needs_input_grad(2))
            v_quats = torch::Tensor();
        if (!ctx->needs_input_grad(3))
            v_scales = torch::Tensor();
        if (!ctx->needs_input_grad(4))
            v_viewmats = torch::Tensor();

        return {
            v_means,
            v_covars,
            v_quats,
            v_scales,
            v_viewmats,
            torch::Tensor(),
            torch::Tensor(),
            torch::Tensor(),
            torch::Tensor(),
            torch::Tensor(),
            torch::Tensor(),
            torch::Tensor(),
            torch::Tensor(),
            torch::Tensor(),
            torch::Tensor()
        };
    }
};