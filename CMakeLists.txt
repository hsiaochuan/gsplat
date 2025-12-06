cmake_minimum_required(VERSION 3.2)
project(lisplat)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_ARCHITECTURES 60)
set(CMAKE_BUILD_TYPE "RELEASE")
set(CMAKE_CUDA_COMPILER /usr/local/cuda/bin/nvcc)


# Add Torch to the project
set(TORCH_CUDA_ARCH_LIST 6.0)
set(Torch_DIR /home/hsiaochuan/program/anaconda3/envs/gsplat-offical/lib/python3.8/site-packages/torch/share/cmake/Torch/)
find_package(Torch REQUIRED QUIET)

set(GSPLAT_SOURCES
        gsplat/cuda/csrc/SphericalHarmonicsCUDA.cu
        gsplat/cuda/csrc/SphericalHarmonics.cpp
        gsplat/cuda/csrc/RelocationCUDA.cu
        gsplat/cuda/csrc/Relocation.cpp
        gsplat/cuda/csrc/RasterizeToPixelsFromWorld3DGSFwd.cu
        gsplat/cuda/csrc/RasterizeToPixelsFromWorld3DGSBwd.cu
        gsplat/cuda/csrc/RasterizeToPixels3DGSFwd.cu
        gsplat/cuda/csrc/RasterizeToPixels3DGSBwd.cu
        gsplat/cuda/csrc/RasterizeToPixels2DGSFwd.cu
        gsplat/cuda/csrc/RasterizeToPixels2DGSBwd.cu
        gsplat/cuda/csrc/RasterizeToIndices3DGS.cu
        gsplat/cuda/csrc/RasterizeToIndices2DGS.cu
        gsplat/cuda/csrc/Rasterization.cpp
        gsplat/cuda/csrc/QuatScaleToCovarCUDA.cu
        gsplat/cuda/csrc/QuatScaleToCovar.cpp
        gsplat/cuda/csrc/ProjectionUT3DGSFused.cu
        gsplat/cuda/csrc/ProjectionEWASimple.cu
        gsplat/cuda/csrc/ProjectionEWA3DGSPacked.cu
        gsplat/cuda/csrc/ProjectionEWA3DGSFused.cu
        gsplat/cuda/csrc/Projection2DGSPacked.cu
        gsplat/cuda/csrc/Projection2DGSFused.cu
        gsplat/cuda/csrc/Projection.cpp
        gsplat/cuda/csrc/NullCUDA.cu
        gsplat/cuda/csrc/Null.cpp
        gsplat/cuda/csrc/IntersectTile.cu
        gsplat/cuda/csrc/Intersect.cpp
        gsplat/cuda/csrc/AdamCUDA.cu
        gsplat/cuda/csrc/Adam.cpp
)
include_directories(
        gsplat)
find_package(Boost REQUIRED COMPONENTS filesystem program_options)
add_executable(gsplat_exe
        ${GSPLAT_SOURCES}
        examples/simple_trainer.cpp
)
target_link_libraries(gsplat_exe ${TORCH_LIBRARIES} ${Boost_LIBRARIES})
