#pragma once

#include "cuda_device.h"
#include "mesh_csg.h"

namespace bob_mesh {
// Mirror the pointer layout in mesh_build.cuh. The per-operation CUDA
// context owns inputs and all temporaries until the result is copied back.
struct Operand {
    CUdeviceptr v, f, edges, offsets, inside, hits;
    U nv, nf, ne, nh;
};
struct Result {
    CUdeviceptr verts, faces;
    U nv, nf, large_loops;
};
U scanDevice(bob_cuda::Device &d, CUdeviceptr counts, U n);

Operand prepareDevice(bob_cuda::Device &d, const double *xyz, U n);
void query(bob_cuda::Device &d, Stats &stats, Operand *operands);
void downloadQuery(const Operand *operands, Query &out);
bool assembleDevice(bob_cuda::Device &d, const Operand *inputs, U op, Result &out);
void validateDevice(bob_cuda::Device &d, CUdeviceptr verts, U nv, CUdeviceptr faces, U nf,
                    Mesh &out);
} // namespace bob_mesh
