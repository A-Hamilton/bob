// Expand a disjoint Bob array/radial solid in copy-major, triangle-corner order.
// Each row-major 3x4 transform is a rigid rotation followed by a translation.
extern "C" __global__ void pattern_expand(const float3 *vertices, const float3 *normals,
                                          unsigned corners, const double *transforms,
                                          unsigned total, float *points, float *directions) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const double *row = transforms + 12 * (i / corners);
    float3 p = vertices[i % corners], n = normals[i % corners];
#pragma unroll
    for (unsigned a = 0; a < 3; ++a, row += 4) {
        points[3 * i + a] = float(row[0] * p.x + row[1] * p.y + row[2] * p.z + row[3]);
        directions[3 * i + a] = float(row[0] * n.x + row[1] * n.y + row[2] * n.z);
    }
}
