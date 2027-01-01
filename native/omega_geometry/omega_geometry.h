#ifndef OMEGA_GEOMETRY_H
#define OMEGA_GEOMETRY_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    double* vertices;      // 3 * num_vertices (f64, Z-up, metres)
    uint32_t num_vertices;
    uint32_t* indices;     // 3 * num_triangles
    uint32_t num_triangles;
    int32_t* face_slots;   // num_triangles material slot indices
    int32_t status;        // 0 = OK, 1 = EMPTY, <0 = ERROR
    char error_msg[256];
} OmegaMeshBuffer;

// CSG operations: op = 0 (union), 1 (difference), 2 (intersect)
OmegaMeshBuffer* omega_csg_op(
    const double* verts_a, uint32_t num_verts_a,
    const uint32_t* idx_a, uint32_t num_tris_a,
    const int32_t* slots_a,
    const double* verts_b, uint32_t num_verts_b,
    const uint32_t* idx_b, uint32_t num_tris_b,
    const int32_t* slots_b,
    int32_t op,
    uint32_t max_triangles
);

void omega_mesh_free(OmegaMeshBuffer* buf);

// Validate topology & compute signed volume
typedef struct {
    int32_t is_watertight;
    int32_t is_manifold;
    int32_t is_consistently_oriented;
    uint32_t boundary_edges;
    uint32_t non_manifold_edges;
    uint32_t degenerate_triangles;
    uint32_t connected_components;
    double signed_volume;
    double surface_area;
    double aabb_min[3];
    double aabb_max[3];
} OmegaTopologyReport;

int32_t omega_validate_mesh(
    const double* verts, uint32_t num_verts,
    const uint32_t* indices, uint32_t num_tris,
    OmegaTopologyReport* out_report
);

#ifdef __cplusplus
}
#endif

#endif // OMEGA_GEOMETRY_H
