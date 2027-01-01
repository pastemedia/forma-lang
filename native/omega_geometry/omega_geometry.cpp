#include "omega_geometry.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <queue>
#include <stdexcept>
#include <unordered_map>
#include <tuple>
#include <utility>
#include <vector>

namespace {

constexpr double EPS = 1e-10;
constexpr double WELD_EPS = 1e-8;
constexpr int MAX_BSP_DEPTH = 128;
constexpr double MAX_COORD = 1e9;

struct Vec3 {
    double x, y, z;
    Vec3() : x(0), y(0), z(0) {}
    Vec3(double x_, double y_, double z_) : x(x_), y(y_), z(z_) {}
    Vec3 operator+(const Vec3& o) const { return {x + o.x, y + o.y, z + o.z}; }
    Vec3 operator-(const Vec3& o) const { return {x - o.x, y - o.y, z - o.z}; }
    Vec3 operator*(double s) const { return {x * s, y * s, z * s}; }
    Vec3 operator/(double s) const { return {x / s, y / s, z / s}; }
    double dot(const Vec3& o) const { return x * o.x + y * o.y + z * o.z; }
    Vec3 cross(const Vec3& o) const {
        return {y * o.z - z * o.y, z * o.x - x * o.z, x * o.y - y * o.x};
    }
    double norm2() const { return x * x + y * y + z * z; }
    double norm() const { return std::sqrt(norm2()); }
    Vec3 normalized() const {
        double n = norm();
        return n > 0.0 ? (*this) / n : Vec3(0, 0, 0);
    }
};

struct Plane {
    Vec3 normal;
    double w;
    Plane() : normal(0, 0, 1), w(0) {}
    Plane(const Vec3& n, double w_) : normal(n), w(w_) {}

    static bool fromPoints(const Vec3& a, const Vec3& b, const Vec3& c, Plane& out) {
        Vec3 n = (b - a).cross(c - a);
        double len = n.norm();
        if (len < 1e-22) return false;
        n = n / len;
        out = Plane(n, n.dot(a));
        return true;
    }

    void flip() {
        normal = normal * -1.0;
        w = -w;
    }
};

struct Polygon {
    std::vector<Vec3> verts;
    Plane plane;
    int32_t slot;

    void flip() {
        std::reverse(verts.begin(), verts.end());
        plane.flip();
    }
};

enum Classify { COPLANAR = 0, FRONT = 1, BACK = 2, SPANNING = 3 };

void splitPolygon(
    const Plane& plane,
    const Polygon& poly,
    std::vector<Polygon>& coplanarFront,
    std::vector<Polygon>& coplanarBack,
    std::vector<Polygon>& front,
    std::vector<Polygon>& back
) {
    int polygonType = 0;
    std::vector<int> types(poly.verts.size());
    for (size_t i = 0; i < poly.verts.size(); ++i) {
        double t = plane.normal.dot(poly.verts[i]) - plane.w;
        int type = (t < -EPS) ? BACK : (t > EPS) ? FRONT : COPLANAR;
        polygonType |= type;
        types[i] = type;
    }

    switch (polygonType) {
        case COPLANAR:
            if (plane.normal.dot(poly.plane.normal) > 0.0) {
                coplanarFront.push_back(poly);
            } else {
                coplanarBack.push_back(poly);
            }
            break;
        case FRONT:
            front.push_back(poly);
            break;
        case BACK:
            back.push_back(poly);
            break;
        case SPANNING: {
            std::vector<Vec3> f, b;
            size_t n = poly.verts.size();
            for (size_t i = 0; i < n; ++i) {
                size_t j = (i + 1) % n;
                int ti = types[i], tj = types[j];
                const Vec3& vi = poly.verts[i];
                const Vec3& vj = poly.verts[j];
                if (ti != BACK) f.push_back(vi);
                if (ti != FRONT) b.push_back(vi);
                if ((ti | tj) == SPANNING) {
                    double denom = plane.normal.dot(vj - vi);
                    double t = (std::abs(denom) > 1e-18)
                                   ? (plane.w - plane.normal.dot(vi)) / denom
                                   : 0.5;
                    t = std::max(0.0, std::min(1.0, t));
                    Vec3 v = vi + (vj - vi) * t;
                    f.push_back(v);
                    b.push_back(v);
                }
            }
            if (f.size() >= 3) {
                Polygon fp;
                fp.verts = std::move(f);
                fp.plane = poly.plane;
                fp.slot = poly.slot;
                front.push_back(std::move(fp));
            }
            if (b.size() >= 3) {
                Polygon bp;
                bp.verts = std::move(b);
                bp.plane = poly.plane;
                bp.slot = poly.slot;
                back.push_back(std::move(bp));
            }
            break;
        }
    }
}

struct BSPNode {
    bool hasPlane = false;
    Plane plane;
    std::unique_ptr<BSPNode> front;
    std::unique_ptr<BSPNode> back;
    std::vector<Polygon> polygons;

    void build(const std::vector<Polygon>& polys, int depth = 0, size_t maxPolys = 2000000) {
        if (polys.empty()) return;
        if (depth > MAX_BSP_DEPTH) {
            throw std::runtime_error("BSP tree exceeded maximum recursion depth");
        }
        if (polys.size() > maxPolys) {
            throw std::runtime_error("CSG exceeded polygon budget during BSP build");
        }
        if (!hasPlane) {
            // Pick a balanced splitter from sample to avoid worst-case O(N^2) trees
            size_t bestIdx = 0;
            if (polys.size() > 8 && depth < 64) {
                size_t step = std::max<size_t>(1, polys.size() / 16);
                bestIdx = (polys.size() / 2);
                size_t bestScore = std::numeric_limits<size_t>::max();
                for (size_t s = 0; s < polys.size(); s += step) {
                    const Plane& cand = polys[s].plane;
                    size_t fc = 0, bc = 0, sc = 0;
                    for (size_t k = 0; k < polys.size(); k += step) {
                        int pt = 0;
                        for (const auto& v : polys[k].verts) {
                            double d = cand.normal.dot(v) - cand.w;
                            pt |= (d < -EPS) ? BACK : (d > EPS) ? FRONT : COPLANAR;
                        }
                        if (pt == FRONT) ++fc;
                        else if (pt == BACK) ++bc;
                        else if (pt == SPANNING) ++sc;
                    }
                    size_t diff = fc > bc ? (fc - bc) : (bc - fc);
                    size_t score = diff + sc * 2;
                    if (score < bestScore) {
                        bestScore = score;
                        bestIdx = s;
                    }
                }
            }
            plane = polys[bestIdx].plane;
            hasPlane = true;
        }

        std::vector<Polygon> fList, bList;
        for (const auto& p : polys) {
            splitPolygon(plane, p, polygons, polygons, fList, bList);
            if (polygons.size() + fList.size() + bList.size() > maxPolys) {
                throw std::runtime_error("CSG exceeded polygon budget during BSP split");
            }
        }
        if (!fList.empty()) {
            if (!front) front = std::make_unique<BSPNode>();
            front->build(fList, depth + 1, maxPolys);
        }
        if (!bList.empty()) {
            if (!back) back = std::make_unique<BSPNode>();
            back->build(bList, depth + 1, maxPolys);
        }
    }

    void invert() {
        for (auto& p : polygons) p.flip();
        if (hasPlane) plane.flip();
        if (front) front->invert();
        if (back) back->invert();
        std::swap(front, back);
    }

    std::vector<Polygon> clipPolygons(const std::vector<Polygon>& polys, size_t maxPolys = 2000000) const {
        if (!hasPlane) return polys;
        std::vector<Polygon> fList, bList;
        for (const auto& p : polys) {
            splitPolygon(plane, p, fList, bList, fList, bList);
            if (fList.size() + bList.size() > maxPolys) {
                throw std::runtime_error("CSG exceeded polygon budget during BSP clipping");
            }
        }
        if (front) fList = front->clipPolygons(fList, maxPolys);
        if (back) {
            bList = back->clipPolygons(bList, maxPolys);
        } else {
            bList.clear();
        }
        if (fList.size() + bList.size() > maxPolys) {
            throw std::runtime_error("CSG exceeded polygon budget during BSP clipping");
        }
        fList.insert(fList.end(), bList.begin(), bList.end());
        return fList;
    }

    void clipTo(const BSPNode& other, size_t maxPolys = 2000000) {
        polygons = other.clipPolygons(polygons, maxPolys);
        if (front) front->clipTo(other, maxPolys);
        if (back) back->clipTo(other, maxPolys);
    }

    void collectPolygons(std::vector<Polygon>& out) const {
        out.insert(out.end(), polygons.begin(), polygons.end());
        if (front) front->collectPolygons(out);
        if (back) back->collectPolygons(out);
    }
};

struct Tri {
    uint32_t a, b, c;
    int32_t slot;
};

struct QuantKey {
    int64_t x, y, z;
    bool operator==(const QuantKey& o) const { return x == o.x && y == o.y && z == o.z; }
};

struct QuantHash {
    size_t operator()(const QuantKey& k) const {
        uint64_t h = 1469598103934665603ULL;
        auto mix = [&](int64_t v) {
            h ^= static_cast<uint64_t>(v);
            h *= 1099511628211ULL;
        };
        mix(k.x); mix(k.y); mix(k.z);
        return static_cast<size_t>(h);
    }
};

uint32_t weldVertex(
    const Vec3& v,
    std::vector<Vec3>& uniqueVerts,
    std::unordered_map<QuantKey, std::vector<uint32_t>, QuantHash>& grid
) {
    const double cell = WELD_EPS * 2.0;
    int64_t gx = static_cast<int64_t>(std::floor(v.x / cell));
    int64_t gy = static_cast<int64_t>(std::floor(v.y / cell));
    int64_t gz = static_cast<int64_t>(std::floor(v.z / cell));

    for (int64_t dx = -1; dx <= 1; ++dx) {
        for (int64_t dy = -1; dy <= 1; ++dy) {
            for (int64_t dz = -1; dz <= 1; ++dz) {
                auto it = grid.find({gx + dx, gy + dy, gz + dz});
                if (it != grid.end()) {
                    for (uint32_t idx : it->second) {
                        if ((uniqueVerts[idx] - v).norm2() <= WELD_EPS * WELD_EPS) {
                            return idx;
                        }
                    }
                }
            }
        }
    }
    uint32_t id = static_cast<uint32_t>(uniqueVerts.size());
    uniqueVerts.push_back(v);
    grid[{gx, gy, gz}].push_back(id);
    return id;
}

// Resolve T-junctions by splitting any triangle edge that passes through another vertex.
// Returns false if maxTris budget is exceeded before convergence.
bool resolveTJunctions(const std::vector<Vec3>& verts, std::vector<Tri>& tris, uint32_t maxTris) {
    const double tol = 2e-8;
    const double tol2 = tol * tol;

    std::vector<Tri> result;
    result.reserve(tris.size() * 2);

    std::vector<Tri> work = std::move(tris);
    size_t passes = 0;
    bool budgetExceeded = false;
    while (!work.empty() && passes < 64) {
        ++passes;
        std::vector<Tri> nextWork;
        bool anySplit = false;

        for (const auto& t : work) {
            uint32_t e[3][2] = {{t.a, t.b}, {t.b, t.c}, {t.c, t.a}};
            uint32_t opp[3] = {t.c, t.a, t.b};
            bool splitDone = false;

            for (int ei = 0; ei < 3; ++ei) {
                uint32_t u = e[ei][0];
                uint32_t v = e[ei][1];
                const Vec3& p0 = verts[u];
                const Vec3& p1 = verts[v];
                Vec3 d = p1 - p0;
                double len2 = d.norm2();
                if (len2 < 1e-16) continue;

                double minX = std::min(p0.x, p1.x) - tol, maxX = std::max(p0.x, p1.x) + tol;
                double minY = std::min(p0.y, p1.y) - tol, maxY = std::max(p0.y, p1.y) + tol;
                double minZ = std::min(p0.z, p1.z) - tol, maxZ = std::max(p0.z, p1.z) + tol;

                // Find vertex strictly on segment (p0, p1) closest to midpoint
                int bestIdx = -1;
                double bestDistMid = 1e9;

                for (size_t k = 0; k < verts.size(); ++k) {
                    if (k == u || k == v || k == opp[ei]) continue;
                    const Vec3& p = verts[k];
                    if (p.x < minX || p.x > maxX || p.y < minY || p.y > maxY || p.z < minZ || p.z > maxZ) continue;
                    if ((p - p0).norm2() <= tol2 || (p - p1).norm2() <= tol2) continue;
                    double param = (p - p0).dot(d) / len2;
                    if (param <= 0.0 || param >= 1.0) continue;
                    Vec3 proj = p0 + d * param;
                    if ((p - proj).norm2() <= tol2) {
                        double dm = std::abs(param - 0.5);
                        if (dm < bestDistMid) {
                            bestDistMid = dm;
                            bestIdx = static_cast<int>(k);
                        }
                    }
                }

                if (bestIdx >= 0) {
                    uint32_t m = static_cast<uint32_t>(bestIdx);
                    if (result.size() + nextWork.size() + 2 <= maxTris) {
                        nextWork.push_back({u, m, opp[ei], t.slot});
                        nextWork.push_back({m, v, opp[ei], t.slot});
                        anySplit = true;
                        splitDone = true;
                        break;
                    }
                    budgetExceeded = true;
                    break;
                }
            }
            if (budgetExceeded) break;
            if (!splitDone) {
                result.push_back(t);
            }
        }
        if (budgetExceeded) return false;
        if (!anySplit) {
            work.clear();
            break;
        }
        work = std::move(nextWork);
    }
    for (const auto& t : work) result.push_back(t);

    // Deduplicate identical triangles and cancel opposing coplanar pairs
    auto canonTri = [](uint32_t a, uint32_t b, uint32_t c) -> std::tuple<uint32_t, uint32_t, uint32_t> {
        if (a <= b && a <= c) return {a, b, c};
        if (b <= a && b <= c) return {b, c, a};
        return {c, a, b};
    };
    std::map<std::tuple<uint32_t, uint32_t, uint32_t>, int> triCount;
    std::map<std::tuple<uint32_t, uint32_t, uint32_t>, int32_t> triSlot;
    for (const auto& t : result) {
        auto key = canonTri(t.a, t.b, t.c);
        auto rev = canonTri(t.a, t.c, t.b);
        if (triCount[rev] > 0) {
            triCount[rev]--;
        } else {
            triCount[key]++;
            triSlot[key] = t.slot;
        }
    }
    tris.clear();
    tris.reserve(result.size());
    for (const auto& kv : triCount) {
        if (kv.second > 0) {
            uint32_t a, b, c;
            std::tie(a, b, c) = kv.first;
            tris.push_back({a, b, c, triSlot[kv.first]});
        }
    }
    return true;
}

std::vector<Polygon> meshToPolygons(
    const double* verts, uint32_t numVerts,
    const uint32_t* indices, uint32_t numTris,
    const int32_t* slots
) {
    std::vector<Polygon> polys;
    polys.reserve(numTris);
    for (uint32_t i = 0; i < numTris; ++i) {
        uint32_t i0 = indices[i * 3 + 0];
        uint32_t i1 = indices[i * 3 + 1];
        uint32_t i2 = indices[i * 3 + 2];
        if (i0 >= numVerts || i1 >= numVerts || i2 >= numVerts) continue;
        Vec3 a(verts[i0 * 3], verts[i0 * 3 + 1], verts[i0 * 3 + 2]);
        Vec3 b(verts[i1 * 3], verts[i1 * 3 + 1], verts[i1 * 3 + 2]);
        Vec3 c(verts[i2 * 3], verts[i2 * 3 + 1], verts[i2 * 3 + 2]);
        Plane pl;
        if (!Plane::fromPoints(a, b, c, pl)) continue;
        Polygon p;
        p.verts = {a, b, c};
        p.plane = pl;
        p.slot = slots ? slots[i] : 0;
        polys.push_back(std::move(p));
    }
    return polys;
}

} // namespace

extern "C" {

OmegaMeshBuffer* omega_csg_op(
    const double* verts_a, uint32_t num_verts_a,
    const uint32_t* idx_a, uint32_t num_tris_a,
    const int32_t* slots_a,
    const double* verts_b, uint32_t num_verts_b,
    const uint32_t* idx_b, uint32_t num_tris_b,
    const int32_t* slots_b,
    int32_t op,
    uint32_t max_triangles
) {
    auto* out = new OmegaMeshBuffer();
    std::memset(out, 0, sizeof(OmegaMeshBuffer));

    try {
        if (!verts_a || !idx_a || !verts_b || !idx_b) {
            out->status = -1;
            std::snprintf(out->error_msg, sizeof(out->error_msg), "Null mesh buffer passed to CSG");
            return out;
        }
        if (op < 0 || op > 2) {
            out->status = -2;
            std::snprintf(out->error_msg, sizeof(out->error_msg), "Invalid CSG operation code: %d", op);
            return out;
        }

        auto validateCoords = [](const double* verts, uint32_t count) -> bool {
            for (uint32_t i = 0; i < count * 3; ++i) {
                if (!std::isfinite(verts[i]) || std::abs(verts[i]) > MAX_COORD) {
                    return false;
                }
            }
            return true;
        };
        if (!validateCoords(verts_a, num_verts_a) || !validateCoords(verts_b, num_verts_b)) {
            out->status = -2;
            std::snprintf(out->error_msg, sizeof(out->error_msg), "Non-finite or out-of-range vertex coordinates in CSG input");
            return out;
        }

        const size_t maxPolys = std::max<size_t>(static_cast<size_t>(max_triangles) * 4, 65536);

        auto polysA = meshToPolygons(verts_a, num_verts_a, idx_a, num_tris_a, slots_a);
        auto polysB = meshToPolygons(verts_b, num_verts_b, idx_b, num_tris_b, slots_b);

        BSPNode a, b;
        a.build(polysA, 0, maxPolys);
        b.build(polysB, 0, maxPolys);

        if (op == 0) { // union
            a.clipTo(b, maxPolys);
            b.clipTo(a, maxPolys);
            b.invert();
            b.clipTo(a, maxPolys);
            b.invert();
            std::vector<Polygon> bp;
            b.collectPolygons(bp);
            a.build(bp, 0, maxPolys);
        } else if (op == 1) { // difference (A - B)
            a.invert();
            a.clipTo(b, maxPolys);
            b.clipTo(a, maxPolys);
            b.invert();
            b.clipTo(a, maxPolys);
            b.invert();
            std::vector<Polygon> bp;
            b.collectPolygons(bp);
            a.build(bp, 0, maxPolys);
            a.invert();
        } else if (op == 2) { // intersect (A & B)
            a.invert();
            b.clipTo(a, maxPolys);
            b.invert();
            a.clipTo(b, maxPolys);
            b.clipTo(a, maxPolys);
            std::vector<Polygon> bp;
            b.collectPolygons(bp);
            a.build(bp, 0, maxPolys);
            a.invert();
        }

        std::vector<Polygon> finalPolys;
        a.collectPolygons(finalPolys);

        std::vector<Vec3> uniqueVerts;
        std::unordered_map<QuantKey, std::vector<uint32_t>, QuantHash> grid;
        std::vector<Tri> tris;

        for (const auto& p : finalPolys) {
            if (p.verts.size() < 3) continue;
            uint32_t v0 = weldVertex(p.verts[0], uniqueVerts, grid);
            for (size_t i = 1; i + 1 < p.verts.size(); ++i) {
                uint32_t v1 = weldVertex(p.verts[i], uniqueVerts, grid);
                uint32_t v2 = weldVertex(p.verts[i + 1], uniqueVerts, grid);
                if (v0 == v1 || v1 == v2 || v2 == v0) continue;
                // Keep all non-identical-index triangles so T-junction stitching remains watertight
                if (tris.size() >= max_triangles) {
                    out->status = -3;
                    std::snprintf(out->error_msg, sizeof(out->error_msg), "CSG exceeded max_triangles budget (%u)", max_triangles);
                    return out;
                }
                tris.push_back({v0, v1, v2, p.slot});
            }
        }

        if (tris.empty()) {
            out->status = 1; // EMPTY solid
            return out;
        }

        if (!resolveTJunctions(uniqueVerts, tris, max_triangles)) {
            out->status = -3;
            std::snprintf(out->error_msg, sizeof(out->error_msg), "CSG T-junction repair exceeded max_triangles budget (%u)", max_triangles);
            return out;
        }

        // Remove any index-degenerate or zero-area triangles introduced during splitting
        std::vector<Tri> cleanTris;
        cleanTris.reserve(tris.size());
        for (const auto& t : tris) {
            if (t.a == t.b || t.b == t.c || t.c == t.a) continue;
            const Vec3& va = uniqueVerts[t.a];
            const Vec3& vb = uniqueVerts[t.b];
            const Vec3& vc = uniqueVerts[t.c];
            if ((vb - va).cross(vc - va).norm() < 1e-18) continue;
            cleanTris.push_back(t);
        }

        if (cleanTris.empty()) {
            out->status = 1;
            return out;
        }

        out->num_vertices = static_cast<uint32_t>(uniqueVerts.size());
        out->num_triangles = static_cast<uint32_t>(cleanTris.size());
        out->vertices = new double[out->num_vertices * 3];
        out->indices = new uint32_t[out->num_triangles * 3];
        out->face_slots = new int32_t[out->num_triangles];

        for (uint32_t i = 0; i < out->num_vertices; ++i) {
            out->vertices[i * 3 + 0] = uniqueVerts[i].x;
            out->vertices[i * 3 + 1] = uniqueVerts[i].y;
            out->vertices[i * 3 + 2] = uniqueVerts[i].z;
        }
        for (uint32_t i = 0; i < out->num_triangles; ++i) {
            out->indices[i * 3 + 0] = cleanTris[i].a;
            out->indices[i * 3 + 1] = cleanTris[i].b;
            out->indices[i * 3 + 2] = cleanTris[i].c;
            out->face_slots[i] = cleanTris[i].slot;
        }
        out->status = 0;
        return out;
    } catch (const std::runtime_error& e) {
        out->status = -4;
        std::snprintf(out->error_msg, sizeof(out->error_msg), "%s", e.what());
        return out;
    } catch (...) {
        out->status = -99;
        std::snprintf(out->error_msg, sizeof(out->error_msg), "Unhandled C++ exception trapped at ABI boundary");
        return out;
    }
}

void omega_mesh_free(OmegaMeshBuffer* buf) {
    if (!buf) return;
    delete[] buf->vertices;
    delete[] buf->indices;
    delete[] buf->face_slots;
    delete buf;
}

int32_t omega_validate_mesh(
    const double* verts, uint32_t num_verts,
    const uint32_t* indices, uint32_t num_tris,
    OmegaTopologyReport* out_report
) {
    if (!verts || !indices || !out_report) return -1;
    std::memset(out_report, 0, sizeof(OmegaTopologyReport));
    if (num_verts == 0 || num_tris == 0) return 1;

    out_report->aabb_min[0] = out_report->aabb_min[1] = out_report->aabb_min[2] = std::numeric_limits<double>::infinity();
    out_report->aabb_max[0] = out_report->aabb_max[1] = out_report->aabb_max[2] = -std::numeric_limits<double>::infinity();

    for (uint32_t i = 0; i < num_verts; ++i) {
        for (int k = 0; k < 3; ++k) {
            double v = verts[i * 3 + k];
            if (!std::isfinite(v)) return -2;
            if (v < out_report->aabb_min[k]) out_report->aabb_min[k] = v;
            if (v > out_report->aabb_max[k]) out_report->aabb_max[k] = v;
        }
    }

    std::map<std::pair<uint32_t, uint32_t>, int> directed;
    std::map<std::pair<uint32_t, uint32_t>, int> undirected;
    std::vector<std::vector<uint32_t>> adj(num_verts);

    double vol6 = 0.0;
    double area = 0.0;
    uint32_t degen = 0;

    for (uint32_t i = 0; i < num_tris; ++i) {
        uint32_t a = indices[i * 3 + 0];
        uint32_t b = indices[i * 3 + 1];
        uint32_t c = indices[i * 3 + 2];
        if (a >= num_verts || b >= num_verts || c >= num_verts) return -3;
        Vec3 va(verts[a * 3], verts[a * 3 + 1], verts[a * 3 + 2]);
        Vec3 vb(verts[b * 3], verts[b * 3 + 1], verts[b * 3 + 2]);
        Vec3 vc(verts[c * 3], verts[c * 3 + 1], verts[c * 3 + 2]);

        Vec3 cross = (vb - va).cross(vc - va);
        double a2 = cross.norm();
        if (a == b || b == c || c == a || a2 < 1e-13) {
            ++degen;
        }
        area += 0.5 * a2;
        vol6 += va.dot(vb.cross(vc));

        uint32_t es[3][2] = {{a, b}, {b, c}, {c, a}};
        for (int e = 0; e < 3; ++e) {
            uint32_t u = es[e][0], v = es[e][1];
            directed[{u, v}]++;
            undirected[{std::min(u, v), std::max(u, v)}]++;
            adj[u].push_back(v);
            adj[v].push_back(u);
        }
    }

    uint32_t boundary = 0;
    uint32_t nonManifold = 0;
    bool oriented = true;

    for (const auto& kv : undirected) {
        uint32_t u = kv.first.first;
        uint32_t v = kv.first.second;
        int total = kv.second;
        if (total == 1) {
            ++boundary;
            oriented = false;
        } else if (total > 2) {
            ++nonManifold;
            oriented = false;
        } else {
            int fwd = directed[{u, v}];
            int rev = directed[{v, u}];
            if (!(fwd == 1 && rev == 1)) {
                oriented = false;
            }
        }
    }

    // Connected components over used vertices
    std::vector<uint8_t> visited(num_verts, 0);
    uint32_t components = 0;
    for (uint32_t i = 0; i < num_verts; ++i) {
        if (adj[i].empty() || visited[i]) continue;
        ++components;
        std::queue<uint32_t> q;
        q.push(i);
        visited[i] = 1;
        while (!q.empty()) {
            uint32_t cur = q.front();
            q.pop();
            for (uint32_t nxt : adj[cur]) {
                if (!visited[nxt]) {
                    visited[nxt] = 1;
                    q.push(nxt);
                }
            }
        }
    }

    out_report->boundary_edges = boundary;
    out_report->non_manifold_edges = nonManifold;
    out_report->degenerate_triangles = degen;
    out_report->connected_components = components;
    out_report->is_watertight = (boundary == 0 && nonManifold == 0) ? 1 : 0;
    out_report->is_manifold = (nonManifold == 0) ? 1 : 0;
    out_report->is_consistently_oriented = oriented ? 1 : 0;
    out_report->signed_volume = vol6 / 6.0;
    out_report->surface_area = area;
    return 0;
}

} // extern "C"
