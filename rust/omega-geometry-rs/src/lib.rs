//! Omega Geometry SDK — Rust Foundation Crate (ADR-001).
//!
//! Canonical conventions: right-handed Z-up, SI metres, f64 world-space precision.
//! Zero external dependencies for clean offline builds.

use std::collections::HashMap;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Vec3d {
    pub x: f64,
    pub y: f64,
    pub z: f64,
}

impl Vec3d {
    pub const fn new(x: f64, y: f64, z: f64) -> Self {
        Self { x, y, z }
    }

    pub fn sub(self, o: Self) -> Self {
        Self::new(self.x - o.x, self.y - o.y, self.z - o.z)
    }

    pub fn dot(self, o: Self) -> f64 {
        self.x * o.x + self.y * o.y + self.z * o.z
    }

    pub fn cross(self, o: Self) -> Self {
        Self::new(
            self.y * o.z - self.z * o.y,
            self.z * o.x - self.x * o.z,
            self.x * o.y - self.y * o.x,
        )
    }

    pub fn is_finite(self) -> bool {
        self.x.is_finite() && self.y.is_finite() && self.z.is_finite()
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Aabb {
    pub min: Vec3d,
    pub max: Vec3d,
}

#[derive(Debug, Clone, PartialEq)]
pub struct TopologyReport {
    pub is_watertight: bool,
    pub is_manifold: bool,
    pub is_consistently_oriented: bool,
    pub boundary_edges: usize,
    pub non_manifold_edges: usize,
    pub signed_volume: f64,
    pub surface_area: f64,
    pub bounds: Option<Aabb>,
}

#[derive(Debug, Clone)]
pub struct IndexedMesh {
    pub vertices: Vec<Vec3d>,
    pub indices: Vec<[u32; 3]>,
}

impl IndexedMesh {
    pub fn unit_cube(size: f64) -> Self {
        let h = size * 0.5;
        let vertices = vec![
            Vec3d::new(-h, -h, -h),
            Vec3d::new(h, -h, -h),
            Vec3d::new(h, h, -h),
            Vec3d::new(-h, h, -h),
            Vec3d::new(-h, -h, h),
            Vec3d::new(h, -h, h),
            Vec3d::new(h, h, h),
            Vec3d::new(-h, h, h),
        ];
        // Outward CCW winding
        let indices = vec![
            [0, 2, 1], [0, 3, 2], // -Z
            [4, 5, 6], [4, 6, 7], // +Z
            [0, 1, 5], [0, 5, 4], // -Y
            [2, 3, 7], [2, 7, 6], // +Y
            [0, 4, 7], [0, 7, 3], // -X
            [1, 2, 6], [1, 6, 5], // +X
        ];
        Self { vertices, indices }
    }

    pub fn validate(&self) -> Result<TopologyReport, &'static str> {
        if self.vertices.iter().any(|v| !v.is_finite()) {
            return Err("Non-finite vertex coordinate");
        }
        if self.vertices.is_empty() || self.indices.is_empty() {
            return Ok(TopologyReport {
                is_watertight: false,
                is_manifold: false,
                is_consistently_oriented: false,
                boundary_edges: 0,
                non_manifold_edges: 0,
                signed_volume: 0.0,
                surface_area: 0.0,
                bounds: None,
            });
        }

        let mut mn = self.vertices[0];
        let mut mx = self.vertices[0];
        for v in &self.vertices {
            mn.x = mn.x.min(v.x);
            mn.y = mn.y.min(v.y);
            mn.z = mn.z.min(v.z);
            mx.x = mx.x.max(v.x);
            mx.y = mx.y.max(v.y);
            mx.z = mx.z.max(v.z);
        }

        let mut directed: HashMap<(u32, u32), usize> = HashMap::new();
        let mut undirected: HashMap<(u32, u32), usize> = HashMap::new();
        let mut vol6 = 0.0f64;
        let mut area = 0.0f64;
        let nv = self.vertices.len() as u32;

        for &[a, b, c] in &self.indices {
            if a >= nv || b >= nv || c >= nv {
                return Err("Triangle index out of bounds");
            }
            let va = self.vertices[a as usize];
            let vb = self.vertices[b as usize];
            let vc = self.vertices[c as usize];
            let cross = vb.sub(va).cross(vc.sub(va));
            area += 0.5 * cross.dot(cross).sqrt();
            vol6 += va.dot(vb.cross(vc));
            for (u, v) in [(a, b), (b, c), (c, a)] {
                *directed.entry((u, v)).or_insert(0) += 1;
                let key = if u < v { (u, v) } else { (v, u) };
                *undirected.entry(key).or_insert(0) += 1;
            }
        }

        let mut boundary = 0usize;
        let mut non_manifold = 0usize;
        let mut oriented = true;
        for (&(u, v), &count) in &undirected {
            if count == 1 {
                boundary += 1;
                oriented = false;
            } else if count > 2 {
                non_manifold += 1;
                oriented = false;
            } else if directed.get(&(u, v)).copied().unwrap_or(0) != 1
                || directed.get(&(v, u)).copied().unwrap_or(0) != 1
            {
                oriented = false;
            }
        }

        Ok(TopologyReport {
            is_watertight: boundary == 0 && non_manifold == 0,
            is_manifold: non_manifold == 0,
            is_consistently_oriented: oriented,
            boundary_edges: boundary,
            non_manifold_edges: non_manifold,
            signed_volume: vol6 / 6.0,
            surface_area: area,
            bounds: Some(Aabb { min: mn, max: mx }),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unit_cube_exact_topology_and_volume() {
        let cube = IndexedMesh::unit_cube(1.0);
        let rep = cube.validate().expect("cube valid");
        assert!(rep.is_watertight);
        assert!(rep.is_manifold);
        assert!(rep.is_consistently_oriented);
        assert_eq!(rep.boundary_edges, 0);
        assert_eq!(rep.non_manifold_edges, 0);
        assert!((rep.signed_volume - 1.0).abs() < 1e-12);
        assert!((rep.surface_area - 6.0).abs() < 1e-12);
    }

    #[test]
    fn open_mesh_detected() {
        let mut cube = IndexedMesh::unit_cube(1.0);
        cube.indices.pop();
        let rep = cube.validate().expect("open mesh analyzed");
        assert!(!rep.is_watertight);
        assert_eq!(rep.boundary_edges, 3);
    }

    #[test]
    fn non_finite_vertex_rejected() {
        let mut cube = IndexedMesh::unit_cube(1.0);
        cube.vertices[0].x = f64::NAN;
        assert!(cube.validate().is_err());
    }
}
