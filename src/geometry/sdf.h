#pragma once

#include <cfloat>
#include <cmath>

#include "geometry/solid.h"

// Signed distance functions: negative inside. Every function returns the exact distance or a
// lower bound of it, so sphere tracing with a step of phi never crosses a surface.

__host__ __device__ inline float3 operator-(float3 a, float3 b) { return {a.x-b.x, a.y-b.y, a.z-b.z}; }

__host__ __device__ inline float length(float3 a) { return sqrtf(a.x*a.x + a.y*a.y + a.z*a.z); }

__host__ __device__ inline float sdBox(const Solid& s, float3 p) {
    const float3 q = {
        fabsf(p.x - s.center.x) - s.size.x,
        fabsf(p.y - s.center.y) - s.size.y,
        fabsf(p.z - s.center.z) - s.size.z
    };
    const float3 outside = {
        fmaxf(q.x, 0.0f),
        fmaxf(q.y, 0.0f),
        fmaxf(q.z, 0.0f)
    };
    return length(outside) + fminf(fmaxf(q.x, fmaxf(q.y, q.z)), 0.0f);
}

__host__ __device__ inline float sdSphere(const Solid& s, float3 p) {
    return length(p - s.center) - s.size.x;
}

__host__ __device__ inline float sdCapsule(const Solid& s, float3 p) {
    float3 q = p - s.center;
    q.y -= fmaxf(fminf(q.y, s.size.y), -s.size.y);
    return length(q) - s.size.x;
}

// Vertical cylinder with flat caps (exact).
__host__ __device__ inline float sdCylinder(const Solid& s, float3 p) {
    const float3 q = p - s.center;
    const float dRadial = sqrtf(q.x * q.x + q.z * q.z) - s.size.x;
    const float dAxial = fabsf(q.y) - s.size.y;
    const float outsideRadial = fmaxf(dRadial, 0.0f);
    const float outsideAxial = fmaxf(dAxial, 0.0f);
    return fminf(fmaxf(dRadial, dAxial), 0.0f)
        + sqrtf(outsideRadial * outsideRadial + outsideAxial * outsideAxial);
}

// Axis-aligned ellipsoid. There is no closed-form distance; this is the usual bound
// k0 (k0 - 1) / k1, exact on the surface and a lower bound elsewhere for moderate ratios.
__host__ __device__ inline float sdEllipsoid(const Solid& s, float3 p) {
    const float3 q = p - s.center;
    const float3 r = s.size;
    const float3 a = {q.x / r.x, q.y / r.y, q.z / r.z};
    const float3 b = {q.x / (r.x * r.x), q.y / (r.y * r.y), q.z / (r.z * r.z)};
    const float k0 = length(a);
    const float k1 = length(b);
    if (k1 < 1e-12f) {
        return -fminf(r.x, fminf(r.y, r.z));  // The center
    }
    return k0 * (k0 - 1.0f) / k1;
}

__host__ __device__ inline float solidPhi(const Solid& s, float3 p) {
    switch (s.type) {
        case SolidType::Sphere: return sdSphere(s, p);
        case SolidType::Box: return sdBox(s, p);
        case SolidType::Capsule: return sdCapsule(s, p);
        case SolidType::Cylinder: return sdCylinder(s, p);
        case SolidType::Ellipsoid: return sdEllipsoid(s, p);
        default: return FLT_MAX;
    }
}

// Distance to the union of the set; nearest receives the index of the closest solid, or -1.
__host__ __device__ inline float solidSetPhi(const SolidSet& set, float3 p, int& nearest) {
    float d = FLT_MAX;
    nearest = -1;
    for (int n = 0; n < set.count; ++n) {
        const float dn = solidPhi(set.solids[n], p);
        if (dn < d) {
            d = dn;
            nearest = n;
        }
    }
    return d;
}

// Sphere tracing against one shape. Returns the hit distance along the unit direction, or a
// negative value when the ray misses within maxDistance.
__host__ __device__ inline float traceShape(const Solid& s, float3 origin, float3 direction, float maxDistance) {
    float t = 0.0f;
    for (int step = 0; step < 256 && t < maxDistance; ++step) {
        const float3 p = {origin.x + direction.x * t, origin.y + direction.y * t, origin.z + direction.z * t};
        const float d = solidPhi(s, p);
        if (d < 1e-4f) {
            return t;
        }
        t += d;
    }
    return -1.0f;
}
