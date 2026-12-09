#pragma once

#include "geometry/solid.h"

__host__ __device__ inline float3 operator-(float3 a, float3 b) { return {a.x-b.x, a.y-b.y, a.z-b.z}; }

__host__ __device__ inline float  length(float3 a) { return sqrtf(a.x*a.x + a.y*a.y + a.z*a.z); }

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

__host__ __device__ inline float solidPhi(const Solid& s, float3 p) {
    switch (s.type) {
        case SolidType::Sphere: return sdSphere(s, p);
        case SolidType::Box: return sdBox(s, p);
        case SolidType::Capsule: return sdCapsule(s, p);
        default: return FLT_MAX;
    }
}