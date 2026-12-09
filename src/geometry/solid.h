#pragma once

#include <cuda_runtime.h>

const static int kMaxSolids = 16;

enum class SolidType: int {
    Default = 0,
    Sphere = 1,
    Box = 2,
    Capsule = 3
};

struct Solid {
    SolidType type = SolidType::Default;
    float3 center{};
    // Sphere: x as radius
    // Box: x, y, z as half sizes
    // Capsule: x as radius, y as half height
    float3 size{};
    float3 velocity{};
};

Solid makeSphere(float3 c, float r);

Solid makeBox(float3 c, float3 s);

Solid makeCapsule(float3 c, float radius, float halfLength);