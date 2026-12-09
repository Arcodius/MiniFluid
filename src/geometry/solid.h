#pragma once

#include <cuda_runtime.h>

#include <vector>

constexpr int kMaxSolids = 16;

enum class SolidType : int {
    Default = 0,   // Not a solid: its distance is "infinitely far"
    Sphere = 1,
    Box = 2,
    Capsule = 3,
    Cylinder = 4,
    Ellipsoid = 5
};
constexpr int kSolidTypeCount = 5;  // Valid types are 1 .. kSolidTypeCount

// A plain struct, so arrays of it can be copied to the GPU byte for byte.
struct Solid {
    SolidType type = SolidType::Default;
    float3 center{};
    // Sphere:    x = radius
    // Box:       x, y, z = half sizes
    // Capsule:   x = radius, y = half length of the vertical segment
    // Cylinder:  x = radius, y = half height (vertical axis)
    // Ellipsoid: x, y, z = semi-axes
    float3 size{};
    // World units per second. The fluid next to the solid moves with it (no-penetration).
    float3 velocity{};
};

// A fixed-size copy of a solid list, passed to kernels by value (it lands in constant memory).
struct SolidSet {
    Solid solids[kMaxSolids];
    int count = 0;
};

Solid makeSphere(float3 c, float r);
Solid makeBox(float3 c, float3 s);
Solid makeCapsule(float3 c, float radius, float halfLength);
Solid makeCylinder(float3 c, float radius, float halfHeight);
Solid makeEllipsoid(float3 c, float3 semiAxes);

// The first kMaxSolids solids of the list.
SolidSet makeSolidSet(const std::vector<Solid>& solids);

const char* solidTypeName(SolidType type);
