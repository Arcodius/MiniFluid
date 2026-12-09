#include "solid.h"

Solid makeSphere(float3 c, float r) {
    return Solid{SolidType::Sphere, c, make_float3(r, 0.0f, 0.0f)};
}

Solid makeBox(float3 c, float3 s) {
    return Solid{SolidType::Box, c, s};
}

Solid makeCapsule(float3 c, float radius, float halfLength) {
    return Solid{SolidType::Capsule, c, make_float3(radius, halfLength, 0.0f)};
}