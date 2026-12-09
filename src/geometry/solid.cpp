#include "solid.h"

#include <algorithm>

Solid makeSphere(float3 c, float r) {
    return Solid{SolidType::Sphere, c, make_float3(r, 0.0f, 0.0f)};
}

Solid makeBox(float3 c, float3 s) {
    return Solid{SolidType::Box, c, s};
}

Solid makeCapsule(float3 c, float radius, float halfLength) {
    return Solid{SolidType::Capsule, c, make_float3(radius, halfLength, 0.0f)};
}

Solid makeCylinder(float3 c, float radius, float halfHeight) {
    return Solid{SolidType::Cylinder, c, make_float3(radius, halfHeight, 0.0f)};
}

Solid makeEllipsoid(float3 c, float3 semiAxes) {
    return Solid{SolidType::Ellipsoid, c, semiAxes};
}

SolidSet makeSolidSet(const std::vector<Solid>& solids) {
    SolidSet set{};
    set.count = std::min(static_cast<int>(solids.size()), kMaxSolids);
    std::copy_n(solids.begin(), set.count, set.solids);
    return set;
}

const char* solidTypeName(SolidType type) {
    switch (type) {
        case SolidType::Sphere: return "Sphere";
        case SolidType::Box: return "Box";
        case SolidType::Capsule: return "Capsule";
        case SolidType::Cylinder: return "Cylinder";
        case SolidType::Ellipsoid: return "Ellipsoid";
        default: return "?";
    }
}
