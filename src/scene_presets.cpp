#include "scene_presets.h"

#include "geometry/solid.h"

namespace {

constexpr float kPi = 3.14159265358979f;

// The obstacle the original scenes were designed around.
const Solid kCentralSphere() {
    return makeCapsule(make_float3(0.5f, 0.75f, 0.5f), 0.25f, 0.15f);
}

// Smoke colors of the colored scenes
const float3 kRed = make_float3(1.0f, 0.32f, 0.18f);
const float3 kBlue = make_float3(0.2f, 0.45f, 1.0f);
const float3 kGold = make_float3(1.0f, 0.75f, 0.2f);
const float3 kTeal = make_float3(0.15f, 0.85f, 0.75f);

ScenePreset makePlume() {
    ScenePreset preset{"Buoyant plume", SmokeParameters{}, {}, {kCentralSphere()}};

    SmokeEmitter source;
    source.center = make_float3(0.5f, 0.07f, 0.5f);
    source.radius = 0.075f;
    source.velocity = make_float3(0.0f, 0.3f, 0.0f);
    source.density = 1.0f;
    source.temperature = 1.0f;
    source.noiseAmplitude = 0.7f;
    source.velocityJitter = 0.35f;
    source.noiseFrequency = 9.0f;
    preset.emitters.push_back(source);
    return preset;
}

ScenePreset makeCollision() {
    ScenePreset preset{"Colliding jets", SmokeParameters{}, {}, {kCentralSphere()}};
    preset.parameters.buoyancyTemperature = 1.8f;
    preset.parameters.vorticity = 3.5f;
    preset.parameters.densityDissipation = 0.12f;

    SmokeEmitter left;
    left.center = make_float3(0.12f, 0.2f, 0.47f);
    left.radius = 0.045f;
    left.velocity = make_float3(1.0f, 0.1f, 0.0f);
    left.temperature = 0.8f;
    left.noiseAmplitude = 0.5f;
    left.velocityJitter = 0.3f;
    preset.emitters.push_back(left);

    SmokeEmitter right = left;
    right.center = make_float3(0.88f, 0.2f, 0.53f);
    right.velocity = make_float3(-1.0f, 0.1f, 0.0f);
    preset.emitters.push_back(right);
    return preset;
}

// Short pulses from a thin disk roll up into vortex rings.
ScenePreset makeRings() {
    ScenePreset preset{"Smoke rings", SmokeParameters{}, {}, {kCentralSphere()}};
    preset.parameters.buoyancyTemperature = 0.4f;
    preset.parameters.vorticity = 0.8f;
    preset.parameters.densityDissipation = 0.02f;

    SmokeEmitter puffer;
    puffer.center = make_float3(0.5f, 0.06f, 0.5f);
    puffer.radius = 0.11f;
    puffer.thickness = 0.025f;
    puffer.velocity = make_float3(0.0f, 2.6f, 0.0f);
    puffer.temperature = 0.3f;
    puffer.noiseAmplitude = 0.2f;
    puffer.velocityJitter = 0.05f;
    puffer.pulsePeriod = 1.4f;
    puffer.pulseDuty = 0.06f;
    preset.emitters.push_back(puffer);
    return preset;
}

ScenePreset makeSwirl() {
    ScenePreset preset{"Wandering source", SmokeParameters{}, {}, {kCentralSphere()}};
    preset.parameters.vorticity = 4.0f;

    SmokeEmitter source;
    source.center = make_float3(0.5f, 0.07f, 0.5f);
    source.radius = 0.06f;
    source.velocity = make_float3(0.0f, 0.4f, 0.0f);
    source.temperature = 1.1f;
    source.noiseAmplitude = 0.7f;
    source.velocityJitter = 0.4f;
    source.orbitRadius = 0.2f;
    source.orbitSpeed = 1.3f;
    preset.emitters.push_back(source);
    return preset;
}

// Parameters for the vortex-ring experiments: no buoyancy, so the rings move only under their
// own induced velocity, and little dissipation, so they stay visible for a long time.
SmokeParameters vortexRingParameters() {
    SmokeParameters parameters;
    parameters.buoyancyDensity = 0.0f;
    parameters.buoyancyTemperature = 0.0f;
    parameters.vorticity = 0.8f;
    parameters.densityDissipation = 0.01f;
    return parameters;
}

// A single short puff from a thin disk, which rolls up into one vortex ring.
SmokeEmitter ringPuff(float3 center, float radius, float speed, float3 color) {
    SmokeEmitter puff;
    puff.center = center;
    puff.radius = radius;
    puff.thickness = 0.022f;
    puff.velocity = make_float3(0.0f, speed, 0.0f);
    puff.temperature = 0.0f;
    puff.noiseAmplitude = 0.15f;
    puff.velocityJitter = 0.04f;
    puff.pulsePeriod = 1.0f;
    puff.pulseDuty = 0.085f;
    puff.pulseCount = 1;
    puff.color = color;
    return puff;
}

// Two coaxial rings fired at each other. As they approach, each stretches the other: both
// slow down and grow in radius, then spread out sideways along the symmetry plane.
ScenePreset makeHeadOnRings() {
    ScenePreset preset{"Head-on vortex rings", vortexRingParameters(), {}, {}};
    preset.emitters.push_back(ringPuff(make_float3(0.5f, 0.15f, 0.5f), 0.12f, 2.4f, kRed));
    preset.emitters.push_back(ringPuff(make_float3(0.5f, 1.35f, 0.5f), 0.12f, -2.4f, kBlue));
    return preset;
}

// Two rings fired one after the other along the same axis. The trailing ring is drawn into the
// leading one, shrinks, speeds up and slips through it, while the leading ring widens and slows:
// they swap places (leapfrogging).
ScenePreset makeLeapfrogRings() {
    ScenePreset preset{"Leapfrogging vortex rings", vortexRingParameters(), {}, {}};
    // Wide rings, so their cores span enough cells to survive the numerical diffusion.
    SmokeEmitter leading = ringPuff(make_float3(0.5f, 0.12f, 0.5f), 0.16f, 2.2f, kGold);
    leading.density = 0.6f;
    SmokeEmitter trailing = leading;
    trailing.pulseDelay = 0.45f;
    trailing.color = kTeal;
    preset.emitters.push_back(leading);
    preset.emitters.push_back(trailing);
    return preset;
}

// Two puffs of smoke shot at each other once. They flatten against each other into a thin
// sheet that rolls up at its rim, and the two colors mix where they meet.
ScenePreset makeCollidingSpheres() {
    ScenePreset preset{"Colliding smoke spheres", SmokeParameters{}, {}, {}};
    preset.parameters.buoyancyTemperature = 0.3f;
    preset.parameters.vorticity = 1.5f;
    preset.parameters.densityDissipation = 0.03f;

    SmokeEmitter left;
    left.center = make_float3(0.18f, 0.55f, 0.5f);
    left.radius = 0.085f;
    left.velocity = make_float3(2.0f, 0.0f, 0.0f);
    left.temperature = 0.2f;
    left.noiseAmplitude = 0.4f;
    left.velocityJitter = 0.1f;
    left.pulsePeriod = 1.0f;
    left.pulseDuty = 0.1f;
    left.pulseCount = 1;
    left.color = kRed;
    preset.emitters.push_back(left);

    SmokeEmitter right = left;
    right.center = make_float3(0.82f, 0.55f, 0.5f);
    right.velocity = make_float3(-2.0f, 0.0f, 0.0f);
    right.color = kBlue;
    preset.emitters.push_back(right);
    return preset;
}

// A broad upward stream, dyed in four bands, past two spheres side by side. Each sphere sits
// above the border between two bands, so its wake shows how the two streams are torn apart and
// mixed; the jet through the gap between the spheres shows the two inner colors.
ScenePreset makeTwinSphereWake() {
    ScenePreset preset{"Flow past twin spheres", SmokeParameters{}, {}, {}};
    preset.parameters.buoyancyTemperature = 0.5f;
    preset.parameters.vorticity = 2.5f;
    preset.parameters.densityDissipation = 0.6f;  // Thin dye, so the spheres and wakes stay visible
    preset.solids = {
        Solid{SolidType::Sphere, make_float3(0.3f, 0.55f, 0.5f), make_float3(0.12f, 0.0f, 0.0f)},
        Solid{SolidType::Sphere, make_float3(0.7f, 0.55f, 0.5f), make_float3(0.12f, 0.0f, 0.0f)}};

    const float3 colors[4] = {kRed, kGold, kTeal, kBlue};
    for (int band = 0; band < 4; ++band) {
        SmokeEmitter stream;
        stream.center = make_float3(0.2f + 0.2f * band, 0.07f, 0.5f);
        stream.radius = 0.13f;
        stream.thickness = 0.04f;
        stream.velocity = make_float3(0.0f, 1.2f, 0.0f);
        stream.density = 0.25f;
        stream.temperature = 0.3f;
        stream.noiseAmplitude = 0.4f;
        stream.velocityJitter = 0.2f;
        stream.color = colors[band];
        preset.emitters.push_back(stream);
    }
    return preset;
}

// Two hot sources circling the center half a turn apart. Their plumes wind around each other
// into a double helix and merge higher up.
ScenePreset makeTwinOrbit() {
    ScenePreset preset{"Twin orbiting plumes", SmokeParameters{}, {}, {}};
    preset.parameters.vorticity = 3.5f;

    SmokeEmitter first;
    first.center = make_float3(0.5f, 0.07f, 0.5f);
    first.radius = 0.055f;
    first.velocity = make_float3(0.0f, 0.45f, 0.0f);
    first.temperature = 1.0f;
    first.noiseAmplitude = 0.6f;
    first.velocityJitter = 0.3f;
    first.orbitRadius = 0.18f;
    first.orbitSpeed = 1.6f;
    first.color = make_float3(1.0f, 0.28f, 0.62f);
    preset.emitters.push_back(first);

    SmokeEmitter second = first;
    second.orbitPhase = kPi;
    second.color = make_float3(0.3f, 0.9f, 0.35f);
    preset.emitters.push_back(second);
    return preset;
}

}

std::vector<ScenePreset> makeScenePresets() {
    return {
        makePlume(), makeCollision(), makeRings(), makeSwirl(),
        makeHeadOnRings(), makeLeapfrogRings(), makeCollidingSpheres(),
        makeTwinSphereWake(), makeTwinOrbit()};
}
