#pragma once

#include "cuda/cuda_fluid_solver.h"

#include <vector>

struct ScenePreset {
    const char* name;
    SmokeParameters parameters;
    std::vector<SmokeEmitter> emitters;
    std::vector<SolidSphere> solids;  // Empty: no obstacle
};

// Built-in smoke scenes for a domain that is 1 world unit wide and deep and 1.5 tall.
std::vector<ScenePreset> makeScenePresets();
