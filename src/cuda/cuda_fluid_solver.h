#pragma once

#include "fluid_math.h"
#include "geometry/solid.h"
#include "grid.h"

#include <cstdint>
#include <vector>

constexpr int kMaxEmitters = 8;

// A spherical smoke emitter. Positions and radii are in world units; velocity in world units per second.
struct SmokeEmitter {
    float3 center = make_float3(0.5f, 0.1f, 0.5f);
    float radius = 0.08f;
    float thickness = 0.0f;        // Half-height of a disk-shaped emitter; 0 for a sphere
    float3 velocity = make_float3(0.0f, 0.5f, 0.0f);
    float density = 2.0f;
    float temperature = 1.0f;
    float noiseAmplitude = 0.5f;   // Relative modulation of injected density / temperature
    float velocityJitter = 0.2f;   // Noise-driven velocity perturbation (world units per second)
    float noiseFrequency = 9.0f;   // Spatial frequency of the emitter noise (per world unit)
    float orbitRadius = 0.0f;      // Circular motion of the emitter center in the XZ plane
    float orbitSpeed = 0.0f;       // Radians per second
    float orbitPhase = 0.0f;       // Orbit angle at t = 0 (radians)
    float pulsePeriod = 0.0f;      // Seconds; 0 means continuous emission
    float pulseDuty = 1.0f;        // Fraction of each period during which the emitter is active
    float pulseDelay = 0.0f;       // Seconds of silence before the first pulse (or before continuous emission)
    int pulseCount = 0;            // Number of pulses; 0 means unlimited
    // Scattering color of the injected smoke. The solver only tracks color while some emitter
    // is not white; the renderer then tints the in-scattered light by it.
    float3 color = make_float3(1.0f, 1.0f, 1.0f);
};

struct SmokeParameters {
    float buoyancyDensity = 0.08f;     // alpha: downward force per unit smoke density
    float buoyancyTemperature = 2.5f;  // beta: upward force per unit temperature
    float vorticity = 3.0f;            // Vorticity confinement strength
    float densityDissipation = 0.05f;  // Exponential decay rate of smoke density (1/s)
    float temperatureCooling = 0.6f;   // Exponential decay rate of temperature (1/s)
    float velocityDamping = 0.0f;      // Exponential decay rate of velocity (1/s)
    float3 wind = make_float3(0.0f, 0.0f, 0.0f); // Constant acceleration applied everywhere
    int pressureCycles = 2;            // Multigrid V-cycles per step (warm-started)
    // While a solid moves, the previous step's pressure is a poor initial guess, so more
    // cycles are needed for the same residual. 4 brings the divergence back to the level of
    // 2 cycles in a still scene.
    int movingSolidPressureCycles = 4;
    // Second-order MacCormack advection with a clamping limiter. On velocity it amplifies
    // grid-scale noise together with vorticity confinement, so it is off by default there.
    bool maccormackScalars = true;
    bool maccormackVelocity = false;
    bool openTop = true;               // Let smoke leave through the top face of the domain
    bool openSides = true;             // Let smoke leave through the x and z faces
};

// Global quality measures of one simulation step, computed on request by GPU reductions.
struct SolverDiagnostics {
    float time = 0.0f;                 // Simulation time at the end of the sampled step (s)
    float divergenceBeforeMax = 0.0f;  // max |div u*| before the pressure projection (1/s)
    float divergenceBeforeRms = 0.0f;
    float divergenceAfterMax = 0.0f;   // max |div u| after the projection (1/s)
    float divergenceAfterRms = 0.0f;
    float pressureResidual = 0.0f;     // ||b - A p|| / ||b|| on the finest multigrid level
    float maxSpeed = 0.0f;             // Largest face velocity component (world units / s)
    float cfl = 0.0f;                  // maxSpeed * dt / h
    float kineticEnergy = 0.0f;        // 0.5 * rho * sum(u^2) * h^3 over all faces
    float smokeMass = 0.0f;            // sum(s) * h^3
    float maxDensity = 0.0f;
    float maxTemperature = 0.0f;
};

// Partial sums written by the diagnostics reduction kernel.
struct DiagnosticReduction {
    double sum;
    double sumSquares;
    unsigned int maxAbsBits;  // Bit pattern of max |x|; NaN compares above every finite value
    unsigned int padding;
};

class CudaFluidSolver {
private:
    DeviceMacGrid3D macgrid_;

    DeviceGrid3D u_next_;
    DeviceGrid3D v_next_;
    DeviceGrid3D w_next_;
    DeviceGrid3D u_scratch_;
    DeviceGrid3D v_scratch_;
    DeviceGrid3D w_scratch_;
    DeviceGrid3D density_;
    DeviceGrid3D temperature_;
    DeviceGrid3D density_next_;
    DeviceGrid3D temperature_next_;
    DeviceGrid3D density_scratch_;
    DeviceGrid3D temperature_scratch_;
    // Density-weighted smoke color (r, g, b), so that mixing and dissipation act on it exactly
    // as on density and color = c / density. Allocated the first time a colored emitter is set.
    DeviceGrid3D color_[3];
    DeviceGrid3D color_next_[3];
    DeviceGrid3D color_scratch_[3];
    bool colored_ = false;
    DeviceGrid3D divergence_;
    DeviceGrid3D residual_;
    DeviceGrid3D solid_; // Binary field which indicates solid existence
    DeviceGrid3D phi_;  // Signed distance to the solid (negative inside); used by the renderer only
    DeviceBuffer<float4> vorticity_;
    DeviceBuffer<float4> cell_force_;

    struct MultigridLevel {
        DeviceGrid3D pressure;
        DeviceGrid3D rhs;
        DeviceGrid3D residual;
        DeviceGrid3D solid;  // Restricted from the finest solid mask (see rebuildCoarseSolids)
    };
    std::vector<MultigridLevel> coarse_levels_;

    void rebuildCoarseSolids();
    // Sets every face next to a solid cell to that solid's velocity.
    void applySolidVelocities();

    DeviceBuffer<DiagnosticReduction> diagnostic_reductions_;
    bool diagnostics_requested_ = false;
    bool diagnostics_pending_ = false;  // Reduced on the GPU but not read back yet
    float diagnostics_dt_ = 0.0f;
    float diagnostics_time_ = 0.0f;

    void computeDiagnostics(float dt);

    SmokeParameters params_;
    std::vector<SmokeEmitter> emitters_;
    std::vector<Solid> solids_;  // At most kMaxSolids
    bool solidsMoving_ = false;  // Some solid has a nonzero velocity
    float time_ = 0.0f;
    uint64_t version_ = 0;  // Bumped whenever the fields a renderer reads (density, temperature, solid) change
public:
    CudaFluidSolver(int nx, int ny, int nz, float h, float rho);
    ~CudaFluidSolver();

    int nx() const noexcept { return macgrid_.nx(); }
    int ny() const noexcept { return macgrid_.ny(); }
    int nz() const noexcept { return macgrid_.nz(); }
    float spacing() const noexcept { return macgrid_.spacing(); }
    float time() const noexcept { return time_; }
    uint64_t version() const noexcept { return version_; }
    int multigridLevels() const noexcept { return static_cast<int>(coarse_levels_.size()) + 1; }
    GridView3D<const float> densityView() const noexcept { return density_.view(); }
    GridView3D<const float> temperatureView() const noexcept { return temperature_.view(); }
    GridView3D<const float> sdfView() const noexcept { return phi_.view(); }
    // Whether the color fields are tracked. Only then are colorView's results meaningful.
    bool colored() const noexcept { return colored_; }
    GridView3D<const float> colorView(int channel) const noexcept { return color_[channel].view(); }
    GridView3D<const float> uView() const noexcept { return macgrid_.u().view(); }
    GridView3D<const float> vView() const noexcept { return macgrid_.v().view(); }
    GridView3D<const float> wView() const noexcept { return macgrid_.w().view(); }

    SmokeParameters& parameters() noexcept { return params_; }
    const SmokeParameters& parameters() const noexcept { return params_; }
    void setEmitters(std::vector<SmokeEmitter> emitters);

    void copyDensitySlice(int k, float* destination, size_t element_count) const;
    void copyDivergenceSlice(int k, float* destination, size_t element_count) const;

    void reset();
    void initDensity();
    void initVelocity();

    void advectVelocity(float dt);
    void addSources(float dt);
    void addForces(float dt);
    void enforceBoundaryVelocity();

    void computeDivergence();
    void solvePressure(float dt, int cycles);
    void applyPressureGradient(float dt);

    void advectDensity(float dt);

    void step(float dt);

    // Replaces every solid by the union of the given solids (at most kMaxSolids); an empty list
    // removes all solids. Moving solids are set once per step, with their velocity: the faces
    // next to them take that velocity, so the fluid is pushed along.
    void setSolids(const std::vector<Solid>& solids);
    const std::vector<Solid>& solids() const noexcept { return solids_; }
    const std::vector<SmokeEmitter>& emitters() const noexcept { return emitters_; }

    // The next step also computes SolverDiagnostics. fetchDiagnostics reads them back
    // (blocking until that step has finished) and returns false if none are pending.
    void requestDiagnostics() noexcept { diagnostics_requested_ = true; }
    bool fetchDiagnostics(SolverDiagnostics& out);
};
