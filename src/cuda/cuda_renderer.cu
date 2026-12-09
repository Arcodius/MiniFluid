#include "cuda_renderer.h"

#include "camera.h"
#include "cuda/cuda_fluid_solver.h"
#include "profile/profiler.h"
#include "geometry/sdf.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cuda_runtime.h>
#include <limits>
#include <stdexcept>

namespace {

// Checkpoint C debug view: true replaces the image with the motion vectors computed in the resolve.
constexpr bool kShowMotionVectors = false;

struct RenderParams {
    float3 bounds;
    float cellSize;
    float3 lightDirection;  // Unit vector pointing toward the sun
    float3 sunRadiance;
    float3 skyRadiance;
    float extinction;
    float albedo;
    float phaseG;
    float emissionStrength;
    float exposure;
    float marchStepCells;   // View ray march step, in cells (RenderSettings::stepCells)
    int lit;
    int emission;
    int floor;
    int colored;            // The color texture holds smoke color; otherwise all smoke is white
};

constexpr float kPi = 3.14159265358979f;

__host__ __device__ float3 add(float3 a, float3 b) {
    return make_float3(a.x + b.x, a.y + b.y, a.z + b.z);
}

__host__ __device__ float3 subtract(float3 a, float3 b) {
    return make_float3(a.x - b.x, a.y - b.y, a.z - b.z);
}

__host__ __device__ float3 multiply(float3 value, float scale) {
    return make_float3(value.x * scale, value.y * scale, value.z * scale);
}

__host__ __device__ float3 multiply(float3 a, float3 b) {
    return make_float3(a.x * b.x, a.y * b.y, a.z * b.z);
}

__host__ __device__ float3 squareRoot(float3 value) {
    return make_float3(sqrtf(value.x), sqrtf(value.y), sqrtf(value.z));
}

__host__ __device__ float3 getMax(float3 a, float b) {
    return make_float3(max(a.x, b), max(a.y, b), max(a.z, b));
}

__device__ float3 mix(float3 a, float3 b, float t) {
    return make_float3(a.x + t * (b.x - a.x), a.y + t * (b.y - a.y), a.z + t * (b.z - a.z));
}

__device__ float dot(float3 a, float3 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

__device__ float3 normalize(float3 value) {
    const float inverseLength = rsqrtf(dot(value, value));
    return multiply(value, inverseLength);
}

__device__ float saturate(float value) {
    return fminf(fmaxf(value, 0.0f), 1.0f);
}

__device__ __forceinline__ 
int clamp(int value, int a, int b) {
    return max(a, min(b, value));
}

__device__ __forceinline__
float lerp(float a, float b, float t) {
    return a + t * (b - a);
}

__device__ __forceinline__
float3 lerp(float3 a, float3 b, float t) {
    return make_float3(lerp(a.x, b.x, t), lerp(a.y, b.y, t), lerp(a.z, b.z, t));
}

// t: how much the new value b contributes to the result.
__device__ __forceinline__
float4 lerp(float4 a, float4 b, float t) {
    return make_float4(lerp(a.x, b.x, t), lerp(a.y, b.y, t), lerp(a.z, b.z, t), lerp(a.w, b.w, t));
}

__device__ float4 sampleBilinear(const float4* frame, float2 coordinate, const int width, const int height) {
    const int x0 = static_cast<int>(coordinate.x);
    const int y0 = static_cast<int>(coordinate.y);
    const int x1 = x0 == width - 1 ? x0 : x0 + 1;
    const int y1 = y0 == height - 1 ? y0 : y0 + 1;

    return lerp(
        lerp(frame[y0 * width + x0], frame[y1 * width + x0], coordinate.y - y0),
        lerp(frame[y0 * width + x1], frame[y1 * width + x1], coordinate.y - y0),
        coordinate.x - x0
    );
}

__device__ float3 rgbToYCoCg(const float3 rgb) {
    float r4 = rgb.x / 4;
    float g2 = rgb.y / 2;
    float b4 = rgb.z / 4;
    return make_float3(
        r4 + g2 + b4,
        r4*2 - b4*2,
        -r4 + g2 - b4
    );
}

__device__ float3 yCoCgToRgb(const float3 yCoCg) {
    return make_float3(
        yCoCg.x + yCoCg.y - yCoCg.z,
        yCoCg.x + yCoCg.z,
        yCoCg.x - yCoCg.y - yCoCg.z
    );
}

__device__ bool intersectVolume(
    float3 origin,
    float3 direction,
    float3 bounds,
    float& entry,
    float& exit) {
    entry = 0.0f;
    exit = FLT_MAX;
    const float origins[3] = {origin.x, origin.y, origin.z};
    const float directions[3] = {direction.x, direction.y, direction.z};
    const float extents[3] = {bounds.x, bounds.y, bounds.z};

    for (int axis = 0; axis < 3; ++axis) {
        if (fabsf(directions[axis]) < 1e-8f) {
            if (origins[axis] < 0.0f || origins[axis] > extents[axis]) {
                return false;
            }
            continue;
        }
        const float inverseDirection = 1.0f / directions[axis];
        float nearDistance = -origins[axis] * inverseDirection;
        float farDistance = (extents[axis] - origins[axis]) * inverseDirection;
        if (nearDistance > farDistance) {
            const float temp = nearDistance;
            nearDistance = farDistance;
            farDistance = temp;
        }
        entry = fmaxf(entry, nearDistance);
        exit = fminf(exit, farDistance);
        if (entry > exit) {
            return false;
        }
    }
    return exit > entry;
}

// Texel centers of the volume textures sit at (i + 0.5) * cellSize, so world coordinates
// map to unnormalized texture coordinates by a single division.
__device__ float sampleDensity(cudaTextureObject_t density, float3 p, float invCellSize) {
    return fmaxf(tex3D<float>(density, p.x * invCellSize, p.y * invCellSize, p.z * invCellSize), 0.0f);
}

__device__ float henyeyGreenstein(float cosTheta, float g) {
    const float g2 = g * g;
    const float denominator = 1.0f + g2 - 2.0f * g * cosTheta;
    return (1.0f - g2) / (4.0f * kPi * denominator * sqrtf(denominator));
}

// Interleaved gradient noise, used to jitter ray origins and dither the output.
__device__ float gradientNoise(float x, float y) {
    const float f = 0.06711056f * x + 0.00583715f * y;
    const float g = 52.9829189f * (f - floorf(f));
    return g - floorf(g);
}

// Optical depth from p toward the light through the density texture.
__device__ float opticalDepthToLight(
    cudaTextureObject_t density, float3 p, const RenderParams& params, float stepCells) {
    float entry;
    float exit;
    if (!intersectVolume(p, params.lightDirection, params.bounds, entry, exit)) {
        return 0.0f;
    }
    const float invCellSize = 1.0f / params.cellSize;
    const float stepSize = params.cellSize * stepCells;
    const int steps = min(static_cast<int>(ceilf((exit - entry) / stepSize)), 1024);
    float tau = 0.0f;
    float t = entry + 0.5f * stepSize;
    for (int s = 0; s < steps && tau < 20.0f; ++s, t += stepSize) {
        tau += sampleDensity(density, add(p, multiply(params.lightDirection, t)), invCellSize)
            * params.extinction * stepSize;
    }
    return tau;
}

__device__ float sampleSdf(cudaTextureObject_t sdf, float3 p, float invCellSize) {
    return tex3D<float>(sdf, p.x * invCellSize, p.y * invCellSize, p.z * invCellSize);
}

// Sphere tracing against the signed distance texture. The texture only exists inside the simulation box, so the ray is first clipped to it. Returns true and the distance along the ray when the surface is reached before maxDistance.
__device__ bool traceSolid(
    cudaTextureObject_t sdf,
    float3 origin,
    float3 direction,
    float maxDistance,
    const RenderParams& params,
    float& hitDistance) {
    float entry;
    float exit;
    if (!intersectVolume(origin, direction, params.bounds, entry, exit)) {
        return false;
    }
    exit = fminf(exit, maxDistance);

    const float invCellSize = 1.0f / params.cellSize;
    const float hitEpsilon = 0.05f * params.cellSize;
    float t = entry;
    for (int step = 0; step < 128 && t < exit; ++step) {
        const float d = sampleSdf(sdf, add(origin, multiply(direction, t)), invCellSize);
        if (d < hitEpsilon) {
            hitDistance = t;
            return true;
        }
        // The distance field says nothing closer than d exists, so a step of d cannot tunnel through the surface. 0.9 leaves a margin for interpolation error in the texture.
        t += 0.9f * d;
    }
    return false;
}

// How much light reaches origin past the solid along direction, in [0, 1].
// A binary hit test sampled at voxel centers turns the smooth shadow cylinder into a staircase
// of voxels. Instead, the ray keeps marching through the solid to find the signed minimum
// distance to the surface along it, and a ramp one cell wide maps that to visibility. The
// result is continuous across the silhouette, so the filtered light volume places the shadow
// edge between voxel centers instead of snapping it to them.
__device__ float solidVisibility(
    cudaTextureObject_t sdf, float3 origin, float3 direction, const RenderParams& params) {
    float entry;
    float exit;
    if (!intersectVolume(origin, direction, params.bounds, entry, exit)) {
        return 1.0f;
    }

    const float invCellSize = 1.0f / params.cellSize;
    const float halfWidth = 0.5f * params.cellSize;
    // Grazing rays creep along the surface; a minimum step keeps them moving.
    const float minStep = 0.1f * params.cellSize;
    float minDistance = FLT_MAX;
    float t = entry;
    for (int step = 0; step < 256 && t < exit; ++step) {
        const float d = sampleSdf(sdf, add(origin, multiply(direction, t)), invCellSize);
        minDistance = fminf(minDistance, d);
        if (minDistance <= -halfWidth) {
            return 0.0f;  // Deep enough inside that the ramp is already at zero
        }
        // Outside, d is a safe step; inside, |d| moves toward the deepest point.
        t += fmaxf(0.9f * fabsf(d), minStep);
    }
    return saturate(0.5f + minDistance * invCellSize);
}

// The surface normal is the normalized gradient of the distance field (central differences).
__device__ float3 sdfNormal(cudaTextureObject_t sdf, float3 p, const RenderParams& params) {
    const float invCellSize = 1.0f / params.cellSize;
    const float e = params.cellSize;
    const float3 gradient = make_float3(
        sampleSdf(sdf, make_float3(p.x + e, p.y, p.z), invCellSize)
            - sampleSdf(sdf, make_float3(p.x - e, p.y, p.z), invCellSize),
        sampleSdf(sdf, make_float3(p.x, p.y + e, p.z), invCellSize)
            - sampleSdf(sdf, make_float3(p.x, p.y - e, p.z), invCellSize),
        sampleSdf(sdf, make_float3(p.x, p.y, p.z + e), invCellSize)
            - sampleSdf(sdf, make_float3(p.x, p.y, p.z - e), invCellSize));
    return normalize(gradient);
}

// ---------------------------------------------------------------------------
// Light volume
// ---------------------------------------------------------------------------

// Smoke optical depth from each cell straight up to the top of the domain: a cheap sky-occlusion term. The solid's share is computed separately as a visibility in lightDepthKernel.
__global__ void skyDepthKernel(
    GridView3D<const float> density, float* skyDepth, float extinctionTimesCell) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int k = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= density.nx || k >= density.nz) {
        return;
    }

    float accumulated = 0.0f;
    for (int j = density.ny - 1; j >= 0; --j) {
        const float value = fmaxf(density(i, j, k), 0.0f) * extinctionTimesCell;
        const size_t index = (static_cast<size_t>(k) * density.ny + j) * density.nx + i;
        skyDepth[index] = accumulated + 0.5f * value;
        accumulated += value;
    }
}

__global__ void lightDepthKernel(
    cudaTextureObject_t density,
    cudaTextureObject_t sdf,
    const float* skyDepth,
    cudaSurfaceObject_t lightDepth,
    int nx,
    int ny,
    int nz,
    RenderParams params) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;
    const int k = blockIdx.z * blockDim.z + threadIdx.z;
    if (i >= nx || j >= ny || k >= nz) {
        return;
    }

    const float3 p = make_float3(
        (i + 0.5f) * params.cellSize,
        (j + 0.5f) * params.cellSize,
        (k + 0.5f) * params.cellSize);
    // Smoke and solid are stored separately: the solid as a visibility in [0, 1], because linearly filtering a huge "opaque" optical depth would make exp(-tau) collapse to zero as soon as any neighboring voxel is blocked, which hardens the edge into voxel steps.
    const float sunVisibility = solidVisibility(sdf, p, params.lightDirection, params);
    const float skyVisibility = solidVisibility(sdf, p, make_float3(0.0f, 1.0f, 0.0f), params);
    // Computed even when fully shadowed, so filtering next to the shadow edge blends real depths.
    const float tau = opticalDepthToLight(density, p, params, 1.0f);
    const size_t index = (static_cast<size_t>(k) * ny + j) * nx + i;
    surf3Dwrite(make_float4(tau, skyDepth[index], sunVisibility, skyVisibility),
        lightDepth, i * sizeof(float4), j, k);
}

__global__ void velocityKernel(GridView3D<const float> u, GridView3D<const float> v, GridView3D<const float> w, cudaSurfaceObject_t velocity, int nx, int ny, int nz) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;
    const int k = blockIdx.z * blockDim.z + threadIdx.z;
    if (i >= nx || j >= ny || k >= nz) {
        return;
    }
    float vu = (u(i, j, k) + u(i+1, j, k)) * 0.5f;
    float vv = (v(i, j, k) + v(i, j+1, k)) * 0.5f;
    float vw = (w(i, j, k) + w(i, j, k+1)) * 0.5f;
    surf3Dwrite(make_float4(vu, vv, vw, 0.0f), velocity, i * sizeof(float4), j, k);
}

// Packs the solver's three density-weighted color channels into one float4 volume, so the ray
// march needs a single filtered fetch per sample.
__global__ void colorKernel(
    GridView3D<const float> red, GridView3D<const float> green, GridView3D<const float> blue,
    cudaSurfaceObject_t color) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;
    const int k = blockIdx.z * blockDim.z + threadIdx.z;
    if (i >= red.nx || j >= red.ny || k >= red.nz) {
        return;
    }
    surf3Dwrite(make_float4(red(i, j, k), green(i, j, k), blue(i, j, k), 0.0f),
        color, i * sizeof(float4), j, k);
}

// ---------------------------------------------------------------------------
// Shading
// ---------------------------------------------------------------------------

__device__ float3 skyColor(float3 direction, const RenderParams& params) {
    const float3 horizon = make_float3(0.78f, 0.80f, 0.84f);
    const float3 zenith = make_float3(0.30f, 0.46f, 0.78f);
    const float elevation = saturate(direction.y);
    float3 color = mix(horizon, zenith, sqrtf(elevation));
    if (direction.y < 0.0f) {
        color = mix(horizon, make_float3(0.42f, 0.42f, 0.44f), saturate(-direction.y * 4.0f));
    }
    color = multiply(color, 0.9f);

    const float sunAmount = saturate(dot(direction, params.lightDirection));
    const float halo = powf(sunAmount, 12.0f) * 0.06f + powf(sunAmount, 900.0f) * 4.0f;
    return add(color, multiply(params.sunRadiance, halo));
}

__device__ float3 floorColor(
    float3 p,
    float3 direction,
    float distance,
    cudaTextureObject_t density,
    cudaTextureObject_t lightDepth,
    cudaTextureObject_t sdf,
    const RenderParams& params) {
    const float tile = 0.25f;
    const int checker = (static_cast<int>(floorf(p.x / tile)) + static_cast<int>(floorf(p.z / tile))) & 1;
    const float contrast = expf(-distance * 0.35f);
    const float albedo = 0.34f + (checker ? 0.05f : -0.02f) * contrast;

    // The same soft visibility as the light volume, traced per pixel, so the floor shadow and
    // the shadow in the smoke have matching edges.
    const float shadow = expf(-opticalDepthToLight(density, p, params, 1.5f))
        * solidVisibility(sdf, p, params.lightDirection, params);
    float occlusion = 1.0f;
    if (p.x > 0.0f && p.z > 0.0f && p.x < params.bounds.x && p.z < params.bounds.z) {
        const float invCellSize = 1.0f / params.cellSize;
        const float4 depth = tex3D<float4>(lightDepth,
            p.x * invCellSize, 0.5f, p.z * invCellSize);
        occlusion = expf(-0.35f * depth.y) * depth.w;
    }

    const float sunFactor = fmaxf(params.lightDirection.y, 0.0f) * shadow;
    const float3 lit = add(
        multiply(params.sunRadiance, sunFactor),
        multiply(params.skyRadiance, occlusion));
    const float3 color = multiply(lit, albedo);

    const float haze = 1.0f - expf(-distance * 0.12f);
    return mix(color, skyColor(direction, params), haze);
}

// Shading of the solid at hit point p: Lambert sun light (dimmed by smoke between the surface
// and the sun) plus a hemispherical sky term, then the same distance haze as the floor.
__device__ float3 solidColor(
    float3 p,
    float3 direction,
    float distance,
    cudaTextureObject_t density,
    cudaTextureObject_t sdf,
    const RenderParams& params) {
    const float3 albedo = make_float3(0.62f, 0.34f, 0.26f);
    const float3 normal = sdfNormal(sdf, p, params);

    const float smokeShadow = expf(-opticalDepthToLight(density, p, params, 1.5f));
    const float diffuse = fmaxf(dot(normal, params.lightDirection), 0.0f) * smokeShadow;
    const float skyAmount = 0.5f + 0.5f * normal.y;  // Facing up sees more sky than facing down

    const float3 lit = add(
        multiply(params.sunRadiance, diffuse),
        multiply(params.skyRadiance, skyAmount));
    const float3 color = make_float3(lit.x * albedo.x, lit.y * albedo.y, lit.z * albedo.z);

    const float haze = 1.0f - expf(-distance * 0.12f);
    return mix(color, skyColor(direction, params), haze);
}

__device__ float3 emissionColor(float temperature) {
    const float t = saturate((temperature - 0.15f) / 0.85f);
    const float t2 = t * t;
    return make_float3(t2 * 1.0f, t2 * t * 0.45f, t2 * t2 * 0.12f);
}

__device__ float3 toneMap(float3 color, float exposure) {
    const float channels[3] = {color.x * exposure, color.y * exposure, color.z * exposure};
    float mapped[3];
    for (int c = 0; c < 3; ++c) {
        const float x = fmaxf(channels[c], 0.0f);
        const float aces = (x * (2.51f * x + 0.03f)) / (x * (2.43f * x + 0.59f) + 0.14f);
        mapped[c] = powf(saturate(aces), 1.0f / 2.2f);
    }
    return make_float3(mapped[0], mapped[1], mapped[2]);
}

__device__ void generateRay(const float x, const float y, const int width, const int height, RenderCamera camera, float3& origin, float3& direction) {
    const float ndcX = 2.0f * (x + 0.5f) / width - 1.0f;
    const float ndcY = 1.0f - 2.0f * (y + 0.5f) / height;
    origin = camera.position;
    if (camera.perspective) {
        const float aspect = static_cast<float>(width) / height;
        direction = normalize(add(
            add(camera.front,
                multiply(camera.right, ndcX * aspect * camera.tangentHalfFov)),
            multiply(camera.up, ndcY * camera.tangentHalfFov)));
    } else {
        origin = add(origin, add(
            multiply(camera.right, ndcX * camera.halfWidth),
            multiply(camera.up, ndcY * camera.halfHeight)));
        direction = camera.front;
    }
}

// The inverse of generateRay: where the point seen along (origin, direction) at 1 / invDepth was in the image of a perspective camera, in the same pixel coordinates as generateRay's x and y: the center of pixel (x, y) comes back as exactly (x, y). Returns false when the point is behind it.
// The point is P = origin + direction / invDepth - M * dt. A perspective projection does not change when the vector it projects is scaled, so P - camera.position is multiplied by invDepth first. That keeps the sky (invDepth = 0, a point at infinity) finite: it projects its direction only.
__device__ bool projectToCamera(
    float3 origin, float3 direction, float invDepth, RenderCamera camera, float3 motionVector, float deltaTime, int width, int height, float2& pixel) {
    if (!camera.perspective) {
        return false;  // Only perspective cameras are reprojected; resolveKernel handles a still orthographic one
    }
    const float3 v = subtract(add(multiply(subtract(origin, camera.position), invDepth), direction), multiply(motionVector, deltaTime));
    const float z = dot(v, camera.front);
    if (z <= 1e-6f) {
        return false;
    }
    const float aspect = static_cast<float>(width) / height;
    const float ndcX = dot(v, camera.right) / (z * camera.tangentHalfFov * aspect);
    const float ndcY = dot(v, camera.up) / (z * camera.tangentHalfFov);
    // generateRay solved for x and y
    pixel.x = (ndcX + 1.0f) * 0.5f * width - 0.5f;
    pixel.y = (1.0f - ndcY) * 0.5f * height - 0.5f;
    return true;
}

__global__ void renderKernel(
    cudaTextureObject_t density,
    cudaTextureObject_t temperature,
    cudaTextureObject_t color,
    cudaTextureObject_t lightDepth,
    cudaTextureObject_t sdf,
    cudaTextureObject_t velocity,
    RenderParams params,
    RenderCamera camera,
    SolidSet solids,
    int width, int height, int frameIndex, float2 jitterRay,
    float4* hdrPixels, float3* motionPixels) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) {
        return;
    }

    float3 direction;
    float3 origin;
    generateRay(x + jitterRay.x, y + jitterRay.y, width, height, camera, origin, direction);

    const float shift = 5.588238f * float(frameIndex % 64);
    const float jitter = gradientNoise(static_cast<float>(x) + shift, static_cast<float>(y) + shift);
    const float invCellSize = 1.0f / params.cellSize;
    float floorDistance = FLT_MAX;
    if (params.lit && params.floor && direction.y < -1e-6f && origin.y > 0.0f) {
        floorDistance = -origin.y / direction.y;
    }

    float3 radiance = make_float3(0.0f, 0.0f, 0.0f);
    float transmittance = 1.0f;
    float entry;
    float exit;
    // Nearest opaque surface along the ray. The solid is only searched for up to the floor, so
    // whichever of the two is hit first wins.
    float solidDistance = FLT_MAX;
    if (params.lit) {
        float hit;
        if (traceSolid(sdf, origin, direction, floorDistance, params, hit)) {
            solidDistance = hit;
        }
    }
    float invDepth = 0.0f;
    float3 m = make_float3(0.0f, 0.0f, 0.0f);
    if (intersectVolume(origin, direction, params.bounds, entry, exit)) {
        // Smoke is only integrated in front of the opaque surface, which is what hides it behind.
        const float surfaceDistance = fminf(floorDistance, solidDistance);
        exit = fminf(exit, surfaceDistance);
        const float stepSize = params.cellSize * params.marchStepCells;
        const int maxSteps = static_cast<int>(ceilf((exit - entry) / stepSize));
        float distance = fmaxf(entry + stepSize * jitter, 1e-6f); // to avoid zero distance in division

        const float cosTheta = dot(direction, params.lightDirection);
        // Multiple scattering approximation: a sum of octaves with progressively weaker
        // extinction and less anisotropic phase (Wrenninge et al.).
        // Phases are scaled by 4*pi so that an isotropic medium has a phase of one.
        float phases[3];
        for (int octave = 0; octave < 3; ++octave) {
            const float lobeG = params.phaseG * powf(0.5f, static_cast<float>(octave));
            phases[octave] = 4.0f * kPi * (0.8f * henyeyGreenstein(cosTheta, lobeG)
                + 0.2f * henyeyGreenstein(cosTheta, -0.3f * lobeG));
        }

        for (int sample = 0; sample < maxSteps && transmittance > 0.003f;
             ++sample, distance += stepSize) {
            const float3 p = add(origin, multiply(direction, distance));
            const float value = sampleDensity(density, p, invCellSize);
            float3 emitted = make_float3(0.0f, 0.0f, 0.0f);
            if (params.emission) {
                const float heat = tex3D<float>(temperature,
                    p.x * invCellSize, p.y * invCellSize, p.z * invCellSize);
                emitted = multiply(emissionColor(heat), params.emissionStrength * stepSize);
            }
            if (value < 1e-4f) {
                radiance = add(radiance, multiply(emitted, transmittance));
                continue;
            }
            const float4 velo4 = tex3D<float4>(velocity, p.x * invCellSize, p.y * invCellSize, p.z * invCellSize);
            const float3 u = make_float3(velo4.x, velo4.y, velo4.z);

            // Smoke color = filtered (density * color) / filtered density. It tints the scattered
            // light only: extinction, and so every shadow, stays gray.
            float3 tint = make_float3(1.0f, 1.0f, 1.0f);
            if (params.colored) {
                const float4 c = tex3D<float4>(color,
                    p.x * invCellSize, p.y * invCellSize, p.z * invCellSize);
                const float invValue = 1.0f / value;
                tint = make_float3(saturate(c.x * invValue), saturate(c.y * invValue), saturate(c.z * invValue));
            }

            if (!params.lit) {
                const float alpha = 1.0f - expf(-value * params.extinction * stepSize);
                const float contribution = transmittance * alpha;
                invDepth += contribution / distance;
                m = add(m, multiply(u, contribution / distance));
                radiance = add(radiance, multiply(multiply(make_float3(0.92f, 0.96f, 1.0f), tint), contribution));
                transmittance *= 1.0f - alpha;
                continue;
            }

            const float4 depth = tex3D<float4>(lightDepth,
                p.x * invCellSize, p.y * invCellSize, p.z * invCellSize);
            float sun = 0.0f;
            float weight = 1.0f;
            float extinctionScale = 1.0f;
            for (int octave = 0; octave < 3; ++octave) {
                sun += weight * phases[octave] * expf(-depth.x * extinctionScale);
                weight *= 0.3f;
                extinctionScale *= 0.5f;
            }
            sun *= depth.z;  // The solid blocks every octave alike
            const float skyVisibility = expf(-depth.y) * depth.w;
            const float3 inScattered = multiply(add(
                multiply(params.sunRadiance, sun),
                multiply(params.skyRadiance, skyVisibility)),
                multiply(tint, params.albedo));
            // const float3 inScattered = multiply(u, 2.0f);

            // Analytic integration of constant in-scattering over the step.
            const float stepTransmittance = expf(-value * params.extinction * stepSize);
            radiance = add(radiance, multiply(
                add(multiply(inScattered, 1.0f - stepTransmittance), emitted), transmittance));
            invDepth += transmittance * (1.0f - stepTransmittance) / distance;
            m = add(m, multiply(u, transmittance * (1.0f - stepTransmittance) / distance));
            transmittance *= stepTransmittance;
        }
    }

    if (params.lit && transmittance > 0.003f) {
        float3 background;
        if (solidDistance < FLT_MAX) {
            const float3 p = add(origin, multiply(direction, solidDistance));
            background = solidColor(p, direction, solidDistance, density, sdf, params);
            invDepth += transmittance / solidDistance;
            // A moving solid: its surface moves with the velocity of the nearest solid, weighted
            // like invDepth so that the reprojection treats it as the depth it blends into.
            int nearest;
            solidSetPhi(solids, p, nearest);
            if (nearest >= 0) {
                m = add(m, multiply(solids.solids[nearest].velocity, transmittance / solidDistance));
            }
        } else if (floorDistance < FLT_MAX) {
            const float3 p = add(origin, multiply(direction, floorDistance));
            background = floorColor(p, direction, floorDistance, density, lightDepth, sdf, params);
            invDepth += transmittance / floorDistance;
        } else {
            background = skyColor(direction, params);
        }
        radiance = add(radiance, multiply(background, transmittance));
    }

    hdrPixels[y * width + x] = make_float4(radiance.x, radiance.y, radiance.z, invDepth);
    motionPixels[y * width + x] = m;
}

// Coverage of the outline around shape at this pixel, in [0, 1]. Sphere tracing keeps the
// smallest distance to the shape seen from the eye, as an angle (perspective) or a length
// (orthographic), and compares it with the pixel size. inside: the ray hits the shape.
__device__ float outlineCoverage(
    const Solid& shape, float3 origin, float3 direction, const RenderCamera& camera, int height,
    float widthPixels, bool& inside) {
    const float pixelSize = camera.perspective
        ? 2.0f * camera.tangentHalfFov / height
        : 2.0f * camera.halfHeight / height;
    inside = false;
    float closest = FLT_MAX;
    float t = 1e-3f;
    for (int step = 0; step < 160 && t < 50.0f; ++step) {
        const float d = solidPhi(shape, add(origin, multiply(direction, t)));
        if (d < 1e-4f) {
            inside = true;
            return 0.0f;
        }
        closest = fminf(closest, camera.perspective ? d / t : d);
        // Near the silhouette d gets small; a minimum of half a pixel keeps the ray moving.
        t += fmaxf(d, 0.5f * pixelSize * (camera.perspective ? t : 1.0f));
    }
    return saturate(widthPixels + 0.5f - closest / pixelSize);
}

// previousCameraValid: false on the first frame, when there is no previous camera to project into.
// cameraUnchanged: the previous and the current camera are identical. Orthographic cameras are not
// reprojected, so for them this is the only case in which the history still lines up.
// Runs at the output resolution (width, height). current and motionPixels are at the render
// resolution (renderWidth, renderHeight); the history and pixels at the output resolution.
__global__ void resolveKernel(
    const float4* current, const float4* previousHistory, float4* currentHistory, const float3* motionPixels, 
    uint8_t* pixels, 
    RenderParams params, RenderCamera previousCamera, bool previousCameraValid, bool cameraUnchanged, RenderCamera currentCamera, 
    int width, int height, int renderWidth, int renderHeight, 
    bool historyReset, const int maxFrames, const float deltaTime, const float2 jitter,
    SelectionOutline outline) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) {
        return;
    }

    const int index = y * width + x;
    // Lesson 5.2: point upsampling. The render pixel whose area contains this output pixel's center.
    const int renderX = min(static_cast<int>((x + 0.5f) * renderWidth / width), renderWidth - 1);
    const int renderY = min(static_cast<int>((y + 0.5f) * renderHeight / height), renderHeight - 1);
    const int renderIndex = renderY * renderWidth + renderX;
    const float4 hdr = current[renderIndex];
    const float3 motionVector = motionPixels[renderIndex];

    // Where this pixel's content was in the previous frame. hdr.w is the inverse depth, not the depth.
    float3 origin;
    float3 direction;
    generateRay(x, y, width, height, currentCamera, origin, direction);
    float2 previousPixel = make_float2(0.0f, 0.0f);
    bool reprojected = false;
    if (previousCameraValid) {
        if (previousCamera.perspective) {
            reprojected = projectToCamera(
                origin, direction, hdr.w, previousCamera, motionVector, deltaTime, width, height, previousPixel);
        } else if (cameraUnchanged && deltaTime < 1e-6f) {
            // A still orthographic camera: every pixel sees what it saw last frame.
            previousPixel = make_float2(static_cast<float>(x), static_cast<float>(y));
            reprojected = true;
        }
    }
    const bool onScreen = reprojected
        && previousPixel.x >= 0.0f && previousPixel.x <= width - 1.0f
        && previousPixel.y >= 0.0f && previousPixel.y <= height - 1.0f;
    const bool usable = !historyReset && onScreen;

    if (kShowMotionVectors) {
        // Checkpoint C: red = horizontal motion, green = vertical, scaled so 1/16 pixel is visible.
        // A still camera must be black everywhere. Blue: no usable history position.
        const float motionScale = 2.0f;
        const int byte = index * 4;
        const float red = onScreen ? saturate(fabsf(previousPixel.x - x) * motionScale) : 0.0f;
        const float green = onScreen ? saturate(fabsf(previousPixel.y - y) * motionScale) : 0.0f;
        pixels[byte + 0] = static_cast<uint8_t>(red * 255.0f + 0.5f);
        pixels[byte + 1] = static_cast<uint8_t>(green * 255.0f + 0.5f);
        pixels[byte + 2] = onScreen ? 0 : 255;
        pixels[byte + 3] = 255;
        return;
    }

    float4 h = usable ? sampleBilinear(previousHistory, previousPixel, width, height) : make_float4(0.0f, 0.0f, 0.0f, 0.0f); // history or 0 if history not usable
    const float n = usable ? h.w : 0;

    // neighbour domain: the 3x3 render pixels around the one this output pixel takes its color from
    // Even if not usable, we still need to compute current pixel
    float3 mu = make_float3(0.0f, 0.0f, 0.0f);
    float3 sqrSum = make_float3(0.0f, 0.0f, 0.0f);
    float3 currentSum = make_float3(0.0f, 0.0f, 0.0f);
    float wSum = 0.0f;
    float confidence = 0.0f;
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            int rx = clamp(renderX - 1 + i, 0, renderWidth - 1);
            int ry = clamp(renderY - 1 + j, 0, renderHeight - 1);
            int id = ry * renderWidth + rx;
            float3 currentRgb = make_float3(current[id].x, current[id].y, current[id].z);
            float3 value = rgbToYCoCg(currentRgb);
            mu = add(mu, value);
            sqrSum = add(sqrSum, multiply(value, value));

            float dx = (rx + 0.5f + jitter.x) * width / renderWidth - (x + 0.5f);
            float dy = (ry + 0.5f + jitter.y) * height / renderHeight - (y + 0.5f);
            float w = exp(-2.29f * (dx * dx + dy * dy));
            confidence = max(confidence, w);
            wSum += w;
            currentSum = add(currentSum, multiply(currentRgb, w));
        }
    }
    float3 currentPixel = multiply(currentSum, 1.0f / wSum);
    if (usable) {
        mu = multiply(mu, 1.0f / 9.0f);
        float3 sigma = squareRoot(getMax(subtract(multiply(sqrSum, 1.0f / 9.0f), multiply(mu, mu)), 0.0f));
        float gamma = 1.0f;
        float3 e = getMax(multiply(sigma, gamma), 0.01f * mu.x); // 0.01 × μ.Y: avoid domain compression
        float3 boundl = subtract(mu, e);
        float3 boundr = add(mu, e);
        float3 boundSize = multiply(subtract(boundr, boundl), 0.5f);

        float3 v = subtract(rgbToYCoCg({h.x, h.y, h.z}), mu);
        // History clip
        float t = max(fabsf(v.x) / boundSize.x, max(fabsf(v.y) / boundSize.y, fabsf(v.z) / boundSize.z));
        if (t > 1) {
            float3 h_rgb = yCoCgToRgb(add(mu, multiply(v, 1.f / t)));
            h.x = h_rgb.x;
            h.y = h_rgb.y;
            h.z = h_rgb.z;
        }
            
        // // History clamp
        // float3 h_ycocg = rgbToYCoCg({h.x, h.y, h.z});
        // float3 h_rgb = yCoCgToRgb(make_float3(
        //     max(boundl.x, min(boundr.x, h_ycocg.x)),
        //     max(boundl.y, min(boundr.y, h_ycocg.y)),
        //     max(boundl.z, min(boundr.z, h_ycocg.z))
        // ));
        // h.x = h_rgb.x;
        // h.y = h_rgb.y;
        // h.z = h_rgb.z;
    }
    
    const float blend = confidence / (n + confidence); // TODO: decrease N if clipped too much
    const float3 rgb = usable ? lerp(make_float3(h.x, h.y, h.z), currentPixel, blend) : currentPixel;
    const float newN = fminf(n + confidence, maxFrames);
    currentHistory[index] = make_float4(rgb.x, rgb.y, rgb.z, newN);
    
    float3 color = params.lit ? toneMap(rgb, params.exposure) : rgb;
    if (outline.enabled) {
        bool inside;
        const float coverage = outlineCoverage(
            outline.shape, origin, direction, currentCamera, height, outline.widthPixels, inside);
        color = lerp(color, outline.color, inside ? outline.fill : coverage);
    }
    const float dither = (gradientNoise(x + 17.0f, y + 59.0f) - 0.5f) / 255.0f;
    int byte = index * 4;
    pixels[byte + 0] = static_cast<uint8_t>(saturate(color.x + dither) * 255.0f + 0.5f);
    pixels[byte + 1] = static_cast<uint8_t>(saturate(color.y + dither) * 255.0f + 0.5f);
    pixels[byte + 2] = static_cast<uint8_t>(saturate(color.z + dither) * 255.0f + 0.5f);
    pixels[byte + 3] = 255;
}

float3 toFloat3(const Vector3& value) {
    return make_float3(value.x, value.y, value.z);
}

bool differ(float3 a, float3 b) {
    return a.x != b.x || a.y != b.y || a.z != b.z;
}

bool sameCamera(const RenderCamera& a, const RenderCamera& b) {
    return !differ(a.position, b.position) && !differ(a.front, b.front)
        && !differ(a.right, b.right) && !differ(a.up, b.up)
        && a.tangentHalfFov == b.tangentHalfFov
        && a.halfWidth == b.halfWidth && a.halfHeight == b.halfHeight
        && a.perspective == b.perspective;
}

float halton(int index, int base) {
    float result = 0.0f;
    float fraction = 1.0f;
    while (index > 0) {
        fraction /= static_cast<float>(base);
        result += fraction * static_cast<float>(index % base);
        index /= base;
    }
    return result;
}

// Whether two settings would produce different HDR radiance. Exposure is left out on purpose:
// it is applied in the resolve, after the accumulation, so changing it needs no new history.
bool radianceSettingsDiffer(const LightingSettings& a, const LightingSettings& b) {
    return a.lightAzimuth != b.lightAzimuth || a.lightElevation != b.lightElevation
        || differ(a.sunColor, b.sunColor) || a.sunIntensity != b.sunIntensity
        || differ(a.skyColor, b.skyColor) || a.ambientIntensity != b.ambientIntensity
        || a.extinction != b.extinction || a.albedo != b.albedo || a.phaseG != b.phaseG
        || a.emissionStrength != b.emissionStrength
        || a.lit != b.lit || a.emission != b.emission || a.floor != b.floor;
}

}

VolumeTexture::VolumeTexture(
    int nx, int ny, int nz, cudaChannelFormatDesc format, bool writable, bool clampToEdge)
    : nx_(nx), ny_(ny), nz_(nz) {
    CUDA_CHECK(cudaMalloc3DArray(&array_, &format, make_cudaExtent(nx, ny, nz),
        writable ? cudaArraySurfaceLoadStore : cudaArrayDefault));

    cudaResourceDesc resource{};
    resource.resType = cudaResourceTypeArray;
    resource.res.array.array = array_;

    cudaTextureDesc description{};
    const cudaTextureAddressMode addressMode =
        clampToEdge ? cudaAddressModeClamp : cudaAddressModeBorder;
    description.addressMode[0] = addressMode;
    description.addressMode[1] = addressMode;
    description.addressMode[2] = addressMode;
    description.filterMode = cudaFilterModeLinear;
    description.readMode = cudaReadModeElementType;
    description.normalizedCoords = 0;
    try {
        CUDA_CHECK(cudaCreateTextureObject(&texture_, &resource, &description, nullptr));
        if (writable) {
            CUDA_CHECK(cudaCreateSurfaceObject(&surface_, &resource));
        }
    } catch (...) {
        releaseNoexcept();
        throw;
    }
}

VolumeTexture::~VolumeTexture() noexcept {
    releaseNoexcept();
}

VolumeTexture::VolumeTexture(VolumeTexture&& other) noexcept
    : array_(std::exchange(other.array_, nullptr)),
      texture_(std::exchange(other.texture_, 0)),
      surface_(std::exchange(other.surface_, 0)),
      nx_(other.nx_), ny_(other.ny_), nz_(other.nz_) {}

VolumeTexture& VolumeTexture::operator=(VolumeTexture&& other) noexcept {
    if (this != &other) {
        releaseNoexcept();
        array_ = std::exchange(other.array_, nullptr);
        texture_ = std::exchange(other.texture_, 0);
        surface_ = std::exchange(other.surface_, 0);
        nx_ = other.nx_;
        ny_ = other.ny_;
        nz_ = other.nz_;
    }
    return *this;
}

void VolumeTexture::releaseNoexcept() noexcept {
    if (surface_ != 0) {
        reportCudaCleanupError(cudaDestroySurfaceObject(surface_));
        surface_ = 0;
    }
    if (texture_ != 0) {
        reportCudaCleanupError(cudaDestroyTextureObject(texture_));
        texture_ = 0;
    }
    if (array_ != nullptr) {
        reportCudaCleanupError(cudaFreeArray(array_));
        array_ = nullptr;
    }
}

void VolumeTexture::copyFrom(GridView3D<const float> source) {
    if (source.nx != nx_ || source.ny != ny_ || source.nz != nz_) {
        throw std::invalid_argument("Volume texture and source grid dimensions do not match");
    }
    cudaMemcpy3DParms copy{};
    copy.srcPtr = make_cudaPitchedPtr(
        const_cast<float*>(source.data), source.nx * sizeof(float), source.nx, source.ny);
    copy.dstArray = array_;
    copy.extent = make_cudaExtent(source.nx, source.ny, source.nz);
    copy.kind = cudaMemcpyDeviceToDevice;
    CUDA_CHECK(cudaMemcpy3D(&copy));
}

CudaRenderer::CudaRenderer(
    CudaFluidSolver& solver,
    Camera& camera,
    std::pair<size_t, size_t> resolution)
    : camera_(camera), solver_(solver),
      density_(solver.nx(), solver.ny(), solver.nz(), cudaCreateChannelDesc<float>(), false),
      temperature_(solver.nx(), solver.ny(), solver.nz(), cudaCreateChannelDesc<float>(), false),
      lightDepth_(solver.nx(), solver.ny(), solver.nz(), cudaCreateChannelDesc<float4>(), true),
      sdf_(solver.nx(), solver.ny(), solver.nz(), cudaCreateChannelDesc<float>(), false, true),
      velocity_(solver.nx(), solver.ny(), solver.nz(), cudaCreateChannelDesc<float4>(), true),
      skyDepth_(checkedElementCount(solver.nx(), solver.ny(), solver.nz())),
      frameIndex_(0) {
    setResolution(resolution.first, resolution.second);
}

void CudaRenderer::setResolution(size_t w, size_t h) {
    if (w == 0 || h == 0
        || w > static_cast<size_t>(std::numeric_limits<int>::max())
        || h > static_cast<size_t>(std::numeric_limits<int>::max())
        || w > std::numeric_limits<size_t>::max() / h
        || w * h > std::numeric_limits<size_t>::max() / 4) {
        throw std::invalid_argument("CUDA render resolution must be positive and fit in memory");
    }
    if (w == width_ && h == height_) {
        return;
    }
    DeviceBuffer<uint8_t> pixels(w * h * 4);
    DeviceBuffer<float4> historyHdrPixels0(w * h);
    DeviceBuffer<float4> historyHdrPixels1(w * h);
    devicePixels_ = std::move(pixels);
    historyHdrPixels0_ = std::move(historyHdrPixels0);
    historyHdrPixels1_ = std::move(historyHdrPixels1);
    previousCameraValid_ = false;  // The previous frame had another size, so its pixels do not line up
    width_ = w;
    height_ = h;
    updateRenderResolution();
}

void CudaRenderer::updateRenderResolution() {
    const size_t scale = static_cast<size_t>(std::max(renderSettings_.renderScale, 1));
    // Rounded up, so the render pixels cover the whole output even when the scale does not divide it
    const size_t w = (width_ + scale - 1) / scale;
    const size_t h = (height_ + scale - 1) / scale;
    if (w == renderWidth_ && h == renderHeight_) {
        return;
    }
    DeviceBuffer<float4> hdrPixels(w * h);
    DeviceBuffer<float3> motionPixels(w * h);
    hdrPixels_ = std::move(hdrPixels);
    motionPixels_ = std::move(motionPixels);
    renderWidth_ = w;
    renderHeight_ = h;
}

std::pair<size_t, size_t> CudaRenderer::getResolution() const {
    return std::pair<size_t, size_t>(width_, height_);
}

namespace {

RenderParams makeRenderParams(const CudaFluidSolver& solver, const LightingSettings& lighting) {
    RenderParams params{};
    params.cellSize = solver.spacing();
    params.bounds = make_float3(
        solver.nx() * params.cellSize,
        solver.ny() * params.cellSize,
        solver.nz() * params.cellSize);
    const float azimuth = DirectX::XMConvertToRadians(lighting.lightAzimuth);
    const float elevation = DirectX::XMConvertToRadians(lighting.lightElevation);
    params.lightDirection = make_float3(
        std::cos(elevation) * std::cos(azimuth),
        std::sin(elevation),
        std::cos(elevation) * std::sin(azimuth));
    params.sunRadiance = multiply(lighting.sunColor, lighting.sunIntensity);
    params.skyRadiance = multiply(lighting.skyColor, lighting.ambientIntensity);
    params.extinction = lighting.extinction;
    params.albedo = lighting.albedo;
    params.phaseG = lighting.phaseG;
    params.emissionStrength = lighting.emissionStrength;
    params.exposure = lighting.exposure;
    params.lit = lighting.lit ? 1 : 0;
    params.emission = lighting.emission ? 1 : 0;
    params.floor = lighting.floor ? 1 : 0;
    params.colored = solver.colored() ? 1 : 0;
    return params;
}

}

void CudaRenderer::updateVolumes() {
    const uint64_t solverVersion = solver_.version();
    const GridView3D<const float> density = solver_.densityView();
    if (densityVersion_ != solverVersion) {
        density_.copyFrom(density);
        sdf_.copyFrom(solver_.sdfView());
        densityVersion_ = solverVersion;
        const dim3 t(8, 8, 4);
        const dim3 b(
            (density.nx + t.x - 1) / t.x,
            (density.ny + t.y - 1) / t.y,
            (density.nz + t.z - 1) / t.z);
        velocityKernel<<<b, t>>>(
            solver_.uView(), solver_.vView(), solver_.wView(), velocity_.surface(), solver_.nx(), solver_.ny(), solver_.nz()
        );
        CUDA_CHECK(cudaGetLastError());
    }
    // Skipped while emission is off, so the version stays old and turning emission back on uploads the current temperature instead of showing the one from when it was turned off.
    if (lighting_.emission && temperatureVersion_ != solverVersion) {
        temperature_.copyFrom(solver_.temperatureView());
        temperatureVersion_ = solverVersion;
    }
    if (solver_.colored() && colorVersion_ != solverVersion) {
        if (color_.texture() == 0) {
            color_ = VolumeTexture(density.nx, density.ny, density.nz,
                cudaCreateChannelDesc<float4>(), true);
        }
        const dim3 t(8, 8, 4);
        const dim3 b(
            (density.nx + t.x - 1) / t.x,
            (density.ny + t.y - 1) / t.y,
            (density.nz + t.z - 1) / t.z);
        colorKernel<<<b, t>>>(
            solver_.colorView(0), solver_.colorView(1), solver_.colorView(2), color_.surface());
        CUDA_CHECK(cudaGetLastError());
        colorVersion_ = solverVersion;
    }
    // Unlit rendering never reads the light volume. lightVolumeInputs_ is left as it was, so it
    // still describes what the volume holds, and switching back to lit rebuilds it only if needed.
    if (!lighting_.lit) {
        return;
    }

    const LightVolumeInputs inputs{
        solverVersion, lighting_.lightAzimuth, lighting_.lightElevation, lighting_.extinction};
    if (inputs == lightVolumeInputs_) {
        return;
    }
    lightVolumeInputs_ = inputs;

    const RenderParams params = makeRenderParams(solver_, lighting_);
    const dim3 columnThreads(16, 16);
    const dim3 columnBlocks(
        (density.nx + columnThreads.x - 1) / columnThreads.x,
        (density.nz + columnThreads.y - 1) / columnThreads.y);
    skyDepthKernel<<<columnBlocks, columnThreads>>>(
        density, skyDepth_.data(), params.extinction * params.cellSize);
    CUDA_CHECK(cudaGetLastError());

    const dim3 threads(8, 8, 4);
    const dim3 blocks(
        (density.nx + threads.x - 1) / threads.x,
        (density.ny + threads.y - 1) / threads.y,
        (density.nz + threads.z - 1) / threads.z);
    lightDepthKernel<<<blocks, threads>>>(
        density_.texture(), sdf_.texture(), skyDepth_.data(), lightDepth_.surface(),
        density.nx, density.ny, density.nz, params);
    CUDA_CHECK(cudaGetLastError());
}

// Check and update parameters
bool CudaRenderer::historyNeedsReset() {
    // Pull-style change detection: each source keeps its own version, and the renderer
    // remembers the version its history was built from. Nobody has to notify the renderer.
    const uint64_t solverVersion = solver_.version();
    bool versionChanged = (solverVersion != historySolverVersion_);
    bool timeAdvanced   = (solver_.time() > lastRenderTime_);
    bool renderChanged  = (renderSettings_ != historyRenderSettings_);
    bool reset          = (versionChanged && !timeAdvanced) || radianceSettingsDiffer(lighting_, historyLighting_) || renderChanged;
    historySolverVersion_ = solverVersion;
    historyLighting_ = lighting_;
    historyRenderSettings_ = renderSettings_;
    return reset;
}

void CudaRenderer::renderToDevice() {
    RenderCamera renderCamera{};
    renderCamera.position = toFloat3(camera_.getPosition());
    renderCamera.front = toFloat3(camera_.getFront());
    renderCamera.right = toFloat3(camera_.getRight());
    renderCamera.up = toFloat3(camera_.getUp());
    renderCamera.perspective = camera_.isPerspective() ? 1 : 0;
    if (renderCamera.perspective) {
        renderCamera.tangentHalfFov = std::tan(
            DirectX::XMConvertToRadians(camera_.getFovY()) * 0.5f);
    } else {
        renderCamera.halfHeight = camera_.getOrthographicZoom() * 0.5f;
        renderCamera.halfWidth = renderCamera.halfHeight
            * static_cast<float>(width_) / static_cast<float>(height_);
    }

    PROFILE_GPU(GpuStage::Volumes, updateVolumes());
    updateRenderResolution();  // The UI may have changed the scale since the last frame

    constexpr int tile = 16;
    const dim3 threads(tile, tile);
    const dim3 outputBlocks(
        (static_cast<unsigned int>(width_) + tile - 1) / tile,
        (static_cast<unsigned int>(height_) + tile - 1) / tile);
    const dim3 renderBlocks(
        (static_cast<unsigned int>(renderWidth_) + tile - 1) / tile,
        (static_cast<unsigned int>(renderHeight_) + tile - 1) / tile);
    RenderParams params = makeRenderParams(solver_, lighting_);
    params.marchStepCells = std::max(renderSettings_.stepCells, 0.05f);  // A zero step would never advance
    
    const int sampleCount = 8 * renderSettings_.renderScale * renderSettings_.renderScale;
    const int index = frameIndex_ % sampleCount + 1;
    float2 jitterRay = {halton(index, 2) - 0.5f, halton(index, 3) - 0.5f};
    const float deltaTime = solver_.time() - lastRenderTime_;
    {
        const GpuScope scope(GpuStage::RayMarch);
        renderKernel<<<renderBlocks, threads>>>(
            density_.texture(), temperature_.texture(), color_.texture(),
            lightDepth_.texture(), sdf_.texture(), velocity_.texture(),
            params, renderCamera, makeSolidSet(solver_.solids()),
            static_cast<int>(renderWidth_), static_cast<int>(renderHeight_), frameIndex_, jitterRay,
            hdrPixels_.data(), motionPixels_.data());
        CUDA_CHECK(cudaGetLastError());
    }
    {
        const GpuScope scope(GpuStage::Resolve);
        resolveKernel<<<outputBlocks, threads>>>(
            hdrPixels_.data(), historyHdrPixels0_.data(),  historyHdrPixels1_.data(), motionPixels_.data(), devicePixels_.data(),
            params, previousCamera_, previousCameraValid_, sameCamera(previousCamera_, renderCamera), renderCamera,
            static_cast<int>(width_), static_cast<int>(height_),
            static_cast<int>(renderWidth_), static_cast<int>(renderHeight_),
            historyNeedsReset(), kMaxAccumulatedFrames, fmaxf(deltaTime, 0.0f), jitterRay, outline_);
        CUDA_CHECK(cudaGetLastError());
    }
    std::swap(historyHdrPixels0_, historyHdrPixels1_);

    previousCamera_ = renderCamera;
    previousCameraValid_ = true;
    frameIndex_++;

    lastRenderTime_ = solver_.time();
}

void CudaRenderer::render(uint8_t* destination, size_t destinationSize) {
    const size_t pixelBytes = width_ * height_ * 4;
    if (destination == nullptr || destinationSize != pixelBytes) {
        throw std::invalid_argument("CUDA render destination size does not match the resolution");
    }

    renderToDevice();
    
    PROFILE_GPU(GpuStage::Readback, CUDA_CHECK(cudaMemcpy(
        destination, devicePixels_.data(), pixelBytes, cudaMemcpyDeviceToHost)));
}

void CudaRenderer::render(cudaArray_t destination) {
    renderToDevice();

    PROFILE_GPU(GpuStage::Readback, CUDA_CHECK(cudaMemcpy2DToArrayAsync(
        destination,
        0, 0,                       // Target offset: 0 byte, 0 line
        devicePixels_.data(),       // Source
        width_ * 4,                 // Source pitch: bytes in a line
        width_ * 4,                 // Width to copy in byte
        height_,                    // Number of lines
        cudaMemcpyDeviceToDevice,
        0                           // Stream: default
    )));
}
