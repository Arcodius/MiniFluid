#include <string.h>
#include <math.h>
#include <stdlib.h>
#include <exception>
#include <string>

#include <SDL3/SDL.h>
#include <SDL3/SDL_main.h>

#include <imgui.h>
#include <imgui_impl_sdl3.h>
#include <imgui_impl_sdlrenderer3.h>

#include "camera.h"
#include "scene_presets.h"
#include "cuda/cuda_fluid_solver.h"
#include "cuda/cuda_renderer.h"
#include "cuda/d3d11_interop.h"
#include "profile/profiler.h"
#include "profile/profiler_ui.h"

uint8_t* gFrameBuffer;
std::vector<uint8_t> gSliceBuffer;
SDL_Window* gSDLWindow;
SDL_Renderer* gSDLRenderer;
SDL_Texture* gRenderTexture;
SDL_Texture* gSliceTexture;
D3D11InteropTarget gInterop;  // Invalid unless init() succeeded; then frames skip the host readback
static int gDone;
static bool gScreenshotRequested;
static std::string gScreenshotPath; // Empty: next free screenshot_N.png
// With --record <dir>, every simulation step renders one frame and saves it as
// <dir>/frame_<step>.png, where <step> is gTotalSteps after that step.
static std::string gRecordDirectory;  // Empty: not recording
static bool gRecordFrameRequested;
const int WINDOW_WIDTH = 768;
const int WINDOW_HEIGHT = 768;
const int RENDER_WIDTH = 768;
const int RENDER_HEIGHT = 768;
constexpr size_t FRAME_BYTES = static_cast<size_t>(RENDER_WIDTH) * RENDER_HEIGHT * 4;
const int SIM_W = 128;
const int SIM_WIDTH = SIM_W;
const int SIM_HEIGHT = SIM_W * 1.5;
const int SIM_DEPTH = SIM_W;
int SLICE_DEPTH = SIM_DEPTH / 2;
constexpr double SIMULATION_DT = 1.0 / 60.0;

CudaFluidSolver solver = CudaFluidSolver(SIM_WIDTH, SIM_HEIGHT, SIM_DEPTH, 1.0f / SIM_WIDTH, 1.0f);
std::vector<ScenePreset> gPresets = makeScenePresets();
int gPresetIndex = 0;
std::vector<Solid> gSolids;
int gSelectedSolid = -1;
bool gSolidDirty = false;
bool gDrawSolidsWindow = false;

bool SMOOTH_RENDERING = true;
bool PAUSE = false;

// Simulation steps taken since startup, including the --start-steps pre-roll. With
// --exit-steps, the interactive loop exits once this reaches gExitSteps (-1: never).
long long gTotalSteps = 0;
long long gExitSteps = -1;
// With --exit-after, the interactive loop exits after this much wall-clock time (0: never),
// so paused benchmarks can run unattended.
Uint64 gExitAfterNs = 0;
Uint64 gLoopStartNs = 0;

Camera* camera;
CudaRenderer* cudaRenderer;
bool gMouseLookActive;
bool gImGuiActive;          // ImGui is only set up for the interactive loop, not for --capture
std::string gOutputDirectory;
std::string gGpuName;

enum class DisplayQuantity {
    Density,
    Divergence
};
DisplayQuantity gDisplayQuantity = DisplayQuantity::Density;

// Simulation and rendering are paced independently. Each simulation step always advances SIMULATION_DT of simulated time; the simulation limit only sets how many steps run per wall-clock second, so a limit other than 60 plays the scene faster or slower than real time.
struct FrameRateSettings {
    bool windowVisible = true;
    bool limitSimulation = true;
    int simulationFps = 60;
    bool limitRender = true;
    int renderFps = 120;
};
FrameRateSettings gFrameRate;

// Counts events over half-second windows to report a rate in events per second.
struct RateMeter {
    Uint64 windowStartNs = 0;
    int count = 0;
    double rate = 0.0;

    void add(Uint64 nowNs, int events) {
        if (windowStartNs == 0) {
            windowStartNs = nowNs;
        }
        count += events;
        const Uint64 elapsed = nowNs - windowStartNs;
        if (elapsed >= 500'000'000ull) {
            rate = count * 1.0e9 / static_cast<double>(elapsed);
            windowStartNs = nowNs;
            count = 0;
        }
    }
};
RateMeter gSimulationRate;
RateMeter gRenderRate;

SDL_FRect calDstRect(int outputWidth, int outputHeight, int simWidth, int simHeight) {
    const float scaleX = static_cast<float>(outputWidth) / simWidth;
    const float scaleY = static_cast<float>(outputHeight) / simHeight;
    const float scale = std::min(scaleX, scaleY);
    const float width  = simWidth  * scale;
    const float height = simHeight * scale;

    SDL_FRect dst_rect;
    dst_rect.x = (outputWidth  - width)  * 0.5f;
    dst_rect.y = (outputHeight - height) * 0.5f;
    dst_rect.w = width;
    dst_rect.h = height;
    return dst_rect;
}

void updateProfilerMetadata() {
    profiler().setMetadata({
        {"scene", gPresets[gPresetIndex].name},
        {"grid", std::to_string(SIM_WIDTH) + "x" + std::to_string(SIM_HEIGHT) + "x" + std::to_string(SIM_DEPTH)},
        {"render", std::to_string(RENDER_WIDTH) + "x" + std::to_string(RENDER_HEIGHT)},
        {"dt", std::to_string(SIMULATION_DT)},
        {"pressure_cycles", std::to_string(solver.parameters().pressureCycles)},
        {"multigrid_levels", std::to_string(solver.multigridLevels())},
        {"gpu", gGpuName},
    });
}

void applyPreset(int index) {
    gPresetIndex = std::clamp(index, 0, static_cast<int>(gPresets.size()) - 1);
    const ScenePreset& preset = gPresets[gPresetIndex];
    solver.parameters() = preset.parameters;
    solver.setEmitters(preset.emitters);
    gSolids = preset.solids;  // An editable copy; the preset itself never changes
    solver.setSolids(gSolids);
    gSelectedSolid = -1;
    gSolidDirty = false;
    solver.reset();
    updateProfilerMetadata();
    SDL_Log("Scene %d: %s", gPresetIndex + 1, preset.name);
}

void OnInit() {
    const float h = solver.spacing();
    const Vector3 center(0.5f * SIM_WIDTH * h, 0.45f * SIM_HEIGHT * h, 0.5f * SIM_DEPTH * h);
    camera = new Camera();
    camera->setFovY(50.0f);
    camera->setPosition(center + Vector3(0.95f, 0.12f, 1.65f));
    camera->lookAt(center);
    cudaRenderer = new CudaRenderer(solver, *camera, {RENDER_WIDTH, RENDER_HEIGHT});
    // Solids come with the scene: applyPreset sets them.
}

bool update(float deltaTime) {
    SDL_Event e;
    while (SDL_PollEvent(&e)) {
        if (gImGuiActive) {
            ImGui_ImplSDL3_ProcessEvent(&e);
        }
        if (e.type == SDL_EVENT_QUIT) {
            return false;
        }
        // SDL recreated every texture (driver update, TDR...), so the registered D3D11 texture is gone.
        if (e.type == SDL_EVENT_RENDER_DEVICE_RESET && gInterop.valid()) {
            if (!gInterop.init(gSDLRenderer, gRenderTexture)) {
                SDL_Log("CUDA-D3D11 interop lost after device reset, using the readback path");
            }
        }
        // While the cursor is over the profiler window, or a widget has keyboard focus,
        // the input belongs to ImGui. Releasing buttons is always handled below.
        const bool uiMouse = gImGuiActive && ImGui::GetIO().WantCaptureMouse;
        const bool uiKeyboard = gImGuiActive && ImGui::GetIO().WantCaptureKeyboard;
        LightingSettings& lighting = cudaRenderer->lighting();
        if (e.type == SDL_EVENT_KEY_UP && e.key.key == SDLK_F1) {
            profiler().setWindowVisible(!profiler().windowVisible());
        }
        if (e.type == SDL_EVENT_KEY_UP && e.key.key == SDLK_F2) {
            gFrameRate.windowVisible = !gFrameRate.windowVisible;
        }
        if (e.type == SDL_EVENT_KEY_UP && e.key.key == SDLK_F3) {
            gDrawSolidsWindow = !gDrawSolidsWindow;
        }
        if (e.type == SDL_EVENT_KEY_UP && !uiKeyboard) {
            switch (e.key.key) {
            case SDLK_ESCAPE:
                return false;
            case SDLK_SPACE:
                PAUSE = !PAUSE;
                break;
            case SDLK_M:
                SMOOTH_RENDERING = !SMOOTH_RENDERING;
                SDL_SetTextureScaleMode(gRenderTexture, SMOOTH_RENDERING ? SDL_SCALEMODE_LINEAR : SDL_SCALEMODE_NEAREST);
                SDL_SetTextureScaleMode(gSliceTexture, SMOOTH_RENDERING ? SDL_SCALEMODE_LINEAR : SDL_SCALEMODE_NEAREST);
                break;
            case SDLK_V:
                gDisplayQuantity = (gDisplayQuantity == DisplayQuantity::Divergence) ? DisplayQuantity::Density : DisplayQuantity::Divergence;
                break;
            case SDLK_P:
                gScreenshotRequested = true;
                break;
            case SDLK_R:
                solver.reset();
                break;
            case SDLK_L:
                lighting.lit = !lighting.lit;
                break;
            case SDLK_F:
                lighting.emission = !lighting.emission;
                break;
            case SDLK_G:
                lighting.floor = !lighting.floor;
                break;
            case SDLK_1:
            case SDLK_2:
            case SDLK_3:
            case SDLK_4:
            case SDLK_5:
            case SDLK_6:
            case SDLK_7:
            case SDLK_8:
            case SDLK_9:
                if (static_cast<int>(e.key.key - SDLK_1) < static_cast<int>(gPresets.size())) {
                    applyPreset(static_cast<int>(e.key.key - SDLK_1));
                }
                break;
            default:
                break;
            }
        }
        if (e.type == SDL_EVENT_KEY_DOWN && !uiKeyboard && e.key.key == SDLK_UP) {
            SLICE_DEPTH++;
            SLICE_DEPTH = std::clamp(SLICE_DEPTH, 0, SIM_DEPTH - 1);
        }
        if (e.type == SDL_EVENT_KEY_DOWN && !uiKeyboard && e.key.key == SDLK_DOWN) {
            SLICE_DEPTH--;
            SLICE_DEPTH = std::clamp(SLICE_DEPTH, 0, SIM_DEPTH - 1);
        }
        if (e.type == SDL_EVENT_MOUSE_BUTTON_DOWN && !uiMouse
            && e.button.button == SDL_BUTTON_RIGHT) {
            gMouseLookActive = true;
        }
        if (e.type == SDL_EVENT_MOUSE_BUTTON_UP
            && e.button.button == SDL_BUTTON_RIGHT) {
            gMouseLookActive = false;
        }
        if (e.type == SDL_EVENT_MOUSE_MOTION && gMouseLookActive) {
            camera->processMouseMotion(e.motion.xrel, e.motion.yrel);
        }
        if (e.type == SDL_EVENT_MOUSE_WHEEL && !uiMouse) {
            const float direction = e.wheel.direction == SDL_MOUSEWHEEL_FLIPPED
                ? -1.0f
                : 1.0f;
            camera->handleScroll(direction * e.wheel.y, deltaTime);
        }
        if (e.type == SDL_EVENT_WINDOW_FOCUS_LOST) {
            gMouseLookActive = false;
        }
    }

    if (gImGuiActive && ImGui::GetIO().WantCaptureKeyboard) {
        return true;
    }
    const bool* keyboardState = SDL_GetKeyboardState(nullptr);
    const bool movingForward = keyboardState[SDL_SCANCODE_W];
    const bool movingBackward = keyboardState[SDL_SCANCODE_S];
    const bool movingLeft = keyboardState[SDL_SCANCODE_A];
    const bool movingRight = keyboardState[SDL_SCANCODE_D];
    const float movementDeltaTime =
        deltaTime * ((movingForward || movingBackward)
            && (movingLeft || movingRight) ? 0.70710678f : 1.0f);
    if (movingForward) {
        camera->handleKeyPress('w', movementDeltaTime);
    }
    if (movingBackward) {
        camera->handleKeyPress('s', movementDeltaTime);
    }
    if (movingLeft) {
        camera->handleKeyPress('a', movementDeltaTime);
    }
    if (movingRight) {
        camera->handleKeyPress('d', movementDeltaTime);
    }

    // Held keys rotate the sun: Left / Right for azimuth, Page Up / Page Down for elevation.
    constexpr float lightDegreesPerSecond = 60.0f;
    LightingSettings& lighting = cudaRenderer->lighting();
    if (keyboardState[SDL_SCANCODE_LEFT]) {
        lighting.lightAzimuth -= lightDegreesPerSecond * deltaTime;
    }
    if (keyboardState[SDL_SCANCODE_RIGHT]) {
        lighting.lightAzimuth += lightDegreesPerSecond * deltaTime;
    }
    if (keyboardState[SDL_SCANCODE_PAGEUP]) {
        lighting.lightElevation += lightDegreesPerSecond * deltaTime;
    }
    if (keyboardState[SDL_SCANCODE_PAGEDOWN]) {
        lighting.lightElevation -= lightDegreesPerSecond * deltaTime;
    }
    lighting.lightAzimuth = std::fmod(lighting.lightAzimuth + 360.0f, 360.0f);
    lighting.lightElevation = std::clamp(lighting.lightElevation, 5.0f, 89.0f);
    return true;
}

void saveScreenshot(const std::string& path) {
    SDL_Surface* screenshot = SDL_RenderReadPixels(gSDLRenderer, nullptr);
    if (!screenshot) {
        SDL_Log("Failed to capture screenshot: %s", SDL_GetError());
        return;
    }
    // PNG by default; a path ending in .bmp keeps the old BMP output.
    const bool bmp = path.size() >= 4 && SDL_strcasecmp(path.c_str() + path.size() - 4, ".bmp") == 0;
    const bool saved = bmp ? SDL_SaveBMP(screenshot, path.c_str()) : SDL_SavePNG(screenshot, path.c_str());
    if (!saved) {
        SDL_Log("Failed to save screenshot to %s: %s", path.c_str(), SDL_GetError());
    } else {
        SDL_Log("Screenshot saved to %s", path.c_str());
    }
    SDL_DestroySurface(screenshot);
}

std::string nextScreenshotPath() {
    const char* basePath = SDL_GetBasePath();
    if (!basePath) {
        SDL_Log("Failed to get application directory: %s", SDL_GetError());
        return "screenshot.png";
    }
    std::string screenshotPath;
    for (Uint64 index = 1;; ++index) {
        screenshotPath = std::string(basePath) + "screenshot_" + std::to_string(index) + ".png";
        SDL_PathInfo pathInfo;
        if (!SDL_GetPathInfo(screenshotPath.c_str(), &pathInfo)) {
            return screenshotPath;
        }
    }
}

#pragma region UI

void drawFrameRateWindow() {
    const ImGuiIO& io = ImGui::GetIO();
    ImGui::SetNextWindowPos(ImVec2(io.DisplaySize.x - 10.0f, 10.0f), ImGuiCond_FirstUseEver, ImVec2(1.0f, 0.0f));
    ImGui::SetNextWindowBgAlpha(0.88f);
    if (ImGui::Begin("Frame Rate (F2)", &gFrameRate.windowVisible, ImGuiWindowFlags_AlwaysAutoResize)) {
        ImGui::Checkbox("Limit simulation", &gFrameRate.limitSimulation);
        ImGui::BeginDisabled(!gFrameRate.limitSimulation);
        ImGui::SetNextItemWidth(160.0f);
        ImGui::SliderInt("Steps/s", &gFrameRate.simulationFps, 1, 240, "%d", ImGuiSliderFlags_AlwaysClamp);
        ImGui::EndDisabled();

        ImGui::Checkbox("Limit render", &gFrameRate.limitRender);
        ImGui::BeginDisabled(!gFrameRate.limitRender);
        ImGui::SetNextItemWidth(160.0f);
        ImGui::SliderInt("Frames/s", &gFrameRate.renderFps, 1, 480, "%d", ImGuiSliderFlags_AlwaysClamp);
        ImGui::EndDisabled();

        if (ImGui::Button("Defaults")) {
            gFrameRate = FrameRateSettings{};
        }

        // Each change restarts the TAA history. Sliders rather than text input: typing "10" would otherwise pass through "1" and restart twice.
        ImGui::Separator();
        RenderSettings& renderSettings = cudaRenderer->renderSettings();
        ImGui::SetNextItemWidth(160.0f);
        ImGui::SliderFloat("Step cells", &renderSettings.stepCells, 0.25f, 40.0f, "%.2f",
            ImGuiSliderFlags_Logarithmic | ImGuiSliderFlags_AlwaysClamp);
        ImGui::SetNextItemWidth(160.0f);
        ImGui::SliderInt("Render scale", &renderSettings.renderScale, 1, 4, "1/%d",
            ImGuiSliderFlags_AlwaysClamp);

        ImGui::Separator();
        ImGui::Text("Simulation: %.1f steps/s%s", gSimulationRate.rate, PAUSE ? " (paused)" : "");
        ImGui::Text("Render:     %.1f FPS", gRenderRate.rate);
        ImGui::TextDisabled("Step dt = 1/%.0f s (fixed)", 1.0 / SIMULATION_DT);
    }
    ImGui::End();
}

// The size field means something different for every type, so a type change starts from these.
Solid makeDefaultSolid(SolidType type, float3 center) {
    switch (type) {
        case SolidType::Sphere: return makeSphere(center, 0.08f);
        case SolidType::Capsule: return makeCapsule(center, 0.05f, 0.08f);
        default: return makeBox(center, make_float3(0.07f, 0.07f, 0.07f));
    }
}

const char* solidTypeName(SolidType type) {
    switch (type) {
        case SolidType::Sphere: return "Sphere";
        case SolidType::Box: return "Box";
        case SolidType::Capsule: return "Capsule";
        default: return "?";
    }
}

// Only edits gSolids and raises gSolidDirty; loop() voxelizes the result once per iteration.
void drawSolidsWindow() {
    ImGui::SetNextWindowPos(ImVec2(10.0f, 10.0f), ImGuiCond_FirstUseEver);
    ImGui::SetNextWindowBgAlpha(0.88f);
    if (ImGui::Begin("Solids (F3)", &gDrawSolidsWindow, ImGuiWindowFlags_AlwaysAutoResize)) {
        const int count = static_cast<int>(gSolids.size());

        ImGui::BeginDisabled(count >= kMaxSolids);
        if (ImGui::Button("Add")) {
            // Just above the bottom emitter, so the effect on the smoke shows at once
            gSolids.push_back(makeDefaultSolid(SolidType::Box, make_float3(0.5f, 0.25f, 0.5f)));
            gSelectedSolid = count;
            gSolidDirty = true;
        }
        ImGui::EndDisabled();
        ImGui::SameLine();
        ImGui::Text("%d / %d", static_cast<int>(gSolids.size()), kMaxSolids);

        for (int i = 0; i < static_cast<int>(gSolids.size()); ++i) {
            ImGui::PushID(i);  // Two boxes have the same label but must be different widgets
            if (ImGui::Selectable(solidTypeName(gSolids[i].type), i == gSelectedSolid)) {
                gSelectedSolid = i;
            }
            ImGui::PopID();
        }

        if (gSelectedSolid >= 0 && gSelectedSolid < static_cast<int>(gSolids.size())) {
            ImGui::Separator();
            Solid& solid = gSolids[gSelectedSolid];
            const float minSize = 2.0f * solver.spacing();  // Thinner solids can fall between cell centers
            constexpr float maxSize = 0.5f;
            constexpr float speed = 0.002f;                 // World units per pixel dragged
            constexpr ImGuiSliderFlags clamp = ImGuiSliderFlags_AlwaysClamp;
            ImGui::PushItemWidth(200.0f);

            int typeIndex = static_cast<int>(solid.type) - 1;  // SolidType starts at 1
            if (ImGui::Combo("Type", &typeIndex, "Sphere\0Box\0Capsule\0")) {
                solid = makeDefaultSolid(static_cast<SolidType>(typeIndex + 1), solid.center);
                gSolidDirty = true;
            }

            gSolidDirty |= ImGui::DragFloat3("Center", &solid.center.x, speed, 0.0f, 1.5f, "%.3f", clamp);
            switch (solid.type) {
                case SolidType::Sphere:
                    gSolidDirty |= ImGui::DragFloat("Radius", &solid.size.x, speed, minSize, maxSize, "%.3f", clamp);
                    break;
                case SolidType::Box:
                    gSolidDirty |= ImGui::DragFloat3("Half size", &solid.size.x, speed, minSize, maxSize, "%.3f", clamp);
                    break;
                case SolidType::Capsule:
                    gSolidDirty |= ImGui::DragFloat("Radius", &solid.size.x, speed, minSize, maxSize, "%.3f", clamp);
                    gSolidDirty |= ImGui::DragFloat("Half length", &solid.size.y, speed, 0.0f, maxSize, "%.3f", clamp);
                    break;
                default:
                    break;
            }
            ImGui::PopItemWidth();

            // Last, because erasing invalidates the reference above
            if (ImGui::Button("Delete")) {
                gSolids.erase(gSolids.begin() + gSelectedSolid);
                gSelectedSolid = std::min(gSelectedSolid, static_cast<int>(gSolids.size()) - 1);
                gSolidDirty = true;
            }
        }
    }
    ImGui::End();
}

void drawUi() {
    const CpuScope scope(CpuStage::Ui);
    ImGui_ImplSDLRenderer3_NewFrame();
    ImGui_ImplSDL3_NewFrame();
    ImGui::NewFrame();
    if (gFrameRate.windowVisible) {
        drawFrameRateWindow();
    }
    if (gDrawSolidsWindow) {
        drawSolidsWindow();
    }
    if (profiler().windowVisible()) {
        ProfilerContext context;
        context.sceneName = gPresets[gPresetIndex].name;
        context.nx = solver.nx();
        context.ny = solver.ny();
        context.nz = solver.nz();
        context.multigridLevels = solver.multigridLevels();
        context.pressureCycles = solver.parameters().pressureCycles;
        context.simulationDt = SIMULATION_DT;
        context.paused = PAUSE;
        context.outputDirectory = gOutputDirectory;
        drawProfilerWindow(profiler(), context);
    }
    ImGui::Render();
    ImGui_ImplSDLRenderer3_RenderDrawData(ImGui::GetDrawData(), gSDLRenderer);
}

#pragma endregion

void render(Uint64 aTicks) {
    SDL_Texture* texture;
    int textureWidth;
    int textureHeight;
    // Interop: CUDA copies the frame straight into the texture. Map waits for D3D to finish with it; unmap must come before SDL_RenderTexture draws it.
    cudaArray* renderArray = nullptr;
    if (gInterop.valid()) {
        const CpuScope renderScope(CpuStage::Render);
        renderArray = gInterop.map();
        if (renderArray != nullptr) {
            cudaRenderer->render(renderArray);
        }
    }
    if (renderArray != nullptr) {
        PROFILE_CPU(CpuStage::Upload, gInterop.unmap());
    } else {
        // Readback path: no interop, or this frame's map failed
        PROFILE_CPU(CpuStage::Render, cudaRenderer->render(gFrameBuffer, FRAME_BYTES));
        const CpuScope upload(CpuStage::Upload);
        if (!SDL_UpdateTexture(gRenderTexture, nullptr, gFrameBuffer, RENDER_WIDTH * 4)) {
            SDL_Log("Failed to update texture: %s", SDL_GetError());
        }
    }
    texture = gRenderTexture;
    textureWidth = RENDER_WIDTH;
    textureHeight = RENDER_HEIGHT;

    {
        const CpuScope present(CpuStage::Present);
        int out_width = 0, out_height = 0;
        SDL_GetCurrentRenderOutputSize(gSDLRenderer, &out_width, &out_height);
        SDL_FRect dst_rect = calDstRect(out_width, out_height, textureWidth, textureHeight);
        SDL_SetRenderDrawColor(gSDLRenderer, 0, 0, 0, 255);
        SDL_RenderClear(gSDLRenderer);
        SDL_RenderTexture(gSDLRenderer, texture, nullptr, &dst_rect); // use all texture
    }

    // Taken before the overlay is drawn, so screenshots never contain the profiler window.
    if (gScreenshotRequested) {
        gScreenshotRequested = false;
        saveScreenshot(gScreenshotPath.empty() ? nextScreenshotPath() : gScreenshotPath);
    }
    if (gRecordFrameRequested) {
        gRecordFrameRequested = false;
        char name[32];
        SDL_snprintf(name, sizeof(name), "frame_%06lld.png", gTotalSteps);
        saveScreenshot(gRecordDirectory + "/" + name);
    }

    if (gImGuiActive) {
        drawUi();
    }

    PROFILE_CPU(CpuStage::Present, SDL_RenderPresent(gSDLRenderer)); // Future need: change to SDL_LockTexture
}

void updateWindowTitle(Uint64 ticks) {
    static Uint64 last_ticks = ticks;
    static int frames = 0;
    ++frames;
    if (ticks - last_ticks < 500) {
        return;
    }
    const double fps = frames * 1000.0 / static_cast<double>(ticks - last_ticks);
    const std::string title = "MiniFluid - " + std::string(gPresets[gPresetIndex].name)
        + " - " + std::to_string(static_cast<int>(fps + 0.5)) + " FPS"
        + (PAUSE ? " (paused)" : "")
        + (profiler().recording() ? " [REC]" : "");
    SDL_SetWindowTitle(gSDLWindow, title.c_str());
    last_ticks = ticks;
    frames = 0;
}

// One iteration polls input, runs the simulation steps that are due, and renders if a frame
// is due. With both limits on, it then sleeps until the next deadline. A profiler frame spans
// from one rendered frame to the next, so its simSteps counts every step in between.
void loop() {
    static Uint64 prevNs = SDL_GetTicksNS();
    static double simAccumulator = 0.0;   // Seconds of wall time owed to the simulation
    static Uint64 nextRenderNs = 0;       // 0: render as soon as possible
    static bool frameOpen = false;
    static int frameSteps = 0;
    constexpr int maxStepsPerIteration = 4;

    FrameProfiler& frameProfiler = profiler();
    if (!frameOpen) {
        frameProfiler.beginFrame();
        frameOpen = true;
        frameSteps = 0;
    }

    const Uint64 nowNs = SDL_GetTicksNS();
    const double frameDt = std::min(static_cast<double>(nowNs - prevNs) / 1.0e9, 0.1);
    prevNs = nowNs;

    bool running;
    PROFILE_CPU(CpuStage::Input, running = update(static_cast<float>(frameDt)));
    if (!running) {
        gDone = 1;
        return;
    }

    // Apply solid edits before the steps, also while paused.
    if (gSolidDirty) {
        gSolidDirty = false;
        const Uint64 start = SDL_GetTicksNS();
        solver.setSolids(gSolids);
        SDL_Log("setSolids: %d solids, %.2f ms",
            static_cast<int>(gSolids.size()), (SDL_GetTicksNS() - start) / 1.0e6);
    }

    // Simulation. While recording, at most one step runs per iteration so each step gets its own frame.
    const bool recording = !gRecordDirectory.empty();
    const int stepLimit = recording ? 1 : maxStepsPerIteration;
    const double simInterval = 1.0 / std::max(gFrameRate.simulationFps, 1);
    int steps = 0;
    if (PAUSE) {
        simAccumulator = 0.0;
    } else {
        int stepsDue = 1;
        if (gFrameRate.limitSimulation) {
            simAccumulator += frameDt;
            stepsDue = std::min(static_cast<int>(simAccumulator / simInterval), stepLimit);
            simAccumulator -= stepsDue * simInterval;
            if (recording) {
                // Saving may be slower than the step rate: keep at most one step owed, not the whole backlog.
                simAccumulator = std::min(simAccumulator, simInterval);
            } else if (stepsDue == maxStepsPerIteration) {
                simAccumulator = 0.0;   // Too far behind: drop the backlog instead of spiralling
            }
        } else {
            simAccumulator = 0.0;
        }
        if (gExitSteps >= 0) {
            stepsDue = static_cast<int>(std::min<long long>(stepsDue, std::max<long long>(gExitSteps - gTotalSteps, 0)));
        }
        if (stepsDue > 0) {
            const CpuScope simulation(CpuStage::Simulation);
            if (frameSteps == 0 && frameProfiler.wantsDiagnostics()) {
                solver.requestDiagnostics();
            }
            for (; steps < stepsDue; ++steps) {
                solver.step(static_cast<float>(SIMULATION_DT));
            }
        }
    }
    frameSteps += steps;
    gTotalSteps += steps;
    gSimulationRate.add(nowNs, steps);
    // Render the final state once and close the profiler frame before exiting.
    const bool exitReached = (gExitSteps >= 0 && gTotalSteps >= gExitSteps)
        || (gExitAfterNs > 0 && nowNs - gLoopStartNs >= gExitAfterNs);

    // Render. A recorded step is always rendered and saved, regardless of the render limit.
    const bool recordFrame = recording && steps > 0;
    const Uint64 renderIntervalNs = 1'000'000'000ull / std::max(gFrameRate.renderFps, 1);
    Uint64 renderCheckNs = SDL_GetTicksNS();
    if (exitReached || recordFrame || !gFrameRate.limitRender || renderCheckNs >= nextRenderNs) {
        // Keep a steady cadence, but do not try to catch up on frames missed long ago.
        nextRenderNs = (renderCheckNs - nextRenderNs > renderIntervalNs)
            ? renderCheckNs + renderIntervalNs
            : nextRenderNs + renderIntervalNs;

        const Uint64 ticksMs = renderCheckNs / 1'000'000ull;
        gRecordFrameRequested = recordFrame;
        render(ticksMs);
        updateWindowTitle(ticksMs);
        gRenderRate.add(renderCheckNs, 1);

        // The render readback has already waited for the GPU, so this copy does not stall.
        SolverDiagnostics diagnostics;
        if (solver.fetchDiagnostics(diagnostics)) {
            frameProfiler.setDiagnostics(diagnostics);
        }
        frameProfiler.setFrameState(PAUSE,
            gFrameRate.limitSimulation ? gFrameRate.simulationFps : 0,
            gFrameRate.limitRender ? gFrameRate.renderFps : 0);
        frameProfiler.endFrame(frameSteps);
        frameOpen = false;
        renderCheckNs = SDL_GetTicksNS();
    }

    if (exitReached) {
        SDL_Log("Exit condition reached after %lld simulation steps, exiting", gTotalSteps);
        gDone = 1;
        return;
    }

    // Sleep only when nothing runs unlimited; otherwise the loop spins as fast as it can.
    const bool simulationIdle = PAUSE || gFrameRate.limitSimulation;
    if (gFrameRate.limitRender && simulationIdle) {
        Uint64 wakeNs = nextRenderNs;
        if (!PAUSE) {
            const double secondsToStep = std::max(simInterval - simAccumulator, 0.0);
            wakeNs = std::min(wakeNs, prevNs + static_cast<Uint64>(secondsToStep * 1.0e9));
        }
        if (wakeNs > renderCheckNs) {
            SDL_DelayPrecise(wakeNs - renderCheckNs);
        }
    }
}

// Offline capture: advance a fixed number of steps, render once, save, and exit.
void capture(int steps, const std::string& path) {
    constexpr float simulation_dt = static_cast<float>(SIMULATION_DT);
    const Uint64 start = SDL_GetTicksNS();
    for (int step = 0; step < steps; ++step) {
        solver.step(simulation_dt);
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    const Uint64 simulated = SDL_GetTicksNS();
    render(0);
    const Uint64 rendered = SDL_GetTicksNS();
    SDL_Log("Captured %d steps: %.2f ms/step, first render %.2f ms",
        steps, (simulated - start) / 1.0e6 / std::max(steps, 1), (rendered - simulated) / 1.0e6);

    constexpr int timed_renders = 10;
    for (int i = 0; i < timed_renders; ++i) {
        render(0);
    }
    SDL_Log("Average render %.2f ms",
        (SDL_GetTicksNS() - rendered) / 1.0e6 / timed_renders);

    gScreenshotPath = path;
    gScreenshotRequested = true;
    render(0);
}

static int run(int argc, char** argv);

int main(int argc, char** argv) {
    // CUDA_CHECK throws on failure; report it instead of terminating silently.
    try {
        return run(argc, argv);
    } catch (const std::exception& e) {
        SDL_Log("Fatal error: %s", e.what());
        SDL_ShowSimpleMessageBox(SDL_MESSAGEBOX_ERROR, "MiniFluid", e.what(), nullptr);
        return 1;
    }
}

static int run(int argc, char** argv) {
    int initialPreset = 0;
    int captureSteps = -1;
    std::string capturePath = "capture.png";
    long long startSteps = 0;
    bool unlit = false;
    bool emission = false;
    bool useInterop = true;
    int renderScale = 1;
#ifdef PROFILE
    bool showProfiler = true;
#else
    bool showProfiler = false;
#endif
    std::string profileRecordPath;
    for (int i = 1; i < argc; ++i) {
        const std::string argument = argv[i];
        if (argument == "--preset" && i + 1 < argc) {
            initialPreset = std::atoi(argv[++i]) - 1;
        } else if (argument == "--capture" && i + 1 < argc) {
            captureSteps = std::atoi(argv[++i]);
            if (i + 1 < argc && argv[i + 1][0] != '-') {
                capturePath = argv[++i];
            }
        } else if (argument == "--start-steps" && i + 1 < argc) {
            startSteps = std::max(std::atoll(argv[++i]), 0LL);
        } else if (argument == "--exit-steps" && i + 1 < argc) {
            gExitSteps = std::max(std::atoll(argv[++i]), 0LL);
        } else if (argument == "--unlit") {
            unlit = true;
        } else if (argument == "--emission") {
            emission = true;
        } else if (argument == "--no-interop") {
            useInterop = false;
        } else if (argument == "--no-render-limit") {
            gFrameRate.limitRender = false;
        } else if (argument == "--render-scale" && i + 1 < argc) {
            renderScale = std::clamp(std::atoi(argv[++i]), 1, 4);
        } else if (argument == "--exit-after" && i + 1 < argc) {
            gExitAfterNs = static_cast<Uint64>(std::max(std::atof(argv[++i]), 0.0) * 1.0e9);
        } else if (argument == "--record" && i + 1 < argc) {
            gRecordDirectory = argv[++i];
        } else if (argument == "--profile") {
            showProfiler = true;
        } else if (argument == "--profile-record" && i + 1 < argc) {
            profileRecordPath = argv[++i];
        }
    }

    if (!SDL_Init(SDL_INIT_VIDEO | SDL_INIT_EVENTS)) {
        return -1;
    }

    CUDA_CHECK(cudaMallocHost(reinterpret_cast<void**>(&gFrameBuffer), FRAME_BYTES)); // ABGR8888
    gSliceBuffer = std::vector<uint8_t>(SIM_WIDTH * SIM_HEIGHT * 4);
    gSDLWindow = SDL_CreateWindow("MiniFluid", WINDOW_WIDTH, WINDOW_HEIGHT, 0);
    // Interop needs D3D11. Without it (e.g. no D3D11 driver), any renderer works for the readback path.
    gSDLRenderer = SDL_CreateRenderer(gSDLWindow, "direct3d11");
    if (gSDLRenderer == nullptr) {
        SDL_Log("No direct3d11 renderer (%s), using the default one", SDL_GetError());
        gSDLRenderer = SDL_CreateRenderer(gSDLWindow, nullptr);
    }
    // == on two const char* compares addresses, not text, so the names are compared with SDL_strcmp.
    const char* rendererName = gSDLRenderer ? SDL_GetRendererName(gSDLRenderer) : nullptr;
    SDL_Log("SDL renderer: %s", rendererName ? rendererName : "(none)");
    if (!SDL_SetRenderVSync(gSDLRenderer, 0)) {
        SDL_Log("Failed to disable VSync: %s", SDL_GetError());
    }
    // Interop needs a STATIC texture (D3D11_USAGE_DEFAULT): CUDA cannot register the DYNAMIC one behind STREAMING. But SDL_UpdateTexture on a STATIC texture creates a staging texture on every call, so the readback path gets a STREAMING texture instead.
    const bool interopRenderer = useInterop && rendererName != nullptr && SDL_strcmp(rendererName, "direct3d11") == 0;
    gRenderTexture = SDL_CreateTexture(gSDLRenderer, SDL_PIXELFORMAT_ABGR8888,
        interopRenderer ? SDL_TEXTUREACCESS_STATIC : SDL_TEXTUREACCESS_STREAMING, RENDER_WIDTH, RENDER_HEIGHT);
    if (interopRenderer && !gInterop.init(gSDLRenderer, gRenderTexture)) {
        SDL_DestroyTexture(gRenderTexture);
        gRenderTexture = SDL_CreateTexture(gSDLRenderer, SDL_PIXELFORMAT_ABGR8888,
            SDL_TEXTUREACCESS_STREAMING, RENDER_WIDTH, RENDER_HEIGHT);
    }
    SDL_Log("Display path: %s", gInterop.valid() ? "CUDA-D3D11 interop" : "host readback");
    gSliceTexture = SDL_CreateTexture(gSDLRenderer, SDL_PIXELFORMAT_ABGR8888, SDL_TEXTUREACCESS_STREAMING, SIM_WIDTH, SIM_HEIGHT);
    if (!gSDLWindow || !gSDLRenderer || !gRenderTexture || !gSliceTexture){
        SDL_Log("Initialization failed: %s", SDL_GetError());
    }
    for (SDL_Texture* texture : {gRenderTexture, gSliceTexture}) {
        if (!SDL_SetTextureScaleMode(
            texture,
            SMOOTH_RENDERING ? SDL_SCALEMODE_LINEAR : SDL_SCALEMODE_NEAREST)) {
            SDL_Log("Failed to set scale mode: %s", SDL_GetError());
        }
    }

    if (const char* basePath = SDL_GetBasePath()) {
        gOutputDirectory = basePath;
    }
    cudaDeviceProp deviceProperties{};
    int device = 0;
    if (cudaGetDevice(&device) == cudaSuccess
        && cudaGetDeviceProperties(&deviceProperties, device) == cudaSuccess) {
        gGpuName = deviceProperties.name;
    }

    OnInit();
    applyPreset(initialPreset);
    cudaRenderer->lighting().lit = !unlit;
    cudaRenderer->lighting().emission = emission;
    cudaRenderer->renderSettings().renderScale = renderScale;

    if (captureSteps >= 0) {
        capture(captureSteps, capturePath);
    } else {
        IMGUI_CHECKVERSION();
        ImGui::CreateContext();
        ImGui::GetIO().IniFilename = nullptr;
        ImGui::StyleColorsDark();
        ImGui_ImplSDL3_InitForSDLRenderer(gSDLWindow, gSDLRenderer);
        ImGui_ImplSDLRenderer3_Init(gSDLRenderer);
        gImGuiActive = true;

        profiler().setWindowVisible(showProfiler);
        if (!profileRecordPath.empty()) {
            if (profiler().startRecording(profileRecordPath)) {
                SDL_Log("Recording profile to %s", profileRecordPath.c_str());
            } else {
                SDL_Log("Failed to open profile recording %s", profileRecordPath.c_str());
            }
        }

        if (!gRecordDirectory.empty()) {
            while (!gRecordDirectory.empty() && (gRecordDirectory.back() == '/' || gRecordDirectory.back() == '\\')) {
                gRecordDirectory.pop_back();
            }
            if (gRecordDirectory.empty() || !SDL_CreateDirectory(gRecordDirectory.c_str())) {
                SDL_Log("Failed to create record directory: %s", SDL_GetError());
                gRecordDirectory.clear();
            } else {
                SDL_Log("Recording frames to %s", gRecordDirectory.c_str());
            }
        }

        // Pre-roll: advance the scene without real-time pacing, then wait paused for the user.
        if (startSteps > 0) {
            if (gExitSteps >= 0) {
                startSteps = std::min(startSteps, gExitSteps);
            }
            const Uint64 preRollStart = SDL_GetTicksNS();
            for (long long step = 0; step < startSteps; ++step) {
                solver.step(static_cast<float>(SIMULATION_DT));
            }
            CUDA_CHECK(cudaDeviceSynchronize());
            gTotalSteps = startSteps;
            PAUSE = true;
            SDL_Log("Pre-simulated %lld steps in %.1f ms, paused",
                startSteps, (SDL_GetTicksNS() - preRollStart) / 1.0e6);
        }

        gDone = 0;
        gLoopStartNs = SDL_GetTicksNS();
        while(!gDone) {
            loop();
        }

        profiler().stopRecording();
        gImGuiActive = false;
        ImGui_ImplSDLRenderer3_Shutdown();
        ImGui_ImplSDL3_Shutdown();
        ImGui::DestroyContext();
    }
    profiler().releaseGpuResources();

    gInterop.release();  // Before the texture it registered is destroyed
    SDL_DestroyTexture(gSliceTexture);
    SDL_DestroyTexture(gRenderTexture);
    SDL_DestroyRenderer(gSDLRenderer);
    SDL_DestroyWindow(gSDLWindow);
    delete cudaRenderer;
    delete camera;
    CUDA_CHECK(cudaFreeHost(gFrameBuffer));
    gFrameBuffer = nullptr;
    SDL_Quit();

    return 0;
}
