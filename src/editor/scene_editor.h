#pragma once

#include "camera.h"
#include "cuda/cuda_fluid_solver.h"

#include <SDL3/SDL_events.h>
#include <imgui.h>

#include <vector>

struct SelectionOutline;

// Maps between world space and window coordinates (those of SDL mouse events and of ImGui).
// The image of the camera fills the rectangle (x, y, width, height) of the window.
struct ViewMapping {
    const Camera* camera = nullptr;
    float x = 0.0f;
    float y = 0.0f;
    float width = 0.0f;
    float height = 0.0f;

    bool valid() const { return camera != nullptr && width > 0.0f && height > 0.0f; }
    // False when p is behind the camera.
    bool worldToWindow(const Vector3& p, ImVec2& out) const;
    Ray windowToRay(float windowX, float windowY) const;
    // World length of one window pixel at the depth of p.
    float worldPerPixel(const Vector3& p) const;
};

enum class ObjectKind { None, Solid, Emitter };

struct Selection {
    ObjectKind kind = ObjectKind::None;
    int index = -1;
};

// Editable copies of the scene's solids and emitters, selection, the translation gizmo and the
// motion of dragged solids. The solver only ever sees what this class sends it.
//
// A solid has a position (what the solver has) and a target (where the user put it). Every
// simulation step moves the solid toward its target by at most maxCellsPerStep cells and gives it
// the matching velocity, so a dragged solid pushes the smoke instead of teleporting through it.
// While paused, solids jump to their targets with zero velocity.
class SceneEditor {
public:
    void load(const std::vector<Solid>& solids, const std::vector<SmokeEmitter>& emitters,
        CudaFluidSolver& solver);

    // Returns true when the event was used (clicks and drags on objects, Delete).
    bool handleEvent(const SDL_Event& e, const ViewMapping& view, bool uiMouse, bool uiKeyboard,
        float time);

    void drawPanel(float stepDt);  // Scene tab contents; stepDt only labels the speed limit
    void drawOverlay(const ViewMapping& view, float time);  // Gizmo and emitter markers

    void beforeStep(CudaFluidSolver& solver, float dt);
    void syncPaused(CudaFluidSolver& solver);
    void syncEmitters(CudaFluidSolver& solver);

    void fillOutline(SelectionOutline& outline, float time) const;

    bool dragging() const { return drag_.handle >= 0; }

private:
    enum Handle {
        kAxisX = 0, kAxisY, kAxisZ,
        kPlaneYZ, kPlaneXZ, kPlaneXY,  // Named by the two axes they move along
        kCenter,                       // Free move in the view plane
        kHandleCount
    };

    struct Drag {
        int handle = -1;
        Vector3 planePoint;
        Vector3 planeNormal;
        Vector3 axis;          // Only for the axis handles
        Vector3 startHit;
        Vector3 startPosition;
    };

    struct GizmoGeometry {
        ImVec2 center;
        ImVec2 axisEnd[3];
        ImVec2 plane[3][4];
        bool axisVisible[3];
    };

    bool selectionValid() const;
    Vector3 selectionPosition(float time) const;     // Where the gizmo sits
    void moveSelection(const Vector3& displayed, float time);
    Solid emitterShape(const SmokeEmitter& e, float time) const;

    bool gizmoGeometry(const ViewMapping& view, float time, GizmoGeometry& g) const;
    int hoveredHandle(const ViewMapping& view, float time, ImVec2 mouse) const;
    bool beginDrag(int handle, const ViewMapping& view, float mouseX, float mouseY, float time);
    void updateDrag(const ViewMapping& view, float mouseX, float mouseY, float time);
    Selection pick(const Ray& ray, float time) const;

    void deleteSelection();
    void duplicateSelection();
    void drawSolidList();
    void drawSolidProperties(float h);
    void drawEmitterList();
    void drawEmitterProperties();

    std::vector<Solid> solids_;
    std::vector<float3> targets_;
    std::vector<SmokeEmitter> emitters_;
    bool solidsDirty_ = false;
    bool emittersDirty_ = false;

    Selection selection_;
    Drag drag_;

    float3 bounds_ = make_float3(1.0f, 1.5f, 1.0f);
    float h_ = 1.0f / 128.0f;
    float maxCellsPerStep_ = 3.0f;
    bool showOutline_ = true;
    bool showEmitters_ = true;
};
