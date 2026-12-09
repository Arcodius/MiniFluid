#include "editor/scene_editor.h"

#include "cuda/cuda_renderer.h"
#include "geometry/sdf.h"

#include <algorithm>
#include <cmath>

namespace {

constexpr float kPi = 3.14159265358979f;

constexpr float kGizmoPixels = 95.0f;     // Screen length of the axis handles
constexpr float kPlaneNear = 0.25f;       // Plane handles span this fraction of the axis length
constexpr float kPlaneFar = 0.5f;
constexpr float kPickPixels = 7.0f;       // How close the cursor must come to an axis
constexpr float kCenterPixels = 8.0f;

const ImU32 kAxisColors[3] = {
    IM_COL32(232, 72, 72, 255), IM_COL32(110, 205, 80, 255), IM_COL32(72, 132, 240, 255)};
const ImU32 kHotColor = IM_COL32(255, 220, 60, 255);
const ImU32 kEmitterMarkerColor = IM_COL32(90, 210, 255, 150);

Vector3 toVector(float3 v) { return Vector3(v.x, v.y, v.z); }
float3 toFloat3(const Vector3& v) { return make_float3(v.x, v.y, v.z); }

Vector3 unitAxis(int axis) {
    return axis == 0 ? Vector3::UnitX : (axis == 1 ? Vector3::UnitY : Vector3::UnitZ);
}

ImU32 withAlpha(ImU32 color, int alpha) {
    return (color & ~IM_COL32_A_MASK) | (static_cast<ImU32>(alpha) << IM_COL32_A_SHIFT);
}

float distanceToSegment(ImVec2 p, ImVec2 a, ImVec2 b) {
    const float abx = b.x - a.x;
    const float aby = b.y - a.y;
    const float lengthSquared = abx * abx + aby * aby;
    float t = lengthSquared > 1e-6f ? ((p.x - a.x) * abx + (p.y - a.y) * aby) / lengthSquared : 0.0f;
    t = std::clamp(t, 0.0f, 1.0f);
    const float dx = p.x - (a.x + t * abx);
    const float dy = p.y - (a.y + t * aby);
    return std::sqrt(dx * dx + dy * dy);
}

// The quad is convex (a projected parallelogram), so p is inside when it lies on the same side of every edge.
bool insideQuad(ImVec2 p, const ImVec2 q[4]) {
    bool positive = false;
    bool negative = false;
    for (int n = 0; n < 4; ++n) {
        const ImVec2 a = q[n];
        const ImVec2 b = q[(n + 1) % 4];
        const float cross = (b.x - a.x) * (p.y - a.y) - (b.y - a.y) * (p.x - a.x);
        positive |= cross > 0.0f;
        negative |= cross < 0.0f;
    }
    return !(positive && negative);
}

bool intersectPlane(const Ray& ray, const Vector3& point, const Vector3& normal, Vector3& hit) {
    const float denominator = ray.direction.Dot(normal);
    if (std::fabs(denominator) < 1e-4f) {
        return false;  // The ray runs along the plane
    }
    const float t = (point - ray.origin).Dot(normal) / denominator;
    if (t < 0.0f) {
        return false;
    }
    hit = ray.origin + ray.direction * t;
    return true;
}

float tangentHalfFov(const Camera& camera) {
    return std::tan(camera.getFovY() * 0.5f * kPi / 180.0f);
}

Solid defaultSolid(SolidType type, float3 center) {
    switch (type) {
        case SolidType::Sphere: return makeSphere(center, 0.08f);
        case SolidType::Capsule: return makeCapsule(center, 0.05f, 0.08f);
        case SolidType::Cylinder: return makeCylinder(center, 0.07f, 0.06f);
        case SolidType::Ellipsoid: return makeEllipsoid(center, make_float3(0.12f, 0.05f, 0.08f));
        default: return makeBox(center, make_float3(0.07f, 0.07f, 0.07f));
    }
}

SmokeEmitter defaultEmitter(float3 center) {
    SmokeEmitter e;
    e.center = center;
    e.radius = 0.07f;
    e.velocity = make_float3(0.0f, 0.6f, 0.0f);
    return e;
}

float3 orbitOffset(const SmokeEmitter& e, float time) {
    if (e.orbitRadius == 0.0f) {
        return make_float3(0.0f, 0.0f, 0.0f);
    }
    const float angle = e.orbitPhase + e.orbitSpeed * time;
    return make_float3(e.orbitRadius * std::cos(angle), 0.0f, e.orbitRadius * std::sin(angle));
}

bool sameFloat3(float3 a, float3 b) {
    return a.x == b.x && a.y == b.y && a.z == b.z;
}

} // namespace

// ---------------------------------------------------------------------------------------------
// ViewMapping: the same projection as the renderer's generateRay, with continuous coordinates.

bool ViewMapping::worldToWindow(const Vector3& p, ImVec2& out) const {
    const Vector3 v = p - camera->getPosition();
    const float aspect = width / height;
    float ndcX;
    float ndcY;
    if (camera->isPerspective()) {
        const float z = v.Dot(camera->getFront());
        if (z <= 1e-4f) {
            return false;
        }
        const float t = tangentHalfFov(*camera);
        ndcX = v.Dot(camera->getRight()) / (z * aspect * t);
        ndcY = v.Dot(camera->getUp()) / (z * t);
    } else {
        const float halfHeight = camera->getOrthographicZoom() * 0.5f;
        ndcX = v.Dot(camera->getRight()) / (halfHeight * aspect);
        ndcY = v.Dot(camera->getUp()) / halfHeight;
    }
    out = ImVec2(x + (ndcX + 1.0f) * 0.5f * width, y + (1.0f - ndcY) * 0.5f * height);
    return true;
}

Ray ViewMapping::windowToRay(float windowX, float windowY) const {
    const float ndcX = 2.0f * (windowX - x) / width - 1.0f;
    const float ndcY = 1.0f - 2.0f * (windowY - y) / height;
    const float aspect = width / height;
    Ray ray;
    if (camera->isPerspective()) {
        const float t = tangentHalfFov(*camera);
        ray.origin = camera->getPosition();
        ray.direction = camera->getFront() + camera->getRight() * (ndcX * aspect * t)
            + camera->getUp() * (ndcY * t);
        ray.direction.Normalize();
    } else {
        const float halfHeight = camera->getOrthographicZoom() * 0.5f;
        ray.origin = camera->getPosition() + camera->getRight() * (ndcX * halfHeight * aspect)
            + camera->getUp() * (ndcY * halfHeight);
        ray.direction = camera->getFront();
    }
    return ray;
}

float ViewMapping::worldPerPixel(const Vector3& p) const {
    if (camera->isPerspective()) {
        const float z = std::max((p - camera->getPosition()).Dot(camera->getFront()), 1e-3f);
        return z * 2.0f * tangentHalfFov(*camera) / height;
    }
    return camera->getOrthographicZoom() / height;
}

// ---------------------------------------------------------------------------------------------
// Scene state and simulation

void SceneEditor::load(const std::vector<Solid>& solids, const std::vector<SmokeEmitter>& emitters,
    CudaFluidSolver& solver) {
    solids_.assign(solids.begin(), solids.begin() + std::min(solids.size(), static_cast<size_t>(kMaxSolids)));
    targets_.clear();
    for (Solid& s : solids_) {
        s.velocity = make_float3(0.0f, 0.0f, 0.0f);
        targets_.push_back(s.center);
    }
    emitters_.assign(emitters.begin(), emitters.begin() + std::min(emitters.size(), static_cast<size_t>(kMaxEmitters)));
    h_ = solver.spacing();
    bounds_ = make_float3(solver.nx() * h_, solver.ny() * h_, solver.nz() * h_);
    selection_ = Selection{};
    drag_ = Drag{};
    solver.setEmitters(emitters_);
    solver.setSolids(solids_);
    solidsDirty_ = false;
    emittersDirty_ = false;
}

void SceneEditor::beforeStep(CudaFluidSolver& solver, float dt) {
    bool changed = solidsDirty_;
    const float maxStep = std::max(maxCellsPerStep_, 0.0f) * h_;
    for (size_t n = 0; n < solids_.size(); ++n) {
        Solid& s = solids_[n];
        Vector3 delta = toVector(targets_[n]) - toVector(s.center);
        const float distance = delta.Length();
        if (distance > maxStep) {
            delta *= maxStep / distance;  // Catch up over the next steps
        }
        const float3 velocity = toFloat3(delta / dt);
        if (distance > 0.0f) {
            s.center = toFloat3(toVector(s.center) + delta);
            if (distance <= maxStep) {
                s.center = targets_[n];  // Arrive exactly, without rounding drift
            }
            changed = true;
        }
        if (!sameFloat3(velocity, s.velocity)) {
            s.velocity = velocity;
            changed = true;
        }
    }
    if (changed) {
        solver.setSolids(solids_);
        solidsDirty_ = false;
    }
}

void SceneEditor::syncPaused(CudaFluidSolver& solver) {
    bool changed = solidsDirty_;
    for (size_t n = 0; n < solids_.size(); ++n) {
        Solid& s = solids_[n];
        if (!sameFloat3(s.center, targets_[n])) {
            s.center = targets_[n];
            changed = true;
        }
        if (!sameFloat3(s.velocity, make_float3(0.0f, 0.0f, 0.0f))) {
            s.velocity = make_float3(0.0f, 0.0f, 0.0f);
            changed = true;
        }
    }
    if (changed) {
        solver.setSolids(solids_);
        solidsDirty_ = false;
    }
}

void SceneEditor::syncEmitters(CudaFluidSolver& solver) {
    if (emittersDirty_) {
        solver.setEmitters(emitters_);
        emittersDirty_ = false;
    }
}

// ---------------------------------------------------------------------------------------------
// Selection

bool SceneEditor::selectionValid() const {
    switch (selection_.kind) {
        case ObjectKind::Solid: return selection_.index >= 0 && selection_.index < static_cast<int>(solids_.size());
        case ObjectKind::Emitter: return selection_.index >= 0 && selection_.index < static_cast<int>(emitters_.size());
        default: return false;
    }
}

Vector3 SceneEditor::selectionPosition(float time) const {
    if (selection_.kind == ObjectKind::Solid) {
        return toVector(targets_[selection_.index]);
    }
    const SmokeEmitter& e = emitters_[selection_.index];
    const float3 offset = orbitOffset(e, time);
    return toVector(e.center) + toVector(offset);
}

// position is what the user edits: the target of a solid, the orbit center of an emitter.
void SceneEditor::moveSelection(const Vector3& position, float) {
    const float3 p = make_float3(
        std::clamp(position.x, 0.0f, bounds_.x),
        std::clamp(position.y, 0.0f, bounds_.y),
        std::clamp(position.z, 0.0f, bounds_.z));
    if (selection_.kind == ObjectKind::Solid) {
        targets_[selection_.index] = p;
    } else if (selection_.kind == ObjectKind::Emitter) {
        emitters_[selection_.index].center = p;
        emittersDirty_ = true;
    }
}

Solid SceneEditor::emitterShape(const SmokeEmitter& e, float time) const {
    const float3 offset = orbitOffset(e, time);
    const float3 center = make_float3(e.center.x + offset.x, e.center.y + offset.y, e.center.z + offset.z);
    if (e.thickness <= 0.0f) {
        return makeSphere(center, e.radius);
    }
    return makeEllipsoid(center, make_float3(e.radius, e.thickness, e.radius));
}

Selection SceneEditor::pick(const Ray& ray, float time) const {
    const float3 origin = toFloat3(ray.origin);
    const float3 direction = toFloat3(ray.direction);
    constexpr float kMaxDistance = 100.0f;
    Selection best;
    float bestDistance = kMaxDistance;
    for (int n = 0; n < static_cast<int>(solids_.size()); ++n) {
        const float t = traceShape(solids_[n], origin, direction, bestDistance);
        if (t >= 0.0f && t < bestDistance) {
            bestDistance = t;
            best = Selection{ObjectKind::Solid, n};
        }
    }
    for (int n = 0; n < static_cast<int>(emitters_.size()); ++n) {
        const float t = traceShape(emitterShape(emitters_[n], time), origin, direction, bestDistance);
        if (t >= 0.0f && t < bestDistance) {
            bestDistance = t;
            best = Selection{ObjectKind::Emitter, n};
        }
    }
    return best;
}

void SceneEditor::deleteSelection() {
    if (!selectionValid()) {
        return;
    }
    const int n = selection_.index;
    if (selection_.kind == ObjectKind::Solid) {
        solids_.erase(solids_.begin() + n);
        targets_.erase(targets_.begin() + n);
        solidsDirty_ = true;
    } else {
        emitters_.erase(emitters_.begin() + n);
        emittersDirty_ = true;
    }
    selection_ = Selection{};
    drag_ = Drag{};
}

void SceneEditor::duplicateSelection() {
    if (!selectionValid()) {
        return;
    }
    const float offset = 0.1f;
    if (selection_.kind == ObjectKind::Solid && static_cast<int>(solids_.size()) < kMaxSolids) {
        Solid copy = solids_[selection_.index];
        copy.center = targets_[selection_.index];
        copy.center.x = std::min(copy.center.x + offset, bounds_.x);
        copy.velocity = make_float3(0.0f, 0.0f, 0.0f);
        solids_.push_back(copy);
        targets_.push_back(copy.center);
        selection_.index = static_cast<int>(solids_.size()) - 1;
        solidsDirty_ = true;
    } else if (selection_.kind == ObjectKind::Emitter && static_cast<int>(emitters_.size()) < kMaxEmitters) {
        SmokeEmitter copy = emitters_[selection_.index];
        copy.center.x = std::min(copy.center.x + offset, bounds_.x);
        emitters_.push_back(copy);
        selection_.index = static_cast<int>(emitters_.size()) - 1;
        emittersDirty_ = true;
    }
}

void SceneEditor::fillOutline(SelectionOutline& outline, float time) const {
    outline.enabled = showOutline_ && selectionValid();
    if (!outline.enabled) {
        return;
    }
    if (selection_.kind == ObjectKind::Solid) {
        outline.shape = solids_[selection_.index];  // Where the solver has it, i.e. what is drawn
        outline.color = make_float3(1.0f, 0.62f, 0.1f);
        outline.fill = 0.0f;
    } else {
        // Emitters are invisible, so their volume is tinted as well.
        outline.shape = emitterShape(emitters_[selection_.index], time);
        outline.color = make_float3(0.3f, 0.85f, 1.0f);
        outline.fill = 0.15f;
    }
}

// ---------------------------------------------------------------------------------------------
// Gizmo

bool SceneEditor::gizmoGeometry(const ViewMapping& view, float time, GizmoGeometry& g) const {
    const Vector3 c = selectionPosition(time);
    if (!view.worldToWindow(c, g.center)) {
        return false;
    }
    const float length = kGizmoPixels * view.worldPerPixel(c);
    for (int a = 0; a < 3; ++a) {
        g.axisVisible[a] = view.worldToWindow(c + unitAxis(a) * length, g.axisEnd[a]);
    }
    // Plane k moves along the two axes other than k.
    for (int k = 0; k < 3; ++k) {
        const Vector3 a = unitAxis((k + 1) % 3) * length;
        const Vector3 b = unitAxis((k + 2) % 3) * length;
        const Vector3 corners[4] = {
            c + a * kPlaneNear + b * kPlaneNear,
            c + a * kPlaneFar + b * kPlaneNear,
            c + a * kPlaneFar + b * kPlaneFar,
            c + a * kPlaneNear + b * kPlaneFar};
        for (int n = 0; n < 4; ++n) {
            if (!view.worldToWindow(corners[n], g.plane[k][n])) {
                g.plane[k][n] = g.center;
            }
        }
    }
    return true;
}

int SceneEditor::hoveredHandle(const ViewMapping& view, float time, ImVec2 mouse) const {
    if (!selectionValid() || !view.valid()) {
        return -1;
    }
    GizmoGeometry g;
    if (!gizmoGeometry(view, time, g)) {
        return -1;
    }
    const float dx = mouse.x - g.center.x;
    const float dy = mouse.y - g.center.y;
    if (dx * dx + dy * dy <= kCenterPixels * kCenterPixels) {
        return kCenter;
    }
    for (int k = 0; k < 3; ++k) {
        if (insideQuad(mouse, g.plane[k])) {
            return kPlaneYZ + k;
        }
    }
    int best = -1;
    float bestDistance = kPickPixels;
    for (int a = 0; a < 3; ++a) {
        if (!g.axisVisible[a]) {
            continue;
        }
        const float d = distanceToSegment(mouse, g.center, g.axisEnd[a]);
        if (d < bestDistance) {
            bestDistance = d;
            best = kAxisX + a;
        }
    }
    return best;
}

bool SceneEditor::beginDrag(int handle, const ViewMapping& view, float mouseX, float mouseY, float time) {
    const Ray ray = view.windowToRay(mouseX, mouseY);
    const Vector3 displayed = selectionPosition(time);
    Drag d;
    d.handle = handle;
    d.planePoint = displayed;
    if (handle <= kAxisZ) {
        // The plane through the axis that faces the camera best.
        d.axis = unitAxis(handle - kAxisX);
        Vector3 toObject = displayed - ray.origin;
        toObject.Normalize();
        d.planeNormal = d.axis.Cross(toObject.Cross(d.axis));
        if (d.planeNormal.Length() < 1e-4f) {
            return false;  // Looking straight down the axis: no usable plane
        }
        d.planeNormal.Normalize();
    } else if (handle <= kPlaneXY) {
        d.planeNormal = unitAxis(handle - kPlaneYZ);
    } else {
        d.planeNormal = view.camera->getFront();
    }
    if (!intersectPlane(ray, d.planePoint, d.planeNormal, d.startHit)) {
        return false;
    }
    d.startPosition = selection_.kind == ObjectKind::Solid
        ? toVector(targets_[selection_.index])
        : toVector(emitters_[selection_.index].center);
    drag_ = d;
    return true;
}

void SceneEditor::updateDrag(const ViewMapping& view, float mouseX, float mouseY, float time) {
    if (!selectionValid()) {
        drag_ = Drag{};
        return;
    }
    Vector3 hit;
    if (!intersectPlane(view.windowToRay(mouseX, mouseY), drag_.planePoint, drag_.planeNormal, hit)) {
        return;
    }
    Vector3 delta = hit - drag_.startHit;
    if (drag_.handle <= kAxisZ) {
        delta = drag_.axis * delta.Dot(drag_.axis);
    }
    moveSelection(drag_.startPosition + delta, time);
}

bool SceneEditor::handleEvent(const SDL_Event& e, const ViewMapping& view, bool uiMouse, bool uiKeyboard,
    float time) {
    if (!view.valid()) {
        return false;
    }
    switch (e.type) {
    case SDL_EVENT_MOUSE_BUTTON_DOWN: {
        if (e.button.button != SDL_BUTTON_LEFT || uiMouse) {
            return false;
        }
        const int handle = hoveredHandle(view, time, ImVec2(e.button.x, e.button.y));
        if (handle >= 0) {
            beginDrag(handle, view, e.button.x, e.button.y, time);
            return true;
        }
        // Clicking an object selects it and drags it in the view plane; empty space deselects.
        selection_ = pick(view.windowToRay(e.button.x, e.button.y), time);
        if (selectionValid()) {
            beginDrag(kCenter, view, e.button.x, e.button.y, time);
        }
        return true;
    }
    case SDL_EVENT_MOUSE_BUTTON_UP:
        if (e.button.button == SDL_BUTTON_LEFT && dragging()) {
            drag_ = Drag{};
            return true;
        }
        return false;
    case SDL_EVENT_MOUSE_MOTION:
        if (dragging()) {
            updateDrag(view, e.motion.x, e.motion.y, time);
            return true;
        }
        return false;
    case SDL_EVENT_KEY_DOWN:
        if (uiKeyboard || !selectionValid()) {
            return false;
        }
        if (e.key.key == SDLK_DELETE) {
            deleteSelection();
            return true;
        }
        if (e.key.key == SDLK_D && (e.key.mod & SDL_KMOD_CTRL)) {
            duplicateSelection();
            return true;
        }
        return false;
    default:
        return false;
    }
}

void SceneEditor::drawOverlay(const ViewMapping& view, float time) {
    if (!view.valid()) {
        return;
    }
    ImDrawList* draw = ImGui::GetBackgroundDrawList();
    draw->PushClipRect(ImVec2(view.x, view.y), ImVec2(view.x + view.width, view.y + view.height), true);

    // Emitters are invisible in the render: mark where they are.
    if (showEmitters_) {
        for (int n = 0; n < static_cast<int>(emitters_.size()); ++n) {
            if (selection_.kind == ObjectKind::Emitter && selection_.index == n) {
                continue;
            }
            const Solid shape = emitterShape(emitters_[n], time);
            const Vector3 c = toVector(shape.center);
            ImVec2 p;
            if (!view.worldToWindow(c, p)) {
                continue;
            }
            const float radius = std::clamp(emitters_[n].radius / view.worldPerPixel(c), 4.0f, 200.0f);
            draw->AddCircle(p, radius, kEmitterMarkerColor, 0, 1.5f);
            draw->AddCircleFilled(p, 2.5f, kEmitterMarkerColor);
        }
    }

    GizmoGeometry g;
    if (selectionValid() && gizmoGeometry(view, time, g)) {
        const ImGuiIO& io = ImGui::GetIO();
        const int hot = dragging() ? drag_.handle
            : (io.WantCaptureMouse ? -1 : hoveredHandle(view, time, io.MousePos));

        for (int k = 0; k < 3; ++k) {
            const bool isHot = hot == kPlaneYZ + k;
            const ImU32 color = isHot ? kHotColor : kAxisColors[k];
            draw->AddQuadFilled(g.plane[k][0], g.plane[k][1], g.plane[k][2], g.plane[k][3],
                withAlpha(color, isHot ? 150 : 70));
            draw->AddQuad(g.plane[k][0], g.plane[k][1], g.plane[k][2], g.plane[k][3],
                withAlpha(color, 200), 1.0f);
        }
        for (int a = 0; a < 3; ++a) {
            if (!g.axisVisible[a]) {
                continue;
            }
            const ImU32 color = hot == kAxisX + a ? kHotColor : kAxisColors[a];
            draw->AddLine(g.center, g.axisEnd[a], color, 3.0f);
            const float dx = g.axisEnd[a].x - g.center.x;
            const float dy = g.axisEnd[a].y - g.center.y;
            const float length = std::sqrt(dx * dx + dy * dy);
            if (length > 1.0f) {
                const ImVec2 d(dx / length, dy / length);
                const ImVec2 normal(-d.y, d.x);
                const ImVec2 tip(g.axisEnd[a].x + d.x * 12.0f, g.axisEnd[a].y + d.y * 12.0f);
                draw->AddTriangleFilled(tip,
                    ImVec2(g.axisEnd[a].x + normal.x * 5.5f, g.axisEnd[a].y + normal.y * 5.5f),
                    ImVec2(g.axisEnd[a].x - normal.x * 5.5f, g.axisEnd[a].y - normal.y * 5.5f), color);
                const char* labels[3] = {"X", "Y", "Z"};
                draw->AddText(ImVec2(tip.x + d.x * 6.0f - 3.0f, tip.y + d.y * 6.0f - 7.0f), color, labels[a]);
            }
        }
        draw->AddCircleFilled(g.center, kCenterPixels - 2.0f,
            hot == kCenter ? kHotColor : IM_COL32(240, 240, 240, 220));
        draw->AddCircle(g.center, kCenterPixels - 2.0f, IM_COL32(20, 20, 20, 200), 0, 1.0f);
    }
    draw->PopClipRect();
}

// ---------------------------------------------------------------------------------------------
// Panel

void SceneEditor::drawPanel(float stepDt) {
    ImGui::SetNextItemWidth(150.0f);
    ImGui::SliderFloat("Max solid speed", &maxCellsPerStep_, 0.25f, 8.0f, "%.2f cells/step",
        ImGuiSliderFlags_AlwaysClamp);
    ImGui::SetItemTooltip("A dragged solid follows the cursor at most this fast (%.2f units/s).\n"
        "Faster solids skip cells in the grid, so smoke can slip through them.",
        maxCellsPerStep_ * h_ / stepDt);
    ImGui::SameLine();
    ImGui::Checkbox("Outline", &showOutline_);
    ImGui::SameLine();
    ImGui::Checkbox("Emitter markers", &showEmitters_);

    if (ImGui::BeginTable("scene_objects", 2, ImGuiTableFlags_BordersInnerV | ImGuiTableFlags_SizingStretchSame)) {
        ImGui::TableNextColumn();
        ImGui::SeparatorText("Solids");
        drawSolidList();
        if (selection_.kind == ObjectKind::Solid && selectionValid()) {
            drawSolidProperties(h_);
        }
        ImGui::TableNextColumn();
        ImGui::SeparatorText("Emitters");
        drawEmitterList();
        if (selection_.kind == ObjectKind::Emitter && selectionValid()) {
            drawEmitterProperties();
        }
        ImGui::EndTable();
    }
}

void SceneEditor::drawSolidList() {
    const int count = static_cast<int>(solids_.size());
    ImGui::BeginDisabled(count >= kMaxSolids);
    if (ImGui::Button("Add##solid")) {
        ImGui::OpenPopup("add_solid");
    }
    ImGui::EndDisabled();
    if (ImGui::BeginPopup("add_solid")) {
        for (int t = 1; t <= kSolidTypeCount; ++t) {
            const SolidType type = static_cast<SolidType>(t);
            if (ImGui::Selectable(solidTypeName(type))) {
                const Solid s = defaultSolid(type, make_float3(0.5f * bounds_.x, 0.3f * bounds_.y, 0.5f * bounds_.z));
                solids_.push_back(s);
                targets_.push_back(s.center);
                selection_ = Selection{ObjectKind::Solid, count};
                solidsDirty_ = true;
            }
        }
        ImGui::EndPopup();
    }
    const bool selected = selection_.kind == ObjectKind::Solid && selectionValid();
    ImGui::SameLine();
    ImGui::BeginDisabled(!selected || count >= kMaxSolids);
    if (ImGui::Button("Duplicate##solid")) {
        duplicateSelection();
    }
    ImGui::EndDisabled();
    ImGui::SameLine();
    ImGui::BeginDisabled(!selected);
    if (ImGui::Button("Delete##solid")) {
        deleteSelection();
    }
    ImGui::EndDisabled();
    ImGui::SameLine();
    ImGui::TextDisabled("%d / %d", static_cast<int>(solids_.size()), kMaxSolids);

    if (ImGui::BeginListBox("##solids", ImVec2(-FLT_MIN, 4.5f * ImGui::GetTextLineHeightWithSpacing()))) {
        for (int n = 0; n < static_cast<int>(solids_.size()); ++n) {
            ImGui::PushID(n);
            char label[48];
            snprintf(label, sizeof(label), "%d  %s", n + 1, solidTypeName(solids_[n].type));
            if (ImGui::Selectable(label, selection_.kind == ObjectKind::Solid && selection_.index == n)) {
                selection_ = Selection{ObjectKind::Solid, n};
            }
            ImGui::PopID();
        }
        ImGui::EndListBox();
    }
}

void SceneEditor::drawSolidProperties(float h) {
    Solid& s = solids_[selection_.index];
    float3& target = targets_[selection_.index];
    const float minSize = 2.0f * h;  // Thinner solids can fall between cell centers
    constexpr float maxSize = 0.5f;
    constexpr float speed = 0.002f;
    constexpr ImGuiSliderFlags clamp = ImGuiSliderFlags_AlwaysClamp;
    bool changed = false;
    ImGui::PushItemWidth(-90.0f);

    int typeIndex = static_cast<int>(s.type) - 1;  // SolidType starts at 1
    if (ImGui::Combo("Type", &typeIndex, "Sphere\0Box\0Capsule\0Cylinder\0Ellipsoid\0")) {
        const Solid replacement = defaultSolid(static_cast<SolidType>(typeIndex + 1), s.center);
        s.type = replacement.type;
        s.size = replacement.size;
        changed = true;
    }
    // The target: a running simulation moves the solid there over the next steps.
    if (ImGui::DragFloat3("Position", &target.x, speed, 0.0f, std::max({bounds_.x, bounds_.y, bounds_.z}), "%.3f", clamp)) {
        target.x = std::clamp(target.x, 0.0f, bounds_.x);
        target.y = std::clamp(target.y, 0.0f, bounds_.y);
        target.z = std::clamp(target.z, 0.0f, bounds_.z);
    }
    switch (s.type) {
        case SolidType::Sphere:
            changed |= ImGui::DragFloat("Radius", &s.size.x, speed, minSize, maxSize, "%.3f", clamp);
            break;
        case SolidType::Box:
            changed |= ImGui::DragFloat3("Half size", &s.size.x, speed, minSize, maxSize, "%.3f", clamp);
            break;
        case SolidType::Capsule:
            changed |= ImGui::DragFloat("Radius", &s.size.x, speed, minSize, maxSize, "%.3f", clamp);
            changed |= ImGui::DragFloat("Half length", &s.size.y, speed, 0.0f, maxSize, "%.3f", clamp);
            break;
        case SolidType::Cylinder:
            changed |= ImGui::DragFloat("Radius", &s.size.x, speed, minSize, maxSize, "%.3f", clamp);
            changed |= ImGui::DragFloat("Half height", &s.size.y, speed, minSize, maxSize, "%.3f", clamp);
            break;
        case SolidType::Ellipsoid:
            changed |= ImGui::DragFloat3("Semi-axes", &s.size.x, speed, minSize, maxSize, "%.3f", clamp);
            break;
        default:
            break;
    }
    ImGui::PopItemWidth();
    ImGui::TextDisabled("Velocity  %.2f  %.2f  %.2f", s.velocity.x, s.velocity.y, s.velocity.z);
    solidsDirty_ |= changed;
}

void SceneEditor::drawEmitterList() {
    const int count = static_cast<int>(emitters_.size());
    ImGui::BeginDisabled(count >= kMaxEmitters);
    if (ImGui::Button("Add##emitter")) {
        emitters_.push_back(defaultEmitter(make_float3(0.5f * bounds_.x, 0.07f, 0.5f * bounds_.z)));
        selection_ = Selection{ObjectKind::Emitter, count};
        emittersDirty_ = true;
    }
    ImGui::EndDisabled();
    const bool selected = selection_.kind == ObjectKind::Emitter && selectionValid();
    ImGui::SameLine();
    ImGui::BeginDisabled(!selected || count >= kMaxEmitters);
    if (ImGui::Button("Duplicate##emitter")) {
        duplicateSelection();
    }
    ImGui::EndDisabled();
    ImGui::SameLine();
    ImGui::BeginDisabled(!selected);
    if (ImGui::Button("Delete##emitter")) {
        deleteSelection();
    }
    ImGui::EndDisabled();
    ImGui::SameLine();
    ImGui::TextDisabled("%d / %d", static_cast<int>(emitters_.size()), kMaxEmitters);

    if (ImGui::BeginListBox("##emitters", ImVec2(-FLT_MIN, 4.5f * ImGui::GetTextLineHeightWithSpacing()))) {
        for (int n = 0; n < static_cast<int>(emitters_.size()); ++n) {
            ImGui::PushID(n);
            const float3 c = emitters_[n].color;
            ImGui::ColorButton("##color", ImVec4(c.x, c.y, c.z, 1.0f),
                ImGuiColorEditFlags_NoTooltip | ImGuiColorEditFlags_NoDragDrop,
                ImVec2(ImGui::GetTextLineHeight(), ImGui::GetTextLineHeight()));
            ImGui::SameLine();
            char label[32];
            snprintf(label, sizeof(label), "Emitter %d", n + 1);
            if (ImGui::Selectable(label, selection_.kind == ObjectKind::Emitter && selection_.index == n)) {
                selection_ = Selection{ObjectKind::Emitter, n};
            }
            ImGui::PopID();
        }
        ImGui::EndListBox();
    }
}

void SceneEditor::drawEmitterProperties() {
    SmokeEmitter& e = emitters_[selection_.index];
    constexpr float speed = 0.002f;
    constexpr ImGuiSliderFlags clamp = ImGuiSliderFlags_AlwaysClamp;
    bool changed = false;
    ImGui::PushItemWidth(-110.0f);
    if (ImGui::DragFloat3("Position", &e.center.x, speed, 0.0f, std::max({bounds_.x, bounds_.y, bounds_.z}), "%.3f", clamp)) {
        e.center.x = std::clamp(e.center.x, 0.0f, bounds_.x);
        e.center.y = std::clamp(e.center.y, 0.0f, bounds_.y);
        e.center.z = std::clamp(e.center.z, 0.0f, bounds_.z);
        changed = true;
    }
    changed |= ImGui::DragFloat("Radius", &e.radius, speed, 2.0f * h_, 0.4f, "%.3f", clamp);
    changed |= ImGui::DragFloat("Thickness", &e.thickness, speed, 0.0f, 0.3f, e.thickness > 0.0f ? "%.3f" : "sphere", clamp);
    changed |= ImGui::DragFloat3("Velocity", &e.velocity.x, 0.01f, -4.0f, 4.0f, "%.2f", clamp);
    changed |= ImGui::DragFloat("Density", &e.density, 0.01f, 0.0f, 10.0f, "%.2f", clamp);
    changed |= ImGui::DragFloat("Temperature", &e.temperature, 0.01f, 0.0f, 10.0f, "%.2f", clamp);
    changed |= ImGui::ColorEdit3("Color", &e.color.x, ImGuiColorEditFlags_Float);
    if (ImGui::TreeNode("Noise")) {
        changed |= ImGui::DragFloat("Amplitude", &e.noiseAmplitude, 0.01f, 0.0f, 2.0f, "%.2f", clamp);
        changed |= ImGui::DragFloat("Jitter", &e.velocityJitter, 0.01f, 0.0f, 2.0f, "%.2f", clamp);
        changed |= ImGui::DragFloat("Frequency", &e.noiseFrequency, 0.05f, 0.5f, 40.0f, "%.1f", clamp);
        ImGui::TreePop();
    }
    if (ImGui::TreeNode("Motion")) {
        changed |= ImGui::DragFloat("Orbit radius", &e.orbitRadius, speed, 0.0f, 0.5f, "%.3f", clamp);
        changed |= ImGui::DragFloat("Orbit speed", &e.orbitSpeed, 0.01f, -10.0f, 10.0f, "%.2f rad/s", clamp);
        changed |= ImGui::DragFloat("Pulse period", &e.pulsePeriod, 0.01f, 0.0f, 10.0f, e.pulsePeriod > 0.0f ? "%.2f s" : "continuous", clamp);
        ImGui::BeginDisabled(e.pulsePeriod <= 0.0f);
        changed |= ImGui::DragFloat("Pulse duty", &e.pulseDuty, 0.01f, 0.01f, 1.0f, "%.2f", clamp);
        changed |= ImGui::DragInt("Pulse count", &e.pulseCount, 0.1f, 0, 100, e.pulseCount > 0 ? "%d" : "unlimited", clamp);
        ImGui::EndDisabled();
        changed |= ImGui::DragFloat("Delay", &e.pulseDelay, 0.01f, 0.0f, 30.0f, "%.2f s", clamp);
        ImGui::TreePop();
    }
    ImGui::PopItemWidth();
    emittersDirty_ |= changed;
}
