bl_info = {
    "name": "Smart Separator",
    "author": "Ugo Ravard",
    "version": (0, 8, 1),
    "blender": (4, 0, 0),
    "location": "3D View > Sidebar > Parts",
    "category": "Mesh",
}

import ast
import heapq
import os
import tempfile
from pathlib import Path
from urllib.request import urlopen
import math
from itertools import count
from statistics import median
from time import monotonic
from types import SimpleNamespace

import bpy
import bpy.utils.previews
import bmesh
import gpu
from gpu_extras.batch import batch_for_shader
from bpy_extras.view3d_utils import (
    location_3d_to_region_2d, region_2d_to_origin_3d, region_2d_to_vector_3d,
)
from mathutils.bvhtree import BVHTree


last_lasso = None
part_search = None


def refresh_lasso(settings, context):
    global last_lasso
    state = last_lasso
    if state is None:
        return
    obj = context.edit_object
    if obj is None or obj.as_pointer() != state.object_pointer or not single_mesh_edit(context):
        last_lasso = None
        return
    mesh = obj.data
    bm = bmesh.from_edit_mesh(mesh)
    current = {face for face in bm.faces if face.select and not face.hide}
    if (len(bm.faces) != state.face_count or current != state.selection
            or any(not face.is_valid or face.hide for face in state.seeds | state.original)):
        last_lasso = None
        return
    update_lasso_selection(state, bm, mesh, settings, current)
from bpy.props import BoolProperty, EnumProperty, FloatProperty, IntProperty, PointerProperty, StringProperty


class PartSettings(bpy.types.PropertyGroup):
    language: EnumProperty(name="Language", items=[
        ("EN", "EN", "English"), ("FR", "FR", "Français")])
    panel_detail: FloatProperty(
        name="Recess Fill", subtype="PERCENTAGE", min=0, max=15, default=4,
        description="How far to follow connected recesses, as a percentage of the selected panel size",
        update=refresh_lasso)
    panel_lasso: BoolProperty(
        name="Door / Panel Mode", default=True,
        description="Keep visible faces whose projected area is mostly inside the outline")
    smooth: IntProperty(name="Lasso Smooth", subtype="PERCENTAGE", min=0, max=100, default=50, update=refresh_lasso)
    quad_faces: IntProperty(name="Target Faces", min=100, max=500000, default=5000)
    quad_sharp: BoolProperty(name="Preserve Sharp Features", default=True)
    quad_boundary: BoolProperty(name="Preserve Open Boundaries", default=True)
    step: FloatProperty(name="Step Size", min=0.1, max=20, default=2,
                        description="Surface distance per step in typical mesh edge lengths")
    name: StringProperty(name="Part Name", default="Part")
    angle: FloatProperty(name="Stop Angle", subtype="ANGLE", min=0,
                         max=math.pi, default=math.radians(55))
    reach: FloatProperty(name="Reach (% of model)", min=0.1, max=100,
                         default=18, description="Maximum weighted surface distance from the seed faces")
    curvature: FloatProperty(name="Bend Penalty", min=0, max=12, default=3)
    seams: BoolProperty(name="Stop at UV Seams", default=False)
    sharp: BoolProperty(name="Stop at Sharp Marks", default=True)
    materials: BoolProperty(name="Stop at Material Changes", default=False)
    non_manifold: BoolProperty(name="Stop at Non-Manifold Edges", default=True)


def region(seeds, settings, budget, allowed=None, accepts=None):
    """Grow across shared edges, favoring short paths on smooth surfaces."""
    distances = {face: 0.0 for face in seeds}
    centers = {}
    order = count()
    pending = [(0.0, next(order), face) for face in seeds]
    heapq.heapify(pending)

    def center(face):
        if face not in centers:
            centers[face] = face.calc_center_median()
        return centers[face]

    while pending:
        cost, _, face = heapq.heappop(pending)
        if cost != distances[face]:
            continue
        for edge in face.edges:
            if settings.seams and edge.seam:
                continue
            if settings.sharp and not edge.smooth:
                continue
            if settings.non_manifold and not edge.is_manifold:
                continue
            for neighbor in edge.link_faces:
                if neighbor == face or neighbor.hide or (allowed is not None and neighbor not in allowed):
                    continue
                if settings.materials and neighbor.material_index != face.material_index:
                    continue
                bend = face.normal.angle(neighbor.normal, 0.0)
                if bend > settings.angle + 1e-6:
                    continue
                if accepts is not None and not accepts(neighbor):
                    continue
                length = (center(face) - center(neighbor)).length
                candidate = cost + length * (1 + settings.curvature * bend)
                if candidate <= budget and candidate < distances.get(neighbor, math.inf):
                    distances[neighbor] = candidate
                    heapq.heappush(pending, (candidate, next(order), neighbor))
    return distances


def model_reach(bm, percentage):
    lo = [math.inf] * 3
    hi = [-math.inf] * 3
    for vertex in bm.verts:
        for axis, value in enumerate(vertex.co):
            lo[axis] = min(lo[axis], value)
            hi[axis] = max(hi[axis], value)
    return math.dist(lo, hi) * percentage / 100


def silhouette_filter(path, window_region, view, transform, margin=0, panel=False):
    """Keep growth inside the lasso's projected silhouette at any depth."""
    segments = list(zip(path, path[1:] + path[:1]))
    bounds = [(min(values), max(values)) for values in zip(*path)]
    cache = {}

    def contains(co):
        point = location_3d_to_region_2d(
            window_region, view, transform @ co)
        inside = False
        if point is not None:
            x, y = point
            if (bounds[0][0] - margin <= x <= bounds[0][1] + margin and
                    bounds[1][0] - margin <= y <= bounds[1][1] + margin):
                for (ax, ay), (bx, by) in segments:
                    if (ay > y) != (by > y) and x < ax + (y - ay) * (bx - ax) / (by - ay):
                        inside = not inside
                if not inside and margin:
                    for (ax, ay), (bx, by) in segments:
                        dx, dy = bx - ax, by - ay
                        length_squared = dx * dx + dy * dy
                        if not length_squared:
                            continue
                        t = min(1, max(0, ((x - ax) * dx + (y - ay) * dy) / length_squared))
                        if (x - ax - t * dx) ** 2 + (y - ay - t * dy) ** 2 <= margin ** 2:
                            inside = True
                            break

        return inside


    def accepts(face):
        if face not in cache:
            center = face.calc_center_median()
            inside = contains(center)
            if inside and panel:
                # Sample within the face so a center on the correct side cannot
                # pull in a large frame face straddling the stroke.
                samples = [center.lerp(vertex.co, 0.75) for vertex in face.verts]
                inside = sum(contains(point) for point in samples) * 2 >= len(samples)
            cache[face] = inside
        return cache[face]

    return accepts


def smooth_boundary(part, original, strength):
    """Reduce jagged cut edges using shared edge lengths as votes."""
    part = set(part)
    band = set(part)
    for _ in range(math.ceil(strength * 4)):
        changes = set()
        for face in band:
            selected_edge_length = unselected_edge_length = 0.0
            for edge in face.edges:
                if not edge.is_manifold:
                    continue
                a, b = edge.link_faces
                neighbor = b if a == face else a
                if neighbor.hide:
                    continue
                if neighbor in part:
                    selected_edge_length += edge.calc_length()
                else:
                    unselected_edge_length += edge.calc_length()
            total = selected_edge_length + unselected_edge_length
            if not total:
                continue
            bias = (1 - strength) * 0.25 + 0.06
            score = (selected_edge_length - unselected_edge_length) / total
            if face in part:
                if score < -(bias if face in original else 0.12):
                    changes.add(face)
            elif score > bias:
                changes.add(face)
        if not changes or not (part ^ changes):
            break
        part ^= changes
    return part


def single_mesh_edit(context):
    return (context.mode == "EDIT_MESH"
            and len(context.objects_in_mode) == 1
            and tuple(context.tool_settings.mesh_select_mode) == (False, False, True))


class MESH_OT_part_preview(bpy.types.Operator):
    bl_idname = "mesh.smart_part_preview"
    bl_label = "Preview from Selected Faces"
    bl_description = "Grow from the current selection, or use Adjust Last Operation to refine the same seeds"
    bl_options = {"REGISTER", "UNDO"}

    angle: FloatProperty(name="Stop Angle", subtype="ANGLE", min=0, max=math.pi)
    reach: FloatProperty(name="Reach (% of model)", min=0.1, max=100)
    curvature: FloatProperty(name="Bend Penalty", min=0, max=12)
    seams: BoolProperty(name="Stop at UV Seams")
    sharp: BoolProperty(name="Stop at Sharp Marks")
    materials: BoolProperty(name="Stop at Material Changes")
    non_manifold: BoolProperty(name="Stop at Non-Manifold Edges")

    @classmethod
    def poll(cls, context):
        return single_mesh_edit(context)

    def execute(self, context):
        mesh = context.edit_object.data
        bm = bmesh.from_edit_mesh(mesh)
        seeds = [face for face in bm.faces if face.select and not face.hide]
        if not seeds:
            self.report({"WARNING"}, "Select a few faces inside the part first")
            return {"CANCELLED"}

        bm.normal_update()
        selection = region(seeds, self, model_reach(bm, self.reach))
        for face in selection:
            face.select_set(True)
        bm.select_flush_mode()
        bmesh.update_edit_mesh(mesh, loop_triangles=False, destructive=False)
        self.report({"INFO"}, f"{len(selection):,} faces selected. Press F9 to refine.")
        return {"FINISHED"}


class MESH_OT_part_apply(bpy.types.Operator):
    bl_idname = "mesh.smart_part_apply"
    bl_label = "Apply Separation"
    bl_description = "Move the selected faces into a new named object"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return single_mesh_edit(context)

    def execute(self, context):
        source = context.edit_object
        if source.data.users > 1:
            self.report({"WARNING"}, "Make the mesh single-user before separating")
            return {"CANCELLED"}
        bm = bmesh.from_edit_mesh(source.data)
        selected = sum(face.select and not face.hide for face in bm.faces)
        if not 0 < selected < len(bm.faces):
            self.report({"WARNING"}, "Select a non-empty part smaller than the entire mesh")
            return {"CANCELLED"}

        previous = {obj.as_pointer() for obj in bpy.data.objects}
        result = bpy.ops.mesh.separate(type="SELECTED")
        if "FINISHED" in result:
            name = context.scene.smart_part_settings.name.strip() or "Part"
            for obj in bpy.data.objects:
                if obj.as_pointer() not in previous:
                    obj.name = name
        return result



LABELS = {
    "name": ("Part Name", "Nom de la pièce"),
    "reach": ("Reach (% of model)", "Portée (% du modèle)"),
    "angle": ("Stop Angle", "Angle limite"),
    "curvature": ("Bend Penalty", "Pénalité de courbure"),
    "sharp": ("Stop at Sharp Marks", "Arrêt aux arêtes marquées vives"),
    "seams": ("Stop at UV Seams", "Arrêt aux coutures UV"),
    "materials": ("Stop at Material Changes", "Arrêt aux changements de matériau"),
    "non_manifold": ("Stop at Non-Manifold Edges", "Arrêt aux arêtes non-manifold"),
    "step": ("Step Size", "Taille du pas"),
}


def language(context):
    return context.scene.smart_part_settings.language


def tr(context, english, french):
    return french if language(context) == "FR" else english


def draw_settings(layout, context, settings, keys):
    for key in keys:
        layout.prop(settings, key, text=tr(context, *LABELS[key]))


class MESH_OT_smart_part_step(bpy.types.Operator):
    bl_idname = "mesh.smart_part_step"
    bl_label = "Smart Selection Step"
    bl_description = "Grow or shrink by surface distance using the boundary settings"
    bl_options = {"REGISTER", "UNDO"}

    shrink: BoolProperty()

    @classmethod
    def poll(cls, context):
        return single_mesh_edit(context)

    def execute(self, context):
        mesh = context.edit_object.data
        bm = bmesh.from_edit_mesh(mesh)
        settings = context.scene.smart_part_settings
        selected = {face for face in bm.faces if face.select and not face.hide}
        if not selected:
            return {"CANCELLED"}
        bm.normal_update()

        # Scale a step by the typical edge size around the selected part.
        lengths = [edge.calc_length() for edge in {edge for face in selected for edge in face.edges}]
        budget = median(lengths) * settings.step
        if self.shrink:
            # Start just outside the part and erode only where growth could cross.
            outside = {
                neighbor for face in selected for edge in face.edges
                for neighbor in edge.link_faces
                if neighbor not in selected and not neighbor.hide
            }
            changed = selected.intersection(region(outside, settings, budget, allowed=selected))
        else:
            changed = region(selected, settings, budget).keys() - selected

        for face in changed:
            face.select_set(not self.shrink)
        bm.select_flush_mode()
        bmesh.update_edit_mesh(mesh, loop_triangles=False, destructive=False)
        return {"FINISHED"}


class VIEW3D_OT_smart_part_lasso(bpy.types.Operator):
    bl_idname = "view3d.smart_part_lasso"
    bl_label = "Smart Lasso"
    bl_description = "Outline a part to grow a 3D selection from its visible faces"
    bl_options = {"UNDO"}

    @classmethod
    def poll(cls, context):
        return single_mesh_edit(context) and context.area and context.area.type == "VIEW_3D"

    def invoke(self, context, event):
        self.area = context.area
        self.window_region = next(region for region in self.area.regions if region.type == "WINDOW")
        self.points = []
        self.mode = "SET"
        self.handle = bpy.types.SpaceView3D.draw_handler_add(
            self.draw_outline, (), "WINDOW", "POST_PIXEL")
        context.window_manager.modal_handler_add(self)
        context.workspace.status_text_set(tr(
            context, "Drag to select. Shift adds, Ctrl subtracts, Esc cancels.",
            "Tracez le lasso. Maj ajoute, Ctrl retire, Échap annule."))
        return {"RUNNING_MODAL"}

    def draw_outline(self):
        if bpy.context.region != self.window_region or len(self.points) < 2:
            return
        shader = gpu.shader.from_builtin("POLYLINE_UNIFORM_COLOR")
        batch = batch_for_shader(shader, "LINE_STRIP", {"pos": [
            (x, y, 0) for x, y in self.points + self.points[:1]
        ]})
        shader.bind()
        shader.uniform_float("viewportSize", gpu.state.viewport_get()[2:])
        shader.uniform_float("lineWidth", 2.5)
        shader.uniform_float("color", (1.0, 0.12, 0.12, 1.0))
        batch.draw(shader)

    def cleanup(self, context):
        if self.handle is not None:
            bpy.types.SpaceView3D.draw_handler_remove(self.handle, "WINDOW")
            self.handle = None
        context.workspace.status_text_set(None)
        self.area.tag_redraw()

    def cancel(self, context):
        self.cleanup(context)

    def modal(self, context, event):
        if event.type in {"ESC", "RIGHTMOUSE"} or not single_mesh_edit(context):
            self.cleanup(context)
            return {"CANCELLED"}

        region = self.window_region
        point = (event.mouse_x - region.x, event.mouse_y - region.y)
        if event.type == "LEFTMOUSE" and event.value == "PRESS":
            if 0 <= point[0] < region.width and 0 <= point[1] < region.height:
                self.points = [point]
                self.started_at = monotonic()
                self.times = [0.0]
                self.mode = "SUB" if event.ctrl else "ADD" if event.shift else "SET"
            return {"RUNNING_MODAL"}

        if self.points and event.type == "MOUSEMOVE":
            if math.dist(point, self.points[-1]) >= 2:
                self.points.append(point)
                self.times.append(monotonic() - self.started_at)
                self.area.tag_redraw()
            return {"RUNNING_MODAL"}

        if self.points and event.type == "LEFTMOUSE" and event.value == "RELEASE":
            self.cleanup(context)
            if len(self.points) < 3:
                return {"CANCELLED"}
            if point != self.points[-1]:
                self.points.append(point)
                self.times.append(monotonic() - self.started_at)
            path = [
                {"name": "", "loc": location, "time": elapsed}
                for location, elapsed in zip(self.points, self.times)
            ]
            with context.temp_override(area=self.area, region=region):
                return self.select_part(context, path)

        return {"RUNNING_MODAL"}

    def select_part(self, context, path):
        obj = context.edit_object
        mesh = obj.data
        bm = bmesh.from_edit_mesh(mesh)
        original = {face for face in bm.faces if face.select and not face.hide}
        result = bpy.ops.view3d.select_lasso(path=path, mode="SET")
        if "FINISHED" not in result:
            return result

        seeds = {face for face in bm.faces if face.select and not face.hide}
        global last_lasso
        last_lasso = None
        if not seeds:
            return {"FINISHED"}
        bm.normal_update()
        state = SimpleNamespace(
            object_pointer=obj.as_pointer(), face_count=len(bm.faces),
            panel=context.scene.smart_part_settings.panel_lasso,
            original=original, seeds=seeds, mode=self.mode, points=self.points[:],
            window=SimpleNamespace(width=context.region.width, height=context.region.height),
            view=SimpleNamespace(perspective_matrix=context.region_data.perspective_matrix.copy()),
            transform=obj.matrix_world.copy(),
        )
        settings = context.scene.smart_part_settings
        update_lasso_selection(state, bm, mesh, settings, seeds)
        last_lasso = state
        return {"FINISHED"}


def fill_panel_recesses(seeds, inside, settings):
    lo = [math.inf] * 3
    hi = [-math.inf] * 3
    for face in seeds:
        for vertex in face.verts:
            for axis, value in enumerate(vertex.co):
                lo[axis] = min(lo[axis], value)
                hi[axis] = max(hi[axis], value)
    budget = math.dist(lo, hi) * settings.panel_detail / 100
    # Recess walls often turn 90 degrees and carry sharp edge marks.
    detail = SimpleNamespace(
        angle=math.pi, curvature=0.25, sharp=False, seams=settings.seams,
        materials=settings.materials, non_manifold=settings.non_manifold,
    )
    return set(region(seeds, detail, budget, accepts=inside))


def update_lasso_selection(state, bm, mesh, settings, current):
    if state.panel:
        inside = silhouette_filter(
            state.points, state.window, state.view, state.transform, panel=True)
        part = {face for face in state.seeds if inside(face)}
        if part and settings.panel_detail:
            part = fill_panel_recesses(part, inside, settings)
    else:
        strict = silhouette_filter(state.points, state.window, state.view, state.transform)
        budget = model_reach(bm, settings.reach)
        part = set(region(state.seeds, settings, budget, accepts=strict))
        strength = settings.smooth / 100
        if strength:
            xs, ys = zip(*state.points)
            span = min(max(xs) - min(xs), max(ys) - min(ys))
            margin = min(40, span * 0.12) * strength
            relaxed = silhouette_filter(state.points, state.window, state.view, state.transform, margin)
            candidates = set(region(state.seeds, settings, budget, accepts=relaxed))
            part = smooth_boundary(candidates, part, strength)

    if state.mode == "ADD":
        part |= state.original
    elif state.mode == "SUB":
        part = state.original - part

    for face in current ^ part:
        face.select_set(face in part)
    bm.select_flush_mode()
    bmesh.update_edit_mesh(mesh, loop_triangles=False, destructive=False)
    state.selection = part


class VIEW3D_OT_find_smart_parts(bpy.types.Operator):
    bl_idname = "view3d.find_smart_parts"
    bl_label = "Find Parts"
    bl_description = "Hover to preview a connected part, then click to select it"
    bl_options = {"UNDO"}

    @classmethod
    def poll(cls, context):
        return single_mesh_edit(context) and context.area and context.area.type == "VIEW_3D"

    def invoke(self, context, event):
        global part_search
        if part_search is not None:
            part_search.cancel(context)
            return {"FINISHED"}

        self.area = context.area
        self.window_region = next(r for r in self.area.regions if r.type == "WINDOW")
        self.obj = context.edit_object
        self.bm = bmesh.from_edit_mesh(self.obj.data)
        self.bm.normal_update()
        self.bm.verts.index_update()
        self.faces = [face for face in self.bm.faces if not face.hide]
        if not self.faces:
            return {"CANCELLED"}
        self.tree = BVHTree.FromPolygons(
            [vertex.co.copy() for vertex in self.bm.verts],
            [[vertex.index for vertex in face.verts] for face in self.faces])
        self.settings = context.scene.smart_part_settings
        self.budget = model_reach(self.bm, self.settings.reach)
        self.hit = None
        self.part = set()
        self.batch = None
        self.handle = bpy.types.SpaceView3D.draw_handler_add(
            self.draw_outline, (), "WINDOW", "POST_VIEW")
        part_search = self
        context.window_manager.modal_handler_add(self)
        self.area.tag_redraw()
        return {"RUNNING_MODAL"}

    def draw_outline(self):
        if bpy.context.region != self.window_region or self.batch is None:
            return
        shader = gpu.shader.from_builtin("POLYLINE_UNIFORM_COLOR")
        shader.bind()
        shader.uniform_float("viewportSize", gpu.state.viewport_get()[2:])
        shader.uniform_float("lineWidth", 3)
        shader.uniform_float("color", (1.0, 0.12, 0.12, 1.0))
        self.batch.draw(shader)

    def preview(self, context, point):
        with context.temp_override(area=self.area, region=self.window_region):
            view = context.region_data
        if view is None:
            return
        world = self.obj.matrix_world
        inverse = world.inverted_safe()
        origin = inverse @ region_2d_to_origin_3d(self.window_region, view, point)
        direction = inverse.to_3x3() @ region_2d_to_vector_3d(self.window_region, view, point)
        _, _, index, _ = self.tree.ray_cast(origin, direction)
        if index == self.hit:
            return
        self.hit = index
        self.part = set() if index is None else set(region(
            [self.faces[index]], self.settings, self.budget))
        edges = {edge for face in self.part for edge in face.edges}
        boundary = [edge for edge in edges if edge.is_boundary
                    or any(face not in self.part for face in edge.link_faces)]
        positions = [world @ vertex.co for edge in (boundary or edges) for vertex in edge.verts]
        self.batch = None
        if positions:
            shader = gpu.shader.from_builtin("POLYLINE_UNIFORM_COLOR")
            self.batch = batch_for_shader(shader, "LINES", {"pos": positions})
        self.area.tag_redraw()

    def cancel(self, context):
        global part_search
        if self.handle is not None:
            bpy.types.SpaceView3D.draw_handler_remove(self.handle, "WINDOW")
            self.handle = None
            self.area.tag_redraw()
        if part_search is self:
            part_search = None

    def modal(self, context, event):
        global last_lasso
        if (part_search is not self or event.type in {"ESC", "RIGHTMOUSE"}
                or not single_mesh_edit(context) or context.edit_object != self.obj
                or not self.bm.is_valid):
            self.cancel(context)
            return {"CANCELLED"}

        for region in self.area.regions:
            if (region.type != "WINDOW" and region.width > 1 and region.height > 1
                    and region.x <= event.mouse_x < region.x + region.width
                    and region.y <= event.mouse_y < region.y + region.height):
                return {"PASS_THROUGH"}
        view = self.window_region
        point = (event.mouse_x - view.x, event.mouse_y - view.y)
        if not (0 <= point[0] < view.width and 0 <= point[1] < view.height):
            return {"PASS_THROUGH"}
        if event.type == "MOUSEMOVE":
            self.preview(context, point)
        elif event.type == "LEFTMOUSE" and event.value == "PRESS":
            self.preview(context, point)
            if self.part:
                for face in self.bm.faces:
                    if not face.hide:
                        face.select_set(face in self.part)
                self.bm.select_flush_mode()
                bmesh.update_edit_mesh(self.obj.data, loop_triangles=False, destructive=False)
                last_lasso = None
                self.cancel(context)
                return {"FINISHED"}
        return {"RUNNING_MODAL"}

class OBJECT_OT_smart_quad_remesh(bpy.types.Operator):
    bl_idname = "object.smart_quad_remesh"
    bl_label = "Quad Remesh Copy"
    bl_description = "Rebuild the active mesh as quads on a separate copy"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT" and context.object and context.object.type == "MESH"

    def execute(self, context):
        source = context.object
        settings = context.scene.smart_part_settings
        mesh = source.data.copy()
        duplicate = bpy.data.objects.new(source.name + "_Quads", mesh)
        context.collection.objects.link(duplicate)
        duplicate.matrix_world = source.matrix_world.copy()
        previous = list(context.selected_objects)
        for obj in previous:
            obj.select_set(False)
        duplicate.select_set(True)
        context.view_layer.objects.active = duplicate
        before = (len(mesh.vertices), len(mesh.edges), len(mesh.polygons))
        completed = False
        try:
            result = bpy.ops.object.quadriflow_remesh(
                mode="FACES", target_faces=settings.quad_faces,
                use_preserve_sharp=settings.quad_sharp,
                use_preserve_boundary=settings.quad_boundary,
                preserve_attributes=True)
            output = duplicate.data
            after = (len(output.vertices), len(output.edges), len(output.polygons))
            completed = ("FINISHED" in result and after[2] > 0
                         and (after != before or output != mesh)
                         and all(len(face.vertices) == 4 for face in output.polygons))
        except RuntimeError as error:
            self.report({"WARNING"}, str(error))
        if not completed:
            bpy.data.objects.remove(duplicate, do_unlink=True)
            if mesh.users == 0:
                bpy.data.meshes.remove(mesh)
            for obj in previous:
                obj.select_set(True)
            context.view_layer.objects.active = source
            self.report({"WARNING"}, tr(context, "QuadriFlow could not remesh this mesh.",
                                       "QuadriFlow n’a pas pu remailler ce mesh."))
            return {"CANCELLED"}
        self.report({"INFO"}, f"{duplicate.name} · {len(duplicate.data.polygons):,} faces")
        return {"FINISHED"}


UPDATE_URL = "https://raw.githubusercontent.com/moumouchee/SmartSeparator/main/smart_separator.py"
pending_update = None
updated_version = None


def source_version(source):
    tree = ast.parse(source)
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "bl_info" for target in node.targets
        ):
            info = ast.literal_eval(node.value)
            version = info.get("version")
            if (info.get("name") == bl_info["name"] and isinstance(version, tuple)
                    and len(version) == 3 and all(type(n) is int and n >= 0 for n in version)):
                return version
    raise ValueError("Invalid Smart Separator version metadata")


class WM_OT_smart_separator_update(bpy.types.Operator):
    bl_idname = "wm.smart_separator_update"
    bl_label = "Smart Separator Update"

    def execute(self, context):
        global pending_update, updated_version
        if updated_version is not None:
            return {"CANCELLED"}
        try:
            if pending_update is None:
                with urlopen(UPDATE_URL, timeout=5) as response:
                    data = response.read(1024 * 1024 + 1)
                    if response.geturl() != UPDATE_URL or len(data) > 1024 * 1024:
                        raise ValueError("Unexpected update response")
                version = source_version(data)
                if version <= bl_info["version"]:
                    self.report({"INFO"}, tr(context, "Smart Separator is up to date.",
                                           "Smart Separator est à jour."))
                    return {"FINISHED"}
                pending_update = (version, data)
            else:
                version, data = pending_update
                destination = Path(__file__).resolve()
                compile(data, str(destination), "exec")
                temporary = None
                try:
                    with tempfile.NamedTemporaryFile(
                        dir=destination.parent, suffix=".tmp", delete=False
                    ) as stream:
                        temporary = Path(stream.name)
                        stream.write(data)
                    os.replace(temporary, destination)
                finally:
                    if temporary is not None:
                        temporary.unlink(missing_ok=True)
                updated_version = version
                pending_update = None
                self.report({"INFO"}, tr(context, "Update installed. Restart Blender.",
                                       "Mise à jour installée. Redémarrez Blender."))
        except (OSError, ValueError, SyntaxError) as error:
            self.report({"ERROR"}, tr(context, "Update failed", "Échec de la mise à jour") + f" — {error}")
            return {"CANCELLED"}
        return {"FINISHED"}


def draw_update(layout, context):
    box = layout.box()
    if updated_version is not None:
        box.label(text=tr(context, "Restart Blender to finish", "Redémarrez Blender"), icon="INFO")
    elif pending_update is not None:
        version = ".".join(map(str, pending_update[0]))
        box.operator("wm.smart_separator_update", icon="IMPORT", text=tr(
            context, f"Install {version}", f"Installer {version}"))
    else:
        box.operator("wm.smart_separator_update", icon="FILE_REFRESH", text=tr(
            context, "Check for Updates", "Vérifier les mises à jour"))

language_icons = None


def make_language_icons():
    previews = bpy.utils.previews.new()
    blue = (0.08, 0.19, 0.43, 1)
    red = (0.83, 0.12, 0.20, 1)
    white = (1, 1, 1, 1)
    clear = (0, 0, 0, 0)
    for code in ("EN", "FR"):
        pixels = []
        for y in range(24):
            for x in range(24):
                if not 4 <= y < 20:
                    color = clear
                elif code == "FR":
                    color = (blue, white, red)[x // 8]
                elif abs(x - 11.5) < 2 or abs(y - 11.5) < 2:
                    color = red
                elif abs(x - 11.5) < 3.5 or abs(y - 11.5) < 3.5:
                    color = white
                else:
                    diagonal = min(abs(y - 4 - x * 15 / 23), abs(19 - y - x * 15 / 23))
                    color = red if diagonal < 0.6 else white if diagonal < 1.8 else blue
                pixels.extend(color)
        icon = previews.new(code)
        icon.icon_size = (24, 24)
        icon.icon_pixels_float = pixels
    return previews

class VIEW3D_PT_smart_parts(bpy.types.Panel):
    bl_label = "Smart Separator"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Parts"

    def draw(self, context):
        layout = self.layout

        settings = context.scene.smart_part_settings
        row = layout.row(align=True)
        for code in ("EN", "FR"):
            button = row.operator("wm.context_set_enum", text=code,
                                  icon_value=language_icons[code].icon_id,
                                  depress=settings.language == code)
            button.data_path = "scene.smart_part_settings.language"
            button.value = code
        row.label(text="v" + ".".join(map(str, bl_info["version"])))

        draw_update(layout, context)
        if context.mode == "OBJECT" and context.object and context.object.type == "MESH":
            for key, en, fr in (
                ("quad_faces", "Target Faces", "Nombre de faces cible"),
                ("quad_sharp", "Preserve Sharp Features", "Préserver les arêtes vives"),
                ("quad_boundary", "Preserve Open Boundaries", "Préserver les bords ouverts"),
            ):
                layout.prop(settings, key, text=tr(context, en, fr))
            layout.operator("object.smart_quad_remesh", text=tr(
                context, "Quad Remesh Copy", "Remailler une copie en quads"))
        if not single_mesh_edit(context):
            layout.label(text=tr(context, "Edit one mesh in Face Select mode.",
                                 "Éditez un seul mesh en mode sélection de faces."))
            return

        root = layout
        layout = root.box()
        layout.label(text=tr(context, "Selection", "Sélection"), icon="FACESEL")
        label = tr(context, "Find Parts", "Rechercher des pièces") if part_search is None else tr(
            context, "Cancel", "Annuler")
        layout.operator("view3d.find_smart_parts", text=label,
                        icon="VIEWZOOM" if part_search is None else "CANCEL",
                        depress=part_search is not None)
        lasso_row = layout.row()
        lasso_row.scale_y = 1.25
        lasso_row.operator("view3d.smart_part_lasso", icon="SELECT_SET",
                           text=tr(context, "Smart Lasso", "Lasso intelligent"))
        layout.prop(settings, "panel_lasso", text=tr(context, "Door / Panel Mode", "Mode porte / panneau"))
        if settings.panel_lasso:
            layout.prop(settings, "panel_detail", text=tr(context, "Recess Fill", "Remplissage des creux"))
        else:
            layout.prop(settings, "smooth", text=tr(context, "Lasso Smooth", "Lissage du lasso"))

        layout = root.box()
        layout.label(text=tr(context, "Refine", "Affiner"), icon="MODIFIER")
        keys = ("reach", "angle", "curvature", "sharp", "seams", "materials", "non_manifold")
        draw_settings(layout, context, settings, keys)
        preview = layout.operator("mesh.smart_part_preview", text=tr(
            context, "Preview from Selected Faces", "Aperçu depuis les faces sélectionnées"))
        for key in keys:
            setattr(preview, key, getattr(settings, key))

        draw_settings(layout, context, settings, ("step",))
        row = layout.row(align=True)
        row.operator("mesh.smart_part_step", text=tr(context, "Smart Grow", "Étendre")).shrink = False
        row.operator("mesh.smart_part_step", text=tr(context, "Smart Shrink", "Réduire")).shrink = True
        layout.label(text=tr(context, "F9 refines the last preview.", "F9 affine le dernier aperçu."))
        layout = root.box()
        layout.label(text=tr(context, "Separate", "Séparer"), icon="MESH_DATA")
        draw_settings(layout, context, settings, ("name",))
        apply = layout.row()
        apply.scale_y = 1.35
        apply.operator("mesh.smart_part_apply", icon="CHECKMARK", text=tr(
            context, "Apply Separation", "Appliquer la séparation"))
        layout.operator("mesh.separate", text=tr(
            context, "Separate All Loose Parts", "Séparer tous les îlots")).type = "LOOSE"


classes = (PartSettings, MESH_OT_part_preview, MESH_OT_part_apply,
           MESH_OT_smart_part_step, VIEW3D_OT_smart_part_lasso, VIEW3D_OT_find_smart_parts, OBJECT_OT_smart_quad_remesh, WM_OT_smart_separator_update, VIEW3D_PT_smart_parts)


def register():
    global language_icons
    language_icons = make_language_icons()
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.Scene.smart_part_settings = PointerProperty(type=PartSettings)


def unregister():
    global language_icons
    if language_icons is not None:
        bpy.utils.previews.remove(language_icons)
        language_icons = None
    if part_search is not None:
        part_search.cancel(bpy.context)
    del bpy.types.Scene.smart_part_settings
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)


if __name__ == "__main__":
    register()












