## Overview
PinSolver is a Blender add-on that leverages OpenCV's powerful PnP (Perspective-n-Point) algorithm to provide intuitive, fast camera and object alignment. By linking 2D coordinates (●) on an image to 3D coordinates (■) in 3D space, it seamlessly supports everything from static object placement to full-fledged video matchmoving. 
Reconstruct mode provides initial camera alignment and sparse 3D points from shared 2D pins, without requiring known 3D geometry.

## Prerequisites
* **Accurately Scaled Models (Layout / Matchmove):** To achieve high-precision alignment and matchmoving, it is absolutely critical that the 3D models or scan data placed in your scene match real-world proportions and dimensions. Incorrect model scale will yield inaccurate calculation results. Reconstruct mode instead requires overlapping views of static features and produces relative-scale geometry.

## Use Cases
* **VFX Compositing, Layout, and Survey Work for Live-Action:**
  Useful for camera layouts against background models, aligning with scan data, and placing props. It also offers a streamlined matchmoving feature using PnP to perform camera solves based on Blender's tracking data.
* **Camera projection. Texture projection.**
* **Aligning architectural renderings**
* **Aligning models with reference photos**
* **Aligning witness cameras to a matchmoved camera with Reconstruct mode.**
* **Lens Parameter Estimation:**
  Even if the camera metadata is unknown, PinSolver automatically estimates the focal length, optical center, and lens distortion based on the spatial relationship between the pins and the 3D model. Matchmove mode also supports variable zoom. *(Note: Variable animated distortion is not supported due to Blender's internal constraints.)*

## Features

### 🔀 Workflow Modes
PinSolver includes three modes depending on your objective:
* **Layout Mode:** Dedicated to single-frame static camera matching and prop placement.
* **Matchmove Mode:** Integrates with Blender's 2D tracking data to dynamically bake camera or object animations.  
* **Reconstruct Mode:** Recovers cameras and sparse 3D points from matching 2D pins across multiple views, without a known 3D model.

### 📐 Pin Align
* Aligns Source and Target meshes or point clouds from matching 3D pin pairs, with optional ICP refinement.

### 🎯 Core PnP Solver
* **1-Pin (Pan):** Aligns a single point by translating the target while preserving rotation.
* **2-Pin (Pan/Orbit):** Calculates basic orientation and translation using two points.
* **3+ Pins (Full 6-DoF):** Solves full 3D position and rotation (6 Degrees of Freedom) using three or more points.
* **Weighting System:** Increases a pin's influence from normal (0.00) to stronger constraint (1.00). A weight of 0 does not exclude the pin from solving.

### 🔄 Versatile Target Modes
* **Camera Mode:** Moves the active camera's position and rotation to match the background.
* **Parent Mode:** Moves the camera's parent object instead. Ideal when the camera utilizes a complex rig, has existing constraints, or already contains animation. 
* **Object Mode:** Reverses the math. It keeps the camera fixed and moves the "selected 3D object" to match the camera's perspective. Selecting a parent object allows for moving multiple objects simultaneously.

### ✋ Interactive Workflow (Undo Supported)
* **Interactive Tweak (Real-time Solve):** Dragging a 3D pin (■) directly in the camera view recalculates the alignment in real-time, allowing the target to follow your mouse smoothly. If you push it too far, press `Ctrl+Z` (Undo) to instantly revert to the previous pose.
* **Interactive Pin Editor:** Safely add, delete, and fine-tune pins across split viewports without triggering a solve computation.
* **Precision Move / Pin Magnifier:** Shift-drag for precise placement, with optional cursor-area magnification while editing or picking pins.
* **Clear All Pins:** A single trash can button safely and instantly resets all accumulated pins.

---

## Mode-Specific Features

### Layout Mode Features
* **Solve Alignment:** Performs standard alignment based on your designated 2D and 3D pin data.
* **Interactive Pin Editor:** Intuitively manipulate pins by dragging them directly in the 3D viewport, using keyboard shortcuts (`A` to add, `X` to delete) instead of relying on manual numeric input.
* **Tweak Mode:** Dragging a pin recalculates the camera/object position in real-time, allowing for visual fine-tuning while previewing the result.

### Matchmove Mode Features
*(Recommended for use after aligning the camera initially in Layout Mode.)*
* **Sync 2D Trackers:** Import markers tracked in Blender's Movie Clip Editor as PinSolver 2D pins with a single click. Sequence solving requires 4+ valid active pins, or 2+ for rotation-only solving with Existing Location.
* **Track Selection Sync:** With Show Pins enabled in Matchmove mode, selecting a pin selects only its Clip track; selecting tracks in Clip updates the active pin without clearing Clip multi-selection. Toggle `Sync Track Selection` in PinSolver Settings; use `Sync 2D Trackers` to refresh pins after joining, deleting, or renaming tracks.
* **Auto Raycast:** Automatically shoots rays from the camera through the 2D pin coordinates to hit the 3D model's surface, acquiring and placing all 3D pins in bulk. Pins aimed at empty space are automatically excluded from the calculation. *(If you enable “Auto Raycast New Tracks,” raycasting will be performed automatically during baking.)*
* **Sequence Solver:** Solves continuously across a specified frame range, automatically baking the camera or object movement into keyframes. Supports focal length changes for zoom lenses.  
> **Disclaimer:** Please keep in mind that this is a simplified feature and might not work perfectly in all situations. However, because it leverages PnP's absolute 3D constraints, it excels in scenes with minimal parallax or subtle camera movements—exactly the kind of shots where the standard 'Solve' in the Movie Clip Editor usually fails.

### Reconstruct Mode Features
* **Solve Reconstruction:** Aligns cameras and recovers sparse 3D points from shared 2D pins across multiple views.
* **Lens Calibration:** Optionally estimates focal length, optical center and distortion, with Lens Groups for shared calibration.
* **Placement / Output:** Adjusts the reconstructed layout, creates 3D point objects, or sends pins to Layout for refinement.

---

## Important Notes
* **Lens Calibration (Layout / Matchmove):** Estimation requires **6+ active pins**. Distortion estimation supports Polynomial Movie Clips assigned to **Target Clip**. Enable **Render Undistorted** on the camera background when viewing corrected footage. Reconstruct requirements are described in its workflow below.

---

## How to Use

### Layout Mode (Static Image Alignment)
1. Set **Workflow Mode** to `Layout`.
2. Click the `+` button under the pin list to add pins (minimum 3).
3. Click `Interactive Pin Editor`. In the viewport, drag the 2D pins (●) to features on the background, and 3D pins (■) to corresponding points on the 3D model. Alternatively, use the Pick tool. Split-viewport picking is supported.
4. Check desired estimation options in the **Lens Calibration** panel if needed.
5. Click `Solve Alignment` (Play icon) to move the camera (or object) to the correct position.
6. Switch to `Interactive Tweak` for minor layout adjustments if necessary. You can also start the layout process directly using Interactive Tweak.

> **💡 Calibration Tips (Layout):**
> * If the camera icon next to "Show Pins" (Undistort 2D Pins) is enabled, 2D pins in the viewport are automatically visually offset to match the distortion correction.
> * When using calibration inside Tweak mode, the calibration solver takes priority over simple translation.

**Manual Animation:** With Blender's Auto Keying enabled, **Interactive Tweak** keys the solve target's location and rotation, including targets without existing keys. Camera lens/shift updates only existing keyed channels. Frame changes refresh pins without solving; the resulting camera keys can guide Matchmove refinement.

### Matchmove Mode (Video / Multi-sequence)
1. Set **Workflow Mode** to `Matchmove`.
2. Assign tracked footage to `Tracker Clip` and click `Sync 2D Trackers` to import markers. If you add or delete trackers later, click it again to resync.
3. Move to the frame where the camera was successfully aligned in Layout mode, and click `Raycast Current Tracks` to snap 3D pins to the model's surface. Adjust pins manually if needed.   
4. On that aligned frame, click `Set Reference Frame` (Clock icon) to establish and lock it as the ground truth. Unlock Reference Frame to use the current timeline frame instead; the reference must be inside the bake range. A completed bake automatically locks the reference it used.
5. Click the `Sequence Solver` button to calculate and bake the animation across the specified range. (If set to "Timeline Markers," it will only bake on frames where a timeline marker exists).

> **Auto Raycast New Tracks:** Newly active trackers are raycast after solving their first active frame and can join subsequent frames. Inaccurate model geometry can reduce solve accuracy.

Enable **Custom Range** to limit baking to **In / Out** and preserve existing keys outside that interval. Boundary guard keys may be added one frame before and after the interval to protect outside interpolation. The boundary buttons use the current frame; the Preview Range icon displays the interval on Blender's timeline. Custom Range also limits Timeline Markers baking and marker references.

> **💡 Calibration Tips (Matchmove):**
> * In Matchmove mode, alongside average/median estimation of focal length, optical center, and distortion for the entire range, you can also perform dynamic zoom lens analysis. Specifying the zoom range with keyframes helps stabilize the analysis.
> * Due to Blender's internal constraints, dynamic analysis of lens distortion cannot be keyframed and is therefore not supported.

### Matchmove Options

**Euler Continuity:** Solve results retain the equivalent Euler rotation closest to the current rotation. Sequence baking also makes Euler keys continuous forward and backward from the Reference Frame without changing their orientations.

**Location Source:** Controls how camera position data is handled during sequence solving.
* **Solve Location** — Standard PnP solve.
* **Existing Location** — Keeps the existing camera position and solves rotation only.
* **Guided Location** — Uses the existing camera animation as a guide.
* **Timeline Markers** — Uses timeline marker camera poses as references while solving **Scene Range**.


**Location Filter:** Smooth / Hyper Smooth reduce camera-position jitter during sequence solving while preserving reference poses. Stronger filtering can increase solve time. Not applied to Existing Location.

**Roll Smoothing:** Reduces sudden roll jitter during Matchmove solving.

### Reconstruct Mode (Multiple Views)
1. Set **Workflow Mode** to `Reconstruct`.
2. Register cameras in **Views**, create them with `+`, or use **Add Cameras from Images / Clips**. Each camera uses its first enabled valid background.
3. Set each View's **Reference Frame** and source-image focal length (**Image Focal (mm)**), then place matching features with **Edit 2D Pins** or the list's eyedropper. Start with at least 8 well-spread common pins; additional cameras need at least 6 consistent connections.
4. Enable **F / C / D** for unknown focal length, optical center or distortion. Matching positive **Lens Group** numbers share calibration; 0 means no explicit group. With **Apply Camera Settings** ON, ungrouped Views using the same Clip also share calibration.
5. Click **Solve Reconstruction** to align the cameras, then adjust **Placement** as needed. **Ground Alignment** levels a three-Pin plane with minimal rotation while keeping the current camera XY; **Height from Cursor** uses the cursor's Z coordinate.
6. Use **Create / Update 3D Points** for point objects, or **Send to Layout** to transfer only the selected camera's pins for refinement. Layout transfer requires the render aspect and pixel aspect to match the source image.

> **Calibration Tips (Reconstruct):**
> * To use movies or image sequences on existing cameras, assign them manually as camera backgrounds and choose each View's **Reference Frame**. Image import creates individual Views, not a sequence.
> * Use static features with sufficient parallax and depth variation. Reconstruction has relative scale; **Scale Reference** uses a **World Reference** camera, a reconstructed Pin and its matching scene point (entered, picked or raycast).
> * Lens estimation requires three or more Views; **C / D** need 8+ pins per estimated View. Distortion requires a Polynomial Movie Clip background. **Apply Camera Settings** synchronizes results to compatible background Clips.
> * Use **Parent** for tracked or animated child cameras; the alignment target must be static and unconstrained. Lock **World Reference** to keep an aligned camera's reference-frame pose fixed.
> * Imports use **Load as Movie Clip** by default; OFF uses Image backgrounds. Movies start at the scene Start frame. **Use as Movie Clip** converts a saved, unpacked still-image background without changing its placement.

### Pin Editing
Hold `Shift` while dragging for precise movement (1/10 speed). **Pin Magnifier** is enabled by default; its toggle, **Zoom** and **Size** are in **PinSolver Settings** (also **Advanced > Display** in Pin Align). It appears while dragging pins, or throughout eyedropper picking.

In Reconstruct's **Edit 2D Pins**, `A` adds a pin, `X` removes the hovered placement from the current View, and the arrow keys switch Views in list order. The pin list shows enabled placements, reconstruction status and the selected View's pixel error; click the count or error to inspect, disable or delete individual View placements. Solve again after changes. View and Pin checkboxes control overall participation. Magnification uses compact pin markers without enlarged labels.

During **Adjust Placement**, use the lists to switch Views or the **Active Pin** pivot without changing the placement. Enter or right-click confirms; Esc reverts.

### Pin Align (3D Model Alignment)
1. In the 3D Viewport sidebar, open the **PinSolver > Pin Align** panel.
2. Set the mesh or point-cloud object to move as **Source** and the reference mesh or point-cloud object as **Target**. With two supported objects selected, the selection button assigns the active object as Target.
3. For pin-based initial alignment, add at least three **Alignment Pin** pairs. Source and Target points can be picked in either order.
4. Use **Preview Pins** to validate the rough alignment. Enable **Pin Scale** only when the objects need a uniform scale adjustment.
5. Use **Preview ICP** to refine the Source against the Target. If already roughly aligned, you can run ICP without pins. Set a **Source Mask** when only part of the Source should contribute.
6. Click **Apply** to keep the previewed transform, or **Revert** to restore the Source transform.



## Q&A / Troubleshooting

**Q: Pressing 'A' in the Interactive Pin Editor or Tweak mode doesn't add a pin.**  
**A:** In Layout mode, 'A' requires a pickable mesh surface or visible point-cloud geometry within the pick circle, not empty background space. Point-cloud picking uses viewport depth; points must be drawn in the view. Use **Mesh to Points** for vertex-only meshes when needed.

**Q: The alignment doesn't match up correctly when I click `Solve Alignment`.**  
**A:** There are several potential causes for this issue:
* If your camera has a `Camera Solver` constraint applied or contains complex keyframe animations, parent the camera to an Empty and change the **Solve Target** to **`Parent`**.
* Your camera settings (focal length, sensor size) might be incorrect. Consider using the Lens Calibration feature to estimate the correct values.
* The geometry or scale of the target 3D object might not accurately match the real-world object.
* The 3D Pin positions might be slightly misaligned on the mesh surface.

**Q: The Lens Calibration checkboxes in Layout / Matchmove are locked.**  
**A:** Check the active pin count and Clip requirements under **Important Notes** above.

**Q: In Tweak mode, dragging a pin feels heavy or the camera doesn't follow the mouse properly.**  
**A:** Do you have any `Lens Calibration` options (like Focal Length) checked? If enabled, the solver tries to absorb the discrepancy by changing the zoom or lens distortion rather than just translating the camera. For smooth positional tweaking, it is highly recommended to perform an initial solve to determine your lens values, and then **uncheck all calibration options** before entering Tweak mode.

## License
CV PinSolver is GPL-3.0-or-later. OpenCV is Apache-2.0 licensed.

