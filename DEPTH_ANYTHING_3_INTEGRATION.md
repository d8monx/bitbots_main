# Integrating Depth Anything 3 into `bitbots_vision`

This document describes how
[Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3) (DA3)
monocular depth estimation is integrated into this workspace. DA3 is exported
to ONNX outside the workspace and runs as a new `depth` node inside the
existing `bitbots_vision` package. It uses ONNX Runtime and shares the
inference setup of the RF-DETR vision. PyTorch is not part of the workspace or
the robot software.

The
[GerdsenAI ROS 2 DA3 wrapper](https://github.com/GerdsenAI/GerdsenAI-Depth-Anything-3-ROS2-Wrapper)
is **not** imported or run. A fork of it is used only as offline export and
reference tooling.

It is a plan, not a finished integration. Steps that touch dependencies,
hardware, or robot configuration still need team confirmation before they are
implemented (see [AGENTS.md](AGENTS.md)).

---

## 0. Step-by-step implementation order

The sections below describe *what* gets built. This section gives the *order*
to build it in. Each step ends with something you can test, so problems show
up early and in small pieces. Start with one model (DA3-Small, one resolution,
fp32) and add the other variants only once the whole chain works.

The key shortcut: the existing model path resolution accepts a **plain
directory path** as well as a conda package name (`resolve_model_path` in
[vision_node.cpp](src/bitbots_vision/src/vision_node.cpp)). So until §11 you
can point the node at a locally exported model directory. No `pixi.toml`
change, conda package, or team approval for dependencies is needed for that
part.

### Phase A: Preparation (no code in this repo)

1. **Settle the blocking open questions** (§15) with the team/tutor: owner and
   name of the fork (Q4), and a first export resolution (Q5). Q1–Q3 can wait
   until Phase F.
2. **Create a branch** `feature/da3-depth-node` from `main` (see
   [AGENTS.md](AGENTS.md#git-conventions)).
3. **Check the baseline:** run `pixi run -e default build --packages-select bitbots_vision`
   and `pixi run -e default test --packages-select bitbots_vision`, so you know
   all tests pass before you change anything.
4. **Get sample data ready:** reuse the MuJoCo renders and rosbag frames from
   [mde_evaluation](mde_evaluation) (`data/sim/`, `data/frames/`). They serve
   as parity-check inputs and later as ground truth for distance errors.

### Phase B: ONNX export in the fork (§4, §5)

5. **Fork and set up** the GerdsenAI wrapper in its own environment with
   PyTorch and DA3. Pin the upstream DA3 commit.
6. **Export DA3-Small:** single view, depth (+ optional confidence) outputs
   only, fixed input size (multiple of the patch size, camera aspect ratio),
   normalisation and channel order baked into the graph, fp32.
7. **Parity check** with Python `onnxruntime` (CPU) against PyTorch on the
   sample frames from step 4. Do not continue until the outputs match.
8. **Write the model directory** (`onnx/da3.onnx`, `model_config.yaml`,
   `LICENSE`, §5) to a local path, e.g. `~/models/da3_small_<res>_fp32/`.
   Keep it outside the repository.
9. Later, repeat 6–8 for `DA3METRIC-LARGE` (checks the metric conversion and
   which resolution the focal length refers to), then for Base/Large and fp16.

### Phase C: Refactors in `bitbots_vision` (no behaviour change, §6.1)

Do these as separate `refactor:` commits before adding any depth code, so a
regression points straight at the refactor.

10. **Move `resolve_model_path`** from `VisionNode` into the processing
    library as a free function that takes a logger. Have `VisionNode` call it.
11. **Extract the ONNX session setup** (`build_session_options`, the
    `BITBOTS_VISION_FORCE_CPU` check, and the CPU-only retry) from
    [rfdetr_handler.cpp](src/bitbots_vision/src/rfdetr_handler.cpp) into
    `onnx_session.hpp/.cpp` in `bitbots_vision_lib`. Have `RfdetrHandler` use
    it.
12. **Verify:** build and test `bitbots_vision`. All existing tests (especially
    `test_rfdetr_handler`) must still pass. Optionally run the `vision` node
    on a rosbag and compare its log and output with the baseline.

### Phase D: Pure depth logic + unit tests (no ROS, no ONNX, §6.1, §6.3, §10)

Write each function together with its gtest (test-first works well here,
because everything can be checked on synthetic data).

13. **`depth_model_config`:** parse the DA3 `model_config.yaml`. Invalid or
    missing fields must fail loudly (see AGENTS.md "Failure Handling"). Test
    with a valid file and with broken ones.
14. **`depth_processing`, step by step:**
    1. pre-processing: `bgra8` → RGB, resize, float tensor (NCHW),
    2. intrinsics scaling from camera resolution to model resolution,
    3. metric conversion (`metric` output kind),
    4. pixel ↔ ray back-projection,
    5. ray–ground-plane intersection plus robust scale estimate (median
       ratio). Return `std::optional` when there are too few ground pixels.
15. **Register the tests** in [CMakeLists.txt](src/bitbots_vision/CMakeLists.txt)
    and run `pixi run -e default test --packages-select bitbots_vision`.

### Phase E: Inference and the `depth` node (§6.1, §6.2, §8)

16. **`DepthHandler`:** create the session with the shared helper from step 11,
    check the input/output names and shapes against `model_config.yaml`, and
    run inference. Add a test that is **skipped** when no DA3 model is found
    (e.g. through an environment variable that holds the local model
    directory).
17. **Check the WebGPU graph split (§4, step 4):** load the model from step 8
    with verbose ONNX Runtime logging and look for nodes that run on CPU. If
    there are many, go back to the export (step 6) and fix them there.
18. **`depth_parameters.yaml`** (generate_parameter_library) and
    **`depthparams.yaml`**: model path, topics, output resolution, rate limit,
    debug outputs.
19. **`depth_node.cpp`, minimal version:** subscribe to image + `camera_info`
    (sensor-data QoS, keep only the latest frame), run inference, and publish
    `depth/image` (relative first, no scaling) with the input header, plus
    `depth/camera_info`. Log the active provider and the inference time.
20. **CMake / package.xml:** `depth` executable, parameter library, install
    targets. Add the `depth` arg to
    [bitbots_vision/launch/vision.launch](src/bitbots_vision/launch/vision.launch)
    (§8.2).
21. **First end-to-end test (offline):** play a rosbag, start the launch file
    with `depth:=true`, and set the model path to the local directory from
    step 8. Check `ros2 topic hz`, stamps/frame IDs, and the depth image in
    RViz/Foxglove. Make sure the RF-DETR outputs are unchanged.
22. **Add the metric parts:** the `metric` branch (with a `DA3METRIC-LARGE`
    export) and scale recovery for `relative` models. This needs the TF camera
    pose plus a source of ground pixels (§10.2), and adds the new `tf2_ros`
    dependency. Then add `depth/confidence`, `depth/debug_image`, and rate
    limiting.
23. **Object distances (§10.3):** subscribe to `balls_in_image` /
    `robots_in_image`, match them to depth frames by exact stamp, sample a
    robust depth per box, back-project, transform via TF, and publish
    `soccer_vision_3d_msgs` on **separate** topics (new dependency
    `soccer_vision_3d_msgs`).
24. **Simulation check:** wire the `depth` arg through the bringup launch
    files (§8.3) and run `mujoco_simulation.launch.py` with `depth:=true`.
    Compare the published ball/robot distances with the simulation's ground
    truth.

### Phase F: Models, dependencies, benchmarks (approval needed, §5, §7, §9, §11)

25. **Propose the Pixi layout to the team** (§7, Q1) and get it confirmed. Only
    then build the `bitbots_model_da3_*` packages with rattler-build, upload
    them to `conda-misc`, add the `depth` feature/environment to
    [pixi.toml](pixi.toml), and regenerate `pixi.lock`. Check that
    `pixi install -e depth` solves on both platforms.
26. **Dev-PC benchmark** of all exported variants (§11.1).
27. **Jetson benchmark**, only with explicit approval (§11.2). Its results
    decide Q2 (WebGPU vs. TensorRT build) and Q5 (resolution, rate limit).
28. **Choose the model** and pin its package (§11.3). Decide with the team
    whether to replace, fuse with, or complement the IPM positions (Q3).

### Phase G: Finishing up (§8.4, §12, §13)

29. **Documentation:** `depth_anything.rst`, README, package description,
    launch arg docs, licences.
30. **Optional:** rosbag topics and monitoring configs (§8.4).
31. **Go through the validation checklist** (§13): full workspace build and
    test, `pixi run -e default format`, review the diff, and open a PR
    against `main`.

---

## 1. Decisions

| # | Decision | Consequence for this plan |
|---|----------|---------------------------|
| D1 | **Target compute:** NVIDIA Jetson GPU on the robot. Developer PCs with an NVIDIA GPU are used for simulation testing and example images. | Both `linux-aarch64` (Jetson) and `linux-64` (dev PC) must be supported. See §9 for the execution provider per platform. |
| D2 | **Use:** distances to obstacles, robots and the ball. **Not** used for localisation (IPM already covers it). | Depth must be **metric** at the detected objects. A metric model or scale recovery is required (§10). Localisation packages stay unchanged. |
| D3 | **Model:** CC BY-NC 4.0 is acceptable (university project), so every DA3 variant may be used. DA3-Small and DA3-Base are considered safe for the compute budget; DA3-Large may fit. The final choice follows benchmarks. | The pipeline must support several variants with no code change (model = data package). A benchmark step is part of the plan (§11). |
| D4 | **No PyTorch** in the workspace. Depth-specific additions go into a **dedicated Pixi feature** rather than `feature.ros`. | Runtime uses ONNX Runtime only. The dedicated feature holds the DA3 model packages (§7). |
| D5 | **Fork** the GerdsenAI wrapper. Do **not** run the wrapper on the robot (or in the workspace at all). The fork is used only as a source for ONNX export and reference code. | No `src/lib` import, no `.gitrepo`, no wrapper patches in this repository. Export runs in the fork's own environment (§4). |
| D6 | **ONNX export**, and **extend `bitbots_vision`** (tutor's recommendation) instead of creating a separate package. DA3 runs as a **separate `depth` node** (own executable) in that package, not inside the existing `VisionNode`. | The depth code, parameters, launch, and tests live in `bitbots_vision` and share its ONNX Runtime setup and model path handling (§6). Because it is a separate node, DA3 latency does not slow down RF-DETR, and depth can be rate-limited or disabled on its own. |

---

## 2. Starting point

### 2.1 This workspace

| Aspect | Current state | Where |
|--------|---------------|-------|
| ROS distro / Python | ROS 2 **Jazzy** via RoboStack, Python 3.12, `numpy <2` | [pixi.toml](pixi.toml) |
| Env / build | Pixi environments `default`, `format`, `robot`; `colcon` via `pixi run build` / `pixi run test` | [pixi.toml](pixi.toml) `[tasks]`, `[environments]` |
| Platforms | `linux-64` and `linux-aarch64` (CI builds on both) | [pixi.toml](pixi.toml), [.github/workflows/ci.yml](.github/workflows/ci.yml) |
| Camera | ZED Mini via imported `zed-ros2-wrapper`, ZED SDK stereo depth disabled | [vision.launch](src/bitbots_misc/bitbots_bringup/launch/vision.launch), [common_stereo.yaml](src/lib/zed-ros2-wrapper/zed_wrapper/config/common_stereo.yaml) |
| Image topics | `zed/zed_node/rgb/image_rect_color` (`bgra8`) and `zed/zed_node/rgb/camera_info`; the MuJoCo sim publishes the same topics | [visionparams.yaml](src/bitbots_vision/config/visionparams.yaml), [simulation.py](src/bitbots_simulation/bitbots_mujoco_sim/bitbots_mujoco_sim/simulation.py) |
| C++ NN inference | `bitbots_vision` runs RF-DETR through ONNX Runtime (`libonnxruntime-webgpu`, self-built, `conda-misc` channel) with a TensorRT → CUDA → WebGPU → CPU fallback chain | [rfdetr_handler.cpp](src/bitbots_vision/src/rfdetr_handler.cpp), [rfdetr_vision.rst](src/bitbots_vision/docs/manual/rfdetr_vision.rst), [CMakeLists.txt](src/bitbots_vision/CMakeLists.txt) |
| Python NN inference | conda-forge `onnxruntime` (CPU only) | [pixi.toml](pixi.toml) `[feature.ros.dependencies]` |
| Model distribution | Model directories shipped as `bitbots_model_*` conda packages from `conda-misc`; the vision node resolves a package name to `$CONDA_PREFIX/share/bitbots_model_<name>` | [pixi.toml](pixi.toml), [vision_parameters.yaml](src/bitbots_vision/config/vision_parameters.yaml) |
| 3D object positions | `soccer_ipm` projects 2D detections onto the ground plane and publishes `soccer_vision_3d_msgs` | [ipm.launch](src/bitbots_misc/bitbots_ipm/launch/ipm.launch), [src/lib/soccer_ipm](src/lib/soccer_ipm) |
| GPU monitoring | `system_monitor` supports Jetson GPUs via sysfs | [gpu.py](src/bitbots_misc/system_monitor/system_monitor/gpu.py) |

**Important finding on ONNX Runtime providers:** the `libonnxruntime-webgpu`
package (both `linux-64` and `linux-aarch64`) ships only the core
`libonnxruntime.so`, without the separate CUDA/TensorRT provider libraries.
The TensorRT/CUDA registration in `RfdetrHandler` therefore falls back, and
the effective GPU path today is **WebGPU (Vulkan)**, on the dev PC and the
Jetson alike. See §9 for what this means for DA3.

### 2.2 DA3 model family (from the upstream model cards)

| Variant | Output | Licence | Notes |
|---------|--------|---------|-------|
| `DA3-SMALL` | relative depth (+ confidence, ray) | Apache 2.0 | cheapest |
| `DA3-BASE` | relative depth (+ confidence, ray) | Apache 2.0 | |
| `DA3-LARGE-1.1` | relative depth (+ confidence, ray) | CC BY-NC 4.0 | prefer `-1.1` over the deprecated original checkpoint |
| `DA3METRIC-LARGE` | **metric** depth (needs focal length) | Apache 2.0 | same backbone size as Large |
| `DA3MONO-LARGE` | relative monocular depth | Apache 2.0 | same backbone size as Large |
| `DA3-GIANT-1.1`, `DA3NESTED-GIANT-LARGE-1.1` | relative / metric | CC BY-NC 4.0 | far too large for the robot |

Upstream states that `DA3METRIC-LARGE` output converts to metres via
`focal * net_output / 300`, with `focal` in pixels. Verify how this interacts
with input resizing during export (§4).

---

## 3. Architecture overview

```text
  fork of GerdsenAI wrapper (outside this repo, own env with PyTorch)
      │  export + parity check per variant / resolution / precision
      ▼
  <model_dir>/onnx/da3.onnx + model_config.yaml
      │  rattler-build
      ▼
  conda-misc: bitbots_model_da3_<variant>   ──►  Pixi feature `depth` (this repo)
                                                   │
  zed/zed_node/rgb/image_rect_color ─┐             ▼
  zed/zed_node/rgb/camera_info  ─────┴──►  bitbots_vision `depth` node (C++, ONNX Runtime)
                                           (separate from the RF-DETR `vision` node)
                                                   │
                       depth image / camera_info / confidence (metric, §10)
                                                   │
                         ┌─────────────────────────┴──────────────┐
                         ▼                                        ▼
         object distances (balls/robots, §10.3)        obstacles (later, §10.4)
```

---

## 4. ONNX export (fork, outside the workspace)

1. Fork the GerdsenAI wrapper into the team's GitHub organisation and pin the
   upstream DA3 commit it builds on. Its `scripts/build_tensorrt_engine.py`
   already contains an ONNX export step that serves as the starting point.
   [ika-rwth-aachen/ros2-depth-anything-v3-trt](https://github.com/ika-rwth-aachen/ros2-depth-anything-v3-trt)
   is a second reference for a DA3 ONNX/TensorRT export and its pre-processing.
2. Keep PyTorch, DA3, and the export dependencies in the fork's own
   environment (e.g. its own `pixi.toml` or `requirements.txt`). Nothing from
   it is added to this repository's [pixi.toml](pixi.toml).
3. Adapt the export script so that it:
   - wraps the DA3 network for a **single view** and exports only the outputs
     we need (depth, and confidence if useful). Drop the ray/camera heads.
   - uses a **fixed input resolution** that is a multiple of the ViT patch size
     and matches the camera aspect ratio, so the node can resize without
     letterboxing and the camera intrinsics stay easy to scale. Several
     resolutions may be exported for benchmarking (§11).
   - bakes the input normalisation (and channel order) into the graph, so the
     node only has to resize and convert to float. This prevents mismatches
     between export and runtime pre-processing.
   - targets an opset supported by the ONNX Runtime version in
     [pixi.toml](pixi.toml), simplifies the graph, and produces fp32 and fp16
     variants (consistent with the RF-DETR fp16 exports).
   - runs a **parity check** of ONNX Runtime vs. PyTorch on sample frames
     (rosbag and MuJoCo images), including the metric conversion for
     `DA3METRIC-LARGE`.
   - writes the model directory described in §5.
4. Check ONNX Runtime's session logs with the WebGPU provider for nodes that
   fall back to CPU. Unsupported operators silently split the graph and
   destroy performance. Fix them in the export wrapper where possible.

---

## 5. Model packages (offline availability)

Robots have no internet access at competitions, so models ship as conda
packages on the self-hosted `conda-misc` channel, following the existing
`bitbots_model_*` packages.

Proposed model directory layout, mirroring the RF-DETR layout in
[rfdetr_vision.rst](src/bitbots_vision/docs/manual/rfdetr_vision.rst):

```text
<model_dir>/
  onnx/da3.onnx
  model_config.yaml
  LICENSE
```

`model_config.yaml` describes what the node needs to interpret the model
without code changes, e.g.:

- variant name and upstream checkpoint / commit,
- input width/height and expected channel order,
- output names and output kind (`relative` or `metric`),
- for metric models: the conversion constant and the reference resolution the
  focal length refers to,
- licence identifier.

Package names should encode variant, resolution, and precision (e.g.
`bitbots_model_da3_small_<res>_fp16`). Never commit ONNX files or TensorRT
engines to this repository.

---

## 6. Extending `bitbots_vision` with a `depth` node

### 6.1 Layout and build

DA3 is added to [src/bitbots_vision](src/bitbots_vision) as a second
executable, `depth`, next to the existing `vision` executable. Both nodes
follow the same structure and share code where it makes sense.

- **C++**, because the only GPU-capable ONNX Runtime in the workspace is the
  C++ `libonnxruntime-webgpu`. The Python `onnxruntime` is CPU only.
- **Shared ONNX Runtime setup.** The execution-provider fallback and the
  CPU-only retry currently live in
  [rfdetr_handler.cpp](src/bitbots_vision/src/rfdetr_handler.cpp). Extract
  them into a small helper (e.g. `onnx_session.hpp`/`.cpp`) in
  `bitbots_vision_lib`, used by both `RfdetrHandler` and the new
  `DepthHandler`. This is a behaviour-preserving refactor and is covered by
  the existing `test_rfdetr_handler`.
- **Shared model path resolution.** `resolve_model_path` is currently a
  private method of `VisionNode` in
  [vision_node.cpp](src/bitbots_vision/src/vision_node.cpp). Move it into
  the processing library so both nodes resolve conda model package names the
  same way.
- **New sources** (names are suggestions):
  - `depth_processing.hpp/.cpp`: pre-processing, intrinsics scaling, metric
    conversion, scale recovery, back-projection. Goes into
    `bitbots_vision_processing` (no ONNX Runtime), so it can be unit tested.
  - `depth_model_config.hpp/.cpp`: parser for the DA3 `model_config.yaml`
    (§5). It stays separate from the existing
    [model_config.hpp](src/bitbots_vision/include/bitbots_vision/model_config.hpp),
    which requires RF-DETR detection classes.
  - `depth_handler.hpp/.cpp`: ONNX session, input/output introspection, and
    inference. Goes into `bitbots_vision_lib`.
  - `depth_node.cpp`: the ROS node and the `depth` executable.
- **Parameters:** a second `generate_parameter_library` target, e.g.
  `depth_parameters` from `config/depth_parameters.yaml`, so that the
  parameter sets of the two nodes stay independent.
- **[CMakeLists.txt](src/bitbots_vision/CMakeLists.txt):** add the new
  sources to the existing libraries, add the `depth` executable and its
  parameter library, and add both to the `install(TARGETS ...)` list.
- **[package.xml](src/bitbots_vision/package.xml):** new dependencies
  `tf2_ros` (scale recovery, §10.2) and `soccer_vision_3d_msgs` (object
  distances, §10.3). Both are already in the workspace. Update the package
  description to mention depth estimation.

### 6.2 Node behaviour

- Subscribes to the camera image and `camera_info` (topic names as
  parameters, defaults matching the ZED / MuJoCo topics). The subscription
  uses a sensor-data QoS and keeps only the latest frame.
- Optional rate limiting / frame skipping, so DA3 does not starve RF-DETR on
  the shared GPU (§9).
- Pre-processing: `bgra8` → RGB, resize to the model input resolution, and
  convert to a float tensor (normalisation is in the graph, §4).
- Inference through ONNX Runtime with the shared provider chain (§6.1, §9).
- Post-processing:
  - metric models: convert to metres using the focal length from
    `camera_info`, scaled to the model input resolution (§10.1).
  - relative models: per-frame scale recovery (§10.2).
- Publishes, with the input image header (same stamp and `frame_id`):
  - `depth/image` (`32FC1`, metres),
  - `depth/camera_info` (intrinsics scaled to the depth image resolution),
  - optional `depth/confidence` (`32FC1`),
  - optional `depth/debug_image` (colourised, only for debugging because of
    bandwidth).
- A parameter controls whether depth is published at model resolution
  (cheaper; consumers use the scaled `camera_info`) or resized to the camera
  resolution.
- Logs inference time and the active execution provider at start-up, as the
  `vision` node does.

### 6.3 Tests

New gtest files in [src/bitbots_vision/test](src/bitbots_vision/test),
registered in [CMakeLists.txt](src/bitbots_vision/CMakeLists.txt) like the
existing ones:

- unit tests for the depth processing code: intrinsics scaling, metric
  conversion, scale-recovery estimator (synthetic data), pixel ↔ ray
  back-projection, and DA3 model config parsing.
- a `DepthHandler` test that is skipped when no DA3 model package is
  installed, so `pixi run -e default test` still works in CI without the
  `depth` feature.
- the existing `RfdetrHandler` tests must still pass after the shared ONNX
  Runtime helper is extracted.

---

## 7. Dependencies (Pixi)

> Per [AGENTS.md](AGENTS.md#dependencies), confirm the exact feature and
> environment layout with the team **before** editing
> [pixi.toml](pixi.toml) or regenerating `pixi.lock`.

The depth node needs no new runtime libraries. ONNX Runtime, OpenCV,
`cv_bridge`, TF, and the soccer message packages are already in
`feature.ros`, so `bitbots_vision` keeps building in the `default`
environment and in CI.

Per D4, the DA3 model packages go into a dedicated feature so that `default`
and CI do not download large models:

```toml
[feature.depth.dependencies]
# DA3 model packages from conda-misc (variant(s) chosen after benchmarking, §11)
bitbots_model_da3_<variant> = "..."

[environments]
default = ["ros", "format"]
format = ["format"]
robot = ["ros", "format", "robot"]               # add "depth" once a model is chosen
depth = ["ros", "format", "depth"]               # dev PC / simulation testing
```

To be confirmed:

- Whether the robot gets the `depth` feature directly in `robot` or a separate
  `robot_depth` environment during the evaluation phase. Check how
  `scripts/deploy_robots.py` selects the environment.
- Whether benchmark models (several variants/resolutions) live in the feature
  or are installed only on demand.

No PyTorch, no PyPI packages, and no CUDA `system-requirements` are added.

---

## 8. Launch and configuration

### 8.1 Parameter files

Canonical defaults go in the new `generate_parameter_library` definition
`src/bitbots_vision/config/depth_parameters.yaml`. The deployed values go in
`src/bitbots_vision/config/depthparams.yaml`. This mirrors the existing split
between
[vision_parameters.yaml](src/bitbots_vision/config/vision_parameters.yaml)
and [visionparams.yaml](src/bitbots_vision/config/visionparams.yaml).
Document parameters by purpose, not by concrete values.

### 8.2 Launch file

Extend the existing
[bitbots_vision/launch/vision.launch](src/bitbots_vision/launch/vision.launch)
with a `depth` arg (default `false` until performance is validated) that
starts the second node:

```xml
<arg name="depth" default="false"
     description="true: starts the Depth Anything 3 depth node" />

<node if="$(var depth)" pkg="bitbots_vision" exec="depth" name="bitbots_depth" output="screen">
    <param from="$(find-pkg-share bitbots_vision)/config/depthparams.yaml" />
    <param name="use_sim_time" value="$(var sim)" />
</node>
```

The existing `vision` node stays as it is.

### 8.3 Wiring into the bringup

1. Add a `depth` arg (default `false`) to
   [bitbots_bringup/launch/vision.launch](src/bitbots_misc/bitbots_bringup/launch/vision.launch)
   and pass it to the included `bitbots_vision/launch/vision.launch`.
2. Propagate the arg through
   [vision_standalone.launch](src/bitbots_misc/bitbots_bringup/launch/vision_standalone.launch),
   [highlevel.launch](src/bitbots_misc/bitbots_bringup/launch/highlevel.launch),
   [teamplayer.launch](src/bitbots_misc/bitbots_bringup/launch/teamplayer.launch),
   and `TEAMPLAYER_ARGS` in
   [mujoco_simulation.launch.py](src/bitbots_misc/bitbots_bringup/launch/mujoco_simulation.launch.py).
3. No `package.xml` change is needed in `bitbots_bringup`, because
   [bitbots_bringup/package.xml](src/bitbots_misc/bitbots_bringup/package.xml)
   already declares `exec_depend` on `bitbots_vision`. Only the model package
   depends on the environment.
4. Simulation: the node runs in each robot's domain on the bridged camera
   topics, so the domain-bridge config needs no change unless depth should be
   visible in the main domain.

### 8.4 Monitoring / recording (optional)

- Add `depth/image` (and optionally `depth/confidence`) to `TOPICS_TO_RECORD`
  in
  [rosbag_record.launch.py](src/bitbots_misc/bitbots_bringup/launch/rosbag_record.launch.py)
  if needed. Mind the bag size (float images).
- Add the debug image to
  [monitoring.rviz](src/bitbots_misc/bitbots_bringup/config/monitoring.rviz) /
  [monitoring_foxglove.json](src/bitbots_misc/bitbots_bringup/config/monitoring_foxglove.json).

---

## 9. Execution provider per platform

| Platform | Today (`libonnxruntime-webgpu`) | Possible improvement |
|----------|---------------------------------|----------------------|
| Dev PC, NVIDIA GPU (`linux-64`) | WebGPU over Vulkan; CPU fallback | Sufficient for simulation and example images. Dev-PC timings are **not** representative of the Jetson. |
| Jetson (`linux-aarch64`) | WebGPU over Vulkan (Jetson Vulkan driver); CPU fallback | ONNX Runtime with the TensorRT (or CUDA) provider built against the Jetson's JetPack/TensorRT, shipped e.g. as an additional `conda-misc` package or via the robot setup. `bitbots_vision` would benefit too. Needs a separate team decision. |

Notes:

- RF-DETR and DA3 share one Jetson GPU. Measure both together (§11) and use
  the node's rate limiting if needed.
- If the TensorRT provider is adopted, enable its engine cache in a
  robot-local directory. Engines are device- and TensorRT-version-specific:
  build them on the robot and never commit them.
- Check WebGPU fp16 support on the Jetson before relying on fp16 exports.
  `RfdetrHandler` already handles session creation failures with a CPU
  retry.

---

## 10. Metric depth and downstream use (D2)

### 10.1 Metric model

`DA3METRIC-LARGE` (Apache 2.0) predicts metric depth given the focal length.
The node takes `fx`/`fy` from `camera_info`, scales them to the model input
resolution, and applies the conversion defined in `model_config.yaml`. The
parity check in §4 must confirm which resolution the focal length refers to.
Its cost is roughly that of DA3-Large, so it is only an option if Large fits
the Jetson budget (D3).

### 10.2 Scale recovery for relative models (Small / Base / Large)

The main-series models predict depth up to an unknown scale. The camera pose
relative to the ground plane is known from TF (this is what IPM uses), so:

1. Select pixels that are known to lie on the ground plane. Line-mask pixels
   from `bitbots_vision` (`line_mask_in_image`) are a good choice; field
   pixels outside detection boxes are an alternative.
2. Compute their expected metric depth by ray-plane intersection, using
   `camera_info` and the TF camera pose at the image stamp.
3. Estimate a robust per-frame scale (e.g. median ratio) and optionally
   smooth it over time. Reject the frame if too few ground pixels are
   available or the camera looks too far upward.
4. Verify experimentally that a pure scale is sufficient (no shift term)
   for each variant.

Both 10.1 and 10.2 should be implemented behind the `relative`/`metric`
output kind from `model_config.yaml`, so the variant can be switched by
changing the model package only.

### 10.3 Object distances (first downstream consumer)

- Computed in the `depth` node, which subscribes to `balls_in_image` /
  `robots_in_image` from the `vision` node in the same package. Match them to
  `depth/image` by exact stamp (all share the input image header). Because
  the depth node may skip frames, detections without a matching depth frame
  are dropped, not paired with an older depth image.
- Sample a robust depth inside each detection (e.g. median of the central
  region or the lower part of the box). Back-project with `camera_info` and
  transform into the target frame via TF.
- Publish `soccer_vision_3d_msgs`, as `soccer_ipm` does, so that the world
  model and behaviour can consume depth-based positions without new message
  types.
- To be decided: replace IPM-based positions, fuse both, or use depth only
  where IPM's ground-plane assumption fails (occluded feet, airborne ball,
  objects far from the plane). Start by publishing on separate topics and
  comparing.

### 10.4 Obstacles (later)

Convert depth + `camera_info` into a point cloud or a ground-projected
occupancy for `bitbots_navigation` path planning. `depth_image_proc` would be
a new dependency, so it needs confirmation per [AGENTS.md](AGENTS.md#dependencies).
This is out of scope for the first step.

Localisation (`bitbots_localization`) is not changed (D2).

---

## 11. Benchmark and model selection (D3)

Run for each candidate (`DA3-SMALL`, `DA3-BASE`, `DA3-LARGE-1.1`,
`DA3METRIC-LARGE`), each export resolution, and fp32/fp16:

1. **Dev PC:** functional check in MuJoCo and on rosbags. Use the
   simulation's ground-truth ball/robot positions to measure distance error
   (note the sim-to-real gap).
2. **Jetson** (only with explicit approval; no motion needed): run
   `vision_standalone.launch depth:=true` and record
   - DA3 latency and achieved rate,
   - RF-DETR rate with and without DA3,
   - GPU/CPU load and memory through `system_monitor`,
   - distance error against measured real distances on recorded scenes.
3. Choose the variant with the best accuracy that keeps the RF-DETR rate
   acceptable. Then pin its model package in the `depth` feature and record
   the results (without hard-coded numbers in code comments) in the docs.

---

## 12. Documentation

- A new manual page next to
  [rfdetr_vision.rst](src/bitbots_vision/docs/manual/rfdetr_vision.rst)
  (e.g. `depth_anything.rst`, linked from
  [index.rst](src/bitbots_vision/docs/index.rst)) describing the `depth`
  node, the topics, the DA3 model directory layout, metric vs. relative
  handling, the `depth` Pixi environment, and the export workflow (with a
  link to the fork).
- Update [src/bitbots_vision/README.md](src/bitbots_vision/README.md) and the
  `package.xml` description to mention the depth node.
- State each model's licence. CC BY-NC 4.0 variants are acceptable for this
  project but must not be redistributed for commercial use.
- Document the new `depth` launch arg in the bringup docs.

---

## 13. Validation checklist

1. Fork: ONNX export plus parity check pass for the candidate variants.
2. `pixi install -e depth` solves on `linux-64` and `linux-aarch64`.
3. `pixi run -e default build --packages-select bitbots_vision` and
   `pixi run -e default test --packages-select bitbots_vision` pass without
   a DA3 model installed, including the existing RF-DETR tests.
4. `pixi run -e depth test --packages-select bitbots_vision` passes with the
   DA3 model installed.
5. Offline: play a rosbag with the ZED image and `camera_info` topics, run
   `bitbots_vision/launch/vision.launch depth:=true`, then check that the
   RF-DETR outputs are unchanged, `ros2 topic hz`, stamps and frames on
   `depth/image`, and the active execution provider in the log.
6. Simulation: `ros2 launch bitbots_bringup mujoco_simulation.launch.py`
   with `depth:=true`. Verify `use_sim_time` and compare object distances
   with ground truth.
7. Jetson: benchmark as in §11 (explicit approval required).
8. `pixi run -e default build` and `pixi run -e default test` still pass for
   the whole workspace.
9. `pixi run -e default format`, then review the diff.

---

## 14. Summary of concrete changes

| File / location | Change |
|-----------------|--------|
| Fork of GerdsenAI wrapper (separate repo) | ONNX export + parity tooling; PyTorch lives only there |
| `conda-misc` channel | `bitbots_model_da3_*` packages (ONNX + `model_config.yaml` + licence) |
| [src/bitbots_vision](src/bitbots_vision) | New `depth` executable, `DepthHandler`, depth processing and model config, `depth_parameters` library, `depthparams.yaml`, tests, docs. ONNX session setup and model path resolution extracted into shared helpers used by both nodes. |
| [bitbots_vision/launch/vision.launch](src/bitbots_vision/launch/vision.launch) | `depth` arg that starts the `depth` node |
| [bitbots_vision/package.xml](src/bitbots_vision/package.xml) | `tf2_ros`, `soccer_vision_3d_msgs` dependencies; description update |
| [pixi.toml](pixi.toml) / `pixi.lock` | New `depth` feature (model packages) + `depth` environment; later added to the robot environment (after team approval) |
| [bitbots_bringup launch files](src/bitbots_misc/bitbots_bringup/launch) | `depth` arg propagated through vision/standalone/highlevel/teamplayer/MuJoCo launches |
| [rosbag_record.launch.py](src/bitbots_misc/bitbots_bringup/launch/rosbag_record.launch.py), monitoring configs | Optional topics / visualisation |
| Robot setup (only if adopted) | ONNX Runtime build with TensorRT provider for Jetson (§9) |

---

## 15. Remaining open questions

1. Pixi layout for the robot during evaluation: add `depth` to `robot` or
   create `robot_depth`? (§7)
2. Jetson: stay with WebGPU, or build ONNX Runtime with the TensorRT provider?
   (§9)
3. Object distances: replace, fuse with, or complement the `soccer_ipm`
   positions? (§10.3)
4. Name and owner of the fork, and who builds and uploads the `conda-misc`
   model packages. (§4, §5)
5. Export resolution(s) and whether DA3 runs on every frame or rate-limited.
   (§4, §6.2, §11)
