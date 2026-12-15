**0. Baseline**
- Create a branch, e.g. `git checkout -b feature/da3-depth`.
- Run `pixi run -e default build`, then `pixi run -e default test --packages-select bitbots_vision`, so you know the existing tests pass before you touch anything.
- Start the sim with `pixi run ros2 launch bitbots_bringup mujoco_simulation.launch.py` and look at the current `debug_image`. The robot stack runs in `ROS_DOMAIN_ID=11`, and `components.debug_active` can be switched on at runtime with `ros2 param set /bitbots_vision components.debug_active true`. The depth image will be viewed exactly the same way.

**1. Python prototype (outside this repo, e.g. in your fork)**
- Download the ONNX model and its `.onnx_data` file.
- Run it with Python `onnxruntime` on a few camera frames from the sim or a rosbag.
- Settle pre-processing (resize, RGB, normalisation, `[1,1,3,H,W]`) and the colouring for display (normalise depth per frame, then apply a colour map).
- If possible, compare against the PyTorch DA3 output once to confirm the normalisation.
- This script becomes the reference you port to C++.

**2. Local model directory (not committed)**
- Create e.g. `~/models/da3_small/` containing `onnx/da3.onnx`, `onnx/model.onnx_data` and `model_config.yaml` (input size, output names, `kind: relative`).
- Keep the data file's original name: the graph refers to it as `model.onnx_data`, even if you rename the `.onnx` file.

**3. Refactor in `bitbots_vision` (no behaviour change)**
- Move the provider fallback and CPU retry from `rfdetr_handler.cpp` into a shared ONNX session helper.
- Move `resolve_model_path` out of `vision_node.cpp`.
- Build and test `bitbots_vision`. The existing RF-DETR tests must still pass. A separate commit for this keeps review easy.

**4. Minimal `depth` node, visual output only**
- Add `config/depth_parameters.yaml` (with `generate_parameter_library`) and `config/depthparams.yaml`. Parameters: model path, image topic, input size, publishing the debug image on/off, frame skipping.
- `DepthHandler`: create the session through the shared helper and fix the free input dimensions in the session options (batch/views = 1, H/W = input size). Fixed shapes are usually much faster on WebGPU.
- `depth_node.cpp`:
  - subscribe to `zed/zed_node/rgb/image_rect_color`,
  - pre-process, run inference,
  - publish `depth/image` (`32FC1`, still relative depth) and `depth/debug_image` (`bgr8`, colourised), both with the input image header.
- In `CMakeLists.txt`, add the `depth` executable and its parameter library, and include them in `install(TARGETS …)`.
- Skip metric depth for now.

**5. Launch wiring**
- Add a `depth` arg (default `false`) to `bitbots_vision/launch/vision.launch`.
- Pass it through bringup `vision.launch`, `highlevel.launch`, `teamplayer.launch`, `TEAMPLAYER_ARGS` in `mujoco_simulation.launch.py`, and `simulator_teamplayer.launch`.

**6. Run it in the simulation**
- Build with `pixi run -e default build --packages-select bitbots_vision bitbots_bringup`.
- Launch `ros2 launch bitbots_bringup mujoco_simulation.launch.py depth:=true`, with the model path set to your local directory.
- In domain 11, view `depth/debug_image` in Foxglove or an image viewer.
- Check the log for which provider is active:
  - it should be WebGPU on the RTX 3050, not the Intel iGPU and not the CPU fallback;
  - check the achieved rate with `ros2 topic hz depth/image`;
  - check that the RF-DETR outputs still look the same.

**7. Tests and cleanup**
- Write gtests for pre-processing, colourisation and the config reader, plus a `DepthHandler` test that is skipped when no model is installed.
- Run `pixi run -e default format`, review the diff, then open a PR.

**After that** come metric depth and scale recovery (§10), object distances, the conda model package and `depth` Pixi feature, and finally the Jetson benchmark.

Steps 1 and 2 don't touch this repository, so you can start there right away. I haven't updated `DEPTH_ANYTHING_3_INTEGRATION.md` yet. §4 there still says the GerdsenAI script exports the model and that normalisation is built into the graph, and both turned out to be wrong.
