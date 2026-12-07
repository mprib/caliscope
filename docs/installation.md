# Installation

We recommend installing Caliscope using `uv`, a fast Python package manager that handles virtual environments and dependency resolution.

!!! note
    This documentation tracks the development version on `main`. The latest PyPI release may differ slightly, including which install extras are available. If a command here does not work against your installed version, check that you are on the current release.

## 1. Check for `uv`

First, check if you already have `uv` installed by running the following command in your terminal:

```bash
uv --version
```

If a version number is printed (e.g., `uv 0.8.5`), you can skip to step 3. If you see an error that the command is not found, please proceed to the next step.

## 2. Install `uv` (if needed)

If you don't have `uv` installed, you can install it with a single command.

=== "Windows"

    ```powershell
    powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
    ```

=== "macOS & Linux"

    ```bash
    curl -LsSf https://astral.sh/uv/install.sh | sh
    ```

## 3. Create a virtual environment

Install Caliscope within a virtual environment to avoid conflicts with other packages.
Caliscope supports Python 3.11 through 3.14.

=== "Windows"

    ```bash
    # Navigate to the directory that will hold your project
    cd path\to\your\project

    # Create a virtual environment using Python 3.12
    uv venv --python 3.12

    # Activate the virtual environment
    .\.venv\Scripts\activate
    ```

=== "macOS"

    ```bash
    # Navigate to the directory that will hold your project
    cd path/to/your/project

    # Create a virtual environment using Python 3.12
    uv venv --python 3.12

    # Activate the virtual environment
    source .venv/bin/activate
    ```

=== "Linux"

    ```bash
    # Install prerequisite packages for GUI display (Ubuntu/Debian)
    sudo apt-get update
    sudo apt-get install --fix-missing libgl1-mesa-dev

    # Navigate to the directory that will hold your project
    cd path/to/your/project

    # Create a virtual environment using Python 3.12
    uv venv --python 3.12

    # Activate the virtual environment
    source .venv/bin/activate
    ```

## 4. Install Caliscope

With your virtual environment activated, you can now install Caliscope using `uv`.

For the **desktop app** (GUI with 3D visualization and ONNX pose tracking):

```bash
uv pip install "caliscope[gui]"
```

For **scripting and library use** (no GUI dependencies):

```bash
uv pip install caliscope
```

For **headless pose tracking** (scripting install plus ONNX inference, no GUI):

```bash
uv pip install "caliscope[tracking]"
```

For **headless pose tracking on an NVIDIA GPU**:

```bash
uv pip install "caliscope[tracking-gpu]"
```

Caliscope tries CUDA when ONNX Runtime exposes it and falls back to CPU if CUDA does not initialize.

The quotes keep shells such as zsh, the macOS default, from treating the square brackets as a filename pattern.

The standard install includes the calibration pipeline (intrinsic and extrinsic) and the scripting API (`caliscope.api`).
The `[tracking]` extra adds `onnxruntime` for neural pose tracking.
The `[gui]` extra includes `[tracking]` and adds the PySide6 desktop interface and 3D visualization.
The `[tracking-gpu]` extra adds `onnxruntime-gpu` instead.

!!! warning "Install one ONNX Runtime build per environment"
    `onnxruntime` and `onnxruntime-gpu` both import as `onnxruntime`, so `[tracking-gpu]` cannot share an environment with `[tracking]` or `[gui]` (which installs `[tracking]`).
    Use `[tracking-gpu]` in a separate environment for headless scripting.

See [Custom ONNX Trackers](onnx_trackers.md) for details on pose model setup.

## 5. Launch from the command line

With the package installed and the virtual environment activated, the main GUI can be launched by running:

```bash
caliscope
```

To try pose-based calibration on public sample video, run:

```bash
caliscope demo
```

The demo downloads a short four-camera clip from Pose2Sim and the required models (about 260 MB on first run), calibrates the cameras from a walking person, and opens the result in your web browser.
It needs one of the `[tracking]`, `[tracking-gpu]`, or `[gui]` extras.

## Troubleshooting

If a 3D view in the desktop app stays blank or reports that OpenGL is unavailable, update your graphics driver and restart Caliscope.

Earlier versions read a `force_cpu_rendering` option from `settings.toml`.
That option has been removed, and Caliscope ignores it if it remains in the file.
