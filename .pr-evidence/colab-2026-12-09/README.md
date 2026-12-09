# Evidence: Tutorial 5 setup on a fresh Google Colab runtime (2026-12-09)

Runtime: Colab CPU runtime, Ubuntu 24.04.5, 2 cores, 12 GB RAM, no CUDA toolkit. villa commit in `01a_setup.log`.

| Step | Log | Result |
|---|---|---|
| Tutorial command as written: `uv sync --extra models` | `01_before_sync.log` | EXIT=1 after 43 s. volume-cartographer: CMake `find_package` cannot find `Ceres` |
| Install the packages listed in the proposed note | `02_apt_install.log` | EXIT=0, 223 s, all 22 packages available |
| `uv sync --extra models` again | `03_after_sync.log` | EXIT=0, 11,544 s (3 h 12 min) |
| `import torch, vc_reader, vc` | `04_import.log` | EXIT=0, torch 2.12.1+cu130 |

`progress.txt` lists the steps with timestamps (UTC).
