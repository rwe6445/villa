# Evidence: the revised package list (f343ba0, no Qt6) on a clean Ubuntu 24.04 container (2026-12-13)

Hugging Face Jobs, image `ubuntu:24.04`, cpu-upgrade (8 vCPU). Job 6b1d810d83f78225c4a19cb3. villa main f182f60bde294c50583515b7a1e97e44386af848, tutorial text from PR branch commit f343ba0.

| Step | Result |
|---|---|
| Universe enabled by default in the image | yes (`Components: main universe restricted multiverse`) |
| `apt-get update` + the f343ba0 `apt-get install` line, unchanged | rc=0, 117 s |
| Qt6 packages installed (`dpkg -l \| grep -c -i qt6`) | 0 before the sync, 0 after |
| `curl` + uv installer (not part of the note; the tutorial links uv's installer) | uv 0.13.15 |
| `CMAKE_BUILD_PARALLEL_LEVEL=4 uv sync --extra models` | rc=0, finished at t+4028 s (about 64 min for the sync) |
| `import torch, vc_reader, vc` | ok, torch 2.12.1+cu130 |

So the full sync, including `volume-cartographer`, builds without Qt6 on this image.

Log excerpt (end of the job):

```
=== STEP apt_botlist rc=0 t+117s
QT6_PKGS=0
uv 0.13.15 (x86_64-unknown-linux-gnu)
=== STEP uv_install rc=0 t+122s
f343ba0 docs: fix Tutorial 5's Ubuntu build prerequisites
f182f60bde294c50583515b7a1e97e44386af848
=== STEP clone rc=0 t+180s
 + vc-object-store==0.1.0 (from file:///w/villa/vc_object_store)
 + vc-reader==0.1.0 (from file:///w/villa/vc_reader)
 + vesuvius==0.2.4 (from file:///w/villa/vesuvius)
 + volume-cartographer==3.0.3 (from file:///w/villa/volume-cartographer)
=== STEP FULL_SYNC rc=0 t+4028s
torch 2.12.1+cu130 vc_reader ok, vc ok
=== STEP import rc=0 t+4040s
QT6_PKGS_AFTER=0
ALL_DONE
```
