# RKNN C API Headers & Bundled Runtime

- Upstream repo: `https://github.com/airockchip/rknn-toolkit2` (and `rknn_model_zoo`)
- Upstream tag: `v2.5.0`
- Header file: `include/rknn_api.h`
  - SHA-256: `2d4160cd868efd7b83a72587e411c16d6972da5876e067bd73665cea778ce666`
- Bundled aarch64 runtime: `lib/aarch64/librknnrt.so` (`2.5.0`, `74ea630ce8@2026-09-30T09:41:17`)
  - SHA-256: `4b6cc575bedf8952b13db4b1190fa3b3d2ac213f00be774ff6ccd19d651970c0`
- Verified against board kernel driver: `rknpu 0.9.7` (system `/usr/lib/librknnrt.so` `2.0.0b0` remains untouched).

CMake prefers `lib/<arch>/librknnrt.so` when `EDGEFLOW_USE_BUNDLED_RKNN=ON` (default) and embeds its directory in the build `RUNPATH`; pass `-DEDGEFLOW_USE_BUNDLED_RKNN=OFF` (or remove the bundled `.so`) to fall back to system `/lib` or `/usr/lib`.
Note: `*.so` is ignored by `.gitignore`, so keep `lib/aarch64/librknnrt.so` provisioned locally on target boards without overwriting `/usr/lib/librknnrt.so`.
