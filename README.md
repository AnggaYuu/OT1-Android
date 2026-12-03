# Solistia-Android

A native ARM64 Android port runtime for **Octopath Traveler II** (Nintendo Switch, v1.0.0 / Unreal Engine 4.27.2). Runs the game's original AArch64 executables directly on Android via Native Code Execution (NCE) and translates Horizon OS and NVN calls into Android Vulkan, AAudio, and MediaCodec.

`Target: Octopath Traveler II 1.0.0 (0100A3501946E000)` | `Arch: arm64-v8a` | `OS: Android 10+ (API 29+)` | `API: Vulkan 1.1+` | `License: MIT`

> [!NOTE]
> **Runtime engine only.** Zero copyrighted game files, executables, assets, shaders, firmware, or cryptographic keys are distributed in this repository or in any release APK. You must supply your own legally obtained **Octopath Traveler II 1.0.0** image (`.nsp` or `.xci`) and console `prod.keys`.
>
> *Octopath Traveler II is the property of Square Enix and Acquire. Solistia-Android is an unofficial fan project with no affiliation with Square Enix, Acquire, or Nintendo.*

---

## Key Features

### HD-2D Visual Fidelity
- **UE4 4.27.2 NVN-over-Vulkan Accuracy**: Proper Reverse-Z `D32_SFLOAT_S8_UINT` depth precision (`EQUAL` masked sprite pass), stencil-aspect lighting channels, unrolled 32-slice 3D color-grading LUTs, SkyLight diffuse spherical-harmonics readbacks, 6-face cubemap point-light shadows, and safe streamed BC/ASTC texture tracking.
- **In-Place 5-Tap AMD FidelityFX CAS**: Replaces UE4's soft 5-tap Catmull-Rom 3D upscale before Slate UI renders, restoring crisp sprite outlines and world detail with zero HUD text halos and negligible GPU cost (`Off / Low / Medium / High`).
- **Optional Zero-Copy FXAA Bypass & Sharp LOD Bias**: Aliases FXAA output directly to Tonemap's crisp target (eliminating pixel-art smear while saving frame time) and defaults `NX_LOD_BIAS=0` with launcher controls.

### Cross-GPU Mobile Performance
- **Hardware-Aware Rendering**: Tuned for **ARM Mali** (Valhall / G57+), **Qualcomm Adreno** (including low-end 5xx/6xx/702), **Samsung Xclipse**, and **PowerVR** GPUs.
- **Bandwidth & CPU Optimizations**: Native `B10G11R11_UFLOAT` HDR targets, `BC1/BC1a/BC3 -> ASTC 4x4` native transcoding on Mali/Xclipse/PowerVR, dual-big-core async command replay (`NX_REPLAY_THREAD=1`), persistent descriptor/texel-view caching, and safe per-effect UE4 post-processing overrides.
- **In-Place Image Streaming**: Reads and decrypts game data directly from `.nsp` or `.xci` on demand without unpacking the 5+ GB archive, paired with one-time on-device UE4 `.pak` shader translation (`libspirvharness.so`).

### Solistia Launcher
- **Octopath-Inspired Interface**: Sharp charcoal-and-ivory layout with instant dark startup, an interactive magnetic compass sea chart backdrop (or your own gallery wallpaper with live dim preview), and a compass/curtain launch transition.
- **Controller-First Navigation**: Full D-pad and analog-stick navigation across left rail, sub-tabs, settings rows, and dialogs.
- **Built-In Tools**: 1-tap performance presets, per-effect UE4 `Auto / On / Off` overrides with live GPU-aware defaults, custom Vulkan driver picker (`libadrenotools`), touch layout editor, save import/export, and debug log export.

---

## Quick Start

### Minimum & Recommended Specs

| Component | Minimum | Recommended |
| --- | --- | --- |
| CPU / ABI | 64-bit ARM (`arm64-v8a`) | Octa-core big.LITTLE (Helio G99 / Snapdragon 7xx+ or better) |
| GPU / API | Vulkan 1.1+ | Mali-G57+, Adreno 618+, Xclipse, or newer |
| Android | Android 10 (API 29) | Android 12+ |
| RAM | 6 GB | 8 GB+ |
| Storage | ~6 GB free (game dump + shader cache) | 8 GB+ free |

### Installation & First Launch

1. Transfer your **Octopath Traveler II 1.0.0** base `.nsp` or `.xci` and `prod.keys` to your device.
2. Install the **Solistia-Android** APK and grant **All Files Access** so the app can manage `Internal storage/Octopath Traveler II/` (saves, `config.txt`, translated shaders, and logs).
3. In the launcher, open **Files -> Data**, pick your game file and `prod.keys`, then tap **Prepare** to pre-translate the game's UE4 Switch shaders once on device.
4. Return to **Play** and launch the game.

---

## Performance & GPU Tuning Guide

Solistia-Android auto-detects your GPU and configures sensible defaults out of the box. You can fine-tune everything from **Display** and **Performance**:

| Device Class | Recommended Preset | Notes |
| --- | --- | --- |
| Mali-G57 / Mid-Range Mali & Low-End Adreno | **720p** + **30 FPS Cap** + **CAS Medium/High** + **FXAA Off** | Keep per-effect UE4 overrides on **Auto** (skips heavy Bokeh DoF, 22-tap SSR, Slate BackgroundBlur, and cloud shadow projection while preserving full HD-2D lighting). |
| High-End Adreno (7xx / 8xx) & Flagship Xclipse | **720p / 1080p** + **CAS Low/Medium** | Try **High** graphics or switch individual UE4 effects from **Auto** to **On**; Adreno users can also load custom Turnip drivers under **Performance**. |
| Tight RAM Devices (6 GB) | **720p** + **Graphics: Low** | Uses power-of-2 capped 3D mip-skipping on streamed BC textures (keeping 2D pixel-art sprites and UI at full resolution) to keep VRAM and RAM lean. |

---

## Architecture & Building from Source

<details>
<summary>Expand project layout & build instructions</summary>

### Codebase Map
- `runtime/src/nce/` - Native ARM64 loader (`main` and `sdk`), `svc` / thread-pointer / counter patching.
- `runtime/src/nvn/` - NVN-over-Vulkan renderer (`PipeMru`, persistent `DescBank`, `EDS1-3`, `BufferCache`, async replay, Mali/Adreno/Xclipse/PowerVR SPIR-V & format pipeline, 5-tap CAS shader).
- `games/octopath2/import/` - UE4 Pak v11 reader, LZ4 decompressor, and on-device `libspirvharness.so` shader pre-translator.
- `games/octopath2/java/` - Solistia Android launcher, interactive magnetic compass sea chart, touch controls editor, and save/log utilities.

### Build Prerequisites
- **Android NDK 28** (`28.2.13676358`), **Android Build Tools 35**, **Android Platform 35**
- **Java 17**, **CMake**, **Ninja**, and **Vulkan Headers** (`VULKAN_SDK`)
- Prebuilt `arm64-v8a` **`libspirvharness.so`** placed at `private/build/spirv_harness_android/libspirvharness.so`

### Build Command
```bash
export ANDROID_HOME=/path/to/android-sdk
export VULKAN_SDK=/path/to/vulkan-headers
bash android/build_apk.sh --game octopath2 --nce --release
```
The compiled APK is output to `private/octopath2/apk_nce/octopath2.apk`.

</details>

---

## Credits & License

### Development Transparency
AI-assisted tooling was used to help draft and refactor portions of the codebase; all hardware testing, GPU/CPU profiling, reverse-engineering verification, log analysis, and direction are performed by a human on real Android devices.

### Contributors & Upstream
- **[Chakeyy](https://github.com/Chakeyy)** (MIT) - Optimization stack, UE4/NVN rendering fixes, 5-tap CAS upscaling, launcher overhaul, and Solistia-Android maintenance (`games/octopath2/`).
- **[xg-hinata](https://github.com/xg-hinata)** (MIT) - Initial Octopath Traveler II engine bring-up and early fixes.
- **[Brandon04Gonzalez](https://github.com/Brandon04Gonzalez)** (`p5r-android`, `nier-android`, `p4au-android`, MIT) - ARM64 NCE loader architecture, on-device NSP/XCI reader, shader import pipeline, and original Android launcher foundation.
- **BelmanteGu** (`SwitchGamesRecomp` / `SuperMarioWonderRecomp`, MIT) - Base Switch Horizon HLE runtime and NVN-over-Vulkan implementation.
- **Ryujinx / Ryubing Contributors** & **.NET Foundation (NativeAOT)** (MIT) - Maxwell-to-SPIR-V shader translator (`libspirvharness.so`; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)).
- **libadrenotools** - Optional custom Vulkan driver loading (`third_party/libadrenotools/LICENSE`).

Licensed under the **MIT License**. See [LICENSE](LICENSE) for details.
