# Octopath Traveler (1) port scaffolding (credit: Angga Yuu)

Status: **UNTESTED**. Derived from `games/octopath2`; built with `bash android/build_apk.sh --game octopath1 --nce --release`
or the `Build Octopath Traveler 1 APK` GitHub Actions workflow.

Assumptions to verify against your own dump:
- Title ID `010043900C198000` (game.cpp, import JNI). Fix both if your dump differs.
- The importer only reads UE4 Pak **v11**. Otherwise shader pre-translation is skipped and the runtime translates
  shaders on demand (stutter on first run).
- Build-ID check is disabled; no TC1 main.npdm values are known (system_resource_size = 0).
- TC2-only rendering tweaks (shader-hash skips, CAS, shadow upscale) are gated on id "octopath2" and are off.
- Package `io.github.octopath1recomp`, so it installs alongside the TC2 app.
