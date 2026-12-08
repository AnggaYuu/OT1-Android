// Octopath Traveler on-device UE4 Pak v11 Maxwell shader extractor.
#pragma once

#include <functional>
#include <string>

namespace nxi {
class GameImage;
}

namespace octopath1 {

// Extracts precompiled NVN Maxwell shader blocks from the game's Switch .pak
// (Engine/GlobalShaderCache-SF_GLSL_SWITCH.bin + material/UI/effect .uexp assets)
// into out_dir/octopath1_shd/ with manifest.tsv for libspirvharness.so --batch.
// Returns the number of unique shader blocks extracted, or -1 on error.
long extract_shaders(const nxi::GameImage& game, const std::string& out_dir,
                     const std::function<void(int, int)>& progress, std::string& error);

}  // namespace octopath1
