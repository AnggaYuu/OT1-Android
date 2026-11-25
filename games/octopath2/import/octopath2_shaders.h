// Octopath Traveler II on-device UE4 Pak v11 Maxwell shader extractor.
#pragma once

#include <functional>
#include <string>

namespace nxi {
class GameImage;
}

namespace octopath2 {

// Extracts precompiled NVN Maxwell shader blocks from Majesty-Switch.pak
// (Engine/GlobalShaderCache-SF_GLSL_SWITCH.bin + material/UI/effect .uexp assets)
// into out_dir/octopath2_shd/ with manifest.tsv for libspirvharness.so --batch.
// Returns the number of unique shader blocks extracted, or -1 on error.
long extract_shaders(const nxi::GameImage& game, const std::string& out_dir,
                     const std::function<void(int, int)>& progress, std::string& error);

}  // namespace octopath2
