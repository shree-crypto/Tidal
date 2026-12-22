# Tidal PC kit (Windows)

Runs Tidal and llama.cpp side by side on the same model (OLMoE-1B-7B) on your PC and writes one
results file.

1. Put `tidal.exe` (from a release, or `cargo build --release`) next to `tidal-laptop.ps1`.
2. Plug in the charger and close other apps.
3. In PowerShell in that folder: `powershell -ExecutionPolicy Bypass -File .\tidal-laptop.ps1 -Step all`
4. Optional, slower: `-Step quality` (perplexity in four modes, scored the same way as llama.cpp).
5. Optional: `-Step glimmer` runs Muse-Glimmer 1.5 30B (Unsloth's 2-bit GGUF, 10.7 GB download) on
   llama.cpp's CPU and iGPU builds. It is a dense model, so Tidal cannot run it yet.
6. The results are in `%USERPROFILE%\tidal-kit\results\SEND-ME-tidal-results.txt`.

What it measures: Tidal in several modes (whole model in RAM, refinements from the SSD, base planes
only, 4 agents with tool-call pauses and memory lending, batching, a shared system prompt with and
without prefix caching), then llama.cpp on the CPU and on the Radeon iGPU (Vulkan) for the same
model.

Needs about 25 GB of free disk (11 GB more for `glimmer`) and internet for the downloads: the
OLMoE checkpoint (14 GB), llama.cpp's Windows CPU and Vulkan builds, two GGUF files from allenai, and
a public-domain text from Project Gutenberg for the quality check. tidal.exe is unsigned, so
Windows may warn before running it.

The NPU is not tested here: no engine runs a custom MoE kernel on the XDNA 2 NPU on Windows yet.
See docs/HARDWARE.md in the repository.

magnitude is not in the comparison: it does not support OLMoE or Qwen3-MoE, the two model families
Tidal runs today.
