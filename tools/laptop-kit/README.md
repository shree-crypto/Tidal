# Tidal PC kit (Windows)

Runs Tidal and llama.cpp side by side on the same model (OLMoE-1B-7B) on your PC and writes one
results file.

1. Download `tidal-pc-kit-windows.zip` from the
   [latest build](https://github.com/shree-crypto/Tidal/releases/tag/latest-build) and unpack it; it
   holds this folder with `tidal.exe`. (Or put a `tidal.exe` you built with
   `cargo build --release --features tidal-cli/vulkan,tidal-cli/gpu` next to `tidal-laptop.ps1`.)
2. Plug in the charger and close other apps.
3. In PowerShell in that folder: `powershell -ExecutionPolicy Bypass -File .\tidal-laptop.ps1 -Step all`
4. Optional, slower: `-Step quality` (perplexity in four modes, scored the same way as llama.cpp).
5. Optional: `-Step glimmer` runs Muse-Glimmer 1.5 30B (Unsloth's 2-bit GGUF, 10.7 GB download) on
   llama.cpp's CPU and iGPU builds. It is a dense model, so Tidal cannot run it yet.
6. Optional: `-Step power` tests the power- and heat-aware SSD budget: it reads the power source
   and SSD temperature on the charger, asks you to unplug, then runs 4 agents on battery with
   `--power-aware on`. Windows reports the power source; SSD temperature is not read on Windows
   yet.
7. Optional: `-Step tasks` runs the selective-escalation tool-call tasks (copy `tool_calls.jsonl`
   and `tool_prompt.txt` from the repository's `tools/tasks` next to the script). It runs all 160
   on the charger with refinement planes on the SSD, then asks you to unplug and runs 40 on
   battery; the battery's energy before and after gives the average power. About 75 minutes.
8. The results are in `%USERPROFILE%\tidal-kit\results\tidal-results.txt`. Please attach
   that file to an issue in the repository.

Single steps can be run on their own with `-Step check|setup|pack|bench|gpu|llama|summary`; `-Work`
changes the work folder (default `%USERPROFILE%\tidal-kit`). `all` runs check, setup, pack, bench,
gpu, llama and summary. Tidal does not use llama.cpp; the `llama` step downloads it only to compare,
and if that fails `all` skips the comparison and keeps Tidal's results. `gpu` repeats three benches
and one perplexity check with Tidal's experts on the integrated GPU (Vulkan or DirectX 12); it is
skipped if tidal.exe was built without GPU support or no GPU driver is found.

Status: the script has not been run end to end on a Windows machine yet. If a step fails, the
error and the log in the results folder are useful to report.

What it measures: Tidal in several modes (whole model in RAM, refinements from the SSD, base planes
only, 4 agents with tool-call pauses and memory lending, batching, a shared system prompt with and
without prefix caching), then llama.cpp on the CPU and on the integrated GPU (Vulkan) for the same
model.

Needs about 25 GB of free disk (11 GB more for `glimmer`) and internet for the downloads: the
OLMoE checkpoint (14 GB), llama.cpp's Windows CPU and Vulkan builds, two GGUF files from allenai, and
a public-domain text from Project Gutenberg for the quality check. tidal.exe is unsigned, so
Windows may warn before running it.

The NPU has its own short test, `tidal-npu.ps1` (AMD Ryzen AI 300 chips, about 3 minutes): it
checks the NPU's answers and speed, then reads prompts with and without it. It uses the pack from
step 3 and downloads and installs nothing. See docs/HARDWARE.md in the repository.

magnitude is not in the comparison: it does not support OLMoE or Qwen3-MoE, the two model families
Tidal runs today.
