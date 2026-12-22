# SPDX-License-Identifier: AGPL-3.0-only
# Builds the vendored ggml (vendor/ggml, MIT) with a GPU backend, as llama.cpp's own top-level
# CMakeLists does: ggml as a subdirectory, so its standalone-only steps are skipped.
cmake_minimum_required(VERSION 3.14)
project(tidal_ggml_gpu C CXX)
add_subdirectory(${TIDAL_GGML_DIR} ggml)
