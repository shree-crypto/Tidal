# DeepSeek 3FS USRBIO header

`hf3fs_usrbio.h` and `LICENSE` from github.com/deepseek-ai/3FS (`src/lib/api/hf3fs_usrbio.h`,
main branch, fetched 2026-12-21), MIT, unchanged. USRBIO is 3FS's user-space ring I/O API.
Tidal loads `libhf3fs_api_shared.so` at run time with `dlopen` when `TIDAL_IO=3fs`; nothing is
linked at build time and 3FS is not needed to build or run Tidal otherwise.
