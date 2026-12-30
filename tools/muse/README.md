# Muse Glimmer worker for Windows

This optional build runs the Muse Glimmer 1.5 30B INT4 Q4_K language model and
DFlash 2 in Sneo. The optional worker reads the original BF16 mmproj GGUF
directly. Its CUDA encoder, preprocessing, and Windows Imaging Component
decoder build entirely from this checkout. The standard desktop and cluster
builds keep their original image path. The shared source also fixes Muse speculative attention
window indexing and top-64 selection, supports explicit reasoning effort with
or without tools, and removes the implicit 1,024-candidate sampling cap.

## Build

The reference machine uses Windows x64, MSVC with Desktop development with
C++, an RTX 3090, CUDA Toolkit 13.3 for the encoder and the Sneo CUDA 12.9
runtime for NVRTC and cuBLAS.

1. Set CUDA_PATH to the CUDA Toolkit root. Put its cuBLAS and cuBLASLt DLLs
   on PATH (for CUDA 13.3, use %CUDA_PATH%\bin\x64). The encoder targets SM 86.
2. From the Sneo root, run `tools\get_runtime.bat` and `tools\muse\build.cmd`.
   The latter defines SNEO_MANAGED_MUSE and writes build\sneo-managed.exe.
3. Put the matching target and DFlash GGUFs together in a dedicated folder.
   For images use mmproj-Muse-Glimmer-1.5-30B-BF16.gguf. No conversion or
   additional repository is needed. The old --vision-pack argument and
   converted packs are unsupported. The worker checks the tower, tokenizer
   IDs and a test encode before accepting requests.

The [CUDA encoder and preprocessing](vision) adapt the image-only BF16 path
from [Basalt-Ampere](https://github.com/dunkman/Basalt-Ampere/tree/df9a56a818520cb3fe839685198b41593898a592/src/models/museglimmer/vision)
under its [MIT license](vision/LICENSE).

## Launch

From PowerShell in the repository root, adjust the paths and select one GPU.
The key file should contain a private random bearer token of at least 16
characters. Keep it outside the repository.

```powershell
$env:CUDA_VISIBLE_DEVICES = '0'
.\build\sneo-managed.exe --port 21085 --api-key-file "$HOME\muse.key" `
    --model "D:\Models\Muse\Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf" `
    --context 196608 --mmproj "D:\Models\mmproj-Muse-Glimmer-1.5-30B-BF16.gguf"
```

Omit the final --mmproj pair for text-only operation. The argument order
is fixed. Use the Authorization bearer header on GET /v1/models and POST
/v1/chat/completions at http://127.0.0.1:21085. A supervisor is optional.

Send inline PNG or JPEG data URLs in user image_url parts. Remote URLs, paths
and video are unsupported. The body limit is 32 MiB. Images are limited to 40 megapixels and 65,535 pixels per side. Each image occupies up
to 4,096 patch rows plus two delimiters. Allow about 3.6 GiB of pinned host
memory for projector weights and up to 3 GiB for the process-local image cache.
Keep the worker local and stop it to clear cached images.

Set reasoning_effort to none for direct answers or use low, medium, high or
xhigh. Omitting it keeps direct answers for plain chat and medium effort with
tools. Explicit effort does not guarantee a fixed number of reasoning tokens.

## Regression checks

Run these from the repository root in an x64 Visual Studio developer prompt
after building. Leave assertions enabled. The GPU check needs a single visible
SM 86 device with at least 1 GiB free. It compiles the kernels from source.

```bat
cl /nologo /EHsc /std:c++17 /O2 /arch:AVX2 /MT /Isrc tools\muse\muse_host_check.cpp /Fo:build\host.obj /Fe:build\host.exe
build\host.exe "D:\Models\Muse\Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
cl /nologo /EHsc /std:c++17 /O2 /arch:AVX2 /MT /Isrc tools\muse\muse_gpu_check.cpp /Fo:build\gpu.obj /Fe:build\gpu.exe
set CUDA_VISIBLE_DEVICES=0
build\gpu.exe src
```

With the vision worker running, use Python with Pillow installed to check
PNG and JPEG recognition, repeated requests, speculative decoding, and
both image orders. This is an end-to-end model test. Inspect the printed
answers if the model varies its formatting or misreads a digit.

```powershell
python tools\muse\vision_check.py --port 21085 --api-key-file "$HOME\muse.key"
```
