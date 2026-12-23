# Bullet baseline: setup

1. `git clone https://github.com/zejia-lin/BulletServe.git ext/bullet`, commit c4aa493, then `git apply repo/tsc/ops/bullet.patch`
   (RTX A6000 = 42 TPCs; stream-mask offset 0x604 for CUDA 13.0-13.2 drivers).
   Do not use the clone address in the Bullet README: it names another host (githubpy.com).
2. `uv venv --python 3.12 ext/bullet-venv`; `VIRTUAL_ENV=ext/bullet-venv uv pip install -e "ext/bullet/python[srt,openai]"`
3. Partition library: `cd ext/bullet/csrc; cmake -B build -DCMAKE_CUDA_ARCHITECTURES=86 -G Ninja -DCMAKE_BUILD_TYPE=Release; cmake --build build`.
   `build/test/libsmctrl_test_stream_mask` must exit 0 (run by `bullet.py ... smoke`).
4. flashinfer kernels do not link with the CUDA 13 compiler: unpack cuda_nvcc 12.6.85, cuda_cudart 12.6.77 and
   cuda_cccl 12.6.77 from developer.download.nvidia.com/compute/cuda/redist into `ext/cuda126`, `ln -s lib lib64`.
5. `python tsc/bullet.py mistral7b smoke`, then `python tsc/bullet.py mistral7b run`.
