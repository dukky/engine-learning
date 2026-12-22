# Net training on an NVIDIA GPU (GTX 1080 Ti, Pascal)

    PY_DIR=<folder> CUDA_LIB=<CUDA 12 toolkit>/lib64 ./setup.sh    # PyTorch 2.7.1 for CUDA 12.6, user folder, no system packages
    ./run.sh NAME train2.py-arguments...                           # one training run, waits for the GPU lock
    BENCH=1 ./run.sh NAME ...                                      # speed only, 200 steps, both input layers; gives up if the lock is taken

CUDA 13 builds of PyTorch do not support this card. `setup.sh` leaves out the CUDA libraries that a local
toolkit already has (BLAS, FFT, solver, sparse, runtime), which saves about 1 GB of downloads. `run.sh` needs
`DATA` (folder with pack0, pack and val200k.w), `OUT`, `PY_DIR`, `CUDA_LIB` and `LOCK`; it reads the data with
UNPACK_THREADS=3 (same stream for any thread count) and never touches the card's power limit.
