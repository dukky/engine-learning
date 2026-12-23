# Net training on an NVIDIA GPU (GTX 1080 Ti, Pascal)

    PY_DIR=<folder> CUDA_LIB=<CUDA 12 toolkit>/lib64 ./setup.sh    # PyTorch 2.7.1 for CUDA 12.6, user folder, no system packages
    ./run.sh NAME train2.py-arguments...                           # one training run, waits for the GPU lock
    BENCH=1 ./run.sh NAME ...                                      # speed only, 200 steps, both input layers; gives up if the lock is taken

CUDA 13 builds of PyTorch do not support this card. `setup.sh` leaves out the CUDA libraries that a local
toolkit already has (BLAS, FFT, solver, sparse, runtime), which saves about 1 GB of downloads. `run.sh` needs
`DATA` (folder with pack0, pack and val200k.w), `OUT`, `PY_DIR`, `CUDA_LIB` and `LOCK`; it reads the data with
UNPACK_THREADS=3 (same stream for any thread count) and never touches the card's power limit.

## The own value net (`own-arms.sh`, 22 Dec 2026)

Rules: `../vnet-RULES.md`. Data (CPU, 6 minutes on one core of the desktop, 6.7 GB):

    convert own32 PACK0,PACK OWN/own32.bin 1 1        # SEED THREADS [copies of positions in check]
    convert val32 VAL200K.f 384 OWN/val32.bin         # the held-out hour: for `--val` only

`own32.bin`: all 210,544,930 packed T80 positions (about 40 hours of April to December 2024) in one shuffled file of Rustduck's 32-byte records. Nothing is filtered:
in check 6.2%, a winning capture 24.7%, seven men or fewer 13.5%, draws 55.7%. The last four bytes, which the trainer ignores, keep the draw
probability, those flags, the plies left and the 50-move count; Rustduck's `pack` refuses such records, so do not pack them.

One arm, or go on with an interrupted one (finished stages are skipped, others resume from their last epoch):

    TRAINER=.../nnue-trainer-cuda TRAINER_SHA=... RFP=.../t80 OWN=.../own OUT=.../own-out LOCK=.../nets-gpu.lock ./own-arms.sh A

Result: `OUT/own-A.bin` (51 MB; B 25 MB), read by the engine as `MCTS_VNET=own-A.bin`. Before any game: `score_values.py` on val200k.f must give
the trainer's last "quantized" loss (`eval --lambda 0.5`), and no more than 1.05x v1's loss.
