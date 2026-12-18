import argparse
import ctypes
import pathlib
import statistics
import sys
import torch


def load_lib(so_path: pathlib.Path):
    lib = ctypes.CDLL(str(so_path))
    fn = lib.cuda_zig_gemm_tn_f16
    fn.argtypes = [
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_void_p,
    ]
    fn.restype = ctypes.c_int
    return fn


def run_zig(fn, a: torch.Tensor, b: torch.Tensor, c: torch.Tensor):
    stream = torch.cuda.current_stream().cuda_stream
    rc = fn(
        a.data_ptr(),
        b.data_ptr(),
        c.data_ptr(),
        a.shape[0],
        b.shape[0],
        a.shape[1],
        ctypes.c_void_p(stream),
    )
    if rc != 0:
        raise RuntimeError(f"cuda_zig_gemm_tn_f16 returned {rc}")


def time_fn(callable_fn, warmup: int, iters: int) -> float:
    for _ in range(warmup):
        callable_fn()
    torch.cuda.synchronize()
    times_ms = []
    for _ in range(iters):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        callable_fn()
        end.record()
        torch.cuda.synchronize()
        times_ms.append(start.elapsed_time(end))
    return statistics.median(times_ms)


def main():
    parser = argparse.ArgumentParser(description="Benchmark cuda-zig FP16 TN GEMM vs PyTorch cuBLAS")
    parser.add_argument(
        "--lib",
        type=pathlib.Path,
        default=pathlib.Path("zig-out/lib/libgemm_bench.so"),
        help="Path to libgemm_bench.so",
    )
    parser.add_argument("--ncu", action="store_true", help="Single launch for ncu profiling")
    parser.add_argument("--ncu-dim", type=int, default=4096, help="Square dimension for --ncu mode")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=30)
    args = parser.parse_args()

    # Match our kernel's FP32 accumulation in cuBLAS.
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False

    fn = load_lib(args.lib)

    if args.ncu:
        m = n = k = args.ncu_dim
        a = torch.randn((m, k), device="cuda", dtype=torch.float16)
        b = torch.randn((n, k), device="cuda", dtype=torch.float16)
        c = torch.empty((m, n), device="cuda", dtype=torch.float16)
        run_zig(fn, a, b, c)
        torch.cuda.synchronize()
        return

    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"{'Shape':>16} | {'Zig ms':>8} | {'Zig TFLOPS':>10} | {'cuBLAS ms':>9} | {'cuBLAS TFLOPS':>13} | {'% cuBLAS':>8} | {'MaxDiff':>8}")
    print("-" * 88)

    for dim in (1024, 2048, 4096, 8192):
        m = n = k = dim
        a = torch.randn((m, k), device="cuda", dtype=torch.float16) * 0.1
        b = torch.randn((n, k), device="cuda", dtype=torch.float16) * 0.1
        c_zig = torch.empty((m, n), device="cuda", dtype=torch.float16)
        b_t = b.t()

        run_zig(fn, a, b, c_zig)
        c_ref = torch.matmul(a, b_t)
        torch.cuda.synchronize()
        max_diff = (c_zig.float() - c_ref.float()).abs().max().item()
        if not (max_diff <= 5e-2):
            print(f"FAIL: {dim}^3 max_diff={max_diff:.6f}", file=sys.stderr)
            sys.exit(1)

        zig_ms = time_fn(lambda: run_zig(fn, a, b, c_zig), args.warmup, args.iters)
        cublas_ms = time_fn(lambda: torch.matmul(a, b_t, out=c_ref), args.warmup, args.iters)

        flops = 2.0 * m * n * k
        zig_tflops = flops / (zig_ms * 1e-3) / 1e12
        cublas_tflops = flops / (cublas_ms * 1e-3) / 1e12
        pct = 100.0 * zig_tflops / cublas_tflops
        print(f"{dim}x{dim}x{dim:>4} | {zig_ms:8.3f} | {zig_tflops:10.2f} | {cublas_ms:9.3f} | {cublas_tflops:13.2f} | {pct:7.1f}% | {max_diff:8.5f}")


if __name__ == "__main__":
    main()
