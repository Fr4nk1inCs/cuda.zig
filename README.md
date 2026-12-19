# cuda.zig

> [!CAUTION]
> This project is an **unstable experimental prototype**.

Prototype library for writing CUDA kernels in pure Zig.

```zig
const builtin = @import("builtin");
const cuda = @import("cuda");

pub const Params = extern struct {
    a: cuda.GlobalConstPtr(f32),
    b: cuda.GlobalConstPtr(f32),
    out: cuda.GlobalPtr(f32),
    n: u32,
    _pad: u32 = 0,
};

fn vecAdd(p: Params) callconv(.kernel) void {
    const i = cuda.ptx.ctaIdX() * cuda.ptx.ntidX() + cuda.ptx.tidX();
    if (i < p.n) p.out[i] = p.a[i] + p.b[i];
}

comptime {
    if (builtin.cpu.arch == .nvptx64) @export(&vecAdd, .{ .name = "vec_add" });
}

pub fn run(ctx: cuda.driver.Context, stream: cuda.driver.Stream, p: Params) !void {
    const cubin align(64) = @embedFile("vec_add.cubin");
    const mod = try cuda.driver.Module.loadCubin(ctx, cubin);
    defer mod.unload(ctx);

    const kernel = try mod.getKernel(ctx, Params, "vec_add");
    try kernel.launch(ctx, stream, .{
        .grid = .{ .x = (p.n + 255) / 256 },
        .block = .{ .x = 256 },
    }, p);
}
```

## Usage

Add `cuda` to `build.zig.zon`:

```bash
zig fetch --save git+https://github.com/Fr4nk1inCs/cuda.zig
```

Wire the library and compile your kernel cubin in `build.zig`:

```zig
const std = @import("std");
const cuda_build = @import("cuda");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    const cuda_dep = b.dependency("cuda", .{ .target = target, .optimize = optimize });
    const nv = cuda_build.DeviceTarget.init(b, cuda_dep, .{ .arch = .sm_80 });
    const cubin = nv.addCubin(.{
        .name = "vec_add",
        .root_source_file = b.path("src/vec_add.zig"),
    });

    const exe_mod = b.createModule(.{
        .root_source_file = b.path("src/main.zig"),
        .target = target,
        .optimize = optimize,
    });
    exe_mod.addImport("cuda", cuda_dep.module("cuda"));
    cubin.embed(exe_mod);

    b.installArtifact(b.addExecutable(.{ .name = "app", .root_module = exe_mod }));
}
```

## Architecture

- **`build.zig` (`DeviceTarget`):** Compiles Zig device code to PTX via `nvptx64-cuda-none`, assembles `.cubin` with `ptxas`, and embeds it into host modules.
- **`cuda.cute`:** CuTe-style static/runtime layouts, layout algebra, swizzles, tensor views, and tiled copy/MMA atoms.
- **`cuda.ptx`:** Wraps `sm_80+` inline PTX instructions for indexing, synchronization, async copies, matrix loads, and Tensor Core MMA.
- **`cuda.driver`:** Dynamically loads `libcuda.so.1` via `std.DynLib` and exposes explicit, non-owning handles parameterized by `Context`.

## Limitations

- **Stability:** Experimental prototype; all APIs are subject to breaking changes.
- **Completeness:** Minimal primitive set only—no built-in op library, warp collectives, `libdevice`, CUDA graphs, NVRTC, or `sm_90+` TMA/WGMMA.
- **Requirements:** Zig `0.17.0` on Linux `x86_64`, NVIDIA CUDA Toolkit (`ptxas`, `cuobjdump`), and an NVIDIA driver providing `libcuda.so.1` (`sm_80+` GPU).

## LLM Usage

Under the [AI-free FOSS Alternatives](https://codeberg.org/ethical-foss/ai-free-foss-alternatives#definitions) taxonomy, this project falls under **Vibecoded** and **AI Code Reviews**: the code and docs were primarily drafted and audited by LLMs under human architectural direction and patch-by-patch review.
