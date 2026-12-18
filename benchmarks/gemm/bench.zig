const std = @import("std");
const cuda = @import("cuda");
const gemm_tiled = @import("gemm_tiled");

const BenchState = struct {
    ctx: cuda.driver.Context,
    mod: cuda.driver.Module,
    kernel: gemm_tiled.PreparedKernel,
};

const SpinLock = struct {
    locked: std.atomic.Value(bool) = .init(false),

    fn lock(self: *SpinLock) void {
        while (self.locked.swap(true, .acquire)) {
            std.atomic.spinLoopHint();
        }
    }

    fn unlock(self: *SpinLock) void {
        self.locked.store(false, .release);
    }
};

const BenchLifecycle = struct {
    const Phase = union(enum) {
        uninitialized,
        driver_ready,
        ready: BenchState,
    };

    lock: SpinLock = .{},
    // Stable storage for Driver so Context.driver pointer remains valid across Phase transitions.
    driver: cuda.driver.Driver = undefined,
    phase: Phase = .uninitialized,

    fn ensureReady(self: *BenchLifecycle) !BenchState {
        self.lock.lock();
        defer self.lock.unlock();

        if (self.phase == .uninitialized) {
            self.driver = try cuda.driver.Driver.init();
            self.phase = .driver_ready;
        }
        const ctx = try self.driver.currentContext();
        switch (self.phase) {
            .uninitialized => unreachable,
            .driver_ready => {
                const cubin = @embedFile("gemm_tiled.cubin");
                const mod = try cuda.driver.Module.loadCubin(ctx, cubin);
                errdefer mod.unload(ctx);
                const kernel = try gemm_tiled.PreparedKernel.init(ctx, mod);
                const state: BenchState = .{
                    .ctx = ctx,
                    .mod = mod,
                    .kernel = kernel,
                };
                self.phase = .{ .ready = state };
                return state;
            },
            .ready => |s| {
                if (s.ctx.raw != ctx.raw) return error.ContextMismatch;
                return s;
            },
        }
    }
};

var g_lifecycle: BenchLifecycle = .{};

/// C-ABI zero-copy entry point for PyTorch benchmarking on the active CUDA stream.
/// Never destroys PyTorch's borrowed stream or context.
export fn cuda_zig_gemm_tn_f16(
    a_ptr: u64,
    b_ptr: u64,
    c_ptr: u64,
    m: u32,
    n: u32,
    k: u32,
    raw_stream: ?*anyopaque,
) callconv(.c) c_int {
    const stream = cuda.driver.Stream.fromRaw(raw_stream);
    const state = g_lifecycle.ensureReady() catch return -1;
    state.kernel.launch(state.ctx, stream, a_ptr, b_ptr, c_ptr, m, n, k) catch return -1;
    return 0;
}
