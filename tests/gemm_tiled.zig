const builtin = @import("builtin");
const std = @import("std");
const cuda = @import("cuda");
const cute = cuda.cute;
const ptx = cuda.ptx;
const Int = cute.Int;

// TN GEMM: C(M, N) = A(M, K) @ B(N, K)^T, row-major f16 in/out, f32 accumulate.
// Fixed 128x128x32 4-stage schedule (64 KiB dynamic SMEM; 32 KiB epilogue aliases SMEM base).
const BM: u32 = 128;
const BN: u32 = 128;
const BK: u32 = 32;
const STAGES: u32 = 4;
const WARP_M: u32 = 2;
const WARP_N: u32 = 4;
const NUM_THREADS: u32 = WARP_M * WARP_N * 32;
pub const smem_bytes: u32 = @as(u32, @max((BM + BN) * BK * STAGES, BM * BN)) * @as(u32, @sizeOf(f16));

/// Shared host/device launch parameters (48 bytes, naturally 8B-aligned).
/// Row strides passed to `cute.makeLayout` are promoted to `u64` (`@as(u64, p.k)`) so large
/// matrices never wrap `u32` offsets.
pub const Params = extern struct {
    a: cuda.GlobalConstPtr(f16),
    b: cuda.GlobalConstPtr(f16),
    c: cuda.GlobalPtr(f16),
    m: u32,
    n: u32,
    k: u32,
    grid_m: u32,
    grid_n: u32,
    raster_factor: u32,
};

fn ceilDiv(a: u32, b: u32) u32 {
    return a / b + @intFromBool(a % b != 0);
}

fn rasterFactor(grid_n: u32) u32 {
    if (grid_n > 5) return 8;
    if (grid_n > 2) return 4;
    if (grid_n > 1) return 2;
    return 1;
}

fn ctaSwizzle(bidx: u32, bidy: u32, f: u32) struct { m: u32, n: u32 } {
    return .{
        .m = bidx / f,
        .n = (bidx % f) + bidy * f,
    };
}

/// Configured `gemm_tiled_tn` kernel handle with dynamic shared memory already set.
pub const PreparedKernel = struct {
    raw: cuda.driver.Kernel(Params),

    pub fn init(ctx: cuda.driver.Context, mod: cuda.driver.Module) !PreparedKernel {
        const raw = try mod.getKernel(ctx, Params, "gemm_tiled_tn");
        try raw.setMaxDynamicSharedBytes(ctx, smem_bytes);
        return .{ .raw = raw };
    }

    pub fn launch(
        self: PreparedKernel,
        ctx: cuda.driver.Context,
        stream: cuda.driver.Stream,
        a: u64,
        b: u64,
        c: u64,
        m: u32,
        n: u32,
        k: u32,
    ) !void {
        if (m == 0 or n == 0) return;
        if ((c & 15) != 0 or (n % 8) != 0) return error.UnsupportedAlignment;
        if (k > 0 and ((a & 15) != 0 or (b & 15) != 0 or (k % 8) != 0)) return error.UnsupportedAlignment;

        const grid_m = ceilDiv(m, BM);
        const grid_n = ceilDiv(n, BN);
        const f = rasterFactor(grid_n);

        try self.raw.launch(ctx, stream, .{
            .grid = .{ .x = grid_m * f, .y = ceilDiv(grid_n, f), .z = 1 },
            .block = .{ .x = NUM_THREADS, .y = 1, .z = 1 },
            .shared_mem_bytes = smem_bytes,
        }, .{
            .a = a,
            .b = b,
            .c = c,
            .m = m,
            .n = n,
            .k = k,
            .grid_m = grid_m,
            .grid_n = grid_n,
            .raster_factor = f,
        });
    }
};

extern var dyn_smem: [0]u8 align(16) addrspace(.shared);

/// Explicit value-passing ring-buffer state machine for multi-stage `cp.async` SMEM pipelining.
/// Keeps `stages - 1` committed groups in flight during steady state.
fn SmemPipeline(comptime stages: u32) type {
    comptime {
        if (stages < 2) @compileError("SmemPipeline requires stages >= 2");
    }
    return struct {
        /// Ready steady-state stage pair: `read_stage` is synchronized for `ldmatrix`,
        /// `write_stage` is free for the next `cp.async` issue.
        const Ready = struct {
            read_stage: u32,
            write_stage: u32,

            /// Commits the `cp.async` group issued into `write_stage` without exposing
            /// the next stages as ready until `Pending.waitReady()` completes.
            fn commitWrite(self: Ready) Pending {
                ptx.cp_async.commitGroup();
                return .{
                    .next_read = (self.read_stage + 1) % stages,
                    .next_write = self.read_stage,
                };
            }

            /// Drains all in-flight `cp.async` groups and synchronizes the CTA before SMEM reuse.
            fn drain(_: Ready) void {
                ptx.cp_async.waitAll();
                ptx.barSync(0);
            }
        };

        /// Transition token representing a committed `cp.async` group whose next stage
        /// is not readable or recyclable until `waitReady()` completes.
        const Pending = struct {
            next_read: u32,
            next_write: u32,

            fn waitReady(self: Pending) Ready {
                ptx.cp_async.waitGroup(stages - 2);
                ptx.barSync(0);
                return .{
                    .read_stage = self.next_read,
                    .write_stage = self.next_write,
                };
            }
        };

        fn commitPrologueStage() void {
            ptx.cp_async.commitGroup();
        }

        /// Transitions from prologue (`stages - 1` committed groups) into steady state.
        fn enterMainloop() Ready {
            ptx.cp_async.waitGroup(stages - 2);
            ptx.barSync(0);
            return .{
                .read_stage = 0,
                .write_stage = stages - 1,
            };
        }
    };
}

fn gemmTiledTn(p: Params) callconv(.kernel) void {
    comptime std.debug.assert(BK == 32);
    const k_vecs: comptime_int = BK / 8;

    const SmemA = cute.StaticLayout(.{ BM, BK, STAGES }, .{ BK, 1, BM * BK });
    const SmemB = cute.StaticLayout(.{ BN, BK, STAGES }, .{ BK, 1, BN * BK });
    const SmemC = cute.StaticRowMajor(.{ BM, BN });

    const CopyAB = cute.atom.GmemToSmemTiledCopy(
        .{ .cache = .cache_global, .prefetch = .l2_128b },
        cute.StaticRowMajor(.{ NUM_THREADS / k_vecs, k_vecs }),
        8,
    );
    const MmaC = cute.atom.TiledMma(cute.atom.SM80_16x8x16(.f16), WARP_M, WARP_N, BM, BN);

    const tid: u32 = ptx.tidX();
    const cta = ctaSwizzle(ptx.ctaIdX(), ptx.ctaIdY(), p.raster_factor);
    if (cta.m >= p.grid_m or cta.n >= p.grid_n) return;

    const valid_m: u32 = @min(BM, p.m - cta.m * BM);
    const valid_n: u32 = @min(BN, p.n - cta.n * BN);

    const mC = cute.makeTensor(p.c, cute.makeLayout(.{ p.m, p.n }, .{ @as(u64, p.n), Int(1){} }));
    const gC = mC.localTile(.{ Int(BM){}, Int(BN){} }, .{ cta.m, cta.n });

    const smem_base: [*]addrspace(.shared) u8 = @ptrCast(&dyn_smem);
    const thr_mma = MmaC.getThreadSlice(tid);
    var acc = thr_mma.makeFragmentC();

    const k_tile_count: u32 = ceilDiv(p.k, BK);
    if (k_tile_count > 0) {
        // Construct input views only when `p.k > 0` to uphold positive-extents layout contract.
        const mA = cute.makeTensor(p.a, cute.makeLayout(.{ p.m, p.k }, .{ @as(u64, p.k), Int(1){} }));
        const mB = cute.makeTensor(p.b, cute.makeLayout(.{ p.n, p.k }, .{ @as(u64, p.k), Int(1){} }));
        const gA = mA.localTile(.{ Int(BM){}, Int(BK){} }, .{ cta.m, cute.all });
        const gB = mB.localTile(.{ Int(BN){}, Int(BK){} }, .{ cta.n, cute.all });

        const sA_ptr: [*]addrspace(.shared) f16 = @ptrCast(@alignCast(smem_base));
        const sB_ptr: [*]addrspace(.shared) f16 = @ptrCast(@alignCast(&smem_base[BM * BK * STAGES * @sizeOf(f16)]));
        const sA = cute.makeTensor(sA_ptr, cute.makeComposedLayout(cute.Swizzle(3, 3, 3), Int(0){}, SmemA{}));
        const sB = cute.makeTensor(sB_ptr, cute.makeComposedLayout(cute.Swizzle(3, 3, 3), Int(0){}, SmemB{}));

        const Pipeline = SmemPipeline(STAGES);
        const thr_copy = CopyAB.getThreadSlice(tid);

        // Prologue: issue `STAGES - 1` committed cp.async groups.
        inline for (0..STAGES - 1) |stage| {
            if (stage < k_tile_count) {
                const valid_k: u32 = @min(BK, p.k - @as(u32, stage) * BK);
                thr_copy.copyZeroFill(
                    gA.slice(.{ cute.all, cute.all, @as(u32, stage) }),
                    sA.slice(.{ cute.all, cute.all, @as(u32, stage) }),
                    valid_m,
                    valid_k,
                );
                thr_copy.copyZeroFill(
                    gB.slice(.{ cute.all, cute.all, @as(u32, stage) }),
                    sB.slice(.{ cute.all, cute.all, @as(u32, stage) }),
                    valid_n,
                    valid_k,
                );
            }
            Pipeline.commitPrologueStage();
        }

        var pipe = Pipeline.enterMainloop();
        var sA_read = sA.slice(.{ cute.all, cute.all, pipe.read_stage });
        var sB_read = sB.slice(.{ cute.all, cute.all, pipe.read_stage });
        var frag_a0 = thr_mma.ldmatrixA(sA_read, 0);
        var frag_b0 = thr_mma.ldmatrixB(sB_read, 0);

        // Steady-state + drain mainloop (1 bar.sync per K-tile).
        for (0..k_tile_count) |k_tile_usize| {
            const k_tile: u32 = @intCast(k_tile_usize);

            // k_block 0: prefetch k_block 1 of current stage, issue next K-tile, then MMA k_block 0.
            const frag_a1 = thr_mma.ldmatrixA(sA_read, 1);
            const frag_b1 = thr_mma.ldmatrixB(sB_read, 1);

            const next_k_tile: u32 = k_tile + STAGES - 1;
            if (next_k_tile < k_tile_count) {
                const valid_k: u32 = @min(BK, p.k - next_k_tile * BK);
                thr_copy.copyZeroFill(
                    gA.slice(.{ cute.all, cute.all, next_k_tile }),
                    sA.slice(.{ cute.all, cute.all, pipe.write_stage }),
                    valid_m,
                    valid_k,
                );
                thr_copy.copyZeroFill(
                    gB.slice(.{ cute.all, cute.all, next_k_tile }),
                    sB.slice(.{ cute.all, cute.all, pipe.write_stage }),
                    valid_n,
                    valid_k,
                );
            }
            const pending = pipe.commitWrite();

            thr_mma.gemm(&acc, frag_a0, frag_b0);

            // k_block 1: wait for `pending`, preload its k_block 0 if more K-tiles remain, then MMA k_block 1.
            pipe = pending.waitReady();
            sA_read = sA.slice(.{ cute.all, cute.all, pipe.read_stage });
            sB_read = sB.slice(.{ cute.all, cute.all, pipe.read_stage });
            if (k_tile + 1 < k_tile_count) {
                frag_a0 = thr_mma.ldmatrixA(sA_read, 0);
                frag_b0 = thr_mma.ldmatrixB(sB_read, 0);
            }

            thr_mma.gemm(&acc, frag_a1, frag_b1);
        }

        pipe.drain();
    }

    // Reused-SMEM Swizzle(3, 3, 4) epilogue (32 KiB aliased at SMEM base).
    const sC_ptr: [*]addrspace(.shared) f16 = @ptrCast(@alignCast(smem_base));
    const sC = cute.makeTensor(sC_ptr, cute.makeComposedLayout(cute.Swizzle(3, 3, 4), Int(0){}, SmemC{}));

    inline for (0..MmaC.m_iter) |m| {
        inline for (0..MmaC.n_iter) |n| {
            const r0, const c0 = thr_mma.cCoordCta(m, n, 0);
            const r2, const c2 = thr_mma.cCoordCta(m, n, 2);
            const p0: *align(4) addrspace(.shared) u32 = @ptrCast(@alignCast(sC.ptrAt(.{ r0, c0 })));
            const p2: *align(4) addrspace(.shared) u32 = @ptrCast(@alignCast(sC.ptrAt(.{ r2, c2 })));
            p0.* = ptx.cvtF16x2(acc[m][n][0], acc[m][n][1]);
            p2.* = ptx.cvtF16x2(acc[m][n][2], acc[m][n][3]);
        }
    }

    ptx.barSync(0);

    const epi_row_base: u32 = tid / 16;
    const epi_col: u32 = (tid % 16) * 8;
    inline for (0..8) |i| {
        const row: u32 = epi_row_base + @as(u32, i) * 16;
        const vec: ptx.Vec128 = ptx.loadShared128(@ptrCast(@alignCast(sC.ptrAt(.{ row, epi_col }))));
        if (row < valid_m and epi_col + 8 <= valid_n) {
            ptx.storeGlobal128(@ptrCast(@alignCast(gC.ptrAt(.{ row, epi_col }))), vec);
        }
    }
}

comptime {
    if (builtin.cpu.arch == .nvptx64) {
        @export(&gemmTiledTn, .{ .name = "gemm_tiled_tn" });
    }
}

const TestEnv = struct {
    drv: cuda.driver.Driver,
    ctx: cuda.driver.Context,
    mod: cuda.driver.Module,
    kernel: PreparedKernel,

    fn init(self: *TestEnv) !void {
        self.drv = try cuda.driver.Driver.init();
        errdefer self.drv.deinit();
        self.ctx = try self.drv.retainPrimaryContext(0);
        errdefer self.ctx.deinit();
        self.mod = try cuda.driver.Module.loadCubin(self.ctx, @embedFile("gemm_tiled.cubin"));
        errdefer self.mod.unload(self.ctx);
        self.kernel = try PreparedKernel.init(self.ctx, self.mod);
    }

    fn deinit(self: *TestEnv) void {
        self.mod.unload(self.ctx);
        self.ctx.deinit();
        self.drv.deinit();
    }
};

fn runGemmCase(
    ctx: cuda.driver.Context,
    kernel: PreparedKernel,
    allocator: std.mem.Allocator,
    m: u32,
    n: u32,
    k: u32,
    use_random: bool,
) !void {
    const a_len: usize = @as(usize, m) * @as(usize, k);
    const b_len: usize = @as(usize, n) * @as(usize, k);
    const c_len: usize = @as(usize, m) * @as(usize, n);

    const h_a = try allocator.alloc(f16, @max(a_len, 1));
    defer allocator.free(h_a);
    const h_b = try allocator.alloc(f16, @max(b_len, 1));
    defer allocator.free(h_b);
    const h_c = try allocator.alloc(f16, @max(c_len, 1));
    defer allocator.free(h_c);

    var prng = std.Random.DefaultPrng.init(0x5A17_0000 ^ (@as(u64, m) << 32) ^ (@as(u64, n) << 16) ^ k);
    const rng = prng.random();

    for (h_a[0..a_len]) |*el| {
        el.* = if (use_random)
            @floatCast(rng.float(f32) * 2.0 - 1.0)
        else
            @floatFromInt(rng.intRangeAtMost(i32, -2, 2));
    }
    for (h_b[0..b_len]) |*el| {
        el.* = if (use_random)
            @floatCast(rng.float(f32) * 2.0 - 1.0)
        else
            @floatFromInt(rng.intRangeAtMost(i32, -2, 2));
    }
    // Pre-fill C with sentinel to ensure K=0 actually overwrites C with exact 0.
    @memset(h_c[0..c_len], @as(f16, 42.0));

    var d_a = try cuda.driver.DeviceSlice(f16).alloc(ctx, @max(a_len, 8));
    defer d_a.free(ctx);
    var d_b = try cuda.driver.DeviceSlice(f16).alloc(ctx, @max(b_len, 8));
    defer d_b.free(ctx);
    var d_c = try cuda.driver.DeviceSlice(f16).alloc(ctx, @max(c_len, 8));
    defer d_c.free(ctx);

    if (a_len > 0) try d_a.subslice(0, a_len).copyFromHost(ctx, h_a[0..a_len]);
    if (b_len > 0) try d_b.subslice(0, b_len).copyFromHost(ctx, h_b[0..b_len]);
    if (c_len > 0) try d_c.subslice(0, c_len).copyFromHost(ctx, h_c[0..c_len]);

    try kernel.launch(ctx, cuda.driver.Stream.default, d_a.ptr, d_b.ptr, d_c.ptr, m, n, k);
    try ctx.synchronize();

    if (c_len == 0) return;
    try d_c.subslice(0, c_len).copyToHost(ctx, h_c[0..c_len]);

    const atol: f32 = if (use_random) 5e-2 else 1e-3;
    const rtol: f32 = if (use_random) 1e-2 else 1e-5;

    for (0..m) |row| {
        for (0..n) |col| {
            var acc: f32 = 0.0;
            for (0..k) |kk| {
                const av: f32 = @floatCast(h_a[row * k + kk]);
                const bv: f32 = @floatCast(h_b[col * k + kk]);
                acc += av * bv;
            }
            const ref_f16: f16 = @floatCast(acc);
            const ref: f32 = @floatCast(ref_f16);
            const got: f32 = @floatCast(h_c[row * n + col]);
            if (k == 0) {
                if (!(got == 0.0)) {
                    std.debug.print("GEMM K=0 non-zero at ({d},{d}): got={d}\n", .{ row, col, got });
                    return error.GemmMismatch;
                }
                continue;
            }
            const diff = @abs(got - ref);
            const tol = atol + rtol * @abs(ref);
            if (!(diff <= tol)) {
                std.debug.print(
                    "GEMM mismatch at ({d},{d}) for ({d}x{d}x{d}): got={d}, ref={d}, diff={d}, tol={d}\n",
                    .{ row, col, m, n, k, got, ref, diff, tol },
                );
                return error.GemmMismatch;
            }
        }
    }
}

test "gemm_tiled_tn aligned standard shapes" {
    var env: TestEnv = undefined;
    try env.init();
    defer env.deinit();
    try runGemmCase(env.ctx, env.kernel, std.testing.allocator, 128, 128, 32, false);
    try runGemmCase(env.ctx, env.kernel, std.testing.allocator, 128, 128, 32, true);
    try runGemmCase(env.ctx, env.kernel, std.testing.allocator, 512, 512, 512, true);
}

test "gemm_tiled_tn partial M/N and K residue" {
    var env: TestEnv = undefined;
    try env.init();
    defer env.deinit();
    try runGemmCase(env.ctx, env.kernel, std.testing.allocator, 130, 248, 40, false);
    try runGemmCase(env.ctx, env.kernel, std.testing.allocator, 130, 248, 40, true);
}

test "gemm_tiled_tn short and wraparound K pipeline depths" {
    var env: TestEnv = undefined;
    try env.init();
    defer env.deinit();
    for ([_]u32{ 8, 16, 24, 32, 64, 96, 128, 136 }) |k_val| {
        try runGemmCase(env.ctx, env.kernel, std.testing.allocator, 128, 128, k_val, false);
    }
}

test "gemm_tiled_tn adaptive rasterization tails" {
    var env: TestEnv = undefined;
    try env.init();
    defer env.deinit();
    try runGemmCase(env.ctx, env.kernel, std.testing.allocator, 128, 384, 32, false); // grid_n = 3, f = 4
    try runGemmCase(env.ctx, env.kernel, std.testing.allocator, 128, 768, 32, false); // grid_n = 6, f = 8
    try runGemmCase(env.ctx, env.kernel, std.testing.allocator, 256, 1024, 32, true); // grid_m = 2 < 8, grid_n = 8
}

test "gemm_tiled_tn degenerate K=0, M=0, N=0" {
    var env: TestEnv = undefined;
    try env.init();
    defer env.deinit();
    try runGemmCase(env.ctx, env.kernel, std.testing.allocator, 130, 128, 0, false);
    try runGemmCase(env.ctx, env.kernel, std.testing.allocator, 0, 128, 32, false);
    try runGemmCase(env.ctx, env.kernel, std.testing.allocator, 128, 0, 32, false);
}

test "gemm_tiled_tn rejects misaligned pointers and non-multiple-of-8 N/K" {
    var env: TestEnv = undefined;
    try env.init();
    defer env.deinit();
    var d_buf = try cuda.driver.DeviceSlice(f16).alloc(env.ctx, 128 * 128);
    defer d_buf.free(env.ctx);
    const misaligned = d_buf.subslice(1, 128 * 128);

    try std.testing.expectError(
        error.UnsupportedAlignment,
        env.kernel.launch(env.ctx, cuda.driver.Stream.default, misaligned.ptr, d_buf.ptr, d_buf.ptr, 128, 128, 32),
    );
    try std.testing.expectError(
        error.UnsupportedAlignment,
        env.kernel.launch(env.ctx, cuda.driver.Stream.default, d_buf.ptr, misaligned.ptr, d_buf.ptr, 128, 128, 32),
    );
    try std.testing.expectError(
        error.UnsupportedAlignment,
        env.kernel.launch(env.ctx, cuda.driver.Stream.default, d_buf.ptr, d_buf.ptr, misaligned.ptr, 128, 128, 32),
    );
    try std.testing.expectError(
        error.UnsupportedAlignment,
        env.kernel.launch(env.ctx, cuda.driver.Stream.default, d_buf.ptr, d_buf.ptr, d_buf.ptr, 128, 130, 32),
    );
    try std.testing.expectError(
        error.UnsupportedAlignment,
        env.kernel.launch(env.ctx, cuda.driver.Stream.default, d_buf.ptr, d_buf.ptr, d_buf.ptr, 128, 128, 30),
    );
}
