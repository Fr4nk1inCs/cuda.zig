const builtin = @import("builtin");
const std = @import("std");
const cuda = @import("cuda");

pub const Params = extern struct {
    a: cuda.GlobalConstPtr(f16),
    b: cuda.GlobalConstPtr(f16),
    c: cuda.GlobalPtr(f32),
    smem_b_offset: u32,
    _pad: u32 = 0,
};

extern var dyn_smem: [0]u8 align(16) addrspace(.shared);

const TileLayout = cuda.cute.StaticRowMajor(.{ 16, 16 });
const TileSwizzle = cuda.cute.Swizzle(1, 3, 3);

fn gemm16x16x16(p: Params) callconv(.kernel) void {
    const ptx = cuda.ptx;
    const cute = cuda.cute;

    const lane = ptx.laneId();
    const smem_base: [*]addrspace(.shared) u8 = @ptrCast(&dyn_smem);

    const gA = cute.Tensor([*]const addrspace(.global) f16, TileLayout, null).init(p.a);
    const gB = cute.Tensor([*]const addrspace(.global) f16, TileLayout, null).init(p.b);
    const gC = cute.Tensor([*]addrspace(.global) f32, TileLayout, null).init(p.c);

    const sA_ptr: [*]addrspace(.shared) f16 = @ptrCast(@alignCast(smem_base));
    const sB_ptr: [*]addrspace(.shared) f16 = @ptrCast(@alignCast(&smem_base[p.smem_b_offset]));
    const sA = cute.Tensor([*]addrspace(.shared) f16, TileLayout, TileSwizzle).init(sA_ptr);
    const sB = cute.Tensor([*]addrspace(.shared) f16, TileLayout, TileSwizzle).init(sB_ptr);

    const cp_row = lane >> 1;
    const cp_col = (lane & 1) * 8;
    ptx.cp_async.copy16(.cg, ptx.smemAddr(@ptrCast(sA.ptrAt(.{ cp_row, cp_col }))), @ptrCast(gA.ptrAt(.{ cp_row, cp_col })));
    ptx.cp_async.copy16(.cg, ptx.smemAddr(@ptrCast(sB.ptrAt(.{ cp_row, cp_col }))), @ptrCast(gB.ptrAt(.{ cp_row, cp_col })));
    ptx.cp_async.commitGroup();
    ptx.cp_async.waitAll();
    ptx.barSync(0);

    const ld_row = lane & 15;
    const ld_col = (lane >> 4) * 8;
    const a_frag = ptx.ldmatrix.load(.x4, false, ptx.smemAddr(@ptrCast(sA.ptrAt(.{ ld_row, ld_col }))));
    const b_frag = ptx.ldmatrix.load(.x4, true, ptx.smemAddr(@ptrCast(sB.ptrAt(.{ ld_row, ld_col }))));

    var acc: [2][4]f32 = .{ .{ 0, 0, 0, 0 }, .{ 0, 0, 0, 0 } };
    inline for (0..2) |n_tile| {
        acc[n_tile] = ptx.mma.m16n8k16(
            .f16,
            .f16,
            a_frag,
            .{ b_frag[n_tile * 2], b_frag[n_tile * 2 + 1] },
            acc[n_tile],
        );
    }

    const group_id = lane >> 2;
    const tid_in_group = lane & 3;
    inline for (0..2) |n_tile| {
        const col_base: u32 = @as(u32, n_tile) * 8 + tid_in_group * 2;
        gC.store(.{ group_id, col_base + 0 }, acc[n_tile][0]);
        gC.store(.{ group_id, col_base + 1 }, acc[n_tile][1]);
        gC.store(.{ group_id + 8, col_base + 0 }, acc[n_tile][2]);
        gC.store(.{ group_id + 8, col_base + 1 }, acc[n_tile][3]);
    }
}

comptime {
    if (builtin.cpu.arch == .nvptx64) {
        @export(&gemm16x16x16, .{ .name = "gemm_16x16x16" });
    }
}

test "gemm 16x16x16" {
    const drv = cuda.driver;
    const cubin align(64) = @embedFile("gemm.cubin");

    var driver = try drv.Driver.init();
    defer driver.deinit();

    const ctx = try driver.retainPrimaryContext(0);
    defer ctx.deinit();

    const mod = try drv.Module.loadCubin(ctx, cubin);
    defer mod.unload(ctx);

    const kernel = try mod.getKernel(ctx, Params, "gemm_16x16x16");
    try kernel.setMaxDynamicSharedBytes(ctx, 65536);

    const stream = try drv.Stream.init(ctx);
    defer stream.deinit(ctx);

    var h_a: [256]f16 = undefined;
    var h_b: [256]f16 = undefined;
    var h_c: [256]f32 = @splat(0);

    for (0..16) |r| {
        for (0..16) |c| {
            const av: f32 = @as(f32, @floatFromInt(@as(i32, @intCast((r * 7 + c * 3) % 11)) - 5)) * 0.25;
            const bv: f32 = @as(f32, @floatFromInt(@as(i32, @intCast((r * 5 + c * 9) % 13)) - 6)) * 0.25;
            h_a[r * 16 + c] = @floatCast(av);
            h_b[r * 16 + c] = @floatCast(bv);
        }
    }

    const d_a = try drv.DeviceSlice(f16).alloc(ctx, 256);
    defer d_a.free(ctx);
    const d_b = try drv.DeviceSlice(f16).alloc(ctx, 256);
    defer d_b.free(ctx);
    const d_c = try drv.DeviceSlice(f32).alloc(ctx, 256);
    defer d_c.free(ctx);

    try d_a.copyFromHostAsync(ctx, stream, &h_a);
    try d_b.copyFromHostAsync(ctx, stream, &h_b);

    const ev_start = try drv.Event.init(ctx);
    defer ev_start.deinit(ctx);
    const ev_end = try drv.Event.init(ctx);
    defer ev_end.deinit(ctx);

    try ev_start.record(ctx, stream);
    try kernel.launch(ctx, stream, .{
        .grid = .{ .x = 1 },
        .block = .{ .x = 32 },
        .shared_mem_bytes = 65536,
    }, .{
        .a = d_a.ptr,
        .b = d_b.ptr,
        .c = d_c.ptr,
        .smem_b_offset = 56 * 1024,
    });
    try ev_end.record(ctx, stream);
    try d_c.copyToHostAsync(ctx, stream, &h_c);
    try stream.synchronize(ctx);

    const elapsed_ms = try drv.Event.elapsedMs(ctx, ev_start, ev_end);
    try std.testing.expect(elapsed_ms >= 0.0);

    for (0..16) |i| {
        for (0..16) |j| {
            var ref: f32 = 0.0;
            for (0..16) |k| {
                ref += @as(f32, @floatCast(h_a[i * 16 + k])) * @as(f32, @floatCast(h_b[k * 16 + j]));
            }
            try std.testing.expect(@abs(h_c[i * 16 + j] - ref) < 1e-3);
        }
    }
}
