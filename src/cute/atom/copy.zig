const std = @import("std");
const ptx = @import("../../ptx.zig");
const int = @import("../int.zig");
const layout_mod = @import("../layout.zig");
const composed_mod = @import("../composed_layout.zig");
const tensor_mod = @import("../tensor.zig");

const isIntType = int.isIntType;
const isLayoutType = layout_mod.isLayoutType;
const isComposedLayout = composed_mod.isComposedLayout;
const isTensorType = tensor_mod.isTensorType;

fn InnerLayoutOf(comptime L: type) type {
    if (isComposedLayout(L)) return L.InnerType;
    return L;
}

const TileSpec = struct {
    tile_rows: comptime_int,
    tile_k: comptime_int,
    iters_m: comptime_int,
    iters_k: comptime_int,
};

/// Concrete 16-byte `cp.async` GMEM->SMEM tiled copy (`sm_80+`).
/// Caller preconditions: 16B-aligned actual view bases for both `g_tile` and `s_tile`,
/// vector-divisible row pitches and composed offsets, backing SMEM covering the full swizzled
/// destination extent, and skipping nonexistent tiles before slicing `g_tile` in `copyZeroFill`.
pub fn GmemToSmemTiledCopy(
    comptime opts: ptx.cp_async.Copy16Options,
    comptime ThreadLayout: type,
    comptime vec_elems: comptime_int,
) type {
    comptime {
        if (vec_elems <= 0) {
            @compileError("GmemToSmemTiledCopy requires vec_elems > 0");
        }
        if (!isLayoutType(ThreadLayout) or !ThreadLayout.is_static or ThreadLayout.rank != 2) {
            @compileError("GmemToSmemTiledCopy requires a plain, static rank-2 ThreadLayout");
        }
        // Validate compact bijection at comptime.
        _ = (ThreadLayout{}).getFlatCoord(0);
    }

    const thread_rows: comptime_int = @TypeOf((ThreadLayout{}).mode(0).size()).value;
    const thread_cols: comptime_int = @TypeOf((ThreadLayout{}).mode(1).size()).value;

    return struct {
        pub const num_threads: u32 = @TypeOf((ThreadLayout{}).size()).value;

        fn validateTiles(comptime GTile: type, comptime STile: type) TileSpec {
            if (!isTensorType(GTile)) {
                @compileError("GmemToSmemTiledCopy expects a Tensor g_tile, got " ++ @typeName(GTile));
            }
            if (!isTensorType(STile)) {
                @compileError("GmemToSmemTiledCopy expects a Tensor s_tile, got " ++ @typeName(STile));
            }
            const g_ptr = @typeInfo(GTile.PtrType).pointer;
            const s_ptr = @typeInfo(STile.PtrType).pointer;
            if (g_ptr.attrs.@"addrspace" != .global) {
                @compileError("GmemToSmemTiledCopy g_tile must be in addrspace(.global)");
            }
            if (s_ptr.attrs.@"addrspace" != .shared) {
                @compileError("GmemToSmemTiledCopy s_tile must be in addrspace(.shared)");
            }
            if (s_ptr.attrs.@"const") {
                @compileError("GmemToSmemTiledCopy s_tile must be writable (non-const)");
            }
            if (GTile.Elem != STile.Elem) {
                @compileError("GmemToSmemTiledCopy g_tile and s_tile must have matching Elem type");
            }
            if (vec_elems * @sizeOf(GTile.Elem) != 16) {
                @compileError(std.fmt.comptimePrint(
                    "GmemToSmemTiledCopy requires 16-byte vectors (vec_elems={d} * @sizeOf({s})={d} != 16)",
                    .{ vec_elems, @typeName(GTile.Elem), @sizeOf(GTile.Elem) },
                ));
            }

            const GL = InnerLayoutOf(GTile.Layout);
            const SL = InnerLayoutOf(STile.Layout);
            if (GL.rank != 2 or SL.rank != 2) {
                @compileError("GmemToSmemTiledCopy requires rank-2 tile layouts");
            }
            const g_s = @typeInfo(GL.Shape).@"struct".field_types;
            const g_d = @typeInfo(GL.Stride).@"struct".field_types;
            const s_s = @typeInfo(SL.Shape).@"struct".field_types;
            const s_d = @typeInfo(SL.Stride).@"struct".field_types;

            if (!isIntType(g_s[0]) or !isIntType(g_s[1]) or !isIntType(s_s[0]) or !isIntType(s_s[1])) {
                @compileError("GmemToSmemTiledCopy requires static rank-2 tile shapes (tile_rows, tile_k)");
            }
            if (g_s[0].value != s_s[0].value or g_s[1].value != s_s[1].value) {
                @compileError("GmemToSmemTiledCopy g_tile and s_tile must have identical static shapes");
            }
            if (!isIntType(g_d[1]) or g_d[1].value != 1 or !isIntType(s_d[1]) or s_d[1].value != 1) {
                @compileError("GmemToSmemTiledCopy requires static contiguous K stride Int(1)");
            }

            const tile_rows = g_s[0].value;
            const tile_k = g_s[1].value;
            if (@rem(tile_k, vec_elems) != 0) {
                @compileError("GmemToSmemTiledCopy requires tile_k % vec_elems == 0");
            }
            const tile_k_vecs = @divExact(tile_k, vec_elems);
            if (@rem(tile_rows, thread_rows) != 0) {
                @compileError("GmemToSmemTiledCopy requires tile_rows % thread_rows == 0");
            }
            if (@rem(tile_k_vecs, thread_cols) != 0) {
                @compileError("GmemToSmemTiledCopy requires (tile_k / vec_elems) % thread_cols == 0");
            }
            return .{
                .tile_rows = tile_rows,
                .tile_k = tile_k,
                .iters_m = @divExact(tile_rows, thread_rows),
                .iters_k = @divExact(tile_k_vecs, thread_cols),
            };
        }

        pub const ThreadSlice = struct {
            tid: u32,

            /// Unpredicated full-tile 16B `cp.async` copy (caller guarantees full tile is backed in GMEM).
            pub fn copy(self: ThreadSlice, g_tile: anytype, s_tile: anytype) void {
                const spec = comptime validateTiles(@TypeOf(g_tile), @TypeOf(s_tile));
                const tAgA = g_tile.recast(u128).localPartition(ThreadLayout{}, self.tid);
                const tAsA = s_tile.recast(u128).localPartition(ThreadLayout{}, self.tid);

                inline for (0..spec.iters_m) |i| {
                    inline for (0..spec.iters_k) |j| {
                        const src: *const addrspace(.global) align(16) anyopaque = tAgA.ptrAt(.{ @as(u32, i), @as(u32, j) });
                        const dst = ptx.smemAddr(tAsA.ptrAt(.{ @as(u32, i), @as(u32, j) }));
                        ptx.cp_async.copy16(opts, dst, src);
                    }
                }
            }

            /// Predicated 16B `cp.async` copy with SMEM zero-fill.
            /// Avoids eager out-of-bounds GMEM pointer advancement before checking `pred`.
            pub fn copyZeroFill(
                self: ThreadSlice,
                g_tile: anytype,
                s_tile: anytype,
                valid_rows: u32,
                valid_k: u32,
            ) void {
                const spec = comptime validateTiles(@TypeOf(g_tile), @TypeOf(s_tile));
                std.debug.assert(valid_rows > 0 and valid_rows <= spec.tile_rows);
                std.debug.assert(valid_k > 0 and valid_k <= spec.tile_k);
                std.debug.assert(valid_k % vec_elems == 0);

                const g_vec = g_tile.recast(u128);
                const tAsA = s_tile.recast(u128).localPartition(ThreadLayout{}, self.tid);
                const thr_row, const thr_col = (ThreadLayout{}).getFlatCoord(@as(ThreadLayout.Index, self.tid));
                const valid_k_vecs: u32 = valid_k / vec_elems;

                inline for (0..spec.iters_m) |i| {
                    inline for (0..spec.iters_k) |j| {
                        const row: u32 = @intCast(thr_row + @as(ThreadLayout.Index, i) * thread_rows);
                        const vec_col: u32 = @intCast(thr_col + @as(ThreadLayout.Index, j) * thread_cols);
                        const pred = row < valid_rows and vec_col < valid_k_vecs;
                        const src: *const addrspace(.global) align(16) anyopaque =
                            if (pred) g_vec.ptrAt(.{ row, vec_col }) else &g_vec.ptr[0];
                        const dst = ptx.smemAddr(tAsA.ptrAt(.{ @as(u32, i), @as(u32, j) }));
                        ptx.cp_async.copy16ZeroFill(opts, dst, src, pred);
                    }
                }
            }
        };

        pub fn getThreadSlice(tid: u32) ThreadSlice {
            std.debug.assert(tid < num_threads);
            return .{ .tid = tid };
        }
    };
}

test "GmemToSmemTiledCopy flat thread layout metadata" {
    const CopyAB = GmemToSmemTiledCopy(
        .{ .cache = .cache_global, .prefetch = .l2_128b },
        layout_mod.StaticRowMajor(.{ 64, 4 }),
        8,
    );
    try std.testing.expectEqual(@as(u32, 256), CopyAB.num_threads);
    try std.testing.expectEqual(@as(u32, 17), CopyAB.getThreadSlice(17).tid);
}

test "GmemToSmemTiledCopy hierarchical thread layout count" {
    const HCopy = GmemToSmemTiledCopy(
        .{ .cache = .cache_always, .prefetch = .none },
        layout_mod.StaticRowMajor(.{ .{ 8, 8 }, 4 }),
        8,
    );
    try std.testing.expectEqual(@as(u32, 256), HCopy.num_threads);
}
