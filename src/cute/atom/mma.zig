const std = @import("std");
const ptx = @import("../../ptx.zig");
const int = @import("../int.zig");
const composed_mod = @import("../composed_layout.zig");
const tensor_mod = @import("../tensor.zig");

const isIntType = int.isIntType;
const isComposedLayout = composed_mod.isComposedLayout;
const isTensorType = tensor_mod.isTensorType;

fn InnerLayoutOf(comptime L: type) type {
    if (isComposedLayout(L)) return L.InnerType;
    return L;
}

/// Ampere `m16n8k16` FP32-accumulate MMA atom (`sm_80+`, `.f16` or `.bf16` inputs).
pub fn SM80_16x8x16(comptime elem_type: ptx.mma.ElemType) type {
    return struct {
        pub const M: u32 = 16;
        pub const N: u32 = 8;
        pub const K: u32 = 16;
        pub const FragmentA = [4]u32;
        pub const FragmentB = [2]u32;
        pub const FragmentC = [4]f32;

        pub fn call(a: FragmentA, b: FragmentB, c: FragmentC) FragmentC {
            return ptx.mma.m16n8k16(elem_type, elem_type, a, b, c);
        }

        /// Atom-local `(row, col)` offset within the `16x8` tile for `lane` (`0..31`)
        /// and comptime `reg_idx` (`0..3`, `@compileError` otherwise).
        pub fn cCoord(lane: u32, comptime reg_idx: usize) struct { u32, u32 } {
            comptime {
                if (reg_idx >= 4) {
                    @compileError("SM80_16x8x16.cCoord reg_idx must be in 0..3");
                }
            }
            std.debug.assert(lane < 32);
            const row: u32 = (lane >> 2) + 8 * @as(u32, @intCast(reg_idx >> 1));
            const col: u32 = 2 * (lane & 3) + @as(u32, @intCast(reg_idx & 1));
            return .{ row, col };
        }
    };
}

/// Concrete warp-tiled Ampere MMA (`warp_m * warp_n` warps over `tile_m x tile_n`).
/// Caller preconditions for `ldmatrixA`/`ldmatrixB`: 16B-aligned actual view base, backing
/// SMEM covering the swizzled extent, warp-convergent execution, and SMEM readiness/barriers.
pub fn TiledMma(
    comptime Atom: type,
    comptime warp_m: u32,
    comptime warp_n: u32,
    comptime tile_m: u32,
    comptime tile_n: u32,
) type {
    comptime {
        if (Atom != SM80_16x8x16(.f16) and Atom != SM80_16x8x16(.bf16)) {
            @compileError("TiledMma Atom must be SM80_16x8x16(.f16) or SM80_16x8x16(.bf16)");
        }
        if (warp_m == 0 or warp_n == 0 or tile_m == 0 or tile_n == 0) {
            @compileError("TiledMma warp_m, warp_n, tile_m, and tile_n must be > 0");
        }
        if (tile_m % (warp_m * Atom.M) != 0) {
            @compileError("TiledMma requires tile_m % (warp_m * Atom.M) == 0");
        }
        if (tile_n % (warp_n * Atom.N) != 0) {
            @compileError("TiledMma requires tile_n % (warp_n * Atom.N) == 0");
        }
    }

    return struct {
        pub const num_threads: u32 = warp_m * warp_n * 32;
        const warp_tile_m: u32 = tile_m / warp_m;
        const warp_tile_n: u32 = tile_n / warp_n;
        pub const m_iter: usize = tile_m / (warp_m * Atom.M);
        pub const n_iter: usize = tile_n / (warp_n * Atom.N);
        pub const FragmentA = [m_iter]Atom.FragmentA;
        pub const FragmentB = [n_iter]Atom.FragmentB;
        pub const FragmentC = [m_iter][n_iter]Atom.FragmentC;

        fn validateSmemStage(comptime SStage: type, comptime expected_rows: u32, comptime k_block: u32) void {
            if (!isTensorType(SStage)) {
                @compileError("TiledMma ldmatrix expects a Tensor s_stage, got " ++ @typeName(SStage));
            }
            const ptr_info = @typeInfo(SStage.PtrType).pointer;
            if (ptr_info.attrs.@"addrspace" != .shared) {
                @compileError("TiledMma ldmatrix s_stage must be in addrspace(.shared)");
            }
            if (@sizeOf(SStage.Elem) != 2) {
                @compileError("TiledMma ldmatrix requires 16-bit elements (@sizeOf(Elem) == 2)");
            }
            if (isComposedLayout(SStage.Layout)) {
                const Outer = SStage.Layout.OuterType;
                if (Outer.bits != 0 and Outer.base < 3) {
                    @compileError("TiledMma ldmatrix requires Swizzle with bits == 0 or base >= 3 (16B row preservation)");
                }
                const OffT = SStage.Layout.Offset;
                if (isIntType(OffT) and @rem(OffT.value, 8) != 0) {
                    @compileError("TiledMma ldmatrix requires ComposedLayout static offset divisible by 8 elements");
                }
            }
            const Inner = InnerLayoutOf(SStage.Layout);
            if (Inner.rank != 2) {
                @compileError("TiledMma ldmatrix requires a rank-2 SMEM stage layout");
            }
            const s_types = @typeInfo(Inner.Shape).@"struct".field_types;
            const d_types = @typeInfo(Inner.Stride).@"struct".field_types;
            if (!isIntType(s_types[0]) or !isIntType(s_types[1])) {
                @compileError("TiledMma ldmatrix requires static (rows, BK) SMEM stage shape");
            }
            if (s_types[0].value != expected_rows) {
                @compileError(std.fmt.comptimePrint(
                    "TiledMma ldmatrix expected {d} rows, got {d}",
                    .{ expected_rows, s_types[0].value },
                ));
            }
            const bk = s_types[1].value;
            if (@rem(bk, Atom.K) != 0) {
                @compileError("TiledMma ldmatrix requires BK % Atom.K == 0");
            }
            if (k_block >= @divExact(bk, Atom.K)) {
                @compileError("TiledMma ldmatrix k_block out of bounds for BK / Atom.K");
            }
            if (!isIntType(d_types[1]) or d_types[1].value != 1) {
                @compileError("TiledMma ldmatrix requires static contiguous K stride Int(1)");
            }
            if (isIntType(d_types[0]) and @rem(d_types[0].value, 8) != 0) {
                @compileError("TiledMma ldmatrix requires static row stride divisible by 8 elements");
            }
        }

        fn assertDynamicDivisibleBy8(s_stage: anytype) void {
            const L = @TypeOf(s_stage).Layout;
            if (comptime isComposedLayout(L)) {
                if (comptime !isIntType(L.Offset)) {
                    std.debug.assert(s_stage.layout.offset % 8 == 0);
                }
                const Inner = L.InnerType;
                const d_types = @typeInfo(Inner.Stride).@"struct".field_types;
                if (comptime !isIntType(d_types[0])) {
                    std.debug.assert(s_stage.layout.inner.stride[0] % 8 == 0);
                }
            } else {
                const d_types = @typeInfo(L.Stride).@"struct".field_types;
                if (comptime !isIntType(d_types[0])) {
                    std.debug.assert(s_stage.layout.stride[0] % 8 == 0);
                }
            }
        }

        pub const ThreadSlice = struct {
            warp_m_idx: u32,
            warp_n_idx: u32,
            lane: u32,

            /// Returns a zero-initialized accumulator fragment.
            pub fn makeFragmentC(_: ThreadSlice) FragmentC {
                const zero_atom: Atom.FragmentC = .{ 0.0, 0.0, 0.0, 0.0 };
                const zero_row: [n_iter]Atom.FragmentC = @splat(zero_atom);
                return @splat(zero_row);
            }

            /// CTA-relative `(row, col)` within `(tile_m, tile_n)` for `acc[m][n][reg_idx]`.
            pub fn cCoordCta(
                self: ThreadSlice,
                comptime m: usize,
                comptime n: usize,
                comptime reg_idx: usize,
            ) struct { u32, u32 } {
                comptime {
                    if (m >= m_iter) @compileError("TiledMma.cCoordCta m out of bounds");
                    if (n >= n_iter) @compileError("TiledMma.cCoordCta n out of bounds");
                    if (reg_idx >= 4) @compileError("TiledMma.cCoordCta reg_idx must be in 0..3");
                }
                const local_r, const local_c = Atom.cCoord(self.lane, reg_idx);
                const warp_m_off: u32 = self.warp_m_idx * warp_tile_m;
                const warp_n_off: u32 = self.warp_n_idx * warp_tile_n;
                return .{
                    warp_m_off + @as(u32, @intCast(m)) * Atom.M + local_r,
                    warp_n_off + @as(u32, @intCast(n)) * Atom.N + local_c,
                };
            }

            /// `TN` (`trans=false`) `ldmatrix.x4` for `A`.
            /// 8x8 matrix origins in register order: `(M,K) = (0,0), (8,0), (0,8), (8,8)`.
            pub fn ldmatrixA(self: ThreadSlice, sA_stage: anytype, comptime k_block: u32) FragmentA {
                comptime validateSmemStage(@TypeOf(sA_stage), tile_m, k_block);
                assertDynamicDivisibleBy8(sA_stage);

                const warp_m_off: u32 = self.warp_m_idx * warp_tile_m;
                const col: u32 = k_block * Atom.K + ((self.lane >> 4) << 3);
                var frag: FragmentA = undefined;
                inline for (0..m_iter) |m| {
                    const row: u32 = warp_m_off + @as(u32, @intCast(m)) * 16 + (self.lane & 15);
                    frag[m] = ptx.ldmatrix.load(.x4, false, ptx.smemAddr(sA_stage.ptrAt(.{ row, col })));
                }
                return frag;
            }

            /// `TN` (`trans=false`) `ldmatrix` for `B` (paired `.x4` + odd `n_iter` `.x2` tail).
            /// Paired `.x4` 8x8 origins: `(N,K) = (0,0), (0,8), (8,0), (8,8)`; `.x2` tail: `(0,0), (0,8)`.
            pub fn ldmatrixB(self: ThreadSlice, sB_stage: anytype, comptime k_block: u32) FragmentB {
                comptime validateSmemStage(@TypeOf(sB_stage), tile_n, k_block);
                assertDynamicDivisibleBy8(sB_stage);

                const warp_n_off: u32 = self.warp_n_idx * warp_tile_n;
                const col: u32 = k_block * Atom.K + (((self.lane >> 3) & 1) << 3);
                var frag: FragmentB = undefined;

                inline for (0..n_iter / 2) |n_pair| {
                    const row: u32 = warp_n_off + @as(u32, @intCast(n_pair)) * 16 + (self.lane & 7) + ((self.lane >> 4) << 3);
                    const regs = ptx.ldmatrix.load(.x4, false, ptx.smemAddr(sB_stage.ptrAt(.{ row, col })));
                    frag[n_pair * 2] = .{ regs[0], regs[1] };
                    frag[n_pair * 2 + 1] = .{ regs[2], regs[3] };
                }

                if (comptime n_iter % 2 == 1) {
                    const n_last: usize = n_iter - 1;
                    const row: u32 = warp_n_off + @as(u32, @intCast(n_last)) * 8 + (self.lane & 7);
                    frag[n_last] = ptx.ldmatrix.load(.x2, false, ptx.smemAddr(sB_stage.ptrAt(.{ row, col })));
                }

                return frag;
            }

            pub fn gemm(_: ThreadSlice, acc: *FragmentC, a: FragmentA, b: FragmentB) void {
                inline for (0..m_iter) |m| {
                    inline for (0..n_iter) |n| {
                        acc[m][n] = Atom.call(a[m], b[n], acc[m][n]);
                    }
                }
            }
        };

        pub fn getThreadSlice(tid: u32) ThreadSlice {
            std.debug.assert(tid < num_threads);
            const warp: u32 = tid >> 5;
            return .{
                .warp_m_idx = warp % warp_m,
                .warp_n_idx = warp / warp_m,
                .lane = tid & 31,
            };
        }
    };
}

test "SM80_16x8x16.cCoord is a bijection over 16x8 tile" {
    const Atom = SM80_16x8x16(.f16);
    var seen: [16][8]bool = @splat(@splat(false));

    for (0..32) |lane_u| {
        const lane: u32 = @intCast(lane_u);
        inline for (0..4) |reg_idx| {
            const r, const c = Atom.cCoord(lane, reg_idx);
            try std.testing.expect(r < 16 and c < 8);
            try std.testing.expect(!seen[r][c]);
            seen[r][c] = true;
        }
    }
    for (0..16) |r| {
        for (0..8) |c| {
            try std.testing.expect(seen[r][c]);
        }
    }
}

test "SM80_16x8x16.cCoord pairs adjacent even/odd columns for cvtF16x2" {
    const Atom = SM80_16x8x16(.f16);
    for (0..32) |lane_u| {
        const lane: u32 = @intCast(lane_u);
        const r0, const c0 = Atom.cCoord(lane, 0);
        const r1, const c1 = Atom.cCoord(lane, 1);
        const r2, const c2 = Atom.cCoord(lane, 2);
        const r3, const c3 = Atom.cCoord(lane, 3);
        try std.testing.expectEqual(r0, r1);
        try std.testing.expectEqual(c0 + 1, c1);
        try std.testing.expectEqual(@as(u32, 0), c0 & 1);
        try std.testing.expectEqual(r2, r3);
        try std.testing.expectEqual(c2 + 1, c3);
        try std.testing.expectEqual(@as(u32, 0), c2 & 1);
    }
}

test "TiledMma geometry and odd n_iter metadata" {
    const Mma = TiledMma(SM80_16x8x16(.f16), 2, 4, 128, 128);
    try std.testing.expectEqual(@as(u32, 256), Mma.num_threads);
    try std.testing.expectEqual(@as(usize, 4), Mma.m_iter);
    try std.testing.expectEqual(@as(usize, 4), Mma.n_iter);

    const OddMma = TiledMma(SM80_16x8x16(.bf16), 1, 1, 16, 24);
    try std.testing.expectEqual(@as(usize, 1), OddMma.m_iter);
    try std.testing.expectEqual(@as(usize, 3), OddMma.n_iter);
}

test "TiledMma.makeFragmentC zero-initializes all accumulator elements" {
    const Mma = TiledMma(SM80_16x8x16(.f16), 2, 4, 128, 128);
    const acc = Mma.getThreadSlice(0).makeFragmentC();
    for (acc) |row| {
        for (row) |atom_c| {
            for (atom_c) |val| try std.testing.expectEqual(@as(f32, 0.0), val);
        }
    }
}

test "TiledMma.cCoordCta is a bijection over 128x128 CTA tile" {
    const Mma = TiledMma(SM80_16x8x16(.f16), 2, 4, 128, 128);
    var seen: [128][128]bool = @splat(@splat(false));
    for (0..Mma.num_threads) |tid_u| {
        const sl = Mma.getThreadSlice(@intCast(tid_u));
        inline for (0..Mma.m_iter) |m| {
            inline for (0..Mma.n_iter) |n| {
                inline for (0..4) |r| {
                    const row, const col = sl.cCoordCta(m, n, r);
                    try std.testing.expect(row < 128 and col < 128);
                    try std.testing.expect(!seen[row][col]);
                    seen[row][col] = true;
                }
            }
        }
    }
    for (0..128) |r| {
        for (0..128) |c| {
            try std.testing.expect(seen[r][c]);
        }
    }
}
