const std = @import("std");

const SwizzleMarker = struct {};

pub fn isSwizzleType(comptime T: type) bool {
    return switch (@typeInfo(T)) {
        .@"struct" => |s| !s.is_tuple and
            @hasDecl(T, "is_swizzle") and
            T.is_swizzle == SwizzleMarker,
        else => false,
    };
}

fn validateOffsetType(comptime T: type) void {
    if (T != u32 and T != u64) {
        @compileError("Swizzle.apply expects u32 or u64 offset, got " ++ @typeName(T));
    }
}

/// XOR bit swizzle: `off ^ shift(off & yyy_mask, S)` on `u32` or `u64` offsets.
/// Upper 32 bits of `u64` pass through untouched.
pub fn Swizzle(comptime B: u5, comptime M: u5, comptime S: i8) type {
    if (B == 0) {
        return struct {
            pub const is_swizzle = SwizzleMarker;
            pub const bits: u5 = 0;
            pub const base: u5 = M;
            pub const shift: i8 = S;
            pub const bit_mask: u32 = 0;
            pub const yyy_mask: u32 = 0;
            pub const zzz_mask: u32 = 0;

            pub fn apply(offset: anytype) @TypeOf(offset) {
                comptime validateOffsetType(@TypeOf(offset));
                return offset;
            }
        };
    }

    const abs_s: usize = @abs(S);
    if (abs_s < B) {
        @compileError("Swizzle requires |S| >= B");
    }
    if (@as(usize, M) + abs_s + @as(usize, B) > 32) {
        @compileError("Swizzle bit range (M + |S| + B) must not exceed 32 bits");
    }

    const pos_s: u5 = if (S > 0) @intCast(S) else 0;
    const neg_s: u5 = if (S < 0) @intCast(abs_s) else 0;

    return struct {
        pub const is_swizzle = SwizzleMarker;
        pub const bits: u5 = B;
        pub const base: u5 = M;
        pub const shift: i8 = S;

        pub const bit_mask: u32 = (@as(u32, 1) << B) - 1;
        pub const yyy_mask: u32 = bit_mask << (M + pos_s);
        pub const zzz_mask: u32 = bit_mask << (M + neg_s);

        pub fn apply(offset: anytype) @TypeOf(offset) {
            const T = @TypeOf(offset);
            comptime validateOffsetType(T);
            const masked: T = offset & @as(T, yyy_mask);
            if (S >= 0) {
                return offset ^ (masked >> pos_s);
            } else {
                return offset ^ (masked << neg_s);
            }
        }
    };
}

fn log2Pow2(comptime n: comptime_int) comptime_int {
    if (n <= 0 or (n & (n - 1)) != 0) {
        @compileError("Swizzle upcast/downcast factor n must be a positive power of two");
    }
    var k: comptime_int = 0;
    var v: comptime_int = n;
    while (v > 1) : (v >>= 1) {
        k += 1;
    }
    return k;
}

/// Upcasts `Swizzle(B, M, S)` by positive power-of-two `n` (`M - log2(n)`).
pub fn UpcastSwizzle(comptime Swiz: type, comptime n: comptime_int) type {
    if (!isSwizzleType(Swiz)) @compileError("UpcastSwizzle expects a Swizzle type");
    const k = log2Pow2(n);
    if (Swiz.bits == 0) {
        const new_m: u5 = if (@as(comptime_int, Swiz.base) >= k) @intCast(@as(comptime_int, Swiz.base) - k) else 0;
        return Swizzle(0, new_m, Swiz.shift);
    }
    if (k > Swiz.base) {
        @compileError("UpcastSwizzle requires log2(n) <= Swizzle.base for non-trivial swizzles");
    }
    return Swizzle(Swiz.bits, @intCast(@as(comptime_int, Swiz.base) - k), Swiz.shift);
}

/// Downcasts `Swizzle(B, M, S)` by positive power-of-two `n` (`M + log2(n)`).
pub fn DowncastSwizzle(comptime Swiz: type, comptime n: comptime_int) type {
    if (!isSwizzleType(Swiz)) @compileError("DowncastSwizzle expects a Swizzle type");
    const k = log2Pow2(n);
    const new_m: comptime_int = @as(comptime_int, Swiz.base) + k;
    if (new_m > 31) {
        @compileError("DowncastSwizzle base exceeds u5 range (31)");
    }
    return Swizzle(Swiz.bits, @intCast(new_m), Swiz.shift);
}

test "Swizzle is an involution for positive/negative shift and identity for B == 0" {
    const SPos = Swizzle(3, 3, 3);
    const SNeg = Swizzle(2, 3, -3);
    const SId = Swizzle(0, 16, 16);

    for (0..4096) |i| {
        const x: u32 = @intCast(i);
        try std.testing.expectEqual(x, SPos.apply(SPos.apply(x)));
        try std.testing.expectEqual(x, SNeg.apply(SNeg.apply(x)));
        try std.testing.expectEqual(x, SId.apply(x));
    }
}

test "Swizzle preserves upper 32 bits of u64 offsets" {
    const SPos = Swizzle(3, 3, 3);
    const SNeg = Swizzle(2, 3, -3);
    const SId = Swizzle(0, 16, 16);
    const hi: u64 = 0xDEAD_BEEF_0000_0000;

    const x64: u64 = hi | 0x0123;
    const sw64 = SPos.apply(x64);
    try std.testing.expectEqual(hi | @as(u64, SPos.apply(@as(u32, 0x0123))), sw64);
    try std.testing.expectEqual(x64, SPos.apply(sw64));
    try std.testing.expectEqual(x64, SId.apply(x64));

    const neg_in: u64 = hi | 0x18;
    const neg_out = SNeg.apply(neg_in);
    try std.testing.expectEqual(hi | 0xD8, neg_out);
    try std.testing.expectEqual(neg_in, SNeg.apply(neg_out));
}

test "UpcastSwizzle and DowncastSwizzle round-trip and match element-level swizzle" {
    const S = Swizzle(3, 3, 3);
    const SU = UpcastSwizzle(S, 8);
    try std.testing.expect(SU == Swizzle(3, 0, 3));
    try std.testing.expect(DowncastSwizzle(SU, 8) == S);

    for (0..512) |vec_i| {
        const v: u32 = @intCast(vec_i);
        try std.testing.expectEqual(S.apply(v * 8) / 8, SU.apply(v));
    }
}

test "UpcastSwizzle clamps base to 0 when B == 0" {
    const Z = Swizzle(0, 1, 3);
    try std.testing.expect(UpcastSwizzle(Z, 8) == Swizzle(0, 0, 3));
    try std.testing.expect(DowncastSwizzle(Z, 4) == Swizzle(0, 3, 3));
}
