const std = @import("std");
const int = @import("int.zig");
const layout_mod = @import("layout.zig");
const swizzle_mod = @import("swizzle.zig");

const Int = int.Int;
const isIntType = int.isIntType;
const isRuntimeUInt = int.isRuntimeUInt;
const isLayoutType = layout_mod.isLayoutType;
const isSwizzleType = swizzle_mod.isSwizzleType;

const ComposedMarker = struct {};

pub fn isComposedLayout(comptime T: type) bool {
    return switch (@typeInfo(T)) {
        .@"struct" => |s| !s.is_tuple and
            @hasDecl(T, "is_composed_layout") and
            T.is_composed_layout == ComposedMarker,
        else => false,
    };
}

fn validateOffsetType(comptime OffsetType: type) void {
    if (OffsetType == comptime_int) {
        @compileError("raw comptime_int is not allowed for ComposedLayout offset; use Int(v){} for static or @as(u32, v) for dynamic");
    }
    if (isIntType(OffsetType)) {
        if (OffsetType.value < 0 or OffsetType.value > std.math.maxInt(u64)) {
            @compileError("ComposedLayout static offset must be in 0..maxInt(u64)");
        }
        return;
    }
    if (isRuntimeUInt(OffsetType)) return;
    @compileError("ComposedLayout offset must be Int(v), u32, or u64, got " ++ @typeName(OffsetType));
}

fn computeIndexType(comptime OffsetType: type, comptime Inner: type) type {
    var needs_u64 = (OffsetType == u64) or (Inner.Index == u64);
    if (isIntType(OffsetType)) {
        if (OffsetType.value > std.math.maxInt(u32)) needs_u64 = true;
        const InnerCosizeT = @TypeOf(@as(Inner, undefined).cosize());
        if (isIntType(InnerCosizeT)) {
            const max_pre = OffsetType.value + InnerCosizeT.value - 1;
            if (max_pre > std.math.maxInt(u64)) {
                @compileError("ComposedLayout static max pre-swizzle offset exceeds u64 range");
            }
            if (max_pre > std.math.maxInt(u32)) needs_u64 = true;
        }
    }
    return if (needs_u64) u64 else u32;
}

fn SumOffsetType(comptime A: type, comptime B: type, comptime W: type) type {
    if (isIntType(A) and isIntType(B)) {
        const s = A.value + B.value;
        if (s > std.math.maxInt(u64)) @compileError("ComposedLayout absorbed static offset exceeds u64 range");
        return Int(s);
    }
    if (isIntType(A) and A.value == 0) {
        if (W == u64 and B == u32) return u64;
        return B;
    }
    if (isIntType(B) and B.value == 0) {
        if (W == u64 and A == u32) return u64;
        return A;
    }
    return W;
}

fn evalSumOffset(comptime W: type, a: anytype, b: anytype) SumOffsetType(@TypeOf(a), @TypeOf(b), W) {
    const A = @TypeOf(a);
    const B = @TypeOf(b);
    const R = SumOffsetType(A, B, W);
    if (comptime isIntType(R)) return .{};
    if (comptime isIntType(A) and A.value == 0) return @as(R, b);
    if (comptime isIntType(B) and B.value == 0) return @as(R, a);
    const lhs: W = if (comptime isIntType(A)) @intCast(A.value) else @as(W, a);
    const rhs: W = if (comptime isIntType(B)) @intCast(B.value) else @as(W, b);
    std.debug.assert(lhs <= std.math.maxInt(W) - rhs);
    return lhs + rhs;
}

pub fn AbsorbPlan(comptime Composed: type, comptime InnerResult: type) type {
    @setEvalBranchQuota(20_000);
    if (!isComposedLayout(Composed)) @compileError("absorb expects a ComposedLayout");
    const NewInner = @FieldType(InnerResult, "layout");
    const DeltaT = @FieldType(InnerResult, "offset");
    const W = if (Composed.Index == u64 or NewInner.Index == u64 or DeltaT == u64 or
        (isIntType(DeltaT) and DeltaT.value > std.math.maxInt(u32)) or
        (isIntType(Composed.Offset) and isIntType(DeltaT) and (Composed.Offset.value + DeltaT.value) > std.math.maxInt(u32)))
        u64
    else
        u32;
    const NewOffT = SumOffsetType(Composed.Offset, DeltaT, W);
    const NewComposed = ComposedLayout(Composed.OuterType, NewOffT, NewInner);
    return struct {
        pub const Out = struct {
            layout: NewComposed,
            offset: Int(0),
        };
        pub fn apply(composed: Composed, r: InnerResult) Out {
            return .{
                .layout = makeComposedLayout(
                    Composed.OuterType,
                    evalSumOffset(W, composed.offset, r.offset),
                    r.layout,
                ),
                .offset = .{},
            };
        }
    };
}

fn ComposedMethods(comptime Self: type, comptime Outer: type, comptime OffsetType: type, comptime Inner: type) type {
    const Idx = computeIndexType(OffsetType, Inner);
    const SizeT = @TypeOf(@as(Inner, undefined).size());
    const CosizeT = @TypeOf(@as(Inner, undefined).cosize());

    return struct {
        fn size(self: Self) SizeT {
            return self.inner.size();
        }

        /// Backing storage must cover all reachable swizzled addresses relative to the base
        /// (for `B > 0`, rounding `offset + inner.cosize()` up to a multiple of `2^(M + |S| + B)` suffices).
        fn cosize(self: Self) CosizeT {
            return self.inner.cosize();
        }

        fn crd2idx(self: Self, coord: anytype) Idx {
            const inner_off: Idx = @as(Idx, self.inner.crd2idx(coord));
            const pre: Idx = if (comptime isIntType(OffsetType)) blk: {
                if (comptime OffsetType.value == 0) break :blk inner_off;
                const off_val: Idx = @intCast(OffsetType.value);
                std.debug.assert(off_val <= std.math.maxInt(Idx) - inner_off);
                break :blk off_val + inner_off;
            } else blk: {
                const off_val: Idx = @as(Idx, self.offset);
                std.debug.assert(off_val <= std.math.maxInt(Idx) - inner_off);
                break :blk off_val + inner_off;
            };
            return Outer.apply(pre);
        }

        fn sliceWithOffset(
            self: Self,
            coord: anytype,
        ) AbsorbPlan(Self, layout_mod.SliceWithOffsetReturn(Inner, @TypeOf(coord))).Out {
            // Absorb slice displacement into `offset` so the swizzle base pointer never moves.
            const r = self.inner.sliceWithOffset(coord);
            return AbsorbPlan(Self, @TypeOf(r)).apply(self, r);
        }

        fn slice(
            self: Self,
            coord: anytype,
        ) @FieldType(AbsorbPlan(Self, layout_mod.SliceWithOffsetReturn(Inner, @TypeOf(coord))).Out, "layout") {
            return self.sliceWithOffset(coord).layout;
        }
    };
}

/// `(Outer o Offset o Inner)(c) = Outer.apply(offset + inner.crd2idx(c))`.
pub fn ComposedLayout(comptime Outer: type, comptime OffsetType: type, comptime Inner: type) type {
    @setEvalBranchQuota(20_000);
    if (!isSwizzleType(Outer)) {
        @compileError("ComposedLayout Outer must be a Swizzle(B, M, S), got " ++ @typeName(Outer));
    }
    validateOffsetType(OffsetType);
    if (!isLayoutType(Inner)) {
        @compileError("ComposedLayout Inner must be a plain Layout (nested ComposedLayout is not supported), got " ++ @typeName(Inner));
    }

    const Idx = computeIndexType(OffsetType, Inner);
    const static_flag = isIntType(OffsetType) and Inner.is_static;

    if (static_flag) {
        return struct {
            const Self = @This();
            const M = ComposedMethods(Self, Outer, OffsetType, Inner);

            pub const is_composed_layout = ComposedMarker;
            pub const OuterType = Outer;
            pub const Offset = OffsetType;
            pub const InnerType = Inner;
            pub const Index = Idx;
            pub const rank: usize = Inner.rank;
            pub const is_static: bool = true;

            offset: OffsetType = .{},
            inner: Inner = .{},

            pub const size = M.size;
            pub const cosize = M.cosize;
            pub const crd2idx = M.crd2idx;
            pub const sliceWithOffset = M.sliceWithOffset;
            pub const slice = M.slice;
        };
    } else {
        return struct {
            const Self = @This();
            const M = ComposedMethods(Self, Outer, OffsetType, Inner);

            pub const is_composed_layout = ComposedMarker;
            pub const OuterType = Outer;
            pub const Offset = OffsetType;
            pub const InnerType = Inner;
            pub const Index = Idx;
            pub const rank: usize = Inner.rank;
            pub const is_static: bool = false;

            offset: OffsetType,
            inner: Inner,

            pub const size = M.size;
            pub const cosize = M.cosize;
            pub const crd2idx = M.crd2idx;
            pub const sliceWithOffset = M.sliceWithOffset;
            pub const slice = M.slice;
        };
    }
}

pub fn makeComposedLayout(
    comptime Outer: type,
    offset: anytype,
    inner: anytype,
) ComposedLayout(Outer, @TypeOf(offset), @TypeOf(inner)) {
    return .{
        .offset = offset,
        .inner = inner,
    };
}

test "ComposedLayout static metadata and swizzled indexing" {
    const Sw = swizzle_mod.Swizzle(3, 3, 3);
    const SmemA = layout_mod.StaticLayout(.{ 128, 32, 4 }, .{ 32, 1, 128 * 32 });
    const sA = makeComposedLayout(Sw, Int(0){}, SmemA{});

    try std.testing.expect(@TypeOf(sA).is_static);
    try std.testing.expectEqual(@as(usize, 0), @sizeOf(@TypeOf(sA)));
    try std.testing.expectEqual(@as(usize, 3), @TypeOf(sA).rank);
    try std.testing.expect(@TypeOf(sA.size()) == Int(128 * 32 * 4));
    try std.testing.expect(@TypeOf(sA.cosize()) == Int(128 * 32 * 4));

    // Swizzle(3,3,3) on row 2, col 0 (linear 64): 64 ^ (64 >> 3) = 72.
    try std.testing.expectEqual(@as(u32, 72), sA.crd2idx(.{ 2, 0, 0 }));
}

test "ComposedLayout.sliceWithOffset absorbs runtime stage offset with zero displacement" {
    const Sw = swizzle_mod.Swizzle(3, 3, 3);
    const SmemA = layout_mod.StaticLayout(.{ 128, 32, 4 }, .{ 32, 1, 128 * 32 });
    const sA = makeComposedLayout(Sw, Int(0){}, SmemA{});

    var stage: u32 = 2;
    _ = &stage;
    const sl = sA.sliceWithOffset(.{ int.all, int.all, stage });
    try std.testing.expect(@TypeOf(sl.offset) == Int(0));
    try std.testing.expect(!@TypeOf(sl.layout).is_static);
    try std.testing.expectEqual(@as(u32, 2 * 128 * 32), sl.layout.offset);

    for (0..16) |r| {
        for (0..32) |c| {
            const ru: u32 = @intCast(r);
            const cu: u32 = @intCast(c);
            try std.testing.expectEqual(sA.crd2idx(.{ ru, cu, stage }), sl.layout.crd2idx(.{ ru, cu }));
        }
    }
}

test "ComposedLayout widens Index to u64 when offset + cosize exceeds u32" {
    const Sw = swizzle_mod.Swizzle(3, 3, 3);
    const BigOff = makeComposedLayout(Sw, Int(std.math.maxInt(u32)){}, layout_mod.StaticRowMajor(.{ 4, 8 }){});
    try std.testing.expect(@TypeOf(BigOff).Index == u64);
    try std.testing.expectEqual(Sw.apply(@as(u64, std.math.maxInt(u32)) + 9), BigOff.crd2idx(.{ 1, 1 }));
}
