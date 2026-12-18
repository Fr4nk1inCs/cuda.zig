const std = @import("std");
const int = @import("int.zig");

const Int = int.Int;
const all = int.all;
const isIntType = int.isIntType;
const isAll = int.isAll;
const isTuple = int.isTuple;
const isRuntimeUInt = int.isRuntimeUInt;
const isStaticType = int.isStaticType;
const CanonicalTuple = int.CanonicalTuple;
const canonicalize = int.canonicalize;
const staticValue = int.staticValue;

const LayoutMarker = struct {};
pub fn isLayoutType(comptime T: type) bool {
    return switch (@typeInfo(T)) {
        .@"struct" => |s| !s.is_tuple and
            @hasDecl(T, "is_plain_layout") and
            T.is_plain_layout == LayoutMarker,
        else => false,
    };
}

fn assertDynamicExtentsPositive(shape: anytype) void {
    const S = @TypeOf(shape);
    if (comptime isIntType(S)) return;
    if (comptime isRuntimeUInt(S)) {
        std.debug.assert(shape > 0);
        return;
    }
    const len = @typeInfo(S).@"struct".field_types.len;
    inline for (0..len) |i| {
        assertDynamicExtentsPositive(shape[i]);
    }
}

fn validateTreeStructure(comptime S: type, comptime D: type) void {
    if (isTuple(S)) {
        if (!isTuple(D)) @compileError("Layout shape/stride structure mismatch");
        const s_types = @typeInfo(S).@"struct".field_types;
        const d_types = @typeInfo(D).@"struct".field_types;
        if (s_types.len != d_types.len) @compileError("Layout shape/stride rank mismatch");
        inline for (s_types, d_types) |ST, DT| {
            validateTreeStructure(ST, DT);
        }
        return;
    }
    if (isTuple(D)) @compileError("Layout shape/stride structure mismatch");
    if (isIntType(S)) {
        if (S.value < 1) @compileError("Layout static extent must be >= 1");
    } else if (!isRuntimeUInt(S)) {
        @compileError("Layout extent must be Int(v), u32, or u64");
    }
    if (isIntType(D)) {
        if (D.value < 0) @compileError("Layout static stride must be >= 0");
    } else if (!isRuntimeUInt(D)) {
        @compileError("Layout stride must be Int(v), u32, or u64");
    }
}

fn staticSizeOf(comptime S: type) comptime_int {
    if (isIntType(S)) return S.value;
    const types = @typeInfo(S).@"struct".field_types;
    var prod: comptime_int = 1;
    inline for (types) |FieldT| {
        prod *= staticSizeOf(FieldT);
    }
    return prod;
}

fn isCosizeStatic(comptime S: type, comptime D: type) bool {
    if (isTuple(S)) {
        const s_types = @typeInfo(S).@"struct".field_types;
        const d_types = @typeInfo(D).@"struct".field_types;
        inline for (s_types, d_types) |ST, DT| {
            if (!isCosizeStatic(ST, DT)) return false;
        }
        return true;
    }
    if (isIntType(S) and S.value == 1) return true;
    if (isIntType(D) and D.value == 0) return true;
    return isIntType(S) and isIntType(D);
}

fn staticMaxOffsetOf(comptime S: type, comptime D: type) comptime_int {
    if (isTuple(S)) {
        const s_types = @typeInfo(S).@"struct".field_types;
        const d_types = @typeInfo(D).@"struct".field_types;
        var acc: comptime_int = 0;
        inline for (s_types, d_types) |ST, DT| {
            acc += staticMaxOffsetOf(ST, DT);
        }
        return acc;
    }
    if (isIntType(S) and S.value == 1) return 0;
    if (isIntType(D) and D.value == 0) return 0;
    return (S.value - 1) * D.value;
}

fn needsU64Leaf(comptime T: type) bool {
    if (T == u64) return true;
    if (isIntType(T)) {
        if (T.value > std.math.maxInt(u64)) @compileError("Layout static leaf exceeds u64 range");
        return T.value > std.math.maxInt(u32);
    }
    if (isTuple(T)) {
        const types = @typeInfo(T).@"struct".field_types;
        inline for (types) |FieldT| {
            if (needsU64Leaf(FieldT)) return true;
        }
    }
    return false;
}

fn computeIndexType(comptime CS: type, comptime CD: type) type {
    var needs_u64 = needsU64Leaf(CS) or needsU64Leaf(CD);
    if (isStaticType(CS)) {
        const sz = staticSizeOf(CS);
        if (sz > std.math.maxInt(u64)) @compileError("Layout static size exceeds u64 range");
        if (sz > std.math.maxInt(u32)) needs_u64 = true;
    }
    if (isCosizeStatic(CS, CD)) {
        const csz = 1 + staticMaxOffsetOf(CS, CD);
        if (csz > std.math.maxInt(u64)) @compileError("Layout static cosize exceeds u64 range");
        if (csz > std.math.maxInt(u32)) needs_u64 = true;
    }
    return if (needs_u64) u64 else u32;
}

fn tupleRank(comptime T: type) usize {
    if (isTuple(T)) return @typeInfo(T).@"struct".field_types.len;
    return 1;
}

fn CoordType(comptime S: type, comptime Idx: type) type {
    if (!isTuple(S)) return Idx;
    const types = @typeInfo(S).@"struct".field_types;
    var out: [types.len]type = undefined;
    inline for (types, 0..) |FieldT, i| {
        out[i] = CoordType(FieldT, Idx);
    }
    return @Tuple(&out);
}

fn FlatCoordType(comptime S: type, comptime Idx: type) type {
    if (!isTuple(S)) return Idx;
    const len = @typeInfo(S).@"struct".field_types.len;
    return @Tuple(&@as([len]type, @splat(Idx)));
}

fn toIndex(comptime Idx: type, val: anytype) Idx {
    const T = @TypeOf(val);
    if (comptime isIntType(T)) {
        comptime {
            if (T.value < 0 or T.value > std.math.maxInt(Idx)) {
                @compileError("static Int coordinate/value out of Index range");
            }
        }
        return @intCast(T.value);
    }
    switch (@typeInfo(T)) {
        .comptime_int => {
            comptime {
                if (val < 0 or val > std.math.maxInt(Idx)) {
                    @compileError("comptime_int coordinate out of Index range");
                }
            }
            return @intCast(val);
        },
        .int => |info| {
            if (comptime info.signedness == .signed) {
                @compileError("coordinate must be an unsigned integer");
            }
            if (comptime info.bits > @bitSizeOf(Idx)) {
                std.debug.assert(val <= std.math.maxInt(Idx));
            }
            return @intCast(val);
        },
        else => @compileError("expected unsigned integer, Int(v){}, or comptime_int coordinate, got " ++ @typeName(T)),
    }
}

fn evalSizeRuntime(comptime Idx: type, shape: anytype) Idx {
    const S = @TypeOf(shape);
    if (comptime isIntType(S)) {
        comptime {
            if (S.value > std.math.maxInt(Idx)) @compileError("static extent exceeds Index range");
        }
        return @intCast(S.value);
    }
    if (comptime isRuntimeUInt(S)) {
        std.debug.assert(shape > 0);
        return @as(Idx, shape);
    }
    const len = @typeInfo(S).@"struct".field_types.len;
    var prod: Idx = 1;
    inline for (0..len) |i| {
        const sub = evalSizeRuntime(Idx, shape[i]);
        std.debug.assert(sub > 0);
        prod *= sub;
    }
    return prod;
}

fn evalMaxOffsetRuntime(comptime Idx: type, shape: anytype, stride: anytype) Idx {
    const S = @TypeOf(shape);
    const D = @TypeOf(stride);
    if (comptime isTuple(S)) {
        const len = @typeInfo(S).@"struct".field_types.len;
        var acc: Idx = 0;
        inline for (0..len) |i| {
            acc += evalMaxOffsetRuntime(Idx, shape[i], stride[i]);
        }
        return acc;
    }
    if (comptime isIntType(S) and S.value == 1) return 0;
    if (comptime isIntType(D) and D.value == 0) return 0;
    const s: Idx = evalSizeRuntime(Idx, shape);
    const d: Idx = toIndex(Idx, stride);
    return (s - 1) * d;
}

fn evalCrd2Idx(comptime Idx: type, shape: anytype, stride: anytype, coord: anytype) Idx {
    const S = @TypeOf(shape);
    const D = @TypeOf(stride);
    const C = @TypeOf(coord);

    if (comptime !isTuple(S)) {
        if (comptime isTuple(C)) @compileError("expected scalar coordinate for scalar layout mode");
        const c = toIndex(Idx, coord);
        if (comptime isIntType(S) and S.value == 1) {
            std.debug.assert(c == 0);
            return 0;
        }
        const s = evalSizeRuntime(Idx, shape);
        std.debug.assert(c < s);
        if (comptime isIntType(D)) {
            if (D.value == 0) return 0;
            if (D.value == 1) return c;
            return c * @as(Idx, @intCast(D.value));
        }
        return c * @as(Idx, stride);
    }

    const len = @typeInfo(S).@"struct".field_types.len;
    if (comptime isTuple(C)) {
        const c_len = @typeInfo(C).@"struct".field_types.len;
        if (comptime c_len != len) @compileError("coordinate rank mismatch");
        var acc: Idx = 0;
        inline for (0..len) |i| {
            acc += evalCrd2Idx(Idx, shape[i], stride[i], coord[i]);
        }
        return acc;
    } else {
        var rem: Idx = toIndex(Idx, coord);
        var acc: Idx = 0;
        inline for (0..len) |i| {
            const sub_coord: Idx = if (i + 1 < len) blk: {
                const sub_sz: Idx = evalSizeRuntime(Idx, shape[i]);
                std.debug.assert(sub_sz > 0);
                const c = rem % sub_sz;
                rem /= sub_sz;
                break :blk c;
            } else rem;
            acc += evalCrd2Idx(Idx, shape[i], stride[i], sub_coord);
        }
        return acc;
    }
}

fn evalUnpackCoord(comptime Idx: type, shape: anytype, idx: Idx) CoordType(@TypeOf(shape), Idx) {
    const S = @TypeOf(shape);
    if (comptime !isTuple(S)) return idx;
    const len = @typeInfo(S).@"struct".field_types.len;
    var out: CoordType(S, Idx) = undefined;
    var rem: Idx = idx;
    inline for (0..len) |i| {
        const sub_idx: Idx = if (i + 1 < len) blk: {
            const sub_sz: Idx = evalSizeRuntime(Idx, shape[i]);
            std.debug.assert(sub_sz > 0);
            const c = rem % sub_sz;
            rem /= sub_sz;
            break :blk c;
        } else rem;
        out[i] = evalUnpackCoord(Idx, shape[i], sub_idx);
    }
    return out;
}

fn validateBijectiveLeaf(comptime S: type, comptime D: type) void {
    if (isTuple(S)) {
        const s_types = @typeInfo(S).@"struct".field_types;
        const d_types = @typeInfo(D).@"struct".field_types;
        inline for (s_types, d_types) |ST, DT| {
            validateBijectiveLeaf(ST, DT);
        }
        return;
    }
    if (isIntType(D) and D.value == 0) {
        if (isIntType(S) and S.value > 1) {
            @compileError("getFlatCoord requires a bijective layout (broadcast stride 0 on extent > 1 is not allowed)");
        }
    }
}

fn RuntimeLeaf(comptime Idx: type) type {
    return struct { s: Idx, d: Idx };
}

fn collectRuntimeLeaves(comptime Idx: type, shape: anytype, stride: anytype, out: []RuntimeLeaf(Idx), cursor: *usize) void {
    const S = @TypeOf(shape);
    if (comptime isTuple(S)) {
        const len = @typeInfo(S).@"struct".field_types.len;
        inline for (0..len) |i| {
            collectRuntimeLeaves(Idx, shape[i], stride[i], out, cursor);
        }
        return;
    }
    const s = evalSizeRuntime(Idx, shape);
    const d: Idx = if (s == 1) 0 else toIndex(Idx, stride);
    out[cursor.*] = .{ .s = s, .d = d };
    cursor.* += 1;
}

fn assertCompactDynamicBijective(comptime Idx: type, shape: anytype, stride: anytype) void {
    const n = comptime countLeaves(@TypeOf(shape));
    var leaves: [n]RuntimeLeaf(Idx) = undefined;
    var cursor: usize = 0;
    collectRuntimeLeaves(Idx, shape, stride, &leaves, &cursor);

    var active: [n]RuntimeLeaf(Idx) = undefined;
    var active_len: usize = 0;
    for (leaves) |lf| {
        if (lf.s > 1) {
            active[active_len] = lf;
            active_len += 1;
        }
    }
    var i: usize = 1;
    while (i < active_len) : (i += 1) {
        const key = active[i];
        var j: usize = i;
        while (j > 0 and active[j - 1].d > key.d) : (j -= 1) {
            active[j] = active[j - 1];
        }
        active[j] = key;
    }
    var expected_stride: Idx = 1;
    for (active[0..active_len]) |lf| {
        std.debug.assert(lf.d == expected_stride);
        expected_stride *= lf.s;
    }
}

fn countLeaves(comptime T: type) usize {
    if (!isTuple(T)) return 1;
    const types = @typeInfo(T).@"struct".field_types;
    var n: usize = 0;
    inline for (types) |FieldT| {
        n += countLeaves(FieldT);
    }
    return n;
}

const StaticLeaf = struct { s: comptime_int, d: comptime_int };

fn collectStaticLeaves(comptime S: type, comptime D: type, comptime out: []StaticLeaf, comptime cursor: *usize) void {
    if (isTuple(S)) {
        const s_types = @typeInfo(S).@"struct".field_types;
        const d_types = @typeInfo(D).@"struct".field_types;
        inline for (s_types, d_types) |ST, DT| {
            collectStaticLeaves(ST, DT, out, cursor);
        }
        return;
    }
    out[cursor.*] = .{ .s = S.value, .d = D.value };
    cursor.* += 1;
}

fn validateCompactStaticBijective(comptime S: type, comptime D: type) void {
    validateBijectiveLeaf(S, D);
    if (!isStaticType(S) or !isStaticType(D)) return;
    const n = countLeaves(S);
    var leaves: [n]StaticLeaf = undefined;
    var cursor: usize = 0;
    collectStaticLeaves(S, D, &leaves, &cursor);

    var active: [n]StaticLeaf = undefined;
    var active_len: usize = 0;
    for (leaves) |lf| {
        if (lf.s > 1) {
            active[active_len] = lf;
            active_len += 1;
        }
    }
    var i: usize = 1;
    while (i < active_len) : (i += 1) {
        const key = active[i];
        var j: usize = i;
        while (j > 0 and active[j - 1].d > key.d) : (j -= 1) {
            active[j] = active[j - 1];
        }
        active[j] = key;
    }
    var expected_stride: comptime_int = 1;
    for (active[0..active_len]) |lf| {
        if (lf.d != expected_stride) {
            @compileError("getFlatCoord requires a compact bijective layout (non-contiguous or overlapping strides)");
        }
        expected_stride *= lf.s;
    }
}

/// Stride-aware inverse mapping `idx -> hierarchical coord`.
fn evalIdx2CrdStrided(comptime Idx: type, shape: anytype, stride: anytype, idx: Idx) CoordType(@TypeOf(shape), Idx) {
    const S = @TypeOf(shape);
    if (comptime isTuple(S)) {
        const len = @typeInfo(S).@"struct".field_types.len;
        var out: CoordType(S, Idx) = undefined;
        inline for (0..len) |i| {
            out[i] = evalIdx2CrdStrided(Idx, shape[i], stride[i], idx);
        }
        return out;
    }
    if (comptime isIntType(S) and S.value == 1) return 0;
    const s: Idx = evalSizeRuntime(Idx, shape);
    if (s == 1) return 0;
    const d: Idx = toIndex(Idx, stride);
    std.debug.assert(d > 0);
    return (idx / d) % s;
}

/// Packs a hierarchical sub-coordinate colexicographically into one `Idx`.
fn evalRepackFlat(comptime Idx: type, shape: anytype, coord: anytype) Idx {
    const S = @TypeOf(shape);
    if (comptime !isTuple(S)) return coord;
    const len = @typeInfo(S).@"struct".field_types.len;
    var acc: Idx = 0;
    var prod: Idx = 1;
    inline for (0..len) |i| {
        acc += evalRepackFlat(Idx, shape[i], coord[i]) * prod;
        if (i + 1 < len) {
            prod *= evalSizeRuntime(Idx, shape[i]);
        }
    }
    return acc;
}

fn evalGetFlatCoord(comptime Idx: type, shape: anytype, stride: anytype, idx: Idx) FlatCoordType(@TypeOf(shape), Idx) {
    const S = @TypeOf(shape);
    const hier = evalIdx2CrdStrided(Idx, shape, stride, idx);
    if (comptime !isTuple(S)) return hier;
    const len = @typeInfo(S).@"struct".field_types.len;
    var out: FlatCoordType(S, Idx) = undefined;
    inline for (0..len) |i| {
        out[i] = evalRepackFlat(Idx, shape[i], hier[i]);
    }
    return out;
}

// Slicing contract: `all` keeps a subtree intact as 1 mode, while a nested tuple
// `.{ .{ all, all }, all }` exposes and concatenates its surviving children.

fn countSliceOutputs(comptime S: type, comptime C: type) usize {
    if (isAll(C)) return 1;
    if (!isTuple(S)) {
        if (isTuple(C)) @compileError("expected scalar coordinate or cute.all for scalar layout mode");
        return 0;
    }
    if (!isTuple(C)) return 0;
    const s_types = @typeInfo(S).@"struct".field_types;
    const c_types = @typeInfo(C).@"struct".field_types;
    if (s_types.len != c_types.len) @compileError("slice coordinate rank mismatch");
    var n: usize = 0;
    inline for (s_types, c_types) |ST, CT| {
        n += countSliceOutputs(ST, CT);
    }
    return n;
}

fn collectSliceTypes(
    comptime S: type,
    comptime D: type,
    comptime C: type,
    comptime out_s: []type,
    comptime out_d: []type,
    comptime cursor: *usize,
) void {
    if (isAll(C)) {
        out_s[cursor.*] = S;
        out_d[cursor.*] = D;
        cursor.* += 1;
        return;
    }
    if (!isTuple(S) or !isTuple(C)) return;
    const s_types = @typeInfo(S).@"struct".field_types;
    const d_types = @typeInfo(D).@"struct".field_types;
    const c_types = @typeInfo(C).@"struct".field_types;
    inline for (s_types, d_types, c_types) |ST, DT, CT| {
        collectSliceTypes(ST, DT, CT, out_s, out_d, cursor);
    }
}

fn SlicePlanTypes(comptime CS: type, comptime CD: type, comptime C: type) struct { Shape: type, Stride: type } {
    @setEvalBranchQuota(10_000);
    const n = countSliceOutputs(CS, C);
    if (n == 0) {
        @compileError("sliceWithOffset requires at least one cute.all mode; use crd2idx for all-fixed coordinates");
    }
    var ks: [n]type = undefined;
    var kd: [n]type = undefined;
    var cursor: usize = 0;
    collectSliceTypes(CS, CD, C, &ks, &kd, &cursor);
    if (n == 1) return .{ .Shape = ks[0], .Stride = kd[0] };
    return .{ .Shape = @Tuple(&ks), .Stride = @Tuple(&kd) };
}

pub fn SliceWithOffsetReturn(comptime L: type, comptime C: type) type {
    return SliceResultType(L.Shape, L.Stride, C, L.Index);
}

fn SliceResultType(comptime CS: type, comptime CD: type, comptime C: type, comptime Idx: type) type {
    const plan = SlicePlanTypes(CS, CD, C);
    return struct {
        layout: Layout(plan.Shape, plan.Stride),
        offset: Idx,
    };
}

fn SliceLayoutType(comptime CS: type, comptime CD: type, comptime C: type) type {
    const plan = SlicePlanTypes(CS, CD, C);
    return Layout(plan.Shape, plan.Stride);
}

fn fillSliceOutputs(
    comptime Idx: type,
    comptime OutS: type,
    comptime OutD: type,
    comptime single: bool,
    comptime base_idx: usize,
    shape: anytype,
    stride: anytype,
    coord: anytype,
    out_s: *OutS,
    out_d: *OutD,
    off: *Idx,
) void {
    const S = @TypeOf(shape);
    const C = @TypeOf(coord);
    if (comptime isAll(C)) {
        if (comptime single) {
            out_s.* = shape;
            out_d.* = stride;
        } else {
            out_s.*[base_idx] = shape;
            out_d.*[base_idx] = stride;
        }
        return;
    }
    if (comptime !isTuple(S) or !isTuple(C)) {
        off.* += evalCrd2Idx(Idx, shape, stride, coord);
        return;
    }
    const s_types = @typeInfo(S).@"struct".field_types;
    const c_types = @typeInfo(C).@"struct".field_types;
    comptime var idx_acc: usize = base_idx;
    inline for (0..s_types.len) |i| {
        fillSliceOutputs(Idx, OutS, OutD, single, idx_acc, shape[i], stride[i], coord[i], out_s, out_d, off);
        idx_acc += comptime countSliceOutputs(s_types[i], c_types[i]);
    }
}

fn LayoutMethods(comptime Self: type, comptime CS: type, comptime CD: type) type {
    const Idx = computeIndexType(CS, CD);
    const SizeReturn = if (isStaticType(CS)) Int(staticSizeOf(CS)) else Idx;
    const CosizeReturn = if (isCosizeStatic(CS, CD)) Int(1 + staticMaxOffsetOf(CS, CD)) else Idx;

    return struct {
        fn size(self: Self) SizeReturn {
            if (comptime isStaticType(CS)) return .{};
            return evalSizeRuntime(Idx, self.shape);
        }

        fn cosize(self: Self) CosizeReturn {
            if (comptime isCosizeStatic(CS, CD)) return .{};
            return 1 + evalMaxOffsetRuntime(Idx, self.shape, self.stride);
        }

        fn crd2idx(self: Self, coord: anytype) Idx {
            return evalCrd2Idx(Idx, self.shape, self.stride, coord);
        }

        fn unpackCoord(self: Self, idx: Idx) CoordType(CS, Idx) {
            const sz: Idx = if (comptime isStaticType(CS)) @intCast(staticSizeOf(CS)) else self.size();
            std.debug.assert(idx < sz);
            return evalUnpackCoord(Idx, self.shape, idx);
        }

        fn getFlatCoord(self: Self, idx: Idx) FlatCoordType(CS, Idx) {
            comptime validateCompactStaticBijective(CS, CD);
            if (comptime !(isStaticType(CS) and isStaticType(CD))) {
                assertCompactDynamicBijective(Idx, self.shape, self.stride);
            }
            const sz: Idx = if (comptime isStaticType(CS)) @intCast(staticSizeOf(CS)) else self.size();
            std.debug.assert(idx < sz);
            return evalGetFlatCoord(Idx, self.shape, self.stride, idx);
        }

        fn mode(self: Self, comptime i: usize) ModeReturn(CS, CD, i) {
            @setEvalBranchQuota(10_000);
            comptime {
                if (i >= tupleRank(CS)) @compileError("Layout.mode index out of bounds");
            }
            if (comptime !isTuple(CS)) return self;
            return makeLayout(self.shape[i], self.stride[i]);
        }

        fn sliceWithOffset(self: Self, coord: anytype) SliceResultType(CS, CD, @TypeOf(coord), Idx) {
            const plan = comptime SlicePlanTypes(CS, CD, @TypeOf(coord));
            const n = comptime countSliceOutputs(CS, @TypeOf(coord));
            var out_s: plan.Shape = undefined;
            var out_d: plan.Stride = undefined;
            var off: Idx = 0;
            fillSliceOutputs(Idx, plan.Shape, plan.Stride, n == 1, 0, self.shape, self.stride, coord, &out_s, &out_d, &off);
            return .{
                .layout = .{ .shape = out_s, .stride = out_d },
                .offset = off,
            };
        }

        fn slice(self: Self, coord: anytype) SliceLayoutType(CS, CD, @TypeOf(coord)) {
            return self.sliceWithOffset(coord).layout;
        }
    };
}

fn ModeReturn(comptime CS: type, comptime CD: type, comptime i: usize) type {
    @setEvalBranchQuota(10_000);
    if (i >= tupleRank(CS)) @compileError("Layout.mode index out of bounds");
    if (!isTuple(CS)) return Layout(CS, CD);
    const s_types = @typeInfo(CS).@"struct".field_types;
    const d_types = @typeInfo(CD).@"struct".field_types;
    return Layout(s_types[i], d_types[i]);
}

fn LayoutImpl(comptime CS: type, comptime CD: type) type {
    comptime validateTreeStructure(CS, CD);
    const Idx = computeIndexType(CS, CD);
    const static_flag = isStaticType(CS) and isStaticType(CD);
    const r = tupleRank(CS);

    if (static_flag) {
        return struct {
            const Self = @This();
            const M = LayoutMethods(Self, CS, CD);

            pub const is_plain_layout = LayoutMarker;
            pub const Shape = CS;
            pub const Stride = CD;
            pub const Index = Idx;
            pub const rank: usize = r;
            pub const is_static: bool = true;

            shape: CS = staticValue(CS),
            stride: CD = staticValue(CD),

            pub const size = M.size;
            pub const cosize = M.cosize;
            pub const crd2idx = M.crd2idx;
            pub const unpackCoord = M.unpackCoord;
            pub const getFlatCoord = M.getFlatCoord;
            pub const mode = M.mode;
            pub const sliceWithOffset = M.sliceWithOffset;
            pub const slice = M.slice;
        };
    } else {
        return struct {
            const Self = @This();
            const M = LayoutMethods(Self, CS, CD);

            pub const is_plain_layout = LayoutMarker;
            pub const Shape = CS;
            pub const Stride = CD;
            pub const Index = Idx;
            pub const rank: usize = r;
            pub const is_static: bool = false;

            shape: CS,
            stride: CD,

            pub const size = M.size;
            pub const cosize = M.cosize;
            pub const crd2idx = M.crd2idx;
            pub const unpackCoord = M.unpackCoord;
            pub const getFlatCoord = M.getFlatCoord;
            pub const mode = M.mode;
            pub const sliceWithOffset = M.sliceWithOffset;
            pub const slice = M.slice;
        };
    }
}

/// Value-based layout canonicalized via `CanonicalTuple` so equivalent anonymous and rebuilt
/// tuples share type identity.
pub fn Layout(comptime ShapeType: type, comptime StrideType: type) type {
    @setEvalBranchQuota(10_000);
    const CS = CanonicalTuple(ShapeType);
    const CD = CanonicalTuple(StrideType);
    return LayoutImpl(CS, CD);
}

fn NormalizeStaticType(comptime x: anytype) type {
    const T = @TypeOf(x);
    if (isIntType(T)) return T;
    switch (@typeInfo(T)) {
        .comptime_int => return Int(x),
        .int => |info| {
            if (info.signedness == .signed) {
                @compileError("StaticLayout expects unsigned comptime integers or Int(v){}");
            }
            return Int(@as(comptime_int, x));
        },
        .@"struct" => |s| {
            if (!s.is_tuple) @compileError("StaticLayout expects integer or tuple");
            const len = s.field_types.len;
            if (len == 0) @compileError("empty tuple is not allowed in StaticLayout");
            if (len == 1) return NormalizeStaticType(x[0]);
            var child_types: [len]type = undefined;
            inline for (0..len) |i| {
                child_types[i] = NormalizeStaticType(x[i]);
            }
            return @Tuple(&child_types);
        },
        else => @compileError("StaticLayout expects comptime_int, unsigned int, Int(v){}, or tuple thereof"),
    }
}

fn StaticCompactStrideType(comptime S: type, comptime col_major: bool, comptime running: *comptime_int) type {
    if (isIntType(S)) {
        if (S.value < 1) @compileError("Layout static extent must be >= 1");
        if (S.value == 1) return Int(0);
        const d = running.*;
        running.* *= S.value;
        return Int(d);
    }
    const types = @typeInfo(S).@"struct".field_types;
    var out: [types.len]type = undefined;
    if (col_major) {
        inline for (0..types.len) |i| {
            out[i] = StaticCompactStrideType(types[i], true, running);
        }
    } else {
        inline for (0..types.len) |rev| {
            const i = types.len - 1 - rev;
            out[i] = StaticCompactStrideType(types[i], false, running);
        }
    }
    return @Tuple(&out);
}

pub fn StaticLayout(comptime shape: anytype, comptime stride: anytype) type {
    @setEvalBranchQuota(10_000);
    return Layout(NormalizeStaticType(shape), NormalizeStaticType(stride));
}

pub fn StaticColMajor(comptime shape: anytype) type {
    @setEvalBranchQuota(10_000);
    const CS = NormalizeStaticType(shape);
    comptime var running: comptime_int = 1;
    const CD = StaticCompactStrideType(CS, true, &running);
    return Layout(CS, CD);
}

pub fn StaticRowMajor(comptime shape: anytype) type {
    @setEvalBranchQuota(10_000);
    const CS = NormalizeStaticType(shape);
    comptime var running: comptime_int = 1;
    const CD = StaticCompactStrideType(CS, false, &running);
    return Layout(CS, CD);
}

pub fn makeLayout(shape: anytype, stride: anytype) Layout(@TypeOf(shape), @TypeOf(stride)) {
    const cs = canonicalize(shape);
    assertDynamicExtentsPositive(cs);
    return .{
        .shape = cs,
        .stride = canonicalize(stride),
    };
}

fn CompactStrideType(comptime CS: type, comptime Idx: type, comptime col_major: bool, comptime RunningT: *type) type {
    if (isIntType(CS)) {
        if (CS.value < 1) @compileError("Layout static extent must be >= 1");
        if (CS.value == 1) return Int(0);
        const D = RunningT.*;
        if (isIntType(D)) {
            const next = D.value * CS.value;
            if (next > std.math.maxInt(u64)) @compileError("compact stride product exceeds u64 range");
            RunningT.* = Int(next);
        } else {
            RunningT.* = Idx;
        }
        return D;
    }
    if (isRuntimeUInt(CS)) {
        const D = RunningT.*;
        RunningT.* = Idx;
        return D;
    }
    const types = @typeInfo(CS).@"struct".field_types;
    var out: [types.len]type = undefined;
    if (col_major) {
        inline for (0..types.len) |i| {
            out[i] = CompactStrideType(types[i], Idx, true, RunningT);
        }
    } else {
        inline for (0..types.len) |rev| {
            const i = types.len - 1 - rev;
            out[i] = CompactStrideType(types[i], Idx, false, RunningT);
        }
    }
    return @Tuple(&out);
}

fn MakeCompactReturn(comptime ShapeType: type, comptime col_major: bool) type {
    @setEvalBranchQuota(10_000);
    const CS = CanonicalTuple(ShapeType);
    const initial_idx = if (needsU64Leaf(CS) or (isStaticType(CS) and staticSizeOf(CS) > std.math.maxInt(u32))) u64 else u32;
    comptime var probe_running: type = Int(1);
    const ProbeCD = CompactStrideType(CS, initial_idx, col_major, &probe_running);
    const ProbeL = Layout(CS, ProbeCD);
    const FinalIdx = ProbeL.Index;
    comptime var final_running: type = Int(1);
    const FinalCD = CompactStrideType(CS, FinalIdx, col_major, &final_running);
    return Layout(CS, FinalCD);
}

fn evalCompactStride(
    comptime CS: type,
    comptime CD: type,
    comptime Idx: type,
    comptime col_major: bool,
    shape: CS,
    running: *Idx,
) CD {
    if (comptime isIntType(CS)) {
        if (comptime CS.value == 1) return .{};
        const d_val = running.*;
        running.* *= @as(Idx, @intCast(CS.value));
        if (comptime isIntType(CD)) return .{};
        return d_val;
    }
    if (comptime isRuntimeUInt(CS)) {
        std.debug.assert(shape > 0);
        const d_val = running.*;
        running.* *= @as(Idx, shape);
        if (comptime isIntType(CD)) return .{};
        return d_val;
    }
    const s_types = @typeInfo(CS).@"struct".field_types;
    const d_types = @typeInfo(CD).@"struct".field_types;
    var out: CD = undefined;
    if (comptime col_major) {
        inline for (0..s_types.len) |i| {
            out[i] = evalCompactStride(s_types[i], d_types[i], Idx, true, shape[i], running);
        }
    } else {
        inline for (0..s_types.len) |rev| {
            const i = s_types.len - 1 - rev;
            out[i] = evalCompactStride(s_types[i], d_types[i], Idx, false, shape[i], running);
        }
    }
    return out;
}

pub fn makeColMajor(shape: anytype) MakeCompactReturn(@TypeOf(shape), true) {
    const R = MakeCompactReturn(@TypeOf(shape), true);
    const cs = canonicalize(shape);
    var running: R.Index = 1;
    const cd = evalCompactStride(R.Shape, R.Stride, R.Index, true, cs, &running);
    return .{ .shape = cs, .stride = cd };
}

pub fn makeRowMajor(shape: anytype) MakeCompactReturn(@TypeOf(shape), false) {
    const R = MakeCompactReturn(@TypeOf(shape), false);
    const cs = canonicalize(shape);
    var running: R.Index = 1;
    const cd = evalCompactStride(R.Shape, R.Stride, R.Index, false, cs, &running);
    return .{ .shape = cs, .stride = cd };
}

test "StaticRowMajor and StaticColMajor metadata and indexing" {
    const R = StaticRowMajor(.{ 4, 8 });
    const C = StaticColMajor(.{ 4, 8 });
    try std.testing.expect(R.is_static);
    try std.testing.expectEqual(@as(usize, 0), @sizeOf(R));
    try std.testing.expectEqual(@as(usize, 2), R.rank);
    try std.testing.expect(R.Index == u32);
    try std.testing.expect(@TypeOf((R{}).size()) == Int(32));
    try std.testing.expect(@TypeOf((R{}).cosize()) == Int(32));

    const r = R{};
    const c = C{};
    for (0..4) |i| {
        for (0..8) |j| {
            try std.testing.expectEqual(@as(u32, @intCast(i * 8 + j)), r.crd2idx(.{ @as(u32, @intCast(i)), @as(u32, @intCast(j)) }));
            try std.testing.expectEqual(@as(u32, @intCast(i + j * 4)), c.crd2idx(.{ @as(u32, @intCast(i)), @as(u32, @intCast(j)) }));
        }
    }
}

test "StaticColMajor and StaticRowMajor emit stride 0 for static extent 1" {
    const C1 = StaticColMajor(.{ 1, 8 });
    try std.testing.expect(C1.Stride == @Tuple(&.{ Int(0), Int(1) }));
    const R1 = StaticRowMajor(.{ 8, 1 });
    try std.testing.expect(R1.Stride == @Tuple(&.{ Int(1), Int(0) }));
}

test "StaticColMajor and StaticRowMajor hierarchical strides" {
    const HCol = StaticColMajor(.{ .{ 4, 2 }, 8 });
    try std.testing.expect(HCol.Stride == @Tuple(&.{ @Tuple(&.{ Int(1), Int(4) }), Int(8) }));
    const HRow = StaticRowMajor(.{ .{ 4, 2 }, 8 });
    try std.testing.expect(HRow.Stride == @Tuple(&.{ @Tuple(&.{ Int(16), Int(8) }), Int(1) }));
}

test "StaticLayout unwraps singleton tuples and accepts typed comptime uints" {
    const U: u32 = 16;
    const S1 = StaticLayout(.{U}, .{Int(1){}});
    try std.testing.expect(S1.Shape == Int(16));
    try std.testing.expect(S1.Stride == Int(1));
}

test "dynamic makeLayout evaluation and canonical type identity" {
    var m: u32 = 64;
    var k: u32 = 32;
    _ = .{ &m, &k };

    const gA = makeLayout(.{ m, k }, .{ k, Int(1){} });
    try std.testing.expect(!@TypeOf(gA).is_static);
    try std.testing.expect(@TypeOf(gA).Index == u32);
    try std.testing.expectEqual(@as(u32, 64 * 32), gA.size());
    try std.testing.expectEqual(@as(u32, 64 * 32), gA.cosize());
    try std.testing.expectEqual(@as(u32, 5 * 32 + 7), gA.crd2idx(.{ 5, 7 }));

    const L_expl = Layout(@Tuple(&.{ u32, u32 }), @Tuple(&.{ u32, Int(1) }));
    try std.testing.expect(@TypeOf(gA) == L_expl);
}

test "makeColMajor retains running stride for runtime extent 1" {
    var one: u32 = 1;
    var eight: u32 = 8;
    _ = .{ &one, &eight };
    const dyn_col = makeColMajor(.{ one, eight });
    try std.testing.expectEqual(@as(u32, 1), dyn_col.stride[1]);
    try std.testing.expect(@TypeOf(dyn_col.stride[0]) == Int(1));
}

test "makeRowMajor widens intermediate products to u64" {
    var m64: u64 = 4;
    var n32: u32 = 100_000;
    var k32: u32 = 100_000;
    _ = .{ &m64, &n32, &k32 };
    const big = makeRowMajor(.{ m64, n32, k32 });
    try std.testing.expect(@TypeOf(big).Index == u64);
    try std.testing.expectEqual(@as(u64, 10_000_000_000), big.stride[0]);
    try std.testing.expectEqual(@as(u64, 100_000), big.stride[1]);
    try std.testing.expectEqual(@as(u64, 20_000_100_003), big.crd2idx(.{ 2, 1, 3 }));
}

test "StaticRowMajor widens Index to u64 when size exceeds u32" {
    const HugeStatic = StaticRowMajor(.{ 65536, 65536 });
    try std.testing.expect(HugeStatic.Index == u64);
    try std.testing.expect(@TypeOf((HugeStatic{}).size()) == Int(65536 * 65536));
}

test "makeColMajor and makeRowMajor widen dynamic strides to u64 after oversized static prefix" {
    var m32: u32 = 3;
    var n32_s: u32 = 5;
    _ = .{ &m32, &n32_s };
    const col_wide = makeColMajor(.{ Int(65536){}, Int(65536){}, m32, n32_s });
    try std.testing.expect(@TypeOf(col_wide).Index == u64);
    try std.testing.expect(@TypeOf(col_wide.stride[2]) == Int(65536 * 65536));
    try std.testing.expect(@TypeOf(col_wide.stride[3]) == u64);
    try std.testing.expectEqual(@as(u64, 3 * 65536 * 65536), col_wide.stride[3]);

    const row_wide = makeRowMajor(.{ m32, n32_s, Int(65536){}, Int(65536){} });
    try std.testing.expect(@TypeOf(row_wide).Index == u64);
    try std.testing.expect(@TypeOf(row_wide.stride[1]) == Int(65536 * 65536));
    try std.testing.expect(@TypeOf(row_wide.stride[0]) == u64);
    try std.testing.expectEqual(@as(u64, 5 * 65536 * 65536), row_wide.stride[0]);
}

test "broadcast layout size, cosize, and indexing" {
    const Bcast = StaticLayout(.{ 8, 4 }, .{ 1, 0 });
    try std.testing.expect(@TypeOf((Bcast{}).size()) == Int(32));
    try std.testing.expect(@TypeOf((Bcast{}).cosize()) == Int(8));
    try std.testing.expectEqual(@as(u32, 5), (Bcast{}).crd2idx(.{ 5, 3 }));

    var dyn_n: u32 = 16;
    _ = &dyn_n;
    const AllZero = makeLayout(.{ dyn_n, Int(4){} }, .{ Int(0){}, Int(0){} });
    try std.testing.expect(@TypeOf(AllZero.cosize()) == Int(1));
}

test "unpackCoord maps linear index colexicographically" {
    const H = StaticRowMajor(.{ .{ 4, 2 }, 8 }){};
    try std.testing.expectEqual(@as(u32, 0), H.unpackCoord(0)[0][0]);
    try std.testing.expectEqual(@as(u32, 1), H.unpackCoord(4)[0][1]);
    try std.testing.expectEqual(@as(u32, 2), H.unpackCoord(16)[1]);
}

test "getFlatCoord is bijective for hierarchical and row-major layouts" {
    const H = StaticRowMajor(.{ .{ 4, 2 }, 8 }){};
    try std.testing.expectEqual(.{ @as(u32, 4), @as(u32, 0) }, H.getFlatCoord(8));
    for (0..64) |idx| {
        const fc = H.getFlatCoord(@intCast(idx));
        try std.testing.expectEqual(@as(u32, @intCast(idx)), H.crd2idx(fc));
    }

    const Thr = StaticRowMajor(.{ 64, 4 }){};
    for (0..256) |tid| {
        const fc = Thr.getFlatCoord(@intCast(tid));
        try std.testing.expectEqual(@as(u32, @intCast(tid / 4)), fc[0]);
        try std.testing.expectEqual(@as(u32, @intCast(tid % 4)), fc[1]);
    }
}

test "getFlatCoord handles static and dynamic extent-1 modes with stride 0" {
    const Thr1 = StaticColMajor(.{ 1, 8 }){};
    for (0..8) |tid| {
        try std.testing.expectEqual(.{ @as(u32, 0), @as(u32, @intCast(tid)) }, Thr1.getFlatCoord(@intCast(tid)));
    }

    var dyn_one: u32 = 1;
    _ = &dyn_one;
    const dyn_thr = makeLayout(.{ dyn_one, Int(8){} }, .{ Int(0){}, Int(1){} });
    try std.testing.expectEqual(.{ @as(u32, 0), @as(u32, 5) }, dyn_thr.getFlatCoord(5));
}

test "Layout.mode extracts sub-layouts" {
    const H = StaticRowMajor(.{ .{ 4, 2 }, 8 }){};
    const m0 = H.mode(0);
    const m1 = H.mode(1);
    try std.testing.expectEqual(@as(u32, 24), m0.crd2idx(.{ 1, 1 }));
    try std.testing.expectEqual(@as(u32, 5), m1.crd2idx(5));
    try std.testing.expectEqual(@as(u32, 5), m1.mode(0).crd2idx(5));
}

test "sliceWithOffset slices stage mode and computes offset" {
    const SmemA = StaticLayout(.{ 128, 32, 4 }, .{ 32, 1, 128 * 32 }){};
    var stage: u32 = 2;
    _ = &stage;
    const sl = SmemA.sliceWithOffset(.{ all, all, stage });
    try std.testing.expect(@TypeOf(sl.layout) == StaticLayout(.{ 128, 32 }, .{ 32, 1 }));
    try std.testing.expectEqual(@as(u32, 2 * 128 * 32), sl.offset);
}

test "slice distinguishes bare all from nested all tuples" {
    const H = StaticRowMajor(.{ .{ 4, 2 }, 8 }){};
    const keep_sub = H.slice(.{ all, all });
    try std.testing.expect(@TypeOf(keep_sub) == StaticLayout(.{ .{ 4, 2 }, 8 }, .{ .{ 16, 8 }, 1 }));
    const flat_sub = H.slice(.{ .{ all, all }, all });
    try std.testing.expect(@TypeOf(flat_sub) == StaticLayout(.{ 4, 2, 8 }, .{ 16, 8, 1 }));
    try std.testing.expectEqual(@as(u32, 27), flat_sub.crd2idx(.{ 1, 1, 3 }));

    const nsl = H.sliceWithOffset(.{ .{ all, 1 }, all });
    try std.testing.expectEqual(@as(u32, 8), nsl.offset);
    try std.testing.expect(@TypeOf(nsl.layout) == StaticLayout(.{ 4, 8 }, .{ 16, 1 }));

    const single_sl = H.sliceWithOffset(.{ .{ 1, all }, 3 });
    try std.testing.expect(@TypeOf(single_sl.layout) == StaticLayout(2, 8));
    try std.testing.expectEqual(@as(u32, 19), single_sl.offset);
}

test "static singleton with huge stride evaluates coord 0 without u32 overflow" {
    const HugeSingleton = StaticLayout(1, 1 << 32){};
    try std.testing.expectEqual(@as(u32, 0), HugeSingleton.crd2idx(0));
}

test "sliceWithOffset preserves u64 offsets exceeding u32" {
    var big_row: u64 = 100_000;
    _ = &big_row;
    const big_l = makeLayout(.{ @as(u64, 200_000), Int(65536){} }, .{ @as(u64, 65536), Int(1){} });
    const big_sl = big_l.sliceWithOffset(.{ big_row, all });
    try std.testing.expectEqual(@as(u64, 100_000 * 65536), big_sl.offset);
}
