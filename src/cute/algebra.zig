const std = @import("std");
const int = @import("int.zig");
const layout_mod = @import("layout.zig");

const Int = int.Int;
const isIntType = int.isIntType;
const isTuple = int.isTuple;
const isRuntimeUInt = int.isRuntimeUInt;
const isScalarInt = int.isScalarInt;
const isLayoutType = layout_mod.isLayoutType;
const Layout = layout_mod.Layout;

fn MulType(comptime Idx: type, comptime A: type, comptime B: type) type {
    if (isIntType(A) and A.value == 0) return Int(0);
    if (isIntType(B) and B.value == 0) return Int(0);
    if (isIntType(A) and isIntType(B)) {
        const prod = A.value * B.value;
        if (prod > std.math.maxInt(u64)) @compileError("algebra static product exceeds u64 range");
        return Int(prod);
    }
    if (isIntType(A) and A.value == 1) return B;
    if (isIntType(B) and B.value == 1) return A;
    return Idx;
}

fn evalMul(comptime Idx: type, a: anytype, b: anytype) MulType(Idx, @TypeOf(a), @TypeOf(b)) {
    const A = @TypeOf(a);
    const B = @TypeOf(b);
    const R = MulType(Idx, A, B);
    if (comptime isIntType(R)) return .{};
    if (comptime isIntType(A) and A.value == 1) return b;
    if (comptime isIntType(B) and B.value == 1) return a;
    const lhs: Idx = if (comptime isIntType(A)) @intCast(A.value) else @as(Idx, a);
    const rhs: Idx = if (comptime isIntType(B)) @intCast(B.value) else @as(Idx, b);
    return lhs * rhs;
}

fn countFlatLeaves(comptime T: type) usize {
    if (!isTuple(T)) return 1;
    const types = @typeInfo(T).@"struct".field_types;
    var n: usize = 0;
    inline for (types) |FieldT| {
        n += countFlatLeaves(FieldT);
    }
    return n;
}

fn collectFlatTypes(comptime T: type, comptime out: []type, comptime cursor: *usize) void {
    if (!isTuple(T)) {
        out[cursor.*] = T;
        cursor.* += 1;
        return;
    }
    const types = @typeInfo(T).@"struct".field_types;
    inline for (types) |FieldT| {
        collectFlatTypes(FieldT, out, cursor);
    }
}

fn FlatTupleType(comptime T: type) type {
    const n = countFlatLeaves(T);
    var types: [n]type = undefined;
    var cursor: usize = 0;
    collectFlatTypes(T, &types, &cursor);
    return @Tuple(&types);
}

fn fillFlatValues(comptime Out: type, comptime base_idx: usize, val: anytype, out: *Out) void {
    const T = @TypeOf(val);
    if (comptime !isTuple(T)) {
        out.*[base_idx] = val;
        return;
    }
    const types = @typeInfo(T).@"struct".field_types;
    comptime var idx_acc: usize = base_idx;
    inline for (0..types.len) |i| {
        fillFlatValues(Out, idx_acc, val[i], out);
        idx_acc += comptime countFlatLeaves(types[i]);
    }
}

fn flattenValues(val: anytype) FlatTupleType(@TypeOf(val)) {
    const Out = FlatTupleType(@TypeOf(val));
    var out: Out = undefined;
    fillFlatValues(Out, 0, val, &out);
    return out;
}

fn unwrapOrTuple(comptime types: []const type) type {
    if (types.len == 1) return types[0];
    return @Tuple(types);
}

fn CoalescePlanImpl(comptime L: type, comptime preserve_tail_unit: bool) type {
    @setEvalBranchQuota(20_000);
    if (!isLayoutType(L)) {
        @compileError("coalesce expects a plain Layout, got " ++ @typeName(L));
    }

    const R = countFlatLeaves(L.Shape);
    const Idx = L.Index;

    const FlatS = FlatTupleType(L.Shape);
    const FlatD = FlatTupleType(L.Stride);
    const flat_s_types = @typeInfo(FlatS).@"struct".field_types;
    const flat_d_types = @typeInfo(FlatD).@"struct".field_types;

    // Right-to-left merge group spanning flat modes `start..end` (`start` supplies the group stride).
    const Group = struct {
        S: type,
        D: type,
        start: usize,
        end: usize,
    };

    const plan = comptime blk: {
        // Built right-to-left in reverse order (groups_rev[count - 1] is the current leftmost group).
        var groups_rev: [R]Group = undefined;
        var count: usize = 1;
        groups_rev[0] = .{
            .S = flat_s_types[R - 1],
            .D = flat_d_types[R - 1],
            .start = R - 1,
            .end = R,
        };

        var k: usize = 0;
        while (k < R - 1) : (k += 1) {
            const i = R - 2 - k;
            const s_i = flat_s_types[i];
            const d_i = flat_d_types[i];

            if (isIntType(s_i) and s_i.value == 1) continue;

            const cur = &groups_rev[count - 1];
            if (!preserve_tail_unit and count == 1 and isIntType(cur.S) and cur.S.value == 1) {
                cur.* = .{ .S = s_i, .D = d_i, .start = i, .end = i + 1 };
                continue;
            }

            const both_zero_stride = isIntType(d_i) and d_i.value == 0 and isIntType(cur.D) and cur.D.value == 0;
            const static_contiguous = isIntType(s_i) and isIntType(d_i) and isIntType(cur.D) and (s_i.value * d_i.value == cur.D.value);
            if (isIntType(cur.S) and (both_zero_stride or static_contiguous)) {
                cur.S = MulType(Idx, s_i, cur.S);
                cur.D = d_i;
                cur.start = i;
                continue;
            }

            groups_rev[count] = .{ .S = s_i, .D = d_i, .start = i, .end = i + 1 };
            count += 1;
        }

        const all_unit = (!preserve_tail_unit and count == 1 and isIntType(groups_rev[0].S) and groups_rev[0].S.value == 1);
        if (all_unit) {
            groups_rev[0].S = Int(1);
            groups_rev[0].D = Int(0);
        }

        var groups: [R]Group = undefined;
        var out_s_arr: [R]type = undefined;
        var out_d_arr: [R]type = undefined;
        for (0..count) |g| {
            groups[g] = groups_rev[count - 1 - g];
            out_s_arr[g] = groups[g].S;
            out_d_arr[g] = groups[g].D;
        }

        break :blk .{
            .groups = groups,
            .count = count,
            .all_unit = all_unit,
            .OutS = unwrapOrTuple(out_s_arr[0..count]),
            .OutD = unwrapOrTuple(out_d_arr[0..count]),
        };
    };

    const OutLayout = Layout(plan.OutS, plan.OutD);

    return struct {
        const Out = OutLayout;

        fn evalGroupShape(comptime g: Group, flat_s: FlatS) g.S {
            if (comptime isIntType(g.S)) return .{};
            const non_unit = comptime blk: {
                var n: usize = 0;
                var only: usize = g.start;
                for (g.start..g.end) |m| {
                    const T = flat_s_types[m];
                    if (!(isIntType(T) and T.value == 1)) {
                        only = m;
                        n += 1;
                    }
                }
                break :blk .{ .count = n, .only = only };
            };
            if (comptime non_unit.count == 1) {
                return flat_s[non_unit.only];
            }
            var acc: Idx = 1;
            inline for (g.start..g.end) |m| {
                const v = flat_s[m];
                const V = @TypeOf(v);
                if (comptime !(isIntType(V) and V.value == 1)) {
                    acc *= if (comptime isIntType(V)) @as(Idx, @intCast(V.value)) else @as(Idx, v);
                }
            }
            return acc;
        }

        fn evalGroupStride(comptime g: Group, flat_d: FlatD) g.D {
            if (comptime isIntType(g.D)) return .{};
            return flat_d[g.start];
        }

        fn applyStridesOnly(l: L) plan.OutD {
            if (comptime plan.all_unit) return .{};
            const flat_d = flattenValues(l.stride);
            if (comptime plan.count == 1) {
                return evalGroupStride(plan.groups[0], flat_d);
            }
            var out_d: plan.OutD = undefined;
            inline for (0..plan.count) |g| {
                out_d[g] = evalGroupStride(plan.groups[g], flat_d);
            }
            return out_d;
        }

        fn apply(l: L) Out {
            if (comptime plan.all_unit) return .{ .shape = .{}, .stride = .{} };
            const flat_s = flattenValues(l.shape);
            const flat_d = flattenValues(l.stride);
            if (comptime plan.count == 1) {
                return .{
                    .shape = evalGroupShape(plan.groups[0], flat_s),
                    .stride = evalGroupStride(plan.groups[0], flat_d),
                };
            }
            var out_s: plan.OutS = undefined;
            var out_d: plan.OutD = undefined;
            inline for (0..plan.count) |g| {
                out_s[g] = evalGroupShape(plan.groups[g], flat_s);
                out_d[g] = evalGroupStride(plan.groups[g], flat_d);
            }
            return .{ .shape = out_s, .stride = out_d };
        }
    };
}

fn CoalescePlan(comptime L: type) type {
    return CoalescePlanImpl(L, false);
}

fn CoalesceXPlan(comptime L: type) type {
    return CoalescePlanImpl(L, true);
}

/// Flattens nested modes and merges contiguous adjacent modes right-to-left without changing
/// the layout function.
pub fn coalesce(l: anytype) CoalescePlan(@TypeOf(l)).Out {
    return CoalescePlan(@TypeOf(l)).apply(l);
}

fn ceilDivComptime(comptime a: comptime_int, comptime b: comptime_int) comptime_int {
    return @divTrunc(a + b - 1, b);
}


/// Composes a single RHS leaf `(S_b, D_b)` against `FlatLhs = CoalesceXPlan(A).Out`
/// using stride-only runtime evaluation (avoids materializing synthetic extended shapes).
fn ComposeLeafPlan(comptime FlatLhs: type, comptime S_b: type, comptime D_b: type, comptime MulIdx: type) type {
    @setEvalBranchQuota(20_000);
    const FlatD = FlatLhs.Stride;

    // Static-0 RHS and rank-1 LHS bypass multi-mode static divisibility restrictions.
    if (isIntType(D_b) and D_b.value == 0) {
        return struct {
            const Out = Layout(S_b, Int(0));
            fn apply(_: FlatD, s_b: S_b, _: D_b) Out {
                return .{ .shape = s_b, .stride = .{} };
            }
        };
    }

    const R = FlatLhs.rank;

    if (R == 1) {
        const OutD = MulType(MulIdx, D_b, FlatD);
        return struct {
            const Out = Layout(S_b, OutD);
            fn apply(flat_d: FlatD, s_b: S_b, d_b: D_b) Out {
                return .{
                    .shape = s_b,
                    .stride = evalMul(MulIdx, d_b, flat_d),
                };
            }
        };
    }
    if (!isIntType(D_b)) {
        @compileError("compose with multi-mode LHS requires static Int(v) RHS stride, got " ++ @typeName(D_b));
    }

    const lhs_s_types = @typeInfo(FlatLhs.Shape).@"struct".field_types;
    const lhs_d_types = @typeInfo(FlatD).@"struct".field_types;

    const EmitEntry = struct {
        S: type,
        D: type,
        lhs_mode: usize,
        scale: comptime_int,
    };

    const plan = comptime blk: {
        var entries: [R]EmitEntry = undefined;
        var emitted: usize = 0;
        var rest_shape_T: type = S_b;
        var rest_stride: comptime_int = D_b.value;

        var i: usize = 0;
        while (i < R - 1) : (i += 1) {
            const curr_s_T = lhs_s_types[i];
            if (!isIntType(curr_s_T)) {
                @compileError(std.fmt.comptimePrint(
                    "compose with multi-mode LHS requires static extent on LHS mode {d}, got {s}",
                    .{ i, @typeName(curr_s_T) },
                ));
            }
            const curr_s: comptime_int = curr_s_T.value;
            if (@rem(rest_stride, curr_s) != 0 and rest_stride >= curr_s) {
                @compileError(std.fmt.comptimePrint(
                    "compose incompatible stride divisibility at LHS mode {d}: rest_stride={d}, curr_shape={d}",
                    .{ i, rest_stride, curr_s },
                ));
            }

            const next_s = ceilDivComptime(curr_s, rest_stride);
            const next_d = ceilDivComptime(rest_stride, curr_s);

            if (next_s == 1 or (isIntType(rest_shape_T) and rest_shape_T.value == 1)) {
                rest_stride = next_d;
                continue;
            }

            if (!isIntType(rest_shape_T)) {
                @compileError(std.fmt.comptimePrint(
                    "compose requires static RHS rest_shape at LHS mode {d} (next_shape={d}, rest_stride={d}), got {s}",
                    .{ i, next_s, rest_stride, @typeName(rest_shape_T) },
                ));
            }

            const rs: comptime_int = rest_shape_T.value;
            const new_s: comptime_int = @min(next_s, rs);
            if (@rem(rs, new_s) != 0) {
                @compileError(std.fmt.comptimePrint(
                    "compose non-divisible emitted extent at LHS mode {d}: rest_shape={d}, new_shape={d}",
                    .{ i, rs, new_s },
                ));
            }

            entries[emitted] = .{
                .S = Int(new_s),
                .D = MulType(MulIdx, Int(rest_stride), lhs_d_types[i]),
                .lhs_mode = i,
                .scale = rest_stride,
            };
            emitted += 1;

            rest_shape_T = Int(@divExact(rs, new_s));
            rest_stride = next_d;
        }

        if (emitted == 0 or !(isIntType(rest_shape_T) and rest_shape_T.value == 1)) {
            entries[emitted] = .{
                .S = rest_shape_T,
                .D = MulType(MulIdx, Int(rest_stride), lhs_d_types[R - 1]),
                .lhs_mode = R - 1,
                .scale = rest_stride,
            };
            emitted += 1;
        }

        var out_s_arr: [R]type = undefined;
        var out_d_arr: [R]type = undefined;
        for (0..emitted) |e| {
            out_s_arr[e] = entries[e].S;
            out_d_arr[e] = entries[e].D;
        }

        break :blk .{
            .entries = entries,
            .count = emitted,
            .OutS = unwrapOrTuple(out_s_arr[0..emitted]),
            .OutD = unwrapOrTuple(out_d_arr[0..emitted]),
        };
    };

    const OutLayout = Layout(plan.OutS, plan.OutD);

    return struct {
        const Out = OutLayout;

        fn evalEntryShape(comptime e: EmitEntry, s_b: S_b) e.S {
            if (comptime isIntType(e.S)) return .{};
            return s_b;
        }

        fn evalEntryStride(comptime e: EmitEntry, flat_d: FlatD) e.D {
            return evalMul(MulIdx, Int(e.scale){}, flat_d[e.lhs_mode]);
        }

        fn apply(flat_d: FlatD, s_b: S_b, _: D_b) Out {
            if (comptime plan.count == 1) {
                return .{
                    .shape = evalEntryShape(plan.entries[0], s_b),
                    .stride = evalEntryStride(plan.entries[0], flat_d),
                };
            }
            var out_s: plan.OutS = undefined;
            var out_d: plan.OutD = undefined;
            inline for (0..plan.count) |e| {
                out_s[e] = evalEntryShape(plan.entries[e], s_b);
                out_d[e] = evalEntryStride(plan.entries[e], flat_d);
            }
            return .{ .shape = out_s, .stride = out_d };
        }
    };
}

/// Right-distributes `flat_lhs` over a Layout RHS hierarchy `(S_b, D_b)`.
fn ComposeLayoutTreePlan(comptime FlatLhs: type, comptime S_b: type, comptime D_b: type, comptime MulIdx: type) type {
    if (!isTuple(S_b)) {
        return ComposeLeafPlan(FlatLhs, S_b, D_b, MulIdx);
    }

    const s_types = @typeInfo(S_b).@"struct".field_types;
    const d_types = @typeInfo(D_b).@"struct".field_types;
    const len = s_types.len;

    const plans = comptime blk: {
        var sub_s: [len]type = undefined;
        var sub_d: [len]type = undefined;
        for (0..len) |i| {
            const Sub = ComposeLayoutTreePlan(FlatLhs, s_types[i], d_types[i], MulIdx);
            sub_s[i] = Sub.Out.Shape;
            sub_d[i] = Sub.Out.Stride;
        }
        break :blk .{
            .OutS = @Tuple(&sub_s),
            .OutD = @Tuple(&sub_d),
        };
    };

    return struct {
        const Out = Layout(plans.OutS, plans.OutD);

        fn apply(flat_d: FlatLhs.Stride, s_b: S_b, d_b: D_b) Out {
            var out_s: plans.OutS = undefined;
            var out_d: plans.OutD = undefined;
            inline for (0..len) |i| {
                const Sub = ComposeLayoutTreePlan(FlatLhs, s_types[i], d_types[i], MulIdx);
                const r = Sub.apply(flat_d, s_b[i], d_b[i]);
                out_s[i] = r.shape;
                out_d[i] = r.stride;
            }
            return .{ .shape = out_s, .stride = out_d };
        }
    };
}

fn ComposePlan(comptime A: type, comptime B: type) type {
    @setEvalBranchQuota(20_000);
    if (!isLayoutType(A)) {
        @compileError("compose LHS must be a Layout, got " ++ @typeName(A));
    }
    if (B == comptime_int) {
        @compileError("raw comptime_int is not allowed in compose RHS; use Int(v){} for static or @as(u32, v) for dynamic");
    }

    if (isLayoutType(B)) {
        const FlatLhsPlan = CoalesceXPlan(A);
        const MulIdx = if (A.Index == u64 or B.Index == u64) u64 else u32;
        const Tree = ComposeLayoutTreePlan(FlatLhsPlan.Out, B.Shape, B.Stride, MulIdx);
        return struct {
            const Out = Tree.Out;
            fn apply(a: A, b: B) Out {
                const flat_d = FlatLhsPlan.applyStridesOnly(a);
                return Tree.apply(flat_d, b.shape, b.stride);
            }
        };
    }

    if (isScalarInt(B)) {
        const Sub = ComposePlan(A, Layout(B, Int(1)));
        return struct {
            const Out = Sub.Out;
            fn apply(a: A, b: B) Out {
                return Sub.apply(a, layout_mod.makeLayout(b, Int(1){}));
            }
        };
    }

    if (!isTuple(B)) {
        @compileError("compose RHS must be a Layout, scalar Int(v)/u32/u64, or tuple tiler, got " ++ @typeName(B));
    }

    const b_types = @typeInfo(B).@"struct".field_types;
    const len = b_types.len;
    if (len == 0) {
        @compileError("empty tuple tiler is not allowed in compose");
    }
    if (len > A.rank) {
        @compileError(std.fmt.comptimePrint(
            "compose tuple tiler rank ({d}) exceeds LHS layout rank ({d})",
            .{ len, A.rank },
        ));
    }

    const mode_plans = comptime blk: {
        var sub_s: [len]type = undefined;
        var sub_d: [len]type = undefined;
        for (0..len) |i| {
            const ModeA = @TypeOf(@as(A, undefined).mode(i));
            const Sub = ComposePlan(ModeA, b_types[i]);
            sub_s[i] = Sub.Out.Shape;
            sub_d[i] = Sub.Out.Stride;
        }
        break :blk .{
            .OutS = unwrapOrTuple(&sub_s),
            .OutD = unwrapOrTuple(&sub_d),
        };
    };

    return struct {
        const Out = Layout(mode_plans.OutS, mode_plans.OutD);
        fn apply(a: A, b: B) Out {
            if (comptime len == 1) {
                const sub = compose(a.mode(0), b[0]);
                return .{ .shape = sub.shape, .stride = sub.stride };
            }
            var out_s: mode_plans.OutS = undefined;
            var out_d: mode_plans.OutD = undefined;
            inline for (0..len) |i| {
                const sub = compose(a.mode(i), b[i]);
                out_s[i] = sub.shape;
                out_d[i] = sub.stride;
            }
            return .{ .shape = out_s, .stride = out_d };
        }
    };
}

/// Algebraic composition `(A o B)(c) = A(B(c))` under extended colexicographic evaluation.
/// Precondition: `a` and `b` must have carry-free / compatible stride-shape alignment so
/// `(a o b)(c) == a(b(c))` for all `c`.
pub fn compose(a: anytype, b: anytype) ComposePlan(@TypeOf(a), @TypeOf(b)).Out {
    return ComposePlan(@TypeOf(a), @TypeOf(b)).apply(a, b);
}

test "coalesce merges hierarchical contiguous modes" {
    const H = layout_mod.StaticLayout(.{ .{ 4, 4 }, 8 }, .{ .{ 1, 4 }, 16 }){};
    try std.testing.expect(@TypeOf(coalesce(H)) == layout_mod.StaticLayout(128, 1));
}

test "coalesce collapses all-unit layout to 1:0 and drops interior unit modes" {
    const U = layout_mod.StaticLayout(.{ 1, .{ 1, 1 } }, .{ 5, .{ 2, 9 } }){};
    try std.testing.expect(@TypeOf(coalesce(U)) == layout_mod.StaticLayout(1, 0));

    const Drop1 = layout_mod.StaticLayout(.{ 1, 4, 1, 2 }, .{ 9, 1, 7, 4 }){};
    try std.testing.expect(@TypeOf(coalesce(Drop1)) == layout_mod.StaticLayout(8, 1));
}

test "coalesce preserves non-contiguous and rank-1 layouts" {
    const NC = layout_mod.StaticLayout(.{ 4, 4 }, .{ 1, 8 }){};
    try std.testing.expect(@TypeOf(coalesce(NC)) == layout_mod.StaticLayout(.{ 4, 4 }, .{ 1, 8 }));

    const R1 = layout_mod.StaticLayout(16, 2){};
    try std.testing.expect(@TypeOf(coalesce(R1)) == layout_mod.StaticLayout(16, 2));
}

test "coalesce merges static and dynamic broadcast modes" {
    const BC = layout_mod.StaticLayout(.{ 4, 8 }, .{ 0, 0 }){};
    try std.testing.expect(@TypeOf(coalesce(BC)) == layout_mod.StaticLayout(32, 0));

    var m: u32 = 10;
    _ = &m;
    const c_dyn_bc = coalesce(layout_mod.makeLayout(.{ m, Int(4){} }, .{ Int(0){}, Int(0){} }));
    try std.testing.expectEqual(@as(u32, 40), c_dyn_bc.size());
    try std.testing.expect(@TypeOf(c_dyn_bc.stride) == Int(0));

    var big_s: u64 = 1 << 30;
    _ = &big_s;
    const big_bc = coalesce(layout_mod.makeLayout(.{ big_s, Int(8){} }, .{ Int(0){}, Int(0){} }));
    try std.testing.expectEqual(@as(u64, 1 << 33), big_bc.size());
    try std.testing.expect(@TypeOf(big_bc.stride) == Int(0));
}

test "coalesce preserves mixed-width dynamic shape without narrowing" {
    var s32: u32 = 8;
    var d64: u64 = 3;
    _ = .{ &s32, &d64 };
    const mixed_w = coalesce(layout_mod.makeLayout(s32, d64));
    try std.testing.expect(@TypeOf(mixed_w.shape) == u32);
    try std.testing.expectEqual(@as(u32, 8), mixed_w.shape);
    try std.testing.expectEqual(@as(u64, 3), mixed_w.stride);
}

test "compose satisfies (A o B)(c) == A(B(c)) for 2D and multi-mode splits" {
    const StaticLayout = layout_mod.StaticLayout;
    const A = StaticLayout(.{ 16, 16 }, .{ 16, 1 }){};
    const B = StaticLayout(.{ 8, 8 }, .{ 16, 1 }){};
    const AB = compose(A, B);
    try std.testing.expect(@TypeOf(AB) == StaticLayout(.{ 8, 8 }, .{ 1, 16 }));
    for (0..8) |i| {
        for (0..8) |j| {
            const c = .{ @as(u32, @intCast(i)), @as(u32, @intCast(j)) };
            try std.testing.expectEqual(A.crd2idx(B.crd2idx(c)), AB.crd2idx(c));
        }
    }

    const A2 = StaticLayout(.{ 4, 8 }, .{ 1, 8 }){};
    const B2 = StaticLayout(8, 2){};
    const AB2 = compose(A2, B2);
    try std.testing.expect(@TypeOf(AB2) == StaticLayout(.{ 2, 4 }, .{ 2, 8 }));
    for (0..8) |c| {
        const cu: u32 = @intCast(c);
        try std.testing.expectEqual(A2.crd2idx(B2.crd2idx(cu)), AB2.crd2idx(cu));
    }
}

test "compose preserves trailing stride on unit-tail LHS" {
    const StaticLayout = layout_mod.StaticLayout;
    const AB = compose(StaticLayout(.{ 4, 1 }, .{ 1, 8 }){}, StaticLayout(2, 4){});
    try std.testing.expect(@TypeOf(AB) == StaticLayout(2, 8));
    try std.testing.expectEqual(@as(u32, 0), AB.crd2idx(0));
    try std.testing.expectEqual(@as(u32, 8), AB.crd2idx(1));
}

test "compose preserves huge broadcast with unit tail without u64 overflow" {
    const StaticLayout = layout_mod.StaticLayout;
    const HugeBroadcast = compose(StaticLayout(.{ 1 << 63, 1 }, .{ 0, 0 }){}, StaticLayout(4, 1){});
    try std.testing.expect(@TypeOf(HugeBroadcast) == StaticLayout(4, 0));
}

test "compose handles static-0 broadcast and rank-1 dynamic shortcuts" {
    const makeLayout = layout_mod.makeLayout;
    var dyn_m: u32 = 32;
    var dyn_s: u32 = 16;
    var dyn_d: u32 = 64;
    _ = .{ &dyn_m, &dyn_s, &dyn_d };

    const DynA = makeLayout(.{ dyn_m, Int(8){} }, .{ dyn_d, Int(1){} });
    const AZ = compose(DynA, makeLayout(dyn_s, Int(0){}));
    try std.testing.expectEqual(@as(u32, 16), AZ.size());
    try std.testing.expect(@TypeOf(AZ.stride) == Int(0));

    const R1C = compose(makeLayout(dyn_m, dyn_d), makeLayout(dyn_s, @as(u32, 3)));
    try std.testing.expectEqual(@as(u32, 16), R1C.size());
    try std.testing.expectEqual(@as(u32, 192), R1C.stride);
}

test "compose handles dynamic LHS strides and dynamic RHS tail extents" {
    const StaticLayout = layout_mod.StaticLayout;
    const makeLayout = layout_mod.makeLayout;
    var dyn_d: u32 = 64;
    var dyn_tail: u32 = 6;
    _ = .{ &dyn_d, &dyn_tail };

    const DynStrideA = makeLayout(.{ Int(4){}, Int(8){} }, .{ Int(1){}, dyn_d });
    const DS_AB = compose(DynStrideA, StaticLayout(8, 2){});
    try std.testing.expect(@TypeOf(DS_AB.stride[0]) == Int(2));
    try std.testing.expectEqual(@as(u32, 64), DS_AB.stride[1]);
    for (0..8) |c| {
        const cu: u32 = @intCast(c);
        try std.testing.expectEqual(DynStrideA.crd2idx(cu * 2), DS_AB.crd2idx(cu));
    }

    const A2 = StaticLayout(.{ 4, 8 }, .{ 1, 8 }){};
    const TailC = compose(A2, makeLayout(dyn_tail, Int(4){}));
    try std.testing.expectEqual(@as(u32, 6), TailC.shape);
    try std.testing.expect(@TypeOf(TailC.stride) == Int(8));
}

test "compose supports by-mode, scalar, nested, and singleton tuple tilers" {
    const StaticLayout = layout_mod.StaticLayout;
    const A3d = StaticLayout(.{ 16, 8, 4 }, .{ 32, 4, 1 }){};
    try std.testing.expect(@TypeOf(compose(A3d, .{ StaticLayout(4, 2){}, Int(4){} })) == StaticLayout(.{ 4, 4 }, .{ 64, 4 }));
    try std.testing.expect(@TypeOf(compose(A3d, .{Int(4){}})) == StaticLayout(4, 32));

    const Sc = compose(StaticLayout(.{ 4, 8 }, .{ 1, 8 }){}, Int(8){});
    try std.testing.expect(@TypeOf(Sc) == StaticLayout(.{ 4, 2 }, .{ 1, 8 }));

    const A = StaticLayout(.{ 16, 16 }, .{ 16, 1 }){};
    const NestedB = StaticLayout(.{ .{ 2, 4 }, 8 }, .{ .{ 16, 32 }, 1 }){};
    try std.testing.expect(@TypeOf(compose(A, NestedB)) == StaticLayout(.{ .{ 2, 4 }, 8 }, .{ .{ 1, 2 }, 16 }));
}

test "compose widens runtime stride products to u64 and avoids extended-shape overflow" {
    const StaticLayout = layout_mod.StaticLayout;
    const makeLayout = layout_mod.makeLayout;

    const BigA = makeLayout(Int(16){}, @as(u64, 1_000_000_000));
    const BigC = compose(BigA, makeLayout(Int(4){}, @as(u32, 10)));
    try std.testing.expect(@TypeOf(BigC.stride) == u64);
    try std.testing.expectEqual(@as(u64, 10_000_000_000), BigC.stride);

    var huge_m: u32 = 1 << 31;
    _ = &huge_m;
    const HugeBC = makeLayout(.{ huge_m, Int(1){} }, .{ Int(0){}, Int(0){} });
    try std.testing.expect(@TypeOf(compose(HugeBC, StaticLayout(4, 1){})) == StaticLayout(4, 0));
}
