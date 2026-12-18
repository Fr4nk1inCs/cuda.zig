const std = @import("std");
const int = @import("int.zig");
const layout_mod = @import("layout.zig");
const swizzle_mod = @import("swizzle.zig");
const composed_mod = @import("composed_layout.zig");
const isComposedLayout = composed_mod.isComposedLayout;

const Int = int.Int;
const All = int.All;
const all = int.all;
const isIntType = int.isIntType;
const isAll = int.isAll;
const isTuple = int.isTuple;
const isRuntimeUInt = int.isRuntimeUInt;
const isScalarInt = int.isScalarInt;
const isStaticType = int.isStaticType;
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
    if (isComposedLayout(A)) {
        if (isComposedLayout(B)) {
            @compileError("compose RHS must be a plain Layout, scalar, or tuple tiler (composed RHS is not supported)");
        }
        const Sub = ComposePlan(A.InnerType, B);
        return struct {
            const Out = composed_mod.ComposedLayout(A.OuterType, A.Offset, Sub.Out);
            fn apply(a: A, b: B) Out {
                return composed_mod.makeComposedLayout(A.OuterType, a.offset, Sub.apply(a.inner, b));
            }
        };
    }
    if (!isLayoutType(A)) {
        @compileError("compose LHS must be a Layout or ComposedLayout, got " ++ @typeName(A));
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


fn validateTilerNoComptimeIntOrAll(comptime T: type, comptime label: []const u8) void {
    if (T == comptime_int) {
        @compileError("raw comptime_int is not allowed in " ++ label ++ "; use Int(v){} for static or @as(u32, v) for dynamic");
    }
    if (isAll(T)) {
        @compileError("cute.all is a slice/coordinate sentinel only and is not allowed in " ++ label);
    }
    if (isLayoutType(T) or isScalarInt(T)) return;
    if (isTuple(T)) {
        const types = @typeInfo(T).@"struct".field_types;
        if (types.len == 0) @compileError("empty tuple is not allowed in " ++ label);
        inline for (types) |FieldT| {
            validateTilerNoComptimeIntOrAll(FieldT, label);
        }
        return;
    }
    @compileError(label ++ " must be a Layout, Int(v), u32, u64, or tuple thereof, got " ++ @typeName(T));
}

fn FilterZerosShapeType(comptime S: type, comptime D: type) type {
    if (isTuple(S)) {
        const s_types = @typeInfo(S).@"struct".field_types;
        const d_types = @typeInfo(D).@"struct".field_types;
        var out: [s_types.len]type = undefined;
        inline for (s_types, d_types, 0..) |ST, DT, i| {
            out[i] = FilterZerosShapeType(ST, DT);
        }
        return @Tuple(&out);
    }
    if (isIntType(D) and D.value == 0) return Int(1);
    return S;
}

fn evalFilterZerosShape(comptime S: type, comptime D: type, shape: S) FilterZerosShapeType(S, D) {
    if (comptime isTuple(S)) {
        const s_types = @typeInfo(S).@"struct".field_types;
        const d_types = @typeInfo(D).@"struct".field_types;
        var out: FilterZerosShapeType(S, D) = undefined;
        inline for (0..s_types.len) |i| {
            out[i] = evalFilterZerosShape(s_types[i], d_types[i], shape[i]);
        }
        return out;
    }
    if (comptime isIntType(D) and D.value == 0) return .{};
    return shape;
}

fn FilterPlan(comptime L: type) type {
    @setEvalBranchQuota(20_000);
    if (!isLayoutType(L)) @compileError("filter expects a plain Layout, got " ++ @typeName(L));
    const ZeroedL = Layout(FilterZerosShapeType(L.Shape, L.Stride), L.Stride);
    const Coal = CoalescePlan(ZeroedL);
    return struct {
        const Out = Coal.Out;
        fn apply(l: L) Out {
            const zeroed: ZeroedL = .{
                .shape = evalFilterZerosShape(L.Shape, L.Stride, l.shape),
                .stride = l.stride,
            };
            return Coal.apply(zeroed);
        }
    };
}

fn isAllBroadcast(comptime L: type) bool {
    return L.rank == 1 and isIntType(L.Shape) and L.Shape.value == 1 and isIntType(L.Stride) and L.Stride.value == 0;
}

fn hasU64Leaf(comptime T: type) bool {
    if (T == u64) return true;
    if (isTuple(T)) {
        const types = @typeInfo(T).@"struct".field_types;
        inline for (types) |FieldT| {
            if (hasU64Leaf(FieldT)) return true;
        }
    }
    return false;
}

fn staticLeavesExceedU32(comptime T: type) bool {
    if (isIntType(T)) return T.value > std.math.maxInt(u32);
    if (isTuple(T)) {
        const types = @typeInfo(T).@"struct".field_types;
        var static_prod: comptime_int = 1;
        inline for (types) |FieldT| {
            if (staticLeavesExceedU32(FieldT)) return true;
            if (isIntType(FieldT)) static_prod *= FieldT.value;
        }
        return static_prod > std.math.maxInt(u32);
    }
    return false;
}

fn DivType(comptime Idx: type, comptime A: type, comptime B: type) type {
    if (isIntType(B) and B.value <= 0) @compileError("division by non-positive static Int");
    if (isIntType(A) and isIntType(B)) return Int(@divTrunc(A.value, B.value));
    if (isIntType(A) and A.value == 0) return Int(0);
    if (isIntType(B) and B.value == 1) return A;
    return Idx;
}

fn CeilDivType(comptime Idx: type, comptime A: type, comptime B: type) type {
    if (isIntType(B) and B.value <= 0) @compileError("ceilDiv by non-positive static Int");
    if (isIntType(A) and isIntType(B)) return Int(ceilDivComptime(A.value, B.value));
    if (isIntType(A) and A.value == 0) return Int(0);
    if (isIntType(B) and B.value == 1) return A;
    return Idx;
}

/// Folds flat shape leaves into one scalar extent (`Int(prod)` if static, else `Idx`).
fn CoalesceShapeType(comptime Idx: type, comptime S: type) type {
    const FlatS = FlatTupleType(S);
    const types = @typeInfo(FlatS).@"struct".field_types;
    var acc: type = Int(1);
    for (types) |FieldT| {
        acc = MulType(Idx, acc, FieldT);
    }
    return acc;
}

fn evalCoalesceShape(comptime Idx: type, shape: anytype) CoalesceShapeType(Idx, @TypeOf(shape)) {
    const Out = CoalesceShapeType(Idx, @TypeOf(shape));
    if (comptime isIntType(Out)) return .{};
    const flat = flattenValues(shape);
    const types = @typeInfo(@TypeOf(flat)).@"struct".field_types;
    var acc: Idx = 1;
    inline for (0..types.len) |i| {
        const v = flat[i];
        const V = @TypeOf(v);
        if (comptime isIntType(V)) {
            if (comptime V.value != 1) acc *= @as(Idx, @intCast(V.value));
        } else {
            std.debug.assert(v > 0);
            acc *= @as(Idx, v);
        }
    }
    return @intCast(acc);
}

/// Computes the layout of translation offsets tiling `filter(layout)` across `[0, cotarget)`.
fn ComplementPlan(comptime L: type, comptime Cotarget: type) type {
    @setEvalBranchQuota(30_000);
    if (!isLayoutType(L)) @compileError("complement expects a plain Layout");
    validateTilerNoComptimeIntOrAll(Cotarget, "complement cotarget");
    if (isLayoutType(Cotarget)) @compileError("complement cotarget must be a shape, not a Layout");

    const FPlan = FilterPlan(L);
    const F = FPlan.Out;
    const f_static_curr_exceeds_u32 = comptime blk: {
        const fs = @typeInfo(FlatTupleType(F.Shape)).@"struct".field_types;
        const fd = @typeInfo(FlatTupleType(F.Stride)).@"struct".field_types;
        var exceeds = false;
        for (fs, fd) |ST, DT| {
            if (isIntType(ST) and isIntType(DT) and ST.value * DT.value > std.math.maxInt(u32)) {
                exceeds = true;
            }
        }
        break :blk exceeds;
    };
    const MulIdx = if (F.Index == u64 or hasU64Leaf(Cotarget) or staticLeavesExceedU32(Cotarget) or f_static_curr_exceeds_u32) u64 else u32;

    if (isAllBroadcast(F)) {
        const CoalS = CoalesceShapeType(MulIdx, Cotarget);
        const OutD = if (isIntType(CoalS) and CoalS.value == 1) Int(0) else Int(1);
        const OutL = Layout(CoalS, OutD);
        return struct {
            const Out = OutL;
            fn apply(_: L, cotarget: Cotarget) Out {
                return .{
                    .shape = evalCoalesceShape(MulIdx, cotarget),
                    .stride = .{},
                };
            }
        };
    }

    const f_rank = countFlatLeaves(F.Shape);
    if (f_rank > 1 and !isStaticType(F.Stride)) {
        @compileError("complement with multi-mode filtered layout requires all strides to be static Int(v)");
    }

    const FlatFS = FlatTupleType(F.Shape);
    const FlatFD = FlatTupleType(F.Stride);
    const fs_types = @typeInfo(FlatFS).@"struct".field_types;
    const fd_types = @typeInfo(FlatFD).@"struct".field_types;

    const sorted_order: [f_rank]usize = comptime blk: {
        var order: [f_rank]usize = undefined;
        for (0..f_rank) |i| order[i] = i;
        if (f_rank > 1) {
            var i: usize = 1;
            while (i < f_rank) : (i += 1) {
                const key = order[i];
                const key_d = fd_types[key].value;
                var j: usize = i;
                while (j > 0 and fd_types[order[j - 1]].value > key_d) : (j -= 1) {
                    order[j] = order[j - 1];
                }
                order[j] = key;
            }
        }
        break :blk order;
    };

    const cot_leaves = countFlatLeaves(Cotarget);
    const FlatCot = FlatTupleType(Cotarget);
    const cot_types = @typeInfo(FlatCot).@"struct".field_types;

    const total_modes = f_rank + 1;
    const plan = comptime blk: {
        var raw_s: [total_modes]type = undefined;
        var raw_d: [total_modes]type = undefined;
        var curr_d_T: type = Int(1);

        for (0..f_rank) |idx_pos| {
            const orig = sorted_order[idx_pos];
            const S_i = fs_types[orig];
            const D_i = fd_types[orig];
            if (isIntType(D_i)) {
                if (D_i.value <= 0) @compileError("complement requires positive strides after filter");
                if (isIntType(curr_d_T) and @rem(D_i.value, curr_d_T.value) != 0) {
                    @compileError(std.fmt.comptimePrint(
                        "complement requires stride divisibility: stride {d} is not divisible by {d}",
                        .{ D_i.value, curr_d_T.value },
                    ));
                }
            }
            raw_s[idx_pos] = DivType(MulIdx, D_i, curr_d_T);
            raw_d[idx_pos] = curr_d_T;
            curr_d_T = MulType(MulIdx, D_i, S_i);
        }

        // Running-divisor ceilDiv(cotarget, curr_d), coalesced into one residual extent.
        var q_T: type = curr_d_T;
        var res_s_T: type = Int(1);
        for (0..cot_leaves) |c_i| {
            const A_i = cot_types[c_i];
            const step_s = CeilDivType(MulIdx, A_i, q_T);
            q_T = CeilDivType(MulIdx, q_T, A_i);
            res_s_T = MulType(MulIdx, res_s_T, step_s);
        }
        raw_s[f_rank] = res_s_T;
        raw_d[f_rank] = if (isIntType(res_s_T) and res_s_T.value == 1) Int(0) else curr_d_T;

        const RawL = Layout(unwrapOrTuple(&raw_s), unwrapOrTuple(&raw_d));
        break :blk .{
            .RawL = RawL,
            .raw_s = raw_s,
            .raw_d = raw_d,
        };
    };

    const Coal = CoalescePlan(plan.RawL);

    return struct {
        const Out = Coal.Out;

        fn apply(l: L, cotarget: Cotarget) Out {
            const f = FPlan.apply(l);
            const flat_fs = flattenValues(f.shape);
            const flat_fd = flattenValues(f.stride);
            const flat_cot = flattenValues(cotarget);

            var out_s: [total_modes]MulIdx = undefined;
            var out_d: [total_modes]MulIdx = undefined;
            var curr_d: MulIdx = 1;

            inline for (0..f_rank) |idx_pos| {
                const orig = sorted_order[idx_pos];
                const s_val = flat_fs[orig];
                const d_val = flat_fd[orig];
                const s_num: MulIdx = if (comptime isIntType(@TypeOf(s_val))) @intCast(@TypeOf(s_val).value) else @as(MulIdx, s_val);
                const d_num: MulIdx = if (comptime isIntType(@TypeOf(d_val))) @intCast(@TypeOf(d_val).value) else @as(MulIdx, d_val);
                std.debug.assert(s_num > 0);
                std.debug.assert(d_num > 0);
                std.debug.assert(d_num % curr_d == 0);
                out_s[idx_pos] = d_num / curr_d;
                out_d[idx_pos] = curr_d;
                std.debug.assert(d_num <= std.math.maxInt(MulIdx) / s_num);
                curr_d = d_num * s_num;
            }

            var q: MulIdx = curr_d;
            var res_s: MulIdx = 1;
            inline for (0..cot_leaves) |c_i| {
                const a_val = flat_cot[c_i];
                const a_num: MulIdx = if (comptime isIntType(@TypeOf(a_val))) @intCast(@TypeOf(a_val).value) else @as(MulIdx, a_val);
                std.debug.assert(a_num > 0);
                const step_s = a_num / q + @intFromBool(a_num % q != 0);
                q = q / a_num + @intFromBool(q % a_num != 0);
                res_s *= step_s;
            }
            out_s[f_rank] = res_s;
            out_d[f_rank] = if (comptime isIntType(plan.raw_s[f_rank]) and plan.raw_s[f_rank].value == 1) 0 else curr_d;

            var raw_shape: plan.RawL.Shape = undefined;
            var raw_stride: plan.RawL.Stride = undefined;
            inline for (0..total_modes) |m| {
                raw_shape[m] = if (comptime isIntType(plan.raw_s[m])) .{} else @intCast(out_s[m]);
                raw_stride[m] = if (comptime isIntType(plan.raw_d[m])) .{} else @intCast(out_d[m]);
            }

            return Coal.apply(.{ .shape = raw_shape, .stride = raw_stride });
        }
    };
}

fn LogicalDividePlan(comptime L: type, comptime Tiler: type) type {
    @setEvalBranchQuota(30_000);
    if (!isLayoutType(L)) @compileError("logicalDivide expects a plain Layout, got " ++ @typeName(L));
    validateTilerNoComptimeIntOrAll(Tiler, "logicalDivide tiler");

    if (isLayoutType(Tiler)) {
        const CoalL = CoalescePlan(L);
        const Comp = ComplementPlan(Tiler, CoalL.Out.Shape);
        const Combined = Layout(
            @Tuple(&.{ Tiler.Shape, Comp.Out.Shape }),
            @Tuple(&.{ Tiler.Stride, Comp.Out.Stride }),
        );
        const Cmp = ComposePlan(L, Combined);
        return struct {
            const Out = Cmp.Out;
            fn apply(l: L, tiler: Tiler) Out {
                const coal_l = CoalL.apply(l);
                const comp = Comp.apply(tiler, coal_l.shape);
                const combined: Combined = .{
                    .shape = .{ tiler.shape, comp.shape },
                    .stride = .{ tiler.stride, comp.stride },
                };
                return Cmp.apply(l, combined);
            }
        };
    }

    if (isScalarInt(Tiler)) {
        const Sub = LogicalDividePlan(L, Layout(Tiler, Int(1)));
        return struct {
            const Out = Sub.Out;
            fn apply(l: L, tiler: Tiler) Out {
                return Sub.apply(l, layout_mod.makeLayout(tiler, Int(1){}));
            }
        };
    }

    const t_types = @typeInfo(Tiler).@"struct".field_types;
    const t_len = t_types.len;
    if (t_len > L.rank) {
        @compileError(std.fmt.comptimePrint(
            "logicalDivide tuple tiler rank ({d}) exceeds layout rank ({d})",
            .{ t_len, L.rank },
        ));
    }

    const total_rank = L.rank;
    const plan = comptime blk: {
        var sub_s: [total_rank]type = undefined;
        var sub_d: [total_rank]type = undefined;
        for (0..t_len) |i| {
            const ModeL = @TypeOf(@as(L, undefined).mode(i));
            const Sub = LogicalDividePlan(ModeL, t_types[i]);
            sub_s[i] = Sub.Out.Shape;
            sub_d[i] = Sub.Out.Stride;
        }
        for (t_len..total_rank) |i| {
            const ModeL = @TypeOf(@as(L, undefined).mode(i));
            sub_s[i] = ModeL.Shape;
            sub_d[i] = ModeL.Stride;
        }
        break :blk .{
            .OutS = unwrapOrTuple(&sub_s),
            .OutD = unwrapOrTuple(&sub_d),
        };
    };

    return struct {
        const Out = Layout(plan.OutS, plan.OutD);
        fn apply(l: L, tiler: Tiler) Out {
            if (comptime total_rank == 1) {
                const sub = logicalDivide(l.mode(0), tiler[0]);
                return .{ .shape = sub.shape, .stride = sub.stride };
            }
            var out_s: plan.OutS = undefined;
            var out_d: plan.OutD = undefined;
            inline for (0..t_len) |i| {
                const sub = logicalDivide(l.mode(i), tiler[i]);
                out_s[i] = sub.shape;
                out_d[i] = sub.stride;
            }
            inline for (t_len..total_rank) |i| {
                const m = l.mode(i);
                out_s[i] = m.shape;
                out_d[i] = m.stride;
            }
            return .{ .shape = out_s, .stride = out_d };
        }
    };
}

/// Splits `layout` into `(Tile, Rest)` modes.
pub fn logicalDivide(l: anytype, tiler: anytype) LogicalDividePlan(@TypeOf(l), @TypeOf(tiler)).Out {
    return LogicalDividePlan(@TypeOf(l), @TypeOf(tiler)).apply(l, tiler);
}

/// Recursively unzips a `logicalDivide` result guided by the original layout `OrigL` and `Tiler` hierarchy.
fn Zip2ByPlan(comptime OrigL: type, comptime DivL: type, comptime Tiler: type) type {
    if (!isTuple(Tiler)) {
        const ds = @typeInfo(DivL.Shape).@"struct".field_types;
        const dd = @typeInfo(DivL.Stride).@"struct".field_types;
        return struct {
            const TileS = ds[0];
            const TileD = dd[0];
            const RestS = ds[1];
            const RestD = dd[1];
            fn unzip(d: DivL) struct { ts: TileS, td: TileD, rs: RestS, rd: RestD } {
                return .{ .ts = d.shape[0], .td = d.stride[0], .rs = d.shape[1], .rd = d.stride[1] };
            }
        };
    }

    const t_types = @typeInfo(Tiler).@"struct".field_types;
    const t_len = t_types.len;
    const orig_rank = OrigL.rank;

    if (orig_rank == 1) {
        // 1-mode original layout with 1-tuple tiler: DivL is already the result of mode 0.
        return Zip2ByPlan(OrigL, DivL, t_types[0]);
    }

    const DivS = @typeInfo(DivL.Shape).@"struct".field_types;
    const DivD = @typeInfo(DivL.Stride).@"struct".field_types;

    const plan = comptime blk: {
        var tile_s: [t_len]type = undefined;
        var tile_d: [t_len]type = undefined;
        var rest_s: [orig_rank]type = undefined;
        var rest_d: [orig_rank]type = undefined;

        for (0..t_len) |i| {
            const OrigMode = @TypeOf(@as(OrigL, undefined).mode(i));
            const Sub = Zip2ByPlan(OrigMode, Layout(DivS[i], DivD[i]), t_types[i]);
            tile_s[i] = Sub.TileS;
            tile_d[i] = Sub.TileD;
            rest_s[i] = Sub.RestS;
            rest_d[i] = Sub.RestD;
        }
        for (t_len..orig_rank) |i| {
            rest_s[i] = DivS[i];
            rest_d[i] = DivD[i];
        }

        break :blk .{
            .TileS = unwrapOrTuple(&tile_s),
            .TileD = unwrapOrTuple(&tile_d),
            .RestS = unwrapOrTuple(&rest_s),
            .RestD = unwrapOrTuple(&rest_d),
        };
    };

    return struct {
        const TileS = plan.TileS;
        const TileD = plan.TileD;
        const RestS = plan.RestS;
        const RestD = plan.RestD;

        fn unzip(d: DivL) struct { ts: TileS, td: TileD, rs: RestS, rd: RestD } {
            var ts: TileS = undefined;
            var td: TileD = undefined;
            var rs: RestS = undefined;
            var rd: RestD = undefined;
            inline for (0..t_len) |i| {
                const OrigMode = @TypeOf(@as(OrigL, undefined).mode(i));
                const Sub = Zip2ByPlan(OrigMode, Layout(DivS[i], DivD[i]), t_types[i]);
                const r = Sub.unzip(.{ .shape = d.shape[i], .stride = d.stride[i] });
                if (comptime t_len == 1) {
                    ts = r.ts;
                    td = r.td;
                } else {
                    ts[i] = r.ts;
                    td[i] = r.td;
                }
                rs[i] = r.rs;
                rd[i] = r.rd;
            }
            inline for (t_len..orig_rank) |i| {
                rs[i] = d.shape[i];
                rd[i] = d.stride[i];
            }
            return .{ .ts = ts, .td = td, .rs = rs, .rd = rd };
        }
    };
}

fn ZippedDividePlan(comptime L: type, comptime Tiler: type) type {
    @setEvalBranchQuota(30_000);
    const Div = LogicalDividePlan(L, Tiler);
    const Zip = Zip2ByPlan(L, Div.Out, Tiler);
    const OutL = Layout(@Tuple(&.{ Zip.TileS, Zip.RestS }), @Tuple(&.{ Zip.TileD, Zip.RestD }));
    return struct {
        const Out = OutL;
        fn apply(l: L, tiler: Tiler) Out {
            const d = Div.apply(l, tiler);
            const z = Zip.unzip(d);
            return .{
                .shape = .{ z.ts, z.rs },
                .stride = .{ z.td, z.rd },
            };
        }
    };
}

/// Regroups `logicalDivide(layout, tiler)` into `((Tile_0, ...), (Rest_0, ..., trailing))`.
pub fn zippedDivide(l: anytype, tiler: anytype) ZippedDividePlan(@TypeOf(l), @TypeOf(tiler)).Out {
    return ZippedDividePlan(@TypeOf(l), @TypeOf(tiler)).apply(l, tiler);
}

fn RepeatAllType(comptime n: usize) type {
    if (n == 1) return All;
    return @Tuple(&@as([n]type, @splat(All)));
}

fn repeatAllVal(comptime n: usize) RepeatAllType(n) {
    if (comptime n == 1) return all;
    var out: RepeatAllType(n) = undefined;
    inline for (0..n) |i| out[i] = all;
    return out;
}

fn PadRestCoordType(comptime RestShape: type, comptime Coord: type) type {
    if (!isTuple(RestShape)) {
        // Normalize singleton tuple coordinate when rest is scalar.
        if (isTuple(Coord)) {
            const c_types = @typeInfo(Coord).@"struct".field_types;
            if (c_types.len == 1) return c_types[0];
        }
        return Coord;
    }
    if (!isTuple(Coord)) return Coord; // bare `all` preserves rest subtree; scalar indexes rest flatly
    const rest_rank = @typeInfo(RestShape).@"struct".field_types.len;
    const c_types = @typeInfo(Coord).@"struct".field_types;
    if (c_types.len > rest_rank) {
        @compileError(std.fmt.comptimePrint(
            "localTile coord rank ({d}) exceeds rest rank ({d})",
            .{ c_types.len, rest_rank },
        ));
    }
    if (c_types.len == rest_rank) return Coord;
    var out: [rest_rank]type = undefined;
    for (0..c_types.len) |i| out[i] = c_types[i];
    for (c_types.len..rest_rank) |i| out[i] = All;
    return @Tuple(&out);
}

fn padRestCoord(comptime RestShape: type, coord: anytype) PadRestCoordType(RestShape, @TypeOf(coord)) {
    const C = @TypeOf(coord);
    if (comptime !isTuple(RestShape)) {
        if (comptime isTuple(C)) {
            const c_len = @typeInfo(C).@"struct".field_types.len;
            if (comptime c_len == 1) return coord[0];
        }
        return coord;
    }
    if (comptime !isTuple(C)) return coord;
    const rest_rank = @typeInfo(RestShape).@"struct".field_types.len;
    const c_len = @typeInfo(C).@"struct".field_types.len;
    if (comptime c_len == rest_rank) return coord;
    var out: PadRestCoordType(RestShape, C) = undefined;
    inline for (0..c_len) |i| out[i] = coord[i];
    inline for (c_len..rest_rank) |i| out[i] = all;
    return out;
}

fn LocalTilePlan(comptime L: type, comptime Tiler: type, comptime TileCoord: type) type {
    @setEvalBranchQuota(100_000);
    if (isComposedLayout(L)) {
        const InnerPlan = LocalTilePlan(L.InnerType, Tiler, TileCoord);
        const Abs = composed_mod.AbsorbPlan(L, InnerPlan.Out);
        return struct {
            const Out = Abs.Out;
            fn apply(l: L, tiler: Tiler, tile_coord: TileCoord) Out {
                return Abs.apply(l, InnerPlan.apply(l.inner, tiler, tile_coord));
            }
        };
    }
    const Z = ZippedDividePlan(L, Tiler);
    const ZOut = Z.Out;
    const z_shapes = @typeInfo(ZOut.Shape).@"struct".field_types;
    const tile_rank = if (isTuple(z_shapes[0])) @typeInfo(z_shapes[0]).@"struct".field_types.len else 1;
    const PaddedCoord = PadRestCoordType(z_shapes[1], TileCoord);
    const SliceCoord = @Tuple(&.{ RepeatAllType(tile_rank), PaddedCoord });
    const OutType = layout_mod.SliceWithOffsetReturn(ZOut, SliceCoord);

    return struct {
        const Out = OutType;
        fn apply(l: L, tiler: Tiler, tile_coord: TileCoord) Out {
            const z = Z.apply(l, tiler);
            const padded = padRestCoord(z_shapes[1], tile_coord);
            return z.sliceWithOffset(.{ repeatAllVal(tile_rank), padded });
        }
    };
}

pub fn LocalTileReturn(comptime L: type, comptime Tiler: type, comptime TileCoord: type) type {
    return LocalTilePlan(L, Tiler, TileCoord).Out;
}

/// Extracts one CTA's tile layout + linear offset from `layout`:
/// `zippedDivide(layout, tiler).sliceWithOffset(.{ repeatAll(tile_rank), tile_coord })`.
pub fn localTile(
    l: anytype,
    tiler: anytype,
    tile_coord: anytype,
) LocalTilePlan(@TypeOf(l), @TypeOf(tiler), @TypeOf(tile_coord)).Out {
    return LocalTilePlan(@TypeOf(l), @TypeOf(tiler), @TypeOf(tile_coord)).apply(l, tiler, tile_coord);
}

fn staticProduct(comptime S: type) comptime_int {
    if (isIntType(S)) return S.value;
    const types = @typeInfo(S).@"struct".field_types;
    var prod: comptime_int = 1;
    inline for (types) |FieldT| {
        prod *= staticProduct(FieldT);
    }
    return prod;
}

fn ProductEachType(comptime S: type) type {
    if (!isTuple(S)) return Int(staticProduct(S));
    const types = @typeInfo(S).@"struct".field_types;
    var out: [types.len]type = undefined;
    inline for (types, 0..) |FieldT, i| {
        out[i] = Int(staticProduct(FieldT));
    }
    return @Tuple(&out);
}

fn LocalPartitionPlan(comptime L: type, comptime ThreadLayout: type) type {
    @setEvalBranchQuota(100_000);
    if (isComposedLayout(L)) {
        const InnerPlan = LocalPartitionPlan(L.InnerType, ThreadLayout);
        const Abs = composed_mod.AbsorbPlan(L, InnerPlan.Out);
        return struct {
            const Out = Abs.Out;
            fn apply(l: L, thread_layout: ThreadLayout, tid: u32) Out {
                return Abs.apply(l, InnerPlan.apply(l.inner, thread_layout, tid));
            }
        };
    }
    if (!isLayoutType(L)) @compileError("localPartition expects a Layout or ComposedLayout, got " ++ @typeName(L));
    if (!isLayoutType(ThreadLayout)) @compileError("localPartition thread_layout must be a plain Layout");
    if (!ThreadLayout.is_static) @compileError("localPartition requires a static compact bijective thread_layout");

    const TilerT = ProductEachType(ThreadLayout.Shape);
    const Z = ZippedDividePlan(L, TilerT);
    const ZOut = Z.Out;
    const z_shapes = @typeInfo(ZOut.Shape).@"struct".field_types;
    const rest_rank = if (isTuple(z_shapes[1])) @typeInfo(z_shapes[1]).@"struct".field_types.len else 1;
    const ThrCoord = @TypeOf(@as(ThreadLayout, undefined).getFlatCoord(0));
    const SliceCoord = @Tuple(&.{ ThrCoord, RepeatAllType(rest_rank) });
    const OutType = layout_mod.SliceWithOffsetReturn(ZOut, SliceCoord);

    return struct {
        const Out = OutType;
        fn apply(l: L, thread_layout: ThreadLayout, tid: u32) Out {
            const z = Z.apply(l, int.staticValue(TilerT));
            const thr_coord = thread_layout.getFlatCoord(@as(ThreadLayout.Index, tid));
            return z.sliceWithOffset(.{ thr_coord, repeatAllVal(rest_rank) });
        }
    };
}

pub fn LocalPartitionReturn(comptime L: type, comptime ThreadLayout: type) type {
    return LocalPartitionPlan(L, ThreadLayout).Out;
}

/// Tiles `layout` by `productEach(thread_layout.shape)` and slices at
/// `.{ thread_layout.getFlatCoord(tid), repeatAll(rest_rank) }` -> `.{ .layout, .offset }`.
pub fn localPartition(
    l: anytype,
    thread_layout: anytype,
    tid: u32,
) LocalPartitionPlan(@TypeOf(l), @TypeOf(thread_layout)).Out {
    return LocalPartitionPlan(@TypeOf(l), @TypeOf(thread_layout)).apply(l, thread_layout, tid);
}


fn UpcastTreePlan(comptime S: type, comptime D: type, comptime n: comptime_int) type {
    if (isTuple(S)) {
        const s_types = @typeInfo(S).@"struct".field_types;
        const d_types = @typeInfo(D).@"struct".field_types;
        const len = s_types.len;
        const plans = comptime blk: {
            var out_s: [len]type = undefined;
            var out_d: [len]type = undefined;
            for (0..len) |i| {
                const Sub = UpcastTreePlan(s_types[i], d_types[i], n);
                out_s[i] = Sub.OutS;
                out_d[i] = Sub.OutD;
            }
            break :blk .{ .OutS = @Tuple(&out_s), .OutD = @Tuple(&out_d) };
        };
        return struct {
            const OutS = plans.OutS;
            const OutD = plans.OutD;
            fn apply(s: S, d: D) struct { s: OutS, d: OutD } {
                var os: OutS = undefined;
                var od: OutD = undefined;
                inline for (0..len) |i| {
                    const Sub = UpcastTreePlan(s_types[i], d_types[i], n);
                    const r = Sub.apply(s[i], d[i]);
                    os[i] = r.s;
                    od[i] = r.d;
                }
                return .{ .s = os, .d = od };
            }
        };
    }

    if (isIntType(D) and D.value == 0) {
        return struct {
            const OutS = S;
            const OutD = Int(0);
            fn apply(s: S, _: D) struct { s: OutS, d: OutD } {
                return .{ .s = s, .d = .{} };
            }
        };
    }

    if (isRuntimeUInt(D)) {
        return struct {
            const OutS = S;
            const OutD = D;
            fn apply(s: S, d: D) struct { s: OutS, d: OutD } {
                if (comptime n > std.math.maxInt(D)) {
                    std.debug.assert(d == 0);
                    return .{ .s = s, .d = 0 };
                }
                std.debug.assert(d % @as(D, n) == 0);
                return .{ .s = s, .d = d / @as(D, n) };
            }
        };
    }

    const dv: comptime_int = D.value;
    if (dv < n) {
        if (@rem(n, dv) != 0) {
            @compileError(std.fmt.comptimePrint(
                "upcast({d}) requires factor n to be divisible by sub-vector stride {d}",
                .{ n, dv },
            ));
        }
        const factor: comptime_int = @divExact(n, dv);
        if (isIntType(S)) {
            if (@rem(S.value, factor) != 0) {
                @compileError(std.fmt.comptimePrint(
                    "upcast({d}) requires whole-vector divisibility: extent {d} is not divisible by {d}",
                    .{ n, S.value, factor },
                ));
            }
            return struct {
                const OutS = Int(@divExact(S.value, factor));
                const OutD = Int(1);
                fn apply(_: S, _: D) struct { s: OutS, d: OutD } {
                    return .{ .s = .{}, .d = .{} };
                }
            };
        } else {
            if (factor > std.math.maxInt(S)) {
                @compileError("upcast sub-vector factor exceeds positive dynamic extent range of " ++ @typeName(S));
            }
            return struct {
                const OutS = S;
                const OutD = Int(1);
                fn apply(s: S, _: D) struct { s: OutS, d: OutD } {
                    std.debug.assert(s % @as(S, factor) == 0);
                    return .{ .s = s / @as(S, factor), .d = .{} };
                }
            };
        }
    } else {
        if (@rem(dv, n) != 0) {
            @compileError(std.fmt.comptimePrint(
                "upcast({d}) requires stride {d} to be divisible by n",
                .{ n, dv },
            ));
        }
        return struct {
            const OutS = S;
            const OutD = Int(@divExact(dv, n));
            fn apply(s: S, _: D) struct { s: OutS, d: OutD } {
                return .{ .s = s, .d = .{} };
            }
        };
    }
}

fn UpcastPlan(comptime L: type, comptime n: comptime_int) type {
    @setEvalBranchQuota(20_000);
    if (n < 1) @compileError("upcast requires n >= 1");
    if (isComposedLayout(L)) {
        if (n == 1) {
            return struct {
                const Out = L;
                fn apply(l: L) Out {
                    return l;
                }
            };
        }
        const NewOuter = swizzle_mod.UpcastSwizzle(L.OuterType, n);
        const InnerUp = UpcastPlan(L.InnerType, n);
        const OffT = L.Offset;
        if (isIntType(OffT)) {
            if (@rem(OffT.value, n) != 0) {
                @compileError(std.fmt.comptimePrint(
                    "upcast({d}) on ComposedLayout requires static offset {d} to be divisible by {d}",
                    .{ n, OffT.value, n },
                ));
            }
            const NewOffT = Int(@divExact(OffT.value, n));
            return struct {
                const Out = composed_mod.ComposedLayout(NewOuter, NewOffT, InnerUp.Out);
                fn apply(l: L) Out {
                    return composed_mod.makeComposedLayout(NewOuter, NewOffT{}, InnerUp.apply(l.inner));
                }
            };
        }
        return struct {
            const Out = composed_mod.ComposedLayout(NewOuter, OffT, InnerUp.Out);
            fn apply(l: L) Out {
                const new_off: OffT = if (comptime n > std.math.maxInt(OffT)) blk: {
                    std.debug.assert(l.offset == 0);
                    break :blk 0;
                } else blk: {
                    std.debug.assert(l.offset % @as(OffT, n) == 0);
                    break :blk l.offset / @as(OffT, n);
                };
                return composed_mod.makeComposedLayout(NewOuter, new_off, InnerUp.apply(l.inner));
            }
        };
    }
    if (!isLayoutType(L)) @compileError("upcast expects a Layout or ComposedLayout, got " ++ @typeName(L));
    if (n == 1) {
        return struct {
            const Out = L;
            fn apply(l: L) Out {
                return l;
            }
        };
    }
    const Tree = UpcastTreePlan(L.Shape, L.Stride, n);
    const OutL = Layout(Tree.OutS, Tree.OutD);
    return struct {
        const Out = OutL;
        fn apply(l: L) Out {
            const r = Tree.apply(l.shape, l.stride);
            return .{ .shape = r.s, .stride = r.d };
        }
    };
}

/// Vectorizes `layout` to view `n` contiguous elements as 1 vector (requires `n >= 1`).
pub fn upcast(l: anytype, comptime n: comptime_int) UpcastPlan(@TypeOf(l), n).Out {
    return UpcastPlan(@TypeOf(l), n).apply(l);
}

fn hasStaticStrideOne(comptime D: type) bool {
    if (isIntType(D)) return D.value == 1;
    if (isTuple(D)) {
        const types = @typeInfo(D).@"struct".field_types;
        inline for (types) |FieldT| {
            if (hasStaticStrideOne(FieldT)) return true;
        }
    }
    return false;
}

fn DowncastScaleType(comptime T: type, comptime n: comptime_int, comptime Idx: type) type {
    if (isIntType(T)) {
        const prod = T.value * n;
        if (prod > std.math.maxInt(u64)) @compileError("downcast static product exceeds u64 range");
        return Int(prod);
    }
    return Idx;
}

fn DowncastTreeTypes(comptime S: type, comptime D: type, comptime n: comptime_int, comptime Idx: type) struct { OutS: type, OutD: type } {
    if (isTuple(S)) {
        const s_types = @typeInfo(S).@"struct".field_types;
        const d_types = @typeInfo(D).@"struct".field_types;
        var out_s: [s_types.len]type = undefined;
        var out_d: [s_types.len]type = undefined;
        for (0..s_types.len) |i| {
            const sub = DowncastTreeTypes(s_types[i], d_types[i], n, Idx);
            out_s[i] = sub.OutS;
            out_d[i] = sub.OutD;
        }
        return .{ .OutS = @Tuple(&out_s), .OutD = @Tuple(&out_d) };
    }
    if (isIntType(D) and D.value == 1) {
        return .{ .OutS = DowncastScaleType(S, n, Idx), .OutD = Int(1) };
    }
    return .{ .OutS = S, .OutD = DowncastScaleType(D, n, Idx) };
}

fn evalDowncastTree(
    comptime S: type,
    comptime D: type,
    comptime n: comptime_int,
    comptime Idx: type,
    s: S,
    d: D,
) struct {
    s: DowncastTreeTypes(S, D, n, Idx).OutS,
    d: DowncastTreeTypes(S, D, n, Idx).OutD,
} {
    const TOut = comptime DowncastTreeTypes(S, D, n, Idx);
    if (comptime isTuple(S)) {
        const s_types = @typeInfo(S).@"struct".field_types;
        const d_types = @typeInfo(D).@"struct".field_types;
        var os: TOut.OutS = undefined;
        var od: TOut.OutD = undefined;
        inline for (0..s_types.len) |i| {
            const r = evalDowncastTree(s_types[i], d_types[i], n, Idx, s[i], d[i]);
            os[i] = r.s;
            od[i] = r.d;
        }
        return .{ .s = os, .d = od };
    }
    if (comptime isIntType(D) and D.value == 1) {
        if (comptime isIntType(S)) return .{ .s = .{}, .d = .{} };
        const x: Idx = @as(Idx, s);
        std.debug.assert(x <= std.math.maxInt(Idx) / @as(Idx, n));
        return .{ .s = x * @as(Idx, n), .d = .{} };
    }
    if (comptime isIntType(D)) return .{ .s = s, .d = .{} };
    const x: Idx = @as(Idx, d);
    std.debug.assert(x <= std.math.maxInt(Idx) / @as(Idx, n));
    return .{ .s = s, .d = x * @as(Idx, n) };
}

fn DowncastPlan(comptime L: type, comptime n: comptime_int) type {
    @setEvalBranchQuota(20_000);
    if (n < 1) @compileError("downcast requires n >= 1");
    if (isComposedLayout(L)) {
        if (n == 1) {
            return struct {
                const Out = L;
                fn apply(l: L) Out {
                    return l;
                }
            };
        }
        const NewOuter = swizzle_mod.DowncastSwizzle(L.OuterType, n);
        const InnerDown = DowncastPlan(L.InnerType, n);
        const OffT = L.Offset;
        if (isIntType(OffT)) {
            const prod = OffT.value * n;
            if (prod > std.math.maxInt(u64)) {
                @compileError("downcast static ComposedLayout offset exceeds u64 range");
            }
            const NewOffT = Int(prod);
            return struct {
                const Out = composed_mod.ComposedLayout(NewOuter, NewOffT, InnerDown.Out);
                fn apply(l: L) Out {
                    return composed_mod.makeComposedLayout(NewOuter, NewOffT{}, InnerDown.apply(l.inner));
                }
            };
        }
        const OutW = if (OffT == u64 or InnerDown.Out.Index == u64 or n > std.math.maxInt(u32)) u64 else u32;
        return struct {
            const Out = composed_mod.ComposedLayout(NewOuter, OutW, InnerDown.Out);
            fn apply(l: L) Out {
                const x: OutW = @as(OutW, l.offset);
                std.debug.assert(x <= std.math.maxInt(OutW) / @as(OutW, n));
                return composed_mod.makeComposedLayout(NewOuter, x * @as(OutW, n), InnerDown.apply(l.inner));
            }
        };
    }
    if (!isLayoutType(L)) @compileError("downcast expects a Layout or ComposedLayout, got " ++ @typeName(L));
    if (n == 1) {
        return struct {
            const Out = L;
            fn apply(l: L) Out {
                return l;
            }
        };
    }
    if (!hasStaticStrideOne(L.Stride)) {
        @compileError("downcast(n > 1) requires at least one static stride-Int(1) leaf");
    }
    const Probe = DowncastTreeTypes(L.Shape, L.Stride, n, L.Index);
    const ProbeL = Layout(Probe.OutS, Probe.OutD);
    const OutIdx = ProbeL.Index;
    const Final = DowncastTreeTypes(L.Shape, L.Stride, n, OutIdx);
    const OutL = Layout(Final.OutS, Final.OutD);
    return struct {
        const Out = OutL;
        fn apply(l: L) Out {
            const r = evalDowncastTree(L.Shape, L.Stride, n, OutIdx, l.shape, l.stride);
            return .{ .shape = r.s, .stride = r.d };
        }
    };
}

/// Expands stride-1 modes by `n` and scales other strides by `n` (requires `n >= 1`).
pub fn downcast(l: anytype, comptime n: comptime_int) DowncastPlan(@TypeOf(l), n).Out {
    return DowncastPlan(@TypeOf(l), n).apply(l);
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

test "FilterPlan strips broadcast modes and collapses all-broadcast to 1:0" {
    const StaticLayout = layout_mod.StaticLayout;
    const B = StaticLayout(.{ 4, 8, 2 }, .{ 1, 0, 4 }){};
    try std.testing.expect(@TypeOf(FilterPlan(@TypeOf(B)).apply(B)) == StaticLayout(8, 1));
    const AllB = StaticLayout(.{ 4, 8 }, .{ 0, 0 }){};
    try std.testing.expect(@TypeOf(FilterPlan(@TypeOf(AllB)).apply(AllB)) == StaticLayout(1, 0));
}

test "ComplementPlan handles contiguous, strided, all-broadcast, and unsorted layouts" {
    const StaticLayout = layout_mod.StaticLayout;
    const StaticColMajor = layout_mod.StaticColMajor;

    const L1 = StaticLayout(4, 1){};
    try std.testing.expect(@TypeOf(ComplementPlan(@TypeOf(L1), Int(24)).apply(L1, Int(24){})) == StaticLayout(6, 4));

    const L2 = StaticLayout(4, 2){};
    try std.testing.expect(@TypeOf(ComplementPlan(@TypeOf(L2), Int(24)).apply(L2, Int(24){})) == StaticLayout(.{ 2, 3 }, .{ 1, 8 }));

    const AllB = StaticLayout(.{ 4, 8 }, .{ 0, 0 }){};
    const Cot = .{ Int(4){}, Int(8){} };
    try std.testing.expect(@TypeOf(ComplementPlan(@TypeOf(AllB), @TypeOf(Cot)).apply(AllB, Cot)) == StaticColMajor(32));

    const Unsorted = StaticLayout(.{ 2, 4 }, .{ 4, 1 }){};
    try std.testing.expect(@TypeOf(ComplementPlan(@TypeOf(Unsorted), Int(32)).apply(Unsorted, Int(32){})) == StaticLayout(4, 8));
}

test "ComplementPlan coalesces dynamic cotargets" {
    const StaticLayout = layout_mod.StaticLayout;
    var d8: u32 = 8;
    var d3: u32 = 3;
    _ = .{ &d8, &d3 };
    const L1 = StaticLayout(4, 1){};
    const C5 = ComplementPlan(@TypeOf(L1), @TypeOf(.{ d8, d3 })).apply(L1, .{ d8, d3 });
    try std.testing.expectEqual(@as(usize, 1), @TypeOf(C5).rank);
    try std.testing.expectEqual(@as(u32, 6), C5.shape);
    try std.testing.expect(@TypeOf(C5.stride) == Int(4));
}

test "logicalDivide avoids u32 ceil overflow on maxInt(u32) extent" {
    var max32: u32 = std.math.maxInt(u32);
    _ = &max32;
    const DivMax = logicalDivide(layout_mod.makeLayout(max32, Int(1){}), Int(2){});
    try std.testing.expectEqual(@as(u32, 0x8000_0000), DivMax.shape[1]);
    try std.testing.expect(@TypeOf(DivMax.stride[1]) == Int(2));

}

test "logicalDivide avoids u32 overflow when tiler running divisor reaches 2^32" {
    const StaticLayout = layout_mod.StaticLayout;
    var max32: u32 = std.math.maxInt(u32);
    _ = &max32;
    const Div65k = logicalDivide(layout_mod.makeLayout(max32, Int(1){}), StaticLayout(65536, 65536){});
    try std.testing.expect(@TypeOf(Div65k.shape[0]) == Int(65536));
    try std.testing.expect(@TypeOf(Div65k.stride[0]) == Int(65536));
    try std.testing.expect(@TypeOf(Div65k.shape[1][0]) == Int(65536));
    try std.testing.expectEqual(@as(u64, 1), Div65k.shape[1][1]);
}

test "localTile tiles dynamic global matrix with partial K tail" {
    const makeLayout = layout_mod.makeLayout;
    var m: u32 = 300;
    var k: u32 = 100;
    var cta_m: u32 = 1;
    _ = .{ &m, &k, &cta_m };

    const gA_layout = makeLayout(.{ m, k }, .{ @as(u64, k), Int(1){} });
    const gA_cta = localTile(gA_layout, .{ Int(128){}, Int(32){} }, .{ cta_m, all });
    try std.testing.expect(@TypeOf(gA_cta.layout.shape[0]) == Int(128));
    try std.testing.expect(@TypeOf(gA_cta.layout.shape[1]) == Int(32));
    try std.testing.expectEqual(@as(u32, 4), gA_cta.layout.shape[2]);
    try std.testing.expectEqual(@as(u64, 128 * 100), gA_cta.offset);
    try std.testing.expectEqual(@as(u64, 3 * 100 + 2 * 32 + 5), gA_cta.layout.crd2idx(.{ 3, 5, 2 }));
}

test "localTile pads short tile_coord and supports bare all and flat rest coords" {
    const StaticRowMajor = layout_mod.StaticRowMajor;
    const A3 = StaticRowMajor(.{ 128, 32, 4 }){};
    const A3_t = localTile(A3, .{ Int(64){}, Int(16){} }, .{ 1, 1 });
    try std.testing.expectEqual(@as(usize, 3), @TypeOf(A3_t.layout).rank);
    try std.testing.expect(@TypeOf(A3_t.layout.shape[0]) == Int(64));
    try std.testing.expect(@TypeOf(A3_t.layout.shape[1]) == Int(16));
    try std.testing.expect(@TypeOf(A3_t.layout.shape[2]) == Int(4));
    try std.testing.expectEqual(A3.crd2idx(.{ 64 + 3, 16 + 5, 2 }), A3_t.offset + A3_t.layout.crd2idx(.{ 3, 5, 2 }));

    const LT_all = localTile(StaticRowMajor(.{ 8, 8 }){}, .{ Int(4){}, Int(4){} }, all);
    try std.testing.expectEqual(@as(usize, 3), @TypeOf(LT_all.layout).rank);
    const LT_flat = localTile(StaticRowMajor(.{ 8, 8 }){}, .{ Int(4){}, Int(4){} }, 3);
    try std.testing.expectEqual(@as(u32, 4 * 8 + 4), LT_flat.offset);
    const LT_1d = localTile(StaticRowMajor(16){}, Int(4){}, .{2});
    try std.testing.expectEqual(@as(u32, 8), LT_1d.offset);
}

test "zippedDivide regroups nested and singleton tuple tilers" {
    const StaticLayout = layout_mod.StaticLayout;
    const StaticRowMajor = layout_mod.StaticRowMajor;

    const ZSingle = zippedDivide(StaticRowMajor(16){}, .{Int(4){}});
    try std.testing.expect(@TypeOf(ZSingle) == StaticLayout(.{ 4, 4 }, .{ 1, 4 }));

    const NestedL = StaticRowMajor(.{ .{ 8, 12 }, 5 }){};
    const ZNested = zippedDivide(NestedL, .{ .{ Int(2){}, Int(3){} }, Int(5){} });
    try std.testing.expect(@TypeOf(ZNested.shape) == @Tuple(&.{
        @Tuple(&.{ @Tuple(&.{ Int(2), Int(3) }), Int(5) }),
        @Tuple(&.{ @Tuple(&.{ Int(4), Int(4) }), Int(1) }),
    }));
}

test "localPartition distributes tiles across flat, hierarchical, 1D, and partial-rank threads" {
    const StaticLayout = layout_mod.StaticLayout;
    const StaticRowMajor = layout_mod.StaticRowMajor;

    const tile_vec = StaticRowMajor(.{ 128, 4 }){};
    const Thr = StaticRowMajor(.{ 64, 4 }){};
    for (0..256) |tid_usize| {
        const tid: u32 = @intCast(tid_usize);
        const part = localPartition(tile_vec, Thr, tid);
        try std.testing.expect(@TypeOf(part.layout) == StaticLayout(.{ 2, 1 }, .{ 256, 0 }));
        const row0 = tid / 4;
        const col0 = tid % 4;
        try std.testing.expectEqual(tile_vec.crd2idx(.{ row0, col0 }), part.offset + part.layout.crd2idx(.{ 0, 0 }));
        try std.testing.expectEqual(tile_vec.crd2idx(.{ row0 + 64, col0 }), part.offset + part.layout.crd2idx(.{ 1, 0 }));
    }

    const HThr = StaticRowMajor(.{ .{ 2, 4 }, 8 }){};
    const Tile16 = StaticRowMajor(.{ 16, 16 }){};
    const hpart = localPartition(Tile16, HThr, 17);
    const fc = HThr.getFlatCoord(17);
    try std.testing.expectEqual(Tile16.crd2idx(.{ fc[0], fc[1] }), hpart.offset + hpart.layout.crd2idx(.{ 0, 0 }));
    try std.testing.expectEqual(Tile16.crd2idx(.{ fc[0] + 8, fc[1] + 8 }), hpart.offset + hpart.layout.crd2idx(.{ 1, 1 }));

    const P1 = localPartition(StaticRowMajor(16){}, StaticRowMajor(4){}, 2);
    try std.testing.expectEqual(@as(u32, 2), P1.offset);
    try std.testing.expect(@TypeOf(P1.layout) == StaticLayout(4, 4));

    const P3 = localPartition(StaticRowMajor(.{ 8, 8, 3 }){}, StaticRowMajor(.{ 4, 4 }){}, 5);
    try std.testing.expectEqual(@as(usize, 3), @TypeOf(P3.layout).rank);
    try std.testing.expectEqual((StaticRowMajor(.{ 8, 8, 3 }){}).crd2idx(.{ 1, 1, 2 }), P3.offset + P3.layout.crd2idx(.{ 0, 0, 2 }));
}

test "upcast and downcast round-trip vector and dynamic layouts" {
    const makeLayout = layout_mod.makeLayout;
    var k: u32 = 64;
    _ = &k;
    const f16_l = makeLayout(.{ Int(128){}, Int(32){} }, .{ k, Int(1){} });
    const vec_l = upcast(f16_l, 8);
    try std.testing.expect(@TypeOf(vec_l.shape) == @Tuple(&.{ Int(128), Int(4) }));
    try std.testing.expectEqual(@as(u32, 8), vec_l.stride[0]);
    try std.testing.expect(@TypeOf(vec_l.stride[1]) == Int(1));

    const back_l = downcast(vec_l, 8);
    try std.testing.expect(@TypeOf(back_l.shape) == @Tuple(&.{ Int(128), Int(32) }));
    try std.testing.expectEqual(@as(u32, 64), back_l.stride[0]);
    try std.testing.expect(@TypeOf(back_l.stride[1]) == Int(1));

    var dyn_n: u32 = 32;
    _ = &dyn_n;
    const dyn_u = upcast(makeLayout(.{ Int(4){}, dyn_n }, .{ dyn_n, Int(1){} }), 8);
    try std.testing.expectEqual(@as(u32, 4), dyn_u.shape[1]);
    try std.testing.expectEqual(@as(u32, 4), dyn_u.stride[0]);
    const dyn_d = downcast(dyn_u, 8);
    try std.testing.expectEqual(@as(u32, 32), dyn_d.shape[1]);
    try std.testing.expectEqual(@as(u32, 32), dyn_d.stride[0]);
}

test "upcast and downcast handle broadcast, sub-vector stride, and n == 1 identity" {
    const StaticLayout = layout_mod.StaticLayout;
    const bcast = StaticLayout(.{ 4, 16 }, .{ 0, 1 }){};
    try std.testing.expect(@TypeOf(upcast(bcast, 4)) == StaticLayout(.{ 4, 4 }, .{ 0, 1 }));
    try std.testing.expect(@TypeOf(downcast(bcast, 4)) == StaticLayout(.{ 4, 64 }, .{ 0, 1 }));

    const up4 = upcast(StaticLayout(8, 2){}, 4);
    try std.testing.expect(@TypeOf(up4) == StaticLayout(4, 1));
    try std.testing.expect(@TypeOf(downcast(up4, 4)) == StaticLayout(16, 1));

    const no_one = StaticLayout(.{ 4, 8 }, .{ 16, 2 }){};
    try std.testing.expect(@TypeOf(upcast(no_one, 1)) == @TypeOf(no_one));
    try std.testing.expect(@TypeOf(downcast(no_one, 1)) == @TypeOf(no_one));
}

test "upcast handles oversized divisor with dynamic zero stride" {
    var zero_d: u32 = 0;
    _ = &zero_d;
    try std.testing.expectEqual(@as(u32, 0), upcast(layout_mod.makeLayout(Int(4){}, zero_d), 1 << 32).stride);
}

test "downcast widens Index to u64 when static product exceeds u32" {
    var dyn_m: u32 = 4;
    _ = &dyn_m;
    const wide_d = downcast(layout_mod.makeLayout(.{ dyn_m, Int(1 << 30){} }, .{ @as(u32, 1 << 30), Int(1){} }), 8);
    try std.testing.expect(@TypeOf(wide_d).Index == u64);
    try std.testing.expect(@TypeOf(wide_d.shape[1]) == Int(1 << 33));
    try std.testing.expectEqual(@as(u64, 1 << 33), wide_d.stride[0]);
}

test "ComposedLayout upcast, downcast, and localPartition preserve swizzled indices" {
    const Sw = swizzle_mod.Swizzle(3, 3, 3);
    const SmemA = layout_mod.StaticLayout(.{ 128, 32, 4 }, .{ 32, 1, 128 * 32 });
    const sA = composed_mod.makeComposedLayout(Sw, Int(0){}, SmemA{});

    var stage: u32 = 3;
    _ = &stage;
    const sA_stage = sA.slice(.{ all, all, stage });
    const sA_vec = upcast(sA_stage, 8);
    try std.testing.expect(@TypeOf(sA_vec).OuterType == swizzle_mod.Swizzle(3, 0, 3));
    try std.testing.expectEqual(@as(u32, stage * 512), sA_vec.offset);

    const sA_back = downcast(sA_vec, 8);
    try std.testing.expect(@TypeOf(sA_back).OuterType == Sw);
    try std.testing.expectEqual(@as(u32, stage * 4096), sA_back.offset);
    try std.testing.expectEqual(sA_stage.crd2idx(.{ 17, 24 }), sA_back.crd2idx(.{ 17, 24 }));

    const Thr = layout_mod.StaticRowMajor(.{ 64, 4 }){};
    for (0..256) |tid_u| {
        const tid: u32 = @intCast(tid_u);
        const part = localPartition(sA_vec, Thr, tid);
        try std.testing.expect(@TypeOf(part.offset) == Int(0));
        const r0 = tid / 4;
        const c0 = tid % 4;
        try std.testing.expectEqual(sA.crd2idx(.{ r0, c0 * 8, stage }) / 8, part.layout.crd2idx(.{ 0, 0 }));
        try std.testing.expectEqual(sA.crd2idx(.{ r0 + 64, c0 * 8, stage }) / 8, part.layout.crd2idx(.{ 1, 0 }));
    }
}

test "ComposedLayout compose with tiler and Layout RHS" {
    const Sw = swizzle_mod.Swizzle(3, 3, 3);
    const SmemA = layout_mod.StaticLayout(.{ 128, 32, 4 }, .{ 32, 1, 128 * 32 });
    const sA = composed_mod.makeComposedLayout(Sw, Int(0){}, SmemA{});

    var stage: u32 = 3;
    _ = &stage;
    const sA_stage = sA.slice(.{ all, all, stage });

    const comp_tiler = compose(sA_stage, .{ Int(8){}, Int(8){} });
    try std.testing.expectEqual(sA_stage.crd2idx(.{ 5, 3 }), comp_tiler.crd2idx(.{ 5, 3 }));
    const B_comp = layout_mod.StaticLayout(.{ 8, 8 }, .{ 1, 128 }){};
    const comp_layout = compose(sA_stage, B_comp);
    try std.testing.expectEqual(sA_stage.crd2idx(B_comp.crd2idx(.{ 5, 3 })), comp_layout.crd2idx(.{ 5, 3 }));
}

test "ComposedLayout localTile absorbs offset with zero displacement" {
    const Sw = swizzle_mod.Swizzle(3, 3, 3);
    const SmemA = layout_mod.StaticLayout(.{ 128, 32, 4 }, .{ 32, 1, 128 * 32 });
    const sA = composed_mod.makeComposedLayout(Sw, Int(0){}, SmemA{});

    var stage: u32 = 3;
    _ = &stage;
    const sA_stage = sA.slice(.{ all, all, stage });

    const lt = localTile(sA_stage, .{ Int(64){}, Int(16){} }, .{ 1, 1 });
    try std.testing.expect(@TypeOf(lt.offset) == Int(0));
    try std.testing.expectEqual(sA_stage.crd2idx(.{ 64 + 7, 16 + 5 }), lt.layout.crd2idx(.{ 7, 5 }));
}

test "ComposedLayout upcast and downcast n == 1 identity" {
    const Sw = swizzle_mod.Swizzle(3, 3, 3);
    const NonUnit = composed_mod.makeComposedLayout(Sw, Int(0){}, layout_mod.StaticLayout(.{ 4, 8 }, .{ 16, 2 }){});
    try std.testing.expect(@TypeOf(upcast(NonUnit, 1)) == @TypeOf(NonUnit));
    try std.testing.expect(@TypeOf(downcast(NonUnit, 1)) == @TypeOf(NonUnit));
}

test "ComposedLayout downcast widens dynamic offset to u64" {
    var dyn_off: u32 = 1 << 30;
    _ = &dyn_off;
    const WideInner = layout_mod.makeLayout(.{ Int(4){}, Int(1 << 30){} }, .{ Int(1 << 30){}, Int(1){} });
    const WideComp = composed_mod.makeComposedLayout(swizzle_mod.Swizzle(3, 0, 3), dyn_off, WideInner);
    const WideDown = downcast(WideComp, 8);
    try std.testing.expect(@TypeOf(WideDown.offset) == u64);
    try std.testing.expectEqual(@as(u64, 1 << 33), WideDown.offset);
}
