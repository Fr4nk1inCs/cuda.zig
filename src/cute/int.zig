const std = @import("std");

/// Zero-sized comptime integer constant.
/// Used when mixing static and runtime ints (`u32`/`u64`).
///
/// ```zig
/// const layout = cute.makeLayout(.{ m, cute.Int(128){} }, .{ cute.Int(128){}, cute.Int(1){} });
/// ```
pub fn Int(comptime v: comptime_int) type {
    return struct {
        pub const value: comptime_int = v;
    };
}

/// Returns `v` as `comptime_int` for `Int(v){}`, or `x` unchanged for `u32`/`u64`.
pub inline fn intVal(x: anytype) IntValType(@TypeOf(x)) {
    const T = @TypeOf(x);
    if (comptime isIntType(T)) return T.value;
    return x;
}

fn IntValType(comptime T: type) type {
    if (isIntType(T)) return comptime_int;
    if (isRuntimeUInt(T)) return T;
    @compileError("intVal expects Int(v), u32, or u64, got " ++ @typeName(T));
}

/// Keeps a mode intact when slicing or tiling.
///
/// ```zig
/// const tile = gA.localTile(.{ cute.Int(128){}, cute.Int(32){} }, .{ cta_m, cute.all });
/// ```
pub const All = struct {};
pub const all: All = .{};

pub fn isIntType(comptime T: type) bool {
    return switch (@typeInfo(T)) {
        .@"struct" => |s| !s.is_tuple and @hasDecl(T, "value") and @TypeOf(T.value) == comptime_int and T == Int(T.value),
        else => false,
    };
}

pub fn isAll(comptime T: type) bool {
    return T == All;
}

pub fn isTuple(comptime T: type) bool {
    return switch (@typeInfo(T)) {
        .@"struct" => |s| s.is_tuple,
        else => false,
    };
}

pub fn isRuntimeUInt(comptime T: type) bool {
    return T == u32 or T == u64;
}

pub fn isScalarInt(comptime T: type) bool {
    return isIntType(T) or isRuntimeUInt(T);
}

pub fn isStaticType(comptime T: type) bool {
    if (comptime isIntType(T)) return true;
    if (comptime isTuple(T)) {
        const types = @typeInfo(T).@"struct".field_types;
        if (types.len == 0) return false;
        inline for (types) |FieldT| {
            if (!isStaticType(FieldT)) return false;
        }
        return true;
    }
    return false;
}

/// Normalizes anonymous tuple types with identical element types to one `@Tuple` type,
/// unwrapping 1-tuples to scalars.
pub fn CanonicalTuple(comptime T: type) type {
    if (isScalarInt(T)) return T;
    if (T == comptime_int) {
        @compileError("raw comptime_int is not allowed in CanonicalTuple; use Int(v){} for static or @as(u32, v) for dynamic");
    }
    if (!isTuple(T)) {
        @compileError("CanonicalTuple expects Int(v), u32, u64, or tuple thereof, got " ++ @typeName(T));
    }
    const types = @typeInfo(T).@"struct".field_types;
    if (types.len == 0) {
        @compileError("empty tuple is not allowed in CanonicalTuple");
    }
    if (types.len == 1) {
        return CanonicalTuple(types[0]);
    }
    var child_types: [types.len]type = undefined;
    inline for (types, 0..) |FieldT, i| {
        child_types[i] = CanonicalTuple(FieldT);
    }
    return @Tuple(&child_types);
}

pub fn canonicalize(x: anytype) CanonicalTuple(@TypeOf(x)) {
    const T = @TypeOf(x);
    const Out = CanonicalTuple(T);
    if (comptime isIntType(T)) return .{};
    if (comptime isRuntimeUInt(T)) return x;
    const len = @typeInfo(T).@"struct".field_types.len;
    if (comptime len == 1) {
        return canonicalize(x[0]);
    }
    var out: Out = undefined;
    inline for (0..len) |i| {
        out[i] = canonicalize(x[i]);
    }
    return out;
}

pub fn staticValue(comptime T: type) T {
    comptime {
        if (!isStaticType(T)) @compileError("staticValue requires a fully static type");
    }
    if (comptime isIntType(T)) return .{};
    const types = @typeInfo(T).@"struct".field_types;
    var out: T = undefined;
    inline for (types, 0..) |FieldT, i| {
        out[i] = staticValue(FieldT);
    }
    return out;
}

test "Int is zero-sized and carries comptime value" {
    const bM = Int(128){};
    const bN = Int(128){};
    const bK = Int(32){};
    try std.testing.expectEqual(@as(usize, 0), @sizeOf(@TypeOf(bM)));
    try std.testing.expectEqual(@as(comptime_int, 128), @TypeOf(bM).value);
    try std.testing.expectEqual(@as(comptime_int, 32), @TypeOf(bK).value);
    try std.testing.expect(@TypeOf(bM) == @TypeOf(bN));
    try std.testing.expect(@TypeOf(bM) != @TypeOf(bK));
}

test "intVal unwraps Int to comptime_int and passes runtime uints through" {
    try std.testing.expect(@TypeOf(intVal(Int(128){})) == comptime_int);
    try std.testing.expectEqual(@as(comptime_int, 128), intVal(Int(128){}));
    try std.testing.expectEqual(@as(comptime_int, -4), intVal(Int(-4){}));
    const coerced: u32 = intVal(Int(64){});
    try std.testing.expectEqual(@as(u32, 64), coerced);

    var a32: u32 = 17;
    var a64: u64 = 1_000_000_000_000;
    _ = .{ &a32, &a64 };
    try std.testing.expect(@TypeOf(intVal(a32)) == u32);
    try std.testing.expectEqual(@as(u32, 17), intVal(a32));
    try std.testing.expect(@TypeOf(intVal(a64)) == u64);
    try std.testing.expectEqual(@as(u64, 1_000_000_000_000), intVal(a64));
}

test "All sentinel is zero-sized" {
    try std.testing.expect(isAll(@TypeOf(all)));
    try std.testing.expect(!isAll(Int(0)));
    try std.testing.expectEqual(@as(usize, 0), @sizeOf(All));
}

test "type predicates classify Int, runtime uints, and tuples" {
    try std.testing.expect(isIntType(Int(128)));
    try std.testing.expect(!isIntType(u32));
    try std.testing.expect(!isIntType(All));
    try std.testing.expect(isRuntimeUInt(u32));
    try std.testing.expect(isRuntimeUInt(u64));
    try std.testing.expect(!isRuntimeUInt(Int(1)));
    try std.testing.expect(isScalarInt(Int(4)));
    try std.testing.expect(isScalarInt(u32));
    try std.testing.expect(!isScalarInt(All));
    try std.testing.expect(isTuple(@TypeOf(.{ Int(1){}, Int(2){} })));
    try std.testing.expect(!isTuple(Int(1)));
}

test "CanonicalTuple normalizes anonymous tuples" {
    // Keeps `m` runtime-known so `canonicalize` is not comptime-folded.
    var m: u32 = 128;
    _ = &m;

    const anon = .{ m, Int(1){} };
    try std.testing.expect(CanonicalTuple(@TypeOf(anon)) == @Tuple(&.{ u32, Int(1) }));

    const c = canonicalize(anon);
    try std.testing.expectEqual(@as(u32, 128), c[0]);
    try std.testing.expect(@TypeOf(c[1]) == Int(1));
}

test "CanonicalTuple unwraps nested 1-tuples" {
    var m: u32 = 128;
    _ = &m;

    try std.testing.expect(CanonicalTuple(@TypeOf(.{Int(4){}})) == Int(4));
    try std.testing.expect(CanonicalTuple(@TypeOf(.{.{m}})) == u32);
    try std.testing.expectEqual(@as(u32, 128), canonicalize(.{.{m}}));
}

test "CanonicalTuple handles nested tuples" {
    var m: u32 = 128;
    _ = &m;

    const nested = .{ .{ Int(4){}, m }, Int(8){} };
    const T_nested = CanonicalTuple(@TypeOf(nested));
    try std.testing.expect(T_nested == @Tuple(&.{ @Tuple(&.{ Int(4), u32 }), Int(8) }));

    const cn = canonicalize(nested);
    try std.testing.expectEqual(@as(u32, 128), cn[0][1]);
}

test "isStaticType and staticValue" {
    try std.testing.expect(!isStaticType(u32));
    try std.testing.expect(!isStaticType(u64));
    try std.testing.expect(!isStaticType(@Tuple(&.{ Int(4), u32 })));

    const S = CanonicalTuple(@TypeOf(.{ .{ Int(2){}, Int(4){} }, Int(8){} }));
    try std.testing.expect(isStaticType(S));
    try std.testing.expectEqual(@as(usize, 0), @sizeOf(S));

    const sv = staticValue(S);
    try std.testing.expect(@TypeOf(sv[0][0]) == Int(2));
    try std.testing.expect(@TypeOf(sv[1]) == Int(8));
}
