const std = @import("std");
const int = @import("int.zig");
const layout_mod = @import("layout.zig");
const swizzle_mod = @import("swizzle.zig");
const composed_mod = @import("composed_layout.zig");
const algebra = @import("algebra.zig");

const Int = int.Int;
const isPlainLayout = layout_mod.isLayoutType;
const isComposedLayout = composed_mod.isComposedLayout;

const TensorMarker = struct {};

pub fn isTensorType(comptime T: type) bool {
    return switch (@typeInfo(T)) {
        .@"struct" => |s| !s.is_tuple and
            @hasDecl(T, "is_tensor") and
            T.is_tensor == TensorMarker,
        else => false,
    };
}

/// Preserves `const`, `volatile`, `allowzero`, and `addrspace` while degrading over-alignment
/// (`>= @alignOf(child)`) to natural element alignment (`null`) and preserving under-alignment.
fn OffsetPtrAttrs(comptime Ptr: type) @TypeOf(@typeInfo(Ptr).pointer.attrs) {
    const info = @typeInfo(Ptr).pointer;
    var attrs = info.attrs;
    if (attrs.@"align") |a| {
        if (a >= @alignOf(info.child)) attrs.@"align" = null;
    }
    return attrs;
}

fn validateRecastElem(comptime T: type, comptime label: []const u8) void {
    if (@sizeOf(T) == 0) {
        @compileError("Tensor.recast " ++ label ++ " type must have nonzero size, got " ++ @typeName(T));
    }
    if (@bitSizeOf(T) != @sizeOf(T) * 8) {
        @compileError("Tensor.recast " ++ label ++ " type must be byte-aligned and unpadded, got " ++ @typeName(T));
    }
}

fn RecastPlan(comptime Ptr: type, comptime LayoutType: type, comptime NewT: type) type {
    const info = @typeInfo(Ptr).pointer;
    const Elem = info.child;
    validateRecastElem(Elem, "source");
    validateRecastElem(NewT, "target");

    var new_attrs = info.attrs;
    new_attrs.@"align" = null;
    const NewPtr = @Pointer(.many, new_attrs, NewT, null);

    const old_sz = @sizeOf(Elem);
    const new_sz = @sizeOf(NewT);

    if (new_sz == old_sz) {
        return struct {
            const Out = Tensor(NewPtr, LayoutType);
            fn apply(ptr: Ptr, layout: LayoutType) Out {
                return .{
                    .ptr = @ptrCast(@alignCast(ptr)),
                    .layout = layout,
                };
            }
        };
    } else if (new_sz > old_sz) {
        if (new_sz % old_sz != 0) {
            @compileError(std.fmt.comptimePrint(
                "Tensor.recast requires integral size ratio: @sizeOf({s})={d} not divisible by @sizeOf({s})={d}",
                .{ @typeName(NewT), new_sz, @typeName(Elem), old_sz },
            ));
        }
        const n = @divExact(new_sz, old_sz);
        const NewLayout = @TypeOf(algebra.upcast(@as(LayoutType, undefined), n));
        return struct {
            const Out = Tensor(NewPtr, NewLayout);
            fn apply(ptr: Ptr, layout: LayoutType) Out {
                return .{
                    .ptr = @ptrCast(@alignCast(ptr)),
                    .layout = algebra.upcast(layout, n),
                };
            }
        };
    } else {
        if (old_sz % new_sz != 0) {
            @compileError(std.fmt.comptimePrint(
                "Tensor.recast requires integral size ratio: @sizeOf({s})={d} not divisible by @sizeOf({s})={d}",
                .{ @typeName(Elem), old_sz, @typeName(NewT), new_sz },
            ));
        }
        const n = @divExact(old_sz, new_sz);
        const NewLayout = @TypeOf(algebra.downcast(@as(LayoutType, undefined), n));
        return struct {
            const Out = Tensor(NewPtr, NewLayout);
            fn apply(ptr: Ptr, layout: LayoutType) Out {
                return .{
                    .ptr = @ptrCast(@alignCast(ptr)),
                    .layout = algebra.downcast(layout, n),
                };
            }
        };
    }
}

fn SliceLayoutOf(comptime LayoutType: type, comptime Coord: type) type {
    if (isComposedLayout(LayoutType)) {
        const InnerRes = layout_mod.SliceWithOffsetReturn(LayoutType.InnerType, Coord);
        const Abs = composed_mod.AbsorbPlan(LayoutType, InnerRes);
        return @FieldType(Abs.Out, "layout");
    }
    return @FieldType(layout_mod.SliceWithOffsetReturn(LayoutType, Coord), "layout");
}

/// Pointer + layout view; zero size overhead when `LayoutType` is static.
pub fn Tensor(comptime Ptr: type, comptime LayoutType: type) type {
    const ptr_ti = @typeInfo(Ptr);
    if (ptr_ti != .pointer or ptr_ti.pointer.size != .many) {
        @compileError("Tensor expects a many-item pointer (`[*]T` or `[*]addrspace(...) T`), got " ++ @typeName(Ptr));
    }
    if (!isPlainLayout(LayoutType) and !isComposedLayout(LayoutType)) {
        @compileError("Tensor expects a plain `Layout` or `ComposedLayout`, got " ++ @typeName(LayoutType));
    }
    const info = ptr_ti.pointer;

    return struct {
        const Self = @This();

        pub const is_tensor = TensorMarker;
        pub const PtrType = Ptr;
        pub const Layout = LayoutType;
        pub const Elem = info.child;
        pub const ElemPtr = @Pointer(.one, OffsetPtrAttrs(Ptr), info.child, null);

        const ViewPtr = if (isComposedLayout(LayoutType))
            Ptr
        else
            @Pointer(.many, OffsetPtrAttrs(Ptr), Elem, null);

        ptr: Ptr,
        layout: LayoutType,

        fn wrap(self: Self, r: anytype) Tensor(ViewPtr, @TypeOf(r.layout)) {
            if (comptime isComposedLayout(LayoutType)) {
                return .{ .ptr = self.ptr, .layout = r.layout };
            }
            const base: ViewPtr = self.ptr;
            return .{ .ptr = base + @as(usize, @intCast(r.offset)), .layout = r.layout };
        }

        pub fn offset(self: Self, coord: anytype) LayoutType.Index {
            return self.layout.crd2idx(coord);
        }

        pub fn ptrAt(self: Self, coord: anytype) ElemPtr {
            return &self.ptr[self.offset(coord)];
        }

        pub fn load(self: Self, coord: anytype) Elem {
            return self.ptr[self.offset(coord)];
        }

        pub fn store(self: Self, coord: anytype, val: Elem) void {
            if (comptime info.attrs.@"const") {
                @compileError("Tensor.store is not allowed on a const-qualified pointer");
            }
            self.ptr[self.offset(coord)] = val;
        }

        pub fn slice(self: Self, coord: anytype) Tensor(ViewPtr, SliceLayoutOf(LayoutType, @TypeOf(coord))) {
            return self.wrap(self.layout.sliceWithOffset(coord));
        }

        pub fn localTile(
            self: Self,
            tiler: anytype,
            tile_coord: anytype,
        ) Tensor(ViewPtr, @FieldType(algebra.LocalTileReturn(LayoutType, @TypeOf(tiler), @TypeOf(tile_coord)), "layout")) {
            return self.wrap(algebra.localTile(self.layout, tiler, tile_coord));
        }

        pub fn localPartition(
            self: Self,
            thread_layout: anytype,
            tid: u32,
        ) Tensor(ViewPtr, @FieldType(algebra.LocalPartitionReturn(LayoutType, @TypeOf(thread_layout)), "layout")) {
            return self.wrap(algebra.localPartition(self.layout, thread_layout, tid));
        }

        /// Reinterprets `Elem` as `NewT` and upcasts/downcasts `self.layout`.
        /// Requires `self.ptr` to be `@alignOf(NewT)`-aligned and storage to cover full recast vectors.
        pub fn recast(self: Self, comptime NewT: type) RecastPlan(Ptr, LayoutType, NewT).Out {
            return RecastPlan(Ptr, LayoutType, NewT).apply(self.ptr, self.layout);
        }
    };
}

pub fn makeTensor(ptr: anytype, layout: anytype) Tensor(@TypeOf(ptr), @TypeOf(layout)) {
    return .{
        .ptr = ptr,
        .layout = layout,
    };
}

test "Tensor static layout has zero overhead and supports load/store/ptrAt" {
    var buf: [64]u32 align(16) = @splat(0);
    const L = layout_mod.StaticRowMajor(.{ 8, 8 });
    const Sw = swizzle_mod.Swizzle(2, 1, 2);

    const base_ptr: [*]align(16) u32 = &buf;
    const s_layout = composed_mod.makeComposedLayout(Sw, Int(0){}, L{});
    const t = makeTensor(base_ptr, s_layout);
    const tp = makeTensor(@as([*]const u32, &buf), L{});

    try std.testing.expectEqual(@sizeOf(@TypeOf(base_ptr)), @sizeOf(@TypeOf(t)));
    try std.testing.expectEqual(@sizeOf([*]const u32), @sizeOf(@TypeOf(tp)));

    for (0..8) |r| {
        for (0..8) |c| {
            t.store(.{ @as(u32, @intCast(r)), @as(u32, @intCast(c)) }, @intCast(r * 100 + c));
            try std.testing.expectEqual(s_layout.crd2idx(.{ r, c }), t.offset(.{ r, c }));
        }
    }
    for (0..8) |r| {
        for (0..8) |c| {
            try std.testing.expectEqual(@as(u32, @intCast(r * 100 + c)), t.load(.{ r, c }));
            try std.testing.expectEqual(@as(u32, @intCast(r * 100 + c)), t.ptrAt(.{ r, c }).*);
        }
    }
}

test "Tensor preserves const, volatile, under-alignment, and degrades plain over-alignment on slice" {
    var buf: [64]u32 align(16) = @splat(0);
    const L = layout_mod.StaticRowMajor(.{ 8, 8 });
    const Sw = swizzle_mod.Swizzle(2, 1, 2);
    const base_ptr: [*]align(16) u32 = &buf;

    const tp = makeTensor(@as([*]const u32, &buf), L{});
    try std.testing.expectEqual((L{}).crd2idx(.{ 3, 5 }), tp.offset(.{ 3, 5 }));
    try std.testing.expect(@typeInfo(@TypeOf(tp.ptrAt(.{ 3, 5 }))).pointer.attrs.@"const");

    const p_sliced = makeTensor(base_ptr, L{}).slice(.{ 2, int.all });
    try std.testing.expect(@typeInfo(@TypeOf(p_sliced.ptr)).pointer.attrs.@"align" == null);
    try std.testing.expectEqual(&buf[16], p_sliced.ptrAt(0));

    const t = makeTensor(base_ptr, composed_mod.makeComposedLayout(Sw, Int(0){}, L{}));
    t.store(.{ 2, 5 }, 123);
    const c_sliced = t.slice(.{ 2, int.all });
    try std.testing.expect(@TypeOf(c_sliced.ptr) == @TypeOf(base_ptr));
    try std.testing.expectEqual(base_ptr, c_sliced.ptr);
    try std.testing.expectEqual(@as(u32, 123), c_sliced.load(5));

    const under_ptr: [*]align(1) u32 = @ptrCast(&buf);
    const t_under = makeTensor(under_ptr, L{});
    try std.testing.expectEqual(@as(?usize, 1), @typeInfo(@TypeOf(t_under.ptrAt(.{ 1, 2 }))).pointer.attrs.@"align");
    try std.testing.expectEqual(@as(?usize, 1), @typeInfo(@TypeOf(t_under.slice(.{ 1, int.all }).ptr)).pointer.attrs.@"align");

    const vol_ptr: [*]volatile u32 = @volatileCast(@as([*]u32, &buf));
    const t_vol = makeTensor(vol_ptr, L{});
    try std.testing.expect(@typeInfo(@TypeOf(t_vol.slice(.{ 0, int.all }).ptr)).pointer.attrs.@"volatile");
    try std.testing.expect(@typeInfo(@TypeOf(t_vol.recast(u16).ptr)).pointer.attrs.@"volatile");
}

test "Tensor recast upcasts, downcasts, and handles equal-width types" {
    var smem: [128 * 32 * 2]f16 align(16) = undefined;
    for (&smem, 0..) |*el, i| el.* = @floatFromInt(i % 251);

    const SmemA = layout_mod.StaticLayout(.{ 128, 32, 2 }, .{ 32, 1, 128 * 32 });
    const Sw = swizzle_mod.Swizzle(3, 3, 3);
    const sA_ptr: [*]align(16) f16 = &smem;
    const sA = makeTensor(sA_ptr, composed_mod.makeComposedLayout(Sw, Int(0){}, SmemA{}));

    var stage: u32 = 1;
    _ = &stage;
    const sA_stage = sA.slice(.{ int.all, int.all, stage });
    const sA_vec = sA_stage.recast(u128);
    const tAsA = sA_vec.localPartition(layout_mod.StaticRowMajor(.{ 64, 4 }){}, 13); // row = 3, col_vec = 1 (elem col 8)
    const expected_ptr: *const u128 = @ptrCast(@alignCast(sA.ptrAt(.{ 3, 8, stage })));
    try std.testing.expectEqual(expected_ptr.*, tAsA.load(.{ 0, 0 }));

    const back_f16 = sA_vec.recast(f16);
    try std.testing.expectEqual(sA_stage.load(.{ 17, 24 }), back_f16.load(.{ 17, 24 }));

    const non_unit = makeTensor(sA_ptr, layout_mod.StaticLayout(.{ 4, 8 }, .{ 16, 2 }){});
    const as_u16 = non_unit.recast(u16);
    try std.testing.expect(@TypeOf(as_u16).Elem == u16);
    try std.testing.expectEqual(@as(u16, @bitCast(non_unit.load(.{ 1, 3 }))), as_u16.load(.{ 1, 3 }));
}

test "Tensor.localTile slices global tile" {
    var gmem: [16 * 16]f16 align(16) = undefined;
    for (&gmem, 0..) |*el, i| el.* = @floatFromInt(i);
    const mA = makeTensor(@as([*]const f16, &gmem), layout_mod.makeLayout(.{ @as(u32, 16), @as(u32, 16) }, .{ @as(u64, 16), Int(1){} }));
    const gA = mA.localTile(.{ Int(8){}, Int(8){} }, .{ 1, 1 });
    try std.testing.expectEqual(mA.load(.{ 10, 11 }), gA.load(.{ 2, 3 }));
}
