const std = @import("std");
const layout = @import("layout.zig");
const swizzle = @import("swizzle.zig");

fn SingleItemPtr(comptime Ptr: type) type {
    const info = @typeInfo(Ptr).pointer;
    var attrs = info.attrs;
    // Runtime element offsets may be less aligned than the base pointer (e.g. `[*]align(16) f16`).
    attrs.@"align" = null;
    return @Pointer(.one, attrs, info.child, null);
}

pub fn Tensor(comptime Ptr: type, comptime L: type, comptime Swiz: ?type) type {
    const info = @typeInfo(Ptr);
    if (info != .pointer or info.pointer.size != .many) {
        @compileError("Tensor expects a many-item pointer (`[*]T` or `[*]addrspace(...) T`)");
    }
    if (!@hasDecl(L, "crd2idx")) {
        @compileError("Tensor layout type must expose `crd2idx`");
    }
    if (Swiz) |S| {
        if (!@hasDecl(S, "apply")) {
            @compileError("Tensor swizzle type must expose `apply`");
        }
    }

    return struct {
        const Self = @This();

        pub const LayoutType = L;
        pub const SwizzleType = Swiz;
        pub const Elem = info.pointer.child;
        pub const ElemPtr = SingleItemPtr(Ptr);

        ptr: Ptr,

        pub fn init(ptr: Ptr) Self {
            return .{ .ptr = ptr };
        }

        pub fn offset(_: Self, coord: anytype) u32 {
            const raw = (L{}).crd2idx(coord);
            if (Swiz) |S| {
                return S.apply(raw);
            }
            return raw;
        }

        pub fn ptrAt(self: Self, coord: anytype) ElemPtr {
            return &self.ptr[self.offset(coord)];
        }

        pub fn load(self: Self, coord: anytype) Elem {
            return self.ptr[self.offset(coord)];
        }

        pub fn store(self: Self, coord: anytype, val: Elem) void {
            self.ptr[self.offset(coord)] = val;
        }
    };
}

test "Tensor view with Swizzle, null Swizzle, and over-aligned pointer" {
    var buf: [64]u32 align(16) = @splat(0);
    const L = layout.StaticRowMajor(.{ 8, 8 });
    const Sw = swizzle.Swizzle(2, 1, 2);

    const TSwiz = Tensor([*]align(16) u32, L, Sw);
    const t = TSwiz.init(&buf);

    for (0..8) |r| {
        for (0..8) |c| {
            t.store(.{ r, c }, @intCast(r * 100 + c));
            try std.testing.expectEqual(Sw.apply((L{}).crd2idx(.{ r, c })), t.offset(.{ r, c }));
        }
    }
    for (0..8) |r| {
        for (0..8) |c| {
            try std.testing.expectEqual(@as(u32, @intCast(r * 100 + c)), t.load(.{ r, c }));
            try std.testing.expectEqual(@as(u32, @intCast(r * 100 + c)), t.ptrAt(.{ r, c }).*);
        }
    }

    const TPlain = Tensor([*]const u32, L, null);
    const tp = TPlain.init(&buf);
    try std.testing.expectEqual((L{}).crd2idx(.{ 3, 5 }), tp.offset(.{ 3, 5 }));
}
