const builtin = @import("builtin");
const std = @import("std");

pub const cp_async = @import("ptx/cp_async.zig");
pub const ldmatrix = @import("ptx/ldmatrix.zig");
pub const mma = @import("ptx/mma.zig");

pub const sm_version: u32 = blk: {
    const name = builtin.cpu.model.name;
    if (!std.mem.startsWith(u8, name, "sm_")) {
        @compileError("unsupported nvptx CPU model: " ++ name);
    }
    var ver: u32 = 0;
    for (name["sm_".len..]) |ch| {
        if (ch < '0' or ch > '9') break;
        ver = ver * 10 + (ch - '0');
    }
    break :blk ver;
};

pub fn requireSm(comptime min_sm: u32) void {
    if (sm_version < min_sm) {
        @compileError(std.fmt.comptimePrint(
            "PTX instruction requires sm_{d}+, but target is {s}",
            .{ min_sm, builtin.cpu.model.name },
        ));
    }
}

/// Requires an explicit `+ptxNN` target feature >= `min_ptx` (no SM fallback).
/// Checked lazily on call so `cuda.ptx` stays importable on host.
pub fn requirePtx(comptime min_ptx: u32) void {
    if (builtin.cpu.arch != .nvptx64) {
        @compileError("requirePtx can only be called when compiling for nvptx64");
    }
    const max_enabled: u32 = comptime blk: {
        var best: u32 = 0;
        for (@typeInfo(std.Target.nvptx.Feature).@"enum".field_names) |name| {
            if (!std.mem.startsWith(u8, name, "ptx")) continue;
            const suffix = name["ptx".len..];
            if (suffix.len == 0) continue;
            var ver: u32 = 0;
            var all_digits = true;
            for (suffix) |ch| {
                if (ch < '0' or ch > '9') {
                    all_digits = false;
                    break;
                }
                ver = ver * 10 + (ch - '0');
            }
            if (!all_digits) continue;
            const feat = @field(std.Target.nvptx.Feature, name);
            if (std.Target.nvptx.featureSetHas(builtin.cpu.features, feat) and ver > best) {
                best = ver;
            }
        }
        break :blk best;
    };
    if (max_enabled == 0) {
        @compileError(std.fmt.comptimePrint(
            "PTX instruction requires explicit ptx_feature >= ptx{d} (e.g. .ptx_feature = \"ptx80\"), but no +ptxNN feature is enabled",
            .{min_ptx},
        ));
    }
    if (max_enabled < min_ptx) {
        @compileError(std.fmt.comptimePrint(
            "PTX instruction requires explicit ptx_feature >= ptx{d}, but enabled target feature is ptx{d}",
            .{ min_ptx, max_enabled },
        ));
    }
}

pub fn tidX() u32 {
    return asm ("mov.u32 %[out], %tid.x;"
        : [out] "=r" (-> u32),
    );
}

pub fn tidY() u32 {
    return asm ("mov.u32 %[out], %tid.y;"
        : [out] "=r" (-> u32),
    );
}

pub fn tidZ() u32 {
    return asm ("mov.u32 %[out], %tid.z;"
        : [out] "=r" (-> u32),
    );
}

pub fn ctaIdX() u32 {
    return asm ("mov.u32 %[out], %ctaid.x;"
        : [out] "=r" (-> u32),
    );
}

pub fn ctaIdY() u32 {
    return asm ("mov.u32 %[out], %ctaid.y;"
        : [out] "=r" (-> u32),
    );
}

pub fn ctaIdZ() u32 {
    return asm ("mov.u32 %[out], %ctaid.z;"
        : [out] "=r" (-> u32),
    );
}

pub fn ntidX() u32 {
    return asm ("mov.u32 %[out], %ntid.x;"
        : [out] "=r" (-> u32),
    );
}

pub fn ntidY() u32 {
    return asm ("mov.u32 %[out], %ntid.y;"
        : [out] "=r" (-> u32),
    );
}

pub fn ntidZ() u32 {
    return asm ("mov.u32 %[out], %ntid.z;"
        : [out] "=r" (-> u32),
    );
}

pub fn nctaIdX() u32 {
    return asm ("mov.u32 %[out], %nctaid.x;"
        : [out] "=r" (-> u32),
    );
}

pub fn nctaIdY() u32 {
    return asm ("mov.u32 %[out], %nctaid.y;"
        : [out] "=r" (-> u32),
    );
}

pub fn nctaIdZ() u32 {
    return asm ("mov.u32 %[out], %nctaid.z;"
        : [out] "=r" (-> u32),
    );
}

pub fn laneId() u32 {
    return asm ("mov.u32 %[out], %laneid;"
        : [out] "=r" (-> u32),
    );
}

pub fn warpId() u32 {
    const linear_tid = tidX() + ntidX() * (tidY() + ntidY() * tidZ());
    return linear_tid >> 5;
}

pub fn warpId1D() u32 {
    return tidX() >> 5;
}

pub fn barSync(comptime barrier: u32) void {
    if (barrier >= 16) @compileError("PTX bar.sync barrier ID must be in 0..15");
    const inst = std.fmt.comptimePrint("bar.sync {d};", .{barrier});
    asm volatile (inst ::: .{ .memory = true });
}

pub fn syncWarp(mask: u32) void {
    asm volatile ("bar.warp.sync %[mask];"
        :
        : [mask] "r" (mask),
        : .{ .memory = true }
    );
}

/// Uses `cvta.to.shared.u64` + `@truncate(u32)` as required under `.address_size 64`.
pub fn smemAddr(ptr: *const addrspace(.shared) anyopaque) u32 {
    const generic: *const anyopaque = @addrSpaceCast(ptr);
    const shared_u64 = asm ("cvta.to.shared.u64 %[out], %[in];"
        : [out] "=l" (-> u64),
        : [in] "l" (@intFromPtr(generic)),
    );
    return @truncate(shared_u64);
}

/// 4-register 128-bit payload for explicit `.v4.b32` vector loads and stores.
pub const Vec128 = @Vector(4, u32);

/// Packs two `f32` values into little-endian `f16x2` (`d[15:0] = lo`, `d[31:16] = hi`).
pub fn cvtF16x2(lo: f32, hi: f32) u32 {
    requireSm(80);
    return asm ("cvt.rn.f16x2.f32 %[d], %[hi], %[lo];"
        : [d] "=r" (-> u32),
        : [lo] "f" (lo),
          [hi] "f" (hi),
    );
}

pub fn loadShared128(ptr: *const addrspace(.shared) align(16) anyopaque) Vec128 {
    const addr = smemAddr(ptr);
    var r0: u32 = undefined;
    var r1: u32 = undefined;
    var r2: u32 = undefined;
    var r3: u32 = undefined;
    asm volatile ("ld.shared.v4.b32 {%[r0], %[r1], %[r2], %[r3]}, [%[addr]];"
        : [r0] "=r" (r0),
          [r1] "=r" (r1),
          [r2] "=r" (r2),
          [r3] "=r" (r3),
        : [addr] "r" (addr),
        : .{ .memory = true }
    );
    return .{ r0, r1, r2, r3 };
}

pub fn storeGlobal128(ptr: *addrspace(.global) align(16) anyopaque, v: Vec128) void {
    asm volatile ("st.global.v4.b32 [%[addr]], {%[v0], %[v1], %[v2], %[v3]};"
        :
        : [addr] "l" (@intFromPtr(ptr)),
          [v0] "r" (v[0]),
          [v1] "r" (v[1]),
          [v2] "r" (v[2]),
          [v3] "r" (v[3]),
        : .{ .memory = true }
    );
}
