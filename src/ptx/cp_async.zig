const std = @import("std");
const ptx = @import("../ptx.zig");

pub const CacheOp = enum { cache_always, cache_global };
pub const Prefetch = enum { none, l2_64b, l2_128b, l2_256b };

pub const Copy16Options = struct {
    cache: CacheOp = .cache_global,
    prefetch: Prefetch = .none,
};

fn cacheSuffix(comptime cache: CacheOp) []const u8 {
    return switch (cache) {
        .cache_always => "ca",
        .cache_global => "cg",
    };
}

fn prefetchSuffix(comptime prefetch: Prefetch) []const u8 {
    return switch (prefetch) {
        .none => "",
        .l2_64b => ".L2::64B",
        .l2_128b => ".L2::128B",
        .l2_256b => ".L2::256B",
    };
}

/// Async 16-byte global-to-shared copy. Requires 16-byte aligned `smem_addr`.
pub fn copy16(
    comptime opts: Copy16Options,
    smem_addr: u32,
    gmem_ptr: *const addrspace(.global) align(16) anyopaque,
) void {
    ptx.requireSm(80);
    if (opts.prefetch != .none) ptx.requirePtx(74);
    const inst = comptime "cp.async." ++ cacheSuffix(opts.cache) ++ ".shared.global" ++ prefetchSuffix(opts.prefetch) ++ " [%[dst]], [%[src]], 16;";
    asm volatile (inst
        :
        : [dst] "r" (smem_addr),
          [src] "l" (@intFromPtr(gmem_ptr)),
        : .{ .memory = true }
    );
}

/// Zero-fills `smem_addr` (`src_size = 0`) when `pred == false`.
/// Precondition: `smem_addr` is 16-byte aligned and `gmem_ptr` points to a valid 16B-aligned
/// global address even when `pred == false`.
pub fn copy16ZeroFill(
    comptime opts: Copy16Options,
    smem_addr: u32,
    gmem_ptr: *const addrspace(.global) align(16) anyopaque,
    pred: bool,
) void {
    ptx.requireSm(80);
    if (opts.prefetch != .none) ptx.requirePtx(74);
    const src_size: u32 = if (pred) 16 else 0;
    const inst = comptime "cp.async." ++ cacheSuffix(opts.cache) ++ ".shared.global" ++ prefetchSuffix(opts.prefetch) ++ " [%[dst]], [%[src]], 16, %[sz];";
    asm volatile (inst
        :
        : [dst] "r" (smem_addr),
          [src] "l" (@intFromPtr(gmem_ptr)),
          [sz] "r" (src_size),
        : .{ .memory = true }
    );
}

pub fn commitGroup() void {
    ptx.requireSm(80);
    asm volatile ("cp.async.commit_group;" ::: .{ .memory = true });
}

pub fn waitGroup(comptime n: u32) void {
    ptx.requireSm(80);
    const inst = std.fmt.comptimePrint("cp.async.wait_group {d};", .{n});
    asm volatile (inst ::: .{ .memory = true });
}

pub fn waitAll() void {
    waitGroup(0);
}
