const builtin = @import("builtin");

pub const cute = @import("cute.zig");

pub const ptx = @import("ptx.zig");

pub const driver = if (builtin.cpu.arch != .nvptx64)
    @import("driver.zig")
else
    @compileError("`cuda.driver` is only available on host targets");

/// `[*]addrspace(.global) T` on nvptx64, `u64` (`CUdeviceptr`) on host.
pub fn GlobalPtr(comptime T: type) type {
    return if (builtin.cpu.arch == .nvptx64) [*]addrspace(.global) T else u64;
}

pub fn GlobalConstPtr(comptime T: type) type {
    return if (builtin.cpu.arch == .nvptx64) [*]const addrspace(.global) T else u64;
}

comptime {
    if (@sizeOf(GlobalPtr(u8)) != 8 or @alignOf(GlobalPtr(u8)) != 8) {
        @compileError("GlobalPtr must be 8-byte sized and aligned");
    }
    if (@sizeOf(GlobalConstPtr(u8)) != 8 or @alignOf(GlobalConstPtr(u8)) != 8) {
        @compileError("GlobalConstPtr must be 8-byte sized and aligned");
    }
}

test {
    _ = cute;
}
