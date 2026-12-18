const std = @import("std");

pub const Arch = enum {
    sm_80,
    sm_86,
    sm_89,
    sm_90,
};

pub const DeviceTargetOptions = struct {
    arch: Arch,
    ptx_feature: ?[]const u8 = null,
    optimize: std.builtin.OptimizeMode = .ReleaseFast,
    strip: bool = true,
    verbose: bool = false,
};

pub const CubinOptions = struct {
    name: []const u8,
    root_source_file: std.Build.LazyPath,
    imports: []const std.Build.Module.Import = &.{},
};

pub const CubinArtifact = struct {
    name: []const u8,
    ptx: std.Build.LazyPath,
    cubin: std.Build.LazyPath,

    /// Exposes `@embedFile("<name>.cubin")` on `host_mod`.
    pub fn embed(self: CubinArtifact, host_mod: *std.Build.Module) void {
        host_mod.addAnonymousImport(host_mod.owner.fmt("{s}.cubin", .{self.name}), .{
            .root_source_file = self.cubin,
        });
    }

    pub fn addSassDump(self: CubinArtifact, b: *std.Build) *std.Build.Step.Run {
        const dump = b.addSystemCommand(&.{ "cuobjdump", "--dump-sass" });
        dump.addFileArg(self.cubin);
        return dump;
    }
};

pub const DeviceTarget = struct {
    b: *std.Build,
    arch: Arch,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    strip: bool,
    verbose: bool,
    cuda_module: *std.Build.Module,

    pub fn init(b: *std.Build, cuda_dep: *std.Build.Dependency, opts: DeviceTargetOptions) DeviceTarget {
        return initRoot(b, cuda_dep.path("src/root.zig"), opts);
    }

    fn validatePtxFeature(ptx: []const u8) void {
        if (!std.mem.startsWith(u8, ptx, "ptx") or ptx.len <= "ptx".len) {
            std.debug.panic("invalid ptx_feature '{s}': expected a single bare ptxNN tag (e.g. \"ptx80\")", .{ptx});
        }
        for (ptx["ptx".len..]) |ch| {
            if (ch < '0' or ch > '9') {
                std.debug.panic("invalid ptx_feature '{s}': expected a single bare ptxNN tag (e.g. \"ptx80\")", .{ptx});
            }
        }
    }

    fn initRoot(b: *std.Build, cuda_root: std.Build.LazyPath, opts: DeviceTargetOptions) DeviceTarget {
        const cpu_features = if (opts.ptx_feature) |ptx| blk: {
            validatePtxFeature(ptx);
            break :blk b.fmt("{s}+{s}", .{ @tagName(opts.arch), ptx });
        } else @tagName(opts.arch);

        const query = std.Target.Query.parse(.{
            .arch_os_abi = "nvptx64-cuda-none",
            .cpu_features = cpu_features,
        }) catch |err| std.debug.panic(
            "invalid nvptx64 target query '{s}': {s}",
            .{ cpu_features, @errorName(err) },
        );
        const dev_target = b.resolveTargetQuery(query);

        const cuda_mod = b.createModule(.{
            .root_source_file = cuda_root,
            .target = dev_target,
            .optimize = opts.optimize,
            .strip = opts.strip,
        });

        return .{
            .b = b,
            .arch = opts.arch,
            .target = dev_target,
            .optimize = opts.optimize,
            .strip = opts.strip,
            .verbose = opts.verbose,
            .cuda_module = cuda_mod,
        };
    }

    pub fn createModule(self: DeviceTarget, root_source_file: std.Build.LazyPath) *std.Build.Module {
        const mod = self.b.createModule(.{
            .root_source_file = root_source_file,
            .target = self.target,
            .optimize = self.optimize,
            .strip = self.strip,
        });
        mod.addImport("cuda", self.cuda_module);
        return mod;
    }

    pub fn addCubin(self: DeviceTarget, opts: CubinOptions) CubinArtifact {
        const b = self.b;

        const root_mod = self.createModule(opts.root_source_file);
        for (opts.imports) |imp| {
            root_mod.addImport(imp.name, imp.module);
        }

        const obj = b.addObject(.{
            .name = opts.name,
            .root_module = root_mod,
        });
        const ptx = obj.getEmittedAsm();

        const ptxas = b.addSystemCommand(&.{
            "ptxas",
            b.fmt("-arch={s}", .{@tagName(self.arch)}),
        });
        if (self.verbose) ptxas.addArg("-v");
        ptxas.addFileArg(ptx);
        ptxas.addArg("-o");
        const cubin = ptxas.addOutputFileArg(b.fmt("{s}.cubin", .{opts.name}));

        return .{
            .name = opts.name,
            .ptx = ptx,
            .cubin = cubin,
        };
    }
};

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    const cuda_mod = b.addModule("cuda", .{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = (target.result.cpu.arch != .nvptx64),
    });

    const test_step = b.step("test", "Run unit and GPU tests");
    test_step.dependOn(addUnitTests(b, cuda_mod));
    test_step.dependOn(addGpuTests(b, cuda_mod, target, optimize));
}

fn addUnitTests(b: *std.Build, cuda_mod: *std.Build.Module) *std.Build.Step {
    const unit_tests = b.addTest(.{
        .name = "cuda-tests",
        .root_module = cuda_mod,
    });
    return &b.addRunArtifact(unit_tests).step;
}

fn addGpuTests(
    b: *std.Build,
    cuda_mod: *std.Build.Module,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
) *std.Build.Step {
    const arch = b.option(Arch, "cuda-arch", "Target CUDA SM for GPU tests") orelse .sm_80;
    const ptx_feature = b.option([]const u8, "cuda-ptx", "PTX ISA feature (e.g. ptx80, ptx87)") orelse "ptx80";
    const ptxas_verbose = b.option(bool, "ptxas-verbose", "Pass -v to ptxas") orelse false;
    const nv = DeviceTarget.initRoot(b, b.path("src/root.zig"), .{
        .arch = arch,
        .ptx_feature = ptx_feature,
        .verbose = ptxas_verbose,
    });

    const gemm_cubin = nv.addCubin(.{
        .name = "gemm",
        .root_source_file = b.path("tests/gemm.zig"),
    });
    b.step("sass-gemm", "Dump SASS for gemm test").dependOn(&gemm_cubin.addSassDump(b).step);

    const gemm_mod = b.createModule(.{
        .root_source_file = b.path("tests/gemm.zig"),
        .target = target,
        .optimize = optimize,
    });
    gemm_mod.addImport("cuda", cuda_mod);
    gemm_cubin.embed(gemm_mod);

    const gemm_tests = b.addTest(.{
        .name = "gemm-test",
        .root_module = gemm_mod,
    });

    const gemm_tiled_cubin = nv.addCubin(.{
        .name = "gemm_tiled",
        .root_source_file = b.path("tests/gemm_tiled.zig"),
    });
    b.step("sass-gemm-tiled", "Dump SASS for gemm_tiled reference kernel").dependOn(&gemm_tiled_cubin.addSassDump(b).step);

    const gemm_tiled_mod = b.createModule(.{
        .root_source_file = b.path("tests/gemm_tiled.zig"),
        .target = target,
        .optimize = optimize,
    });
    gemm_tiled_mod.addImport("cuda", cuda_mod);
    gemm_tiled_cubin.embed(gemm_tiled_mod);

    const gemm_tiled_tests = b.addTest(.{
        .name = "gemm-tiled-test",
        .root_module = gemm_tiled_mod,
    });

    const bench_mod = b.createModule(.{
        .root_source_file = b.path("benchmarks/gemm/bench.zig"),
        .target = target,
        .optimize = .ReleaseFast,
    });
    bench_mod.addImport("cuda", cuda_mod);
    bench_mod.addImport("gemm_tiled", gemm_tiled_mod);
    gemm_tiled_cubin.embed(bench_mod);

    const bench_lib = b.addLibrary(.{
        .name = "gemm_bench",
        .linkage = .dynamic,
        .root_module = bench_mod,
    });
    const install_bench = b.addInstallArtifact(bench_lib, .{});
    b.step("bench-gemm", "Build libgemm_bench.so for PyTorch cuBLAS benchmark").dependOn(&install_bench.step);

    const gpu_step = b.step("test-gpu", "Run GPU tests");
    gpu_step.dependOn(&b.addRunArtifact(gemm_tests).step);
    gpu_step.dependOn(&b.addRunArtifact(gemm_tiled_tests).step);
    return gpu_step;
}
