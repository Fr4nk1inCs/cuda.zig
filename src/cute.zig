const int = @import("cute/int.zig");
const layout = @import("cute/layout.zig");
const algebra = @import("cute/algebra.zig");
const swizzle = @import("cute/swizzle.zig");
const composed_layout = @import("cute/composed_layout.zig");
const tensor = @import("cute/tensor.zig");

pub const Int = int.Int;
pub const intVal = int.intVal;
pub const All = int.All;
pub const all = int.all;
pub const Layout = layout.Layout;
pub const StaticLayout = layout.StaticLayout;
pub const StaticRowMajor = layout.StaticRowMajor;
pub const StaticColMajor = layout.StaticColMajor;
pub const makeLayout = layout.makeLayout;
pub const makeRowMajor = layout.makeRowMajor;
pub const makeColMajor = layout.makeColMajor;
pub const coalesce = algebra.coalesce;
pub const compose = algebra.compose;
pub const logicalDivide = algebra.logicalDivide;
pub const zippedDivide = algebra.zippedDivide;
pub const localTile = algebra.localTile;
pub const localPartition = algebra.localPartition;
pub const upcast = algebra.upcast;
pub const downcast = algebra.downcast;
pub const Swizzle = swizzle.Swizzle;
pub const ComposedLayout = composed_layout.ComposedLayout;
pub const makeComposedLayout = composed_layout.makeComposedLayout;
pub const Tensor = tensor.Tensor;
pub const makeTensor = tensor.makeTensor;

const atom_copy = @import("cute/atom/copy.zig");
const atom_mma = @import("cute/atom/mma.zig");

pub const atom = struct {
    pub const GmemToSmemTiledCopy = atom_copy.GmemToSmemTiledCopy;
    pub const SM80_16x8x16 = atom_mma.SM80_16x8x16;
    pub const TiledMma = atom_mma.TiledMma;
};

test {
    _ = int;
    _ = layout;
    _ = algebra;
    _ = swizzle;
    _ = composed_layout;
    _ = tensor;
    _ = atom_copy;
    _ = atom_mma;
}
