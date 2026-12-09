//! GateRV3 kernel-option names and the feature flags they select.

pub(super) const DEFAULT_WORKSPACE_BYTES: usize = 64 * 1024 * 1024;

pub(super) const GT_CREATE_GRAPH: u32 = 1;
pub(super) const GT_CREATE_FP16: u32 = 2;
pub(super) const GT_CREATE_FUSE_SILU: u32 = 4;
pub(super) const GT_CREATE_TUNE_PROJECTIONS: u32 = 8;
pub(super) const GT_CREATE_FUSE_GATE_POOL: u32 = 16;
pub(super) const GT_CREATE_FP16_QKV: u32 = 32;

pub(super) const GATE_OPTIONS: [(&str, u32); 4] = [
    ("fuse_silu", GT_CREATE_FUSE_SILU),
    ("tune_projections", GT_CREATE_TUNE_PROJECTIONS),
    ("fuse_gate_pool", GT_CREATE_FUSE_GATE_POOL),
    ("fp16_qkv", GT_CREATE_FP16_QKV),
];
