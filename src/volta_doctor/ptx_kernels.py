"""Self-contained SM 7.0 (Volta GV100) PTX kernels for zero-dependency CUDA qualification.

Compiled live via `libcuda.so.1` (`cuModuleLoadDataEx`) — requires no `nvcc`, PyTorch, or CuPy.

Included kernels:
  1. mem_fill / mem_copy_inv / mem_verify_inv / mem_read_bw:
       Full-VRAM multi-pattern SSO (0xAAAA/0x5555), byte-lane crosstalk (0x00FF/0xFF00),
       and address-hashed PRNG / inverted PRNG streaming integrity + bandwidth sweep.
  2. mem_bank_hammer_write / mem_bank_hammer_verify:
       Warp-scattered 256 KiB coprime-stride row-miss / bank-conflict hammer (`tRC`/`tFAW`
       and 4096-bit bus SSN stress across all 32 FBPA subpartitions) using cache-bypassing
       `ld.global.cv` and write-through `st.global.wt` (100% race-free bijection).
  3. fp32_gate:
       Non-damping period-2 IEEE-754 FFMA reflection chain (detects any single-bit ALU error).
  4. hmma_gate:
       Volta Tensor Core `wmma.mma.sync.aligned.row.col.m16n16k16.f32.f32` peak-current
       saturation + bit-exact digest gate (also used for pulsed di/dt voltage-droop stress).
  5. xbar_l2_gate:
       2 MiB L2/XBAR resident bandwidth & XOR integrity gate.
"""

PTX_SM70_SUITE = rb"""
.version 6.4
.target sm_70
.address_size 64

// ---------------------------------------------------------------------------
// 1. Streaming multi-pattern HBM2 fill / invert-copy / verify / read-BW
//    mode 0: 0xAAAAAAAA / 0x55555555 (worst-case SSO DQ toggling)
//    mode 1: 0x00FF00FF / 0xFF00FF00 / 0x0F0F0F0F / 0xF0F0F0F0 (byte-lane crosstalk)
//    mode 2: address-hashed PRNG ^ seed
//    mode 3: ~(address-hashed PRNG ^ seed)
// ---------------------------------------------------------------------------
.visible .entry mem_fill(
    .param .u64 p_dst,
    .param .u32 p_n_vec4,
    .param .u32 p_mode,
    .param .u32 p_seed
)
{
    .reg .pred %p<5>;
    .reg .b32  %r<16>;
    .reg .b64  %rd<4>;
    ld.param.u64 %rd1, [p_dst];
    ld.param.u32 %r1, [p_n_vec4];
    ld.param.u32 %r2, [p_mode];
    ld.param.u32 %r3, [p_seed];
    mov.u32 %r4, %tid.x;
    mov.u32 %r5, %ctaid.x;
    mov.u32 %r6, %ntid.x;
    mad.lo.u32 %r7, %r5, %r6, %r4;
    setp.ge.u32 %p1, %r7, %r1;
    @%p1 bra $MF_END;

    setp.eq.u32 %p2, %r2, 0;
    @%p2 bra $MF_M0;
    setp.eq.u32 %p3, %r2, 1;
    @%p3 bra $MF_M1;

    mul.lo.u32 %r8, %r7, 0x9E3779B1;
    xor.b32 %r8, %r8, %r3;
    add.u32 %r9, %r8, 0x13579BDF;
    xor.b32 %r10, %r8, 0xA5A55A5A;
    add.u32 %r11, %r9, %r10;
    setp.eq.u32 %p4, %r2, 2;
    @%p4 bra $MF_ST;
    not.b32 %r8, %r8;
    not.b32 %r9, %r9;
    not.b32 %r10, %r10;
    not.b32 %r11, %r11;
    bra $MF_ST;

$MF_M0:
    mov.u32 %r8,  0xAAAAAAAA;
    mov.u32 %r9,  0x55555555;
    mov.u32 %r10, 0xAAAAAAAA;
    mov.u32 %r11, 0x55555555;
    bra $MF_ST;

$MF_M1:
    mov.u32 %r8,  0x00FF00FF;
    mov.u32 %r9,  0xFF00FF00;
    mov.u32 %r10, 0x0F0F0F0F;
    mov.u32 %r11, 0xF0F0F0F0;

$MF_ST:
    mul.wide.u32 %rd2, %r7, 16;
    add.u64 %rd3, %rd1, %rd2;
    st.global.cs.v4.u32 [%rd3], {%r8,%r9,%r10,%r11};
$MF_END:
    ret;
}

.visible .entry mem_copy_inv(
    .param .u64 p_src,
    .param .u64 p_dst,
    .param .u32 p_n_vec4
)
{
    .reg .pred %p<2>;
    .reg .b32  %r<12>;
    .reg .b64  %rd<6>;
    ld.param.u64 %rd1, [p_src];
    ld.param.u64 %rd2, [p_dst];
    ld.param.u32 %r1, [p_n_vec4];
    mov.u32 %r2, %tid.x;
    mov.u32 %r3, %ctaid.x;
    mov.u32 %r4, %ntid.x;
    mad.lo.u32 %r5, %r3, %r4, %r2;
    setp.ge.u32 %p1, %r5, %r1;
    @%p1 bra $MC_END;
    mul.wide.u32 %rd3, %r5, 16;
    add.u64 %rd4, %rd1, %rd3;
    add.u64 %rd5, %rd2, %rd3;
    ld.global.cs.v4.u32 {%r6,%r7,%r8,%r9}, [%rd4];
    not.b32 %r6, %r6;
    not.b32 %r7, %r7;
    not.b32 %r8, %r8;
    not.b32 %r9, %r9;
    st.global.cs.v4.u32 [%rd5], {%r6,%r7,%r8,%r9};
$MC_END:
    ret;
}

.visible .entry mem_verify_inv(
    .param .u64 p_buf,
    .param .u64 p_errs,
    .param .u32 p_n_vec4,
    .param .u32 p_mode,
    .param .u32 p_seed
)
{
    .reg .pred %p<6>;
    .reg .b32  %r<18>;
    .reg .b64  %rd<5>;
    ld.param.u64 %rd1, [p_buf];
    ld.param.u64 %rd2, [p_errs];
    ld.param.u32 %r1, [p_n_vec4];
    ld.param.u32 %r2, [p_mode];
    ld.param.u32 %r3, [p_seed];
    mov.u32 %r4, %tid.x;
    mov.u32 %r5, %ctaid.x;
    mov.u32 %r6, %ntid.x;
    mad.lo.u32 %r7, %r5, %r6, %r4;
    setp.ge.u32 %p1, %r7, %r1;
    @%p1 bra $MV_END;

    setp.eq.u32 %p2, %r2, 0;
    @%p2 bra $MV_M0;
    setp.eq.u32 %p3, %r2, 1;
    @%p3 bra $MV_M1;

    mul.lo.u32 %r8, %r7, 0x9E3779B1;
    xor.b32 %r8, %r8, %r3;
    add.u32 %r9, %r8, 0x13579BDF;
    xor.b32 %r10, %r8, 0xA5A55A5A;
    add.u32 %r11, %r9, %r10;
    setp.eq.u32 %p4, %r2, 2;
    @%p4 bra $MV_CHK;
    not.b32 %r8, %r8;
    not.b32 %r9, %r9;
    not.b32 %r10, %r10;
    not.b32 %r11, %r11;
    bra $MV_CHK;

$MV_M0:
    mov.u32 %r8,  0xAAAAAAAA;
    mov.u32 %r9,  0x55555555;
    mov.u32 %r10, 0xAAAAAAAA;
    mov.u32 %r11, 0x55555555;
    bra $MV_CHK;

$MV_M1:
    mov.u32 %r8,  0x00FF00FF;
    mov.u32 %r9,  0xFF00FF00;
    mov.u32 %r10, 0x0F0F0F0F;
    mov.u32 %r11, 0xF0F0F0F0;

$MV_CHK:
    not.b32 %r8, %r8;
    not.b32 %r9, %r9;
    not.b32 %r10, %r10;
    not.b32 %r11, %r11;

    mul.wide.u32 %rd3, %r7, 16;
    add.u64 %rd4, %rd1, %rd3;
    ld.global.cs.v4.u32 {%r12,%r13,%r14,%r15}, [%rd4];
    xor.b32 %r12, %r12, %r8;
    xor.b32 %r13, %r13, %r9;
    xor.b32 %r14, %r14, %r10;
    xor.b32 %r15, %r15, %r11;
    or.b32  %r12, %r12, %r13;
    or.b32  %r14, %r14, %r15;
    or.b32  %r12, %r12, %r14;
    setp.eq.u32 %p5, %r12, 0;
    @%p5 bra $MV_END;
    atom.global.add.u32 %r16, [%rd2], 1;
$MV_END:
    ret;
}

.visible .entry mem_read_bw(
    .param .u64 p_src,
    .param .u64 p_sink,
    .param .u32 p_n_vec4
)
{
    .reg .pred %p<2>;
    .reg .b32  %r<14>;
    .reg .b64  %rd<5>;
    ld.param.u64 %rd1, [p_src];
    ld.param.u64 %rd2, [p_sink];
    ld.param.u32 %r1, [p_n_vec4];
    mov.u32 %r2, %tid.x;
    mov.u32 %r3, %ctaid.x;
    mov.u32 %r4, %ntid.x;
    mad.lo.u32 %r5, %r3, %r4, %r2;
    setp.ge.u32 %p1, %r5, %r1;
    @%p1 bra $MR_END;
    mul.wide.u32 %rd3, %r5, 16;
    add.u64 %rd4, %rd1, %rd3;
    ld.global.cs.v4.u32 {%r6,%r7,%r8,%r9}, [%rd4];
    xor.b32 %r6, %r6, %r7;
    xor.b32 %r8, %r8, %r9;
    xor.b32 %r6, %r6, %r8;
    setp.eq.u32 %p1, %r6, 0xDEADBEEF;
    @%p1 st.global.u32 [%rd2], %r6;
$MR_END:
    ret;
}

// ---------------------------------------------------------------------------
// 2. Random Bank-Conflict / Row-Miss HBM2 Hammer (tRC / tFAW / SSN stress)
//    p_mask MUST be (2^K - 1) where 2^K <= buffer_vec4.
//    Every thread's index is a race-free bijection:
//      idx(tid, step) = (tid * 0x4001 + step * 0x10003) & p_mask
//    Consecutive warp lanes are separated by 0x4001 * 16 B (~256 KiB), forcing
//    continuous DRAM bank conflicts and row misses across all 32 FBPA subpartitions.
//    NOTE: Launch with total_threads * p_steps <= (p_mask + 1) OR launch exactly
//    p_n_vec4 threads with step=0 for full bijective permutation across the entire buffer!
// ---------------------------------------------------------------------------
.visible .entry mem_bank_hammer_write(
    .param .u64 p_buf,
    .param .u32 p_mask,
    .param .u32 p_seed
)
{
    .reg .pred %p<2>;
    .reg .b32  %r<16>;
    .reg .b64  %rd<4>;
    ld.param.u64 %rd1, [p_buf];
    ld.param.u32 %r1, [p_mask];
    ld.param.u32 %r2, [p_seed];
    mov.u32 %r3, %tid.x;
    mov.u32 %r4, %ctaid.x;
    mov.u32 %r5, %ntid.x;
    mad.lo.u32 %r6, %r4, %r5, %r3;      // tid in [0 .. p_mask]
    setp.gt.u32 %p1, %r6, %r1;
    @%p1 bra $BH_WEND;

    // Bijective permutation mod (p_mask+1): odd multiplier 0x00014001 (~1.3 MiB lane stride!)
    mul.lo.u32 %r7, %r6, 0x00014001;
    xor.b32 %r7, %r7, %r2;
    and.b32 %r7, %r7, %r1;

    // Complementary SSO + address-hashed payload
    mul.lo.u32 %r8, %r7, 0x9E3779B1;
    xor.b32 %r8, %r8, %r2;
    not.b32 %r9, %r8;
    xor.b32 %r10, %r8, 0x55AA55AA;
    not.b32 %r11, %r10;

    mul.wide.u32 %rd2, %r7, 16;
    add.u64 %rd3, %rd1, %rd2;
    st.global.wt.v4.u32 [%rd3], {%r8,%r9,%r10,%r11};
$BH_WEND:
    ret;
}

.visible .entry mem_bank_hammer_verify(
    .param .u64 p_buf,
    .param .u64 p_errs,
    .param .u32 p_mask,
    .param .u32 p_seed
)
{
    .reg .pred %p<3>;
    .reg .b32  %r<20>;
    .reg .b64  %rd<5>;
    ld.param.u64 %rd1, [p_buf];
    ld.param.u64 %rd2, [p_errs];
    ld.param.u32 %r1, [p_mask];
    ld.param.u32 %r2, [p_seed];
    mov.u32 %r3, %tid.x;
    mov.u32 %r4, %ctaid.x;
    mov.u32 %r5, %ntid.x;
    mad.lo.u32 %r6, %r4, %r5, %r3;
    setp.gt.u32 %p1, %r6, %r1;
    @%p1 bra $BH_VEND;

    // Different odd multiplier (0x00028003) visits every slot in a fresh bank-conflict order!
    mul.lo.u32 %r7, %r6, 0x00028003;
    xor.b32 %r7, %r7, %r2;
    and.b32 %r7, %r7, %r1;

    mul.lo.u32 %r8, %r7, 0x9E3779B1;
    xor.b32 %r8, %r8, %r2;
    not.b32 %r9, %r8;
    xor.b32 %r10, %r8, 0x55AA55AA;
    not.b32 %r11, %r10;

    mul.wide.u32 %rd3, %r7, 16;
    add.u64 %rd4, %rd1, %rd3;
    ld.global.cv.v4.u32 {%r12,%r13,%r14,%r15}, [%rd4];
    xor.b32 %r12, %r12, %r8;
    xor.b32 %r13, %r13, %r9;
    xor.b32 %r14, %r14, %r10;
    xor.b32 %r15, %r15, %r11;
    or.b32  %r12, %r12, %r13;
    or.b32  %r14, %r14, %r15;
    or.b32  %r12, %r12, %r14;
    setp.eq.u32 %p2, %r12, 0;
    @%p2 bra $BH_VEND;
    atom.global.add.u32 %r16, [%rd2], 1;
$BH_VEND:
    ret;
}

// ---------------------------------------------------------------------------
// 3. FP32 FFMA non-damping exact reflection gate
// ---------------------------------------------------------------------------
.visible .entry fp32_gate(
    .param .u64 p_out,
    .param .u32 p_iters
)
{
    .reg .pred %p<2>;
    .reg .b32  %r<8>;
    .reg .b64  %rd<5>;
    .reg .f32  %f<24>;

    ld.param.u64 %rd1, [p_out];
    ld.param.u32 %r1, [p_iters];
    mov.u32 %r2, %tid.x;
    mov.u32 %r3, %ctaid.x;
    mov.u32 %r4, %ntid.x;
    mad.lo.u32 %r2, %r3, %r4, %r2;

    and.b32 %r5, %r2, 255;
    cvt.rn.f32.u32 %f0, %r5;
    mul.rn.f32 %f0, %f0, 0f3B800000;
    add.rn.f32 %f0, %f0, 0f3F800000;

    mov.f32 %f1, 0fBF800000;
    shr.u32 %r6, %r2, 8;
    and.b32 %r6, %r6, 15;
    cvt.rn.f32.u32 %f2, %r6;
    mul.rn.f32 %f2, %f2, 0f3D800000;
    add.rn.f32 %f2, %f2, 0f40600000;

    add.rn.f32 %f4,  %f0, 0f00000000;
    add.rn.f32 %f5,  %f0, 0f3D000000;
    add.rn.f32 %f6,  %f0, 0f3D800000;
    add.rn.f32 %f7,  %f0, 0f3DC00000;
    add.rn.f32 %f8,  %f0, 0f3E000000;
    add.rn.f32 %f9,  %f0, 0f3E200000;
    add.rn.f32 %f10, %f0, 0f3E400000;
    add.rn.f32 %f11, %f0, 0f3E600000;
    add.rn.f32 %f12, %f0, 0f3E800000;
    add.rn.f32 %f13, %f0, 0f3E900000;
    add.rn.f32 %f14, %f0, 0f3EA00000;
    add.rn.f32 %f15, %f0, 0f3EB00000;
    add.rn.f32 %f16, %f0, 0f3EC00000;
    add.rn.f32 %f17, %f0, 0f3ED00000;
    add.rn.f32 %f18, %f0, 0f3EE00000;
    add.rn.f32 %f19, %f0, 0f3EF00000;

    mov.u32 %r7, 0;
$FP32_LOOP:
    setp.ge.u32 %p1, %r7, %r1;
    @%p1 bra $FP32_DONE;
    fma.rn.f32 %f4,  %f4,  %f1, %f2;
    fma.rn.f32 %f5,  %f5,  %f1, %f2;
    fma.rn.f32 %f6,  %f6,  %f1, %f2;
    fma.rn.f32 %f7,  %f7,  %f1, %f2;
    fma.rn.f32 %f8,  %f8,  %f1, %f2;
    fma.rn.f32 %f9,  %f9,  %f1, %f2;
    fma.rn.f32 %f10, %f10, %f1, %f2;
    fma.rn.f32 %f11, %f11, %f1, %f2;
    fma.rn.f32 %f12, %f12, %f1, %f2;
    fma.rn.f32 %f13, %f13, %f1, %f2;
    fma.rn.f32 %f14, %f14, %f1, %f2;
    fma.rn.f32 %f15, %f15, %f1, %f2;
    fma.rn.f32 %f16, %f16, %f1, %f2;
    fma.rn.f32 %f17, %f17, %f1, %f2;
    fma.rn.f32 %f18, %f18, %f1, %f2;
    fma.rn.f32 %f19, %f19, %f1, %f2;
    fma.rn.f32 %f4,  %f4,  %f1, %f2;
    fma.rn.f32 %f5,  %f5,  %f1, %f2;
    fma.rn.f32 %f6,  %f6,  %f1, %f2;
    fma.rn.f32 %f7,  %f7,  %f1, %f2;
    fma.rn.f32 %f8,  %f8,  %f1, %f2;
    fma.rn.f32 %f9,  %f9,  %f1, %f2;
    fma.rn.f32 %f10, %f10, %f1, %f2;
    fma.rn.f32 %f11, %f11, %f1, %f2;
    fma.rn.f32 %f12, %f12, %f1, %f2;
    fma.rn.f32 %f13, %f13, %f1, %f2;
    fma.rn.f32 %f14, %f14, %f1, %f2;
    fma.rn.f32 %f15, %f15, %f1, %f2;
    fma.rn.f32 %f16, %f16, %f1, %f2;
    fma.rn.f32 %f17, %f17, %f1, %f2;
    fma.rn.f32 %f18, %f18, %f1, %f2;
    fma.rn.f32 %f19, %f19, %f1, %f2;
    add.u32 %r7, %r7, 1;
    bra $FP32_LOOP;
$FP32_DONE:
    .reg .b32 %h<16>;
    mov.b32 %h0,  %f4;  mov.b32 %h1,  %f5;  mov.b32 %h2,  %f6;  mov.b32 %h3,  %f7;
    mov.b32 %h4,  %f8;  mov.b32 %h5,  %f9;  mov.b32 %h6,  %f10; mov.b32 %h7,  %f11;
    mov.b32 %h8,  %f12; mov.b32 %h9,  %f13; mov.b32 %h10, %f14; mov.b32 %h11, %f15;
    mov.b32 %h12, %f16; mov.b32 %h13, %f17; mov.b32 %h14, %f18; mov.b32 %h15, %f19;
    xor.b32 %h0, %h0, %h1;   xor.b32 %h2, %h2, %h3;
    xor.b32 %h4, %h4, %h5;   xor.b32 %h6, %h6, %h7;
    xor.b32 %h8, %h8, %h9;   xor.b32 %h10, %h10, %h11;
    xor.b32 %h12, %h12, %h13; xor.b32 %h14, %h14, %h15;
    xor.b32 %h0, %h0, %h2;   xor.b32 %h4, %h4, %h6;
    xor.b32 %h8, %h8, %h10;  xor.b32 %h12, %h12, %h14;
    xor.b32 %h0, %h0, %h4;   xor.b32 %h8, %h8, %h12;
    xor.b32 %h0, %h0, %h8;
    mul.wide.u32 %rd2, %r2, 4;
    add.u64 %rd3, %rd1, %rd2;
    st.global.u32 [%rd3], %h0;
    ret;
}

// ---------------------------------------------------------------------------
// 4. Volta Tensor Core HMMA saturation + bit-exact digest / di/dt pulse kernel
// ---------------------------------------------------------------------------
.visible .entry hmma_gate(
    .param .u64 p_tile_a,
    .param .u64 p_tile_b,
    .param .u64 p_out,
    .param .u32 p_iters
)
{
    .reg .pred %p<2>;
    .reg .b32  %r<12>;
    .reg .b64  %rd<8>;
    .reg .b32  %a<8>;
    .reg .b32  %b<8>;
    .reg .f32  %c0_<8>;
    .reg .f32  %c1_<8>;
    .reg .f32  %c2_<8>;
    .reg .f32  %c3_<8>;

    ld.param.u64 %rd1, [p_tile_a];
    ld.param.u64 %rd2, [p_tile_b];
    ld.param.u64 %rd3, [p_out];
    ld.param.u32 %r1, [p_iters];

    mov.u32 %r2, %tid.x;
    mov.u32 %r3, %ctaid.x;
    mov.u32 %r4, %ntid.x;
    mad.lo.u32 %r5, %r3, %r4, %r2;

    wmma.load.a.sync.aligned.row.m16n16k16.f16 {%a0,%a1,%a2,%a3,%a4,%a5,%a6,%a7}, [%rd1], 16;
    wmma.load.b.sync.aligned.col.m16n16k16.f16 {%b0,%b1,%b2,%b3,%b4,%b5,%b6,%b7}, [%rd2], 16;

    mov.f32 %c0_0, 0f00000000; mov.f32 %c0_1, 0f00000000; mov.f32 %c0_2, 0f00000000; mov.f32 %c0_3, 0f00000000;
    mov.f32 %c0_4, 0f00000000; mov.f32 %c0_5, 0f00000000; mov.f32 %c0_6, 0f00000000; mov.f32 %c0_7, 0f00000000;
    mov.f32 %c1_0, 0f3F800000; mov.f32 %c1_1, 0f3F800000; mov.f32 %c1_2, 0f3F800000; mov.f32 %c1_3, 0f3F800000;
    mov.f32 %c1_4, 0f3F800000; mov.f32 %c1_5, 0f3F800000; mov.f32 %c1_6, 0f3F800000; mov.f32 %c1_7, 0f3F800000;
    mov.f32 %c2_0, 0f40000000; mov.f32 %c2_1, 0f40000000; mov.f32 %c2_2, 0f40000000; mov.f32 %c2_3, 0f40000000;
    mov.f32 %c2_4, 0f40000000; mov.f32 %c2_5, 0f40000000; mov.f32 %c2_6, 0f40000000; mov.f32 %c2_7, 0f40000000;
    mov.f32 %c3_0, 0f40400000; mov.f32 %c3_1, 0f40400000; mov.f32 %c3_2, 0f40400000; mov.f32 %c3_3, 0f40400000;
    mov.f32 %c3_4, 0f40400000; mov.f32 %c3_5, 0f40400000; mov.f32 %c3_6, 0f40400000; mov.f32 %c3_7, 0f40400000;

    mov.u32 %r7, 0;
$HMMA_LOOP:
    setp.ge.u32 %p1, %r7, %r1;
    @%p1 bra $HMMA_DONE;
    wmma.mma.sync.aligned.row.col.m16n16k16.f32.f32
        {%c0_0,%c0_1,%c0_2,%c0_3,%c0_4,%c0_5,%c0_6,%c0_7},
        {%a0,%a1,%a2,%a3,%a4,%a5,%a6,%a7},
        {%b0,%b1,%b2,%b3,%b4,%b5,%b6,%b7},
        {%c0_0,%c0_1,%c0_2,%c0_3,%c0_4,%c0_5,%c0_6,%c0_7};
    wmma.mma.sync.aligned.row.col.m16n16k16.f32.f32
        {%c1_0,%c1_1,%c1_2,%c1_3,%c1_4,%c1_5,%c1_6,%c1_7},
        {%a0,%a1,%a2,%a3,%a4,%a5,%a6,%a7},
        {%b0,%b1,%b2,%b3,%b4,%b5,%b6,%b7},
        {%c1_0,%c1_1,%c1_2,%c1_3,%c1_4,%c1_5,%c1_6,%c1_7};
    wmma.mma.sync.aligned.row.col.m16n16k16.f32.f32
        {%c2_0,%c2_1,%c2_2,%c2_3,%c2_4,%c2_5,%c2_6,%c2_7},
        {%a0,%a1,%a2,%a3,%a4,%a5,%a6,%a7},
        {%b0,%b1,%b2,%b3,%b4,%b5,%b6,%b7},
        {%c2_0,%c2_1,%c2_2,%c2_3,%c2_4,%c2_5,%c2_6,%c2_7};
    wmma.mma.sync.aligned.row.col.m16n16k16.f32.f32
        {%c3_0,%c3_1,%c3_2,%c3_3,%c3_4,%c3_5,%c3_6,%c3_7},
        {%a0,%a1,%a2,%a3,%a4,%a5,%a6,%a7},
        {%b0,%b1,%b2,%b3,%b4,%b5,%b6,%b7},
        {%c3_0,%c3_1,%c3_2,%c3_3,%c3_4,%c3_5,%c3_6,%c3_7};
    add.u32 %r7, %r7, 1;
    bra $HMMA_LOOP;
$HMMA_DONE:
    .reg .b32 %x<4>;
    mov.b32 %x0, %c0_0; mov.b32 %x1, %c0_1; xor.b32 %x0, %x0, %x1;
    mov.b32 %x1, %c0_2; xor.b32 %x0, %x0, %x1; mov.b32 %x1, %c0_3; xor.b32 %x0, %x0, %x1;
    mov.b32 %x1, %c0_4; xor.b32 %x0, %x0, %x1; mov.b32 %x1, %c0_5; xor.b32 %x0, %x0, %x1;
    mov.b32 %x1, %c0_6; xor.b32 %x0, %x0, %x1; mov.b32 %x1, %c0_7; xor.b32 %x0, %x0, %x1;
    mov.b32 %x1, %c1_0; xor.b32 %x0, %x0, %x1; mov.b32 %x1, %c1_1; xor.b32 %x0, %x0, %x1;
    mov.b32 %x1, %c1_2; xor.b32 %x0, %x0, %x1; mov.b32 %x1, %c1_3; xor.b32 %x0, %x0, %x1;
    mov.b32 %x1, %c1_4; xor.b32 %x0, %x0, %x1; mov.b32 %x1, %c1_5; xor.b32 %x0, %x0, %x1;
    mov.b32 %x1, %c1_6; xor.b32 %x0, %x0, %x1; mov.b32 %x1, %c1_7; xor.b32 %x0, %x0, %x1;
    mov.b32 %x1, %c2_0; xor.b32 %x0, %x0, %x1; mov.b32 %x1, %c2_1; xor.b32 %x0, %x0, %x1;
    mov.b32 %x1, %c2_2; xor.b32 %x0, %x0, %x1; mov.b32 %x1, %c2_3; xor.b32 %x0, %x0, %x1;
    mov.b32 %x1, %c2_4; xor.b32 %x0, %x0, %x1; mov.b32 %x1, %c2_5; xor.b32 %x0, %x0, %x1;
    mov.b32 %x1, %c2_6; xor.b32 %x0, %x0, %x1; mov.b32 %x1, %c2_7; xor.b32 %x0, %x0, %x1;
    mov.b32 %x1, %c3_0; xor.b32 %x0, %x0, %x1; mov.b32 %x1, %c3_1; xor.b32 %x0, %x0, %x1;
    mov.b32 %x1, %c3_2; xor.b32 %x0, %x0, %x1; mov.b32 %x1, %c3_3; xor.b32 %x0, %x0, %x1;
    mov.b32 %x1, %c3_4; xor.b32 %x0, %x0, %x1; mov.b32 %x1, %c3_5; xor.b32 %x0, %x0, %x1;
    mov.b32 %x1, %c3_6; xor.b32 %x0, %x0, %x1; mov.b32 %x1, %c3_7; xor.b32 %x0, %x0, %x1;
    mul.wide.u32 %rd4, %r5, 4;
    add.u64 %rd5, %rd3, %rd4;
    st.global.u32 [%rd5], %x0;
    ret;
}

// ---------------------------------------------------------------------------
// 5. L2 / XBAR resident bandwidth + XOR integrity gate
// ---------------------------------------------------------------------------
.visible .entry xbar_l2_gate(
    .param .u64 p_buf,
    .param .u64 p_out,
    .param .u32 p_mask,
    .param .u32 p_passes
)
{
    .reg .pred %p<2>;
    .reg .b32  %r<16>;
    .reg .b64  %rd<8>;
    .reg .b32  %v<16>;
    .reg .b32  %acc<4>;

    ld.param.u64 %rd1, [p_buf];
    ld.param.u64 %rd2, [p_out];
    ld.param.u32 %r1, [p_mask];
    ld.param.u32 %r2, [p_passes];

    mov.u32 %r3, %tid.x;
    mov.u32 %r4, %ctaid.x;
    mov.u32 %r5, %ntid.x;
    mad.lo.u32 %r6, %r4, %r5, %r3;

    mov.u32 %acc0, 0; mov.u32 %acc1, 0; mov.u32 %acc2, 0; mov.u32 %acc3, 0;
    mov.u32 %r7, 0;
    and.b32 %r8, %r6, %r1;
$L2_LOOP:
    setp.ge.u32 %p1, %r7, %r2;
    @%p1 bra $L2_DONE;

    mul.wide.u32 %rd3, %r8, 16;
    add.u64 %rd4, %rd1, %rd3;
    ld.global.cg.v4.u32 {%v0,%v1,%v2,%v3}, [%rd4];
    add.u32 %r8, %r8, 16384;
    and.b32 %r8, %r8, %r1;

    mul.wide.u32 %rd3, %r8, 16;
    add.u64 %rd4, %rd1, %rd3;
    ld.global.cg.v4.u32 {%v4,%v5,%v6,%v7}, [%rd4];
    add.u32 %r8, %r8, 16384;
    and.b32 %r8, %r8, %r1;

    mul.wide.u32 %rd3, %r8, 16;
    add.u64 %rd4, %rd1, %rd3;
    ld.global.cg.v4.u32 {%v8,%v9,%v10,%v11}, [%rd4];
    add.u32 %r8, %r8, 16384;
    and.b32 %r8, %r8, %r1;

    mul.wide.u32 %rd3, %r8, 16;
    add.u64 %rd4, %rd1, %rd3;
    ld.global.cg.v4.u32 {%v12,%v13,%v14,%v15}, [%rd4];
    add.u32 %r8, %r8, 16385;
    and.b32 %r8, %r8, %r1;

    xor.b32 %acc0, %acc0, %v0;  xor.b32 %acc1, %acc1, %v1;
    xor.b32 %acc2, %acc2, %v2;  xor.b32 %acc3, %acc3, %v3;
    xor.b32 %acc0, %acc0, %v4;  xor.b32 %acc1, %acc1, %v5;
    xor.b32 %acc2, %acc2, %v6;  xor.b32 %acc3, %acc3, %v7;
    xor.b32 %acc0, %acc0, %v8;  xor.b32 %acc1, %acc1, %v9;
    xor.b32 %acc2, %acc2, %v10; xor.b32 %acc3, %acc3, %v11;
    xor.b32 %acc0, %acc0, %v12; xor.b32 %acc1, %acc1, %v13;
    xor.b32 %acc2, %acc2, %v14; xor.b32 %acc3, %acc3, %v15;

    add.u32 %r7, %r7, 1;
    bra $L2_LOOP;
$L2_DONE:
    xor.b32 %acc0, %acc0, %acc1;
    xor.b32 %acc2, %acc2, %acc3;
    xor.b32 %acc0, %acc0, %acc2;
    mul.wide.u32 %rd5, %r6, 4;
    add.u64 %rd6, %rd2, %rd5;
    st.global.u32 [%rd6], %acc0;
    ret;
}
"""
