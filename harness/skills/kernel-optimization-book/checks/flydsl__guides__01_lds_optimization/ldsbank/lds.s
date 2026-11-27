	.amdgcn_target "amdgcn-amd-amdhsa--gfx950"
	.amdhsa_code_object_version 6
	.section	.text._Z5benchILi0ELi0ELi1ELi0ELi0EEvPKiS1_Piii,"axG",@progbits,_Z5benchILi0ELi0ELi1ELi0ELi0EEvPKiS1_Piii,comdat
	.protected	_Z5benchILi0ELi0ELi1ELi0ELi0EEvPKiS1_Piii ; -- Begin function _Z5benchILi0ELi0ELi1ELi0ELi0EEvPKiS1_Piii
	.globl	_Z5benchILi0ELi0ELi1ELi0ELi0EEvPKiS1_Piii
	.p2align	8
	.type	_Z5benchILi0ELi0ELi1ELi0ELi0EEvPKiS1_Piii,@function
_Z5benchILi0ELi0ELi1ELi0ELi0EEvPKiS1_Piii: ; @_Z5benchILi0ELi0ELi1ELi0ELi0EEvPKiS1_Piii
	.cfi_startproc
; %bb.0:
	.cfi_escape 0x0f, 0x04, 0x30, 0x36, 0xe9, 0x02 ; CFA is 0 in private_wave aspace
	.cfi_undefined 16
	s_load_dword s3, s[0:1], 0x2c
	s_waitcnt lgkmcnt(0)
	s_and_b32 s3, s3, 0xffff
	s_cmp_lg_u32 s3, 1
	s_cbranch_scc1 .LBB0_7
; %bb.1:
	v_sub_u32_e32 v1, 0x1ffe, v0
	v_lshrrev_b32_e32 v1, 1, v1
	v_add_u32_e32 v2, 1, v1
	v_lshlrev_b32_e32 v4, 2, v0
	v_and_b32_e32 v3, 0x1ff8, v2
	v_add_u32_e32 v6, 64, v4
	s_mov_b32 s6, 0
	s_mov_b64 s[4:5], 0
	v_mov_b32_e32 v5, 0
	s_mov_b32 s7, 0
.LBB0_2:                                ; =>This Inner Loop Header: Depth=1
	s_add_i32 s7, s7, 8
	v_lshl_add_u32 v7, s6, 2, v4
	s_add_i32 s6, s6, 16
	v_add_u32_e32 v8, 64, v6
	v_cmp_eq_u32_e32 vcc, s7, v3
	v_mov_b32_e32 v1, v6
	s_or_b64 s[4:5], vcc, s[4:5]
	v_mov_b32_e32 v6, v8
	ds_write2_b32 v7, v5, v5 offset1:1
	ds_write2_b32 v7, v5, v5 offset0:2 offset1:3
	ds_write2_b32 v7, v5, v5 offset0:4 offset1:5
	ds_write2_b32 v7, v5, v5 offset0:6 offset1:7
	ds_write2_b32 v7, v5, v5 offset0:8 offset1:9
	ds_write2_b32 v7, v5, v5 offset0:10 offset1:11
	ds_write2_b32 v7, v5, v5 offset0:12 offset1:13
	ds_write2_b32 v7, v5, v5 offset0:14 offset1:15
	s_andn2_b64 exec, exec, s[4:5]
	s_cbranch_execnz .LBB0_2
; %bb.3:
	s_or_b64 exec, exec, s[4:5]
	v_and_b32_e32 v2, 7, v2
	v_cmp_ne_u32_e32 vcc, 0, v2
	s_and_saveexec_b64 s[4:5], vcc
	s_cbranch_execz .LBB0_6
; %bb.4:
	v_sub_u32_e32 v2, 0, v2
	s_mov_b64 s[6:7], 0
	v_mov_b32_e32 v3, 0
.LBB0_5:                                ; =>This Inner Loop Header: Depth=1
	v_add_co_u32_e32 v2, vcc, 1, v2
	ds_write2_b32 v1, v3, v3 offset1:1
	s_or_b64 s[6:7], vcc, s[6:7]
	v_add_u32_e32 v1, 8, v1
	s_andn2_b64 exec, exec, s[6:7]
	s_cbranch_execnz .LBB0_5
.LBB0_6:
	s_or_b64 exec, exec, s[4:5]
	v_sub_u32_e32 v2, 0x2000, v0
	v_and_b32_e32 v3, 0x3ffe, v2
	v_add_u32_e32 v1, v0, v3
	v_cmp_ne_u32_e64 s[6:7], v2, v3
	s_and_saveexec_b64 s[4:5], s[6:7]
	s_cbranch_execnz .LBB0_8
	s_branch .LBB0_10
.LBB0_7:
	s_mov_b64 s[6:7], -1
	v_mov_b32_e32 v1, v0
	s_and_saveexec_b64 s[4:5], s[6:7]
	s_cbranch_execz .LBB0_10
.LBB0_8:
	v_lshlrev_b32_e32 v2, 2, v1
	s_lshl_b32 s8, s3, 2
	s_mov_b64 s[6:7], 0
	v_mov_b32_e32 v3, 0
	s_movk_i32 s9, 0x1fff
.LBB0_9:                                ; =>This Inner Loop Header: Depth=1
	v_add_u32_e32 v1, s3, v1
	v_cmp_lt_u32_e32 vcc, s9, v1
	ds_write_b32 v2, v3
	s_or_b64 s[6:7], vcc, s[6:7]
	v_add_u32_e32 v2, s8, v2
	s_andn2_b64 exec, exec, s[6:7]
	s_cbranch_execnz .LBB0_9
.LBB0_10:
	s_or_b64 exec, exec, s[4:5]
	s_load_dwordx2 s[4:5], s[0:1], 0x18
	s_waitcnt lgkmcnt(0)
	s_barrier
	s_cmp_lt_i32 s4, 1
	s_cbranch_scc1 .LBB0_13
; %bb.11:
	s_load_dwordx2 s[6:7], s[0:1], 0x0
	v_and_b32_e32 v1, 63, v0
	v_lshlrev_b32_e32 v1, 2, v1
	s_waitcnt lgkmcnt(0)
	global_load_dword v2, v1, s[6:7]
	v_mov_b32_e32 v1, 0
	.p2align	5, , 4
.LBB0_12:                               ; =>This Inner Loop Header: Depth=1
	s_waitcnt vmcnt(0)
	;;#ASMSTART
	ds_read_b32 v3, v2
	;;#ASMEND
	s_add_i32 s4, s4, -1
	;;#ASMSTART
	s_waitcnt lgkmcnt(0)
	;;#ASMEND
	s_cmp_lg_u32 s4, 0
	v_xor_b32_e32 v1, v3, v1
	v_and_b32_e32 v3, s5, v3
	v_add_u32_e32 v2, v3, v2
	s_cbranch_scc1 .LBB0_12
	s_branch .LBB0_14
.LBB0_13:
	v_mov_b32_e32 v1, 0
.LBB0_14:
	s_load_dwordx2 s[0:1], s[0:1], 0x10
	s_mul_i32 s2, s2, s3
	v_add_u32_e32 v2, s2, v0
	v_mov_b32_e32 v3, 0
	s_waitcnt lgkmcnt(0)
	v_lshl_add_u64 v[2:3], v[2:3], 2, s[0:1]
	global_store_dword v[2:3], v1, off
	s_endpgm
.Lfunc_end0:
	.size	_Z5benchILi0ELi0ELi1ELi0ELi0EEvPKiS1_Piii, .Lfunc_end0-_Z5benchILi0ELi0ELi1ELi0ELi0EEvPKiS1_Piii
	.cfi_endproc
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel _Z5benchILi0ELi0ELi1ELi0ELi0EEvPKiS1_Piii
		.amdhsa_group_segment_fixed_size 32768
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size 288
		.amdhsa_user_sgpr_count 2
		.amdhsa_user_sgpr_dispatch_ptr 0
		.amdhsa_user_sgpr_queue_ptr 0
		.amdhsa_user_sgpr_kernarg_segment_ptr 1
		.amdhsa_user_sgpr_dispatch_id 0
		.amdhsa_user_sgpr_kernarg_preload_length 0
		.amdhsa_user_sgpr_kernarg_preload_offset 0
		.amdhsa_user_sgpr_private_segment_size 0
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_enable_private_segment 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 81
		.amdhsa_next_free_sgpr 96
		.amdhsa_accum_offset 12
		.amdhsa_reserve_vcc 1
		.amdhsa_float_round_mode_32 0
		.amdhsa_float_round_mode_16_64 0
		.amdhsa_float_denorm_mode_32 3
		.amdhsa_float_denorm_mode_16_64 3
		.amdhsa_dx10_clamp 1
		.amdhsa_ieee_mode 1
		.amdhsa_fp16_overflow 0
		.amdhsa_tg_split 0
		.amdhsa_exception_fp_ieee_invalid_op 0
		.amdhsa_exception_fp_denorm_src 0
		.amdhsa_exception_fp_ieee_div_zero 0
		.amdhsa_exception_fp_ieee_overflow 0
		.amdhsa_exception_fp_ieee_underflow 0
		.amdhsa_exception_fp_ieee_inexact 0
		.amdhsa_exception_int_div_zero 0
	.end_amdhsa_kernel
	.section	.text._Z5benchILi0ELi0ELi1ELi0ELi0EEvPKiS1_Piii,"axG",@progbits,_Z5benchILi0ELi0ELi1ELi0ELi0EEvPKiS1_Piii,comdat
                                        ; -- End function
	.set .L_Z5benchILi0ELi0ELi1ELi0ELi0EEvPKiS1_Piii.num_vgpr, 9
	.set .L_Z5benchILi0ELi0ELi1ELi0ELi0EEvPKiS1_Piii.num_agpr, 0
	.set .L_Z5benchILi0ELi0ELi1ELi0ELi0EEvPKiS1_Piii.numbered_sgpr, 10
	.set .L_Z5benchILi0ELi0ELi1ELi0ELi0EEvPKiS1_Piii.num_named_barrier, 0
	.set .L_Z5benchILi0ELi0ELi1ELi0ELi0EEvPKiS1_Piii.private_seg_size, 0
	.set .L_Z5benchILi0ELi0ELi1ELi0ELi0EEvPKiS1_Piii.uses_vcc, 1
	.set .L_Z5benchILi0ELi0ELi1ELi0ELi0EEvPKiS1_Piii.uses_flat_scratch, 0
	.set .L_Z5benchILi0ELi0ELi1ELi0ELi0EEvPKiS1_Piii.has_dyn_sized_stack, 0
	.set .L_Z5benchILi0ELi0ELi1ELi0ELi0EEvPKiS1_Piii.has_recursion, 0
	.set .L_Z5benchILi0ELi0ELi1ELi0ELi0EEvPKiS1_Piii.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 528
; TotalNumSgprs: 16
; NumVgprs: 9
; NumAgprs: 0
; TotalNumVgprs: 9
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 32768 bytes/workgroup (compile time only)
; SGPRBlocks: 12
; VGPRBlocks: 10
; NumSGPRsForWavesPerEU: 102
; NumVGPRsForWavesPerEU: 81
; AccumOffset: 12
; Occupancy: 5
; WaveLimiterHint : 0
; COMPUTE_PGM_RSRC2:SCRATCH_EN: 0
; COMPUTE_PGM_RSRC2:USER_SGPR: 2
; COMPUTE_PGM_RSRC2:TRAP_HANDLER: 0
; COMPUTE_PGM_RSRC2:TGID_X_EN: 1
; COMPUTE_PGM_RSRC2:TGID_Y_EN: 0
; COMPUTE_PGM_RSRC2:TGID_Z_EN: 0
; COMPUTE_PGM_RSRC2:TIDIG_COMP_CNT: 0
; COMPUTE_PGM_RSRC3_GFX90A:ACCUM_OFFSET: 2
; COMPUTE_PGM_RSRC3_GFX90A:TG_SPLIT: 0
	.section	.text._Z5benchILi0ELi0ELi8ELi0ELi0EEvPKiS1_Piii,"axG",@progbits,_Z5benchILi0ELi0ELi8ELi0ELi0EEvPKiS1_Piii,comdat
	.protected	_Z5benchILi0ELi0ELi8ELi0ELi0EEvPKiS1_Piii ; -- Begin function _Z5benchILi0ELi0ELi8ELi0ELi0EEvPKiS1_Piii
	.globl	_Z5benchILi0ELi0ELi8ELi0ELi0EEvPKiS1_Piii
	.p2align	8
	.type	_Z5benchILi0ELi0ELi8ELi0ELi0EEvPKiS1_Piii,@function
_Z5benchILi0ELi0ELi8ELi0ELi0EEvPKiS1_Piii: ; @_Z5benchILi0ELi0ELi8ELi0ELi0EEvPKiS1_Piii
	.cfi_startproc
; %bb.0:
	.cfi_escape 0x0f, 0x04, 0x30, 0x36, 0xe9, 0x02 ; CFA is 0 in private_wave aspace
	.cfi_undefined 16
	s_load_dword s3, s[0:1], 0x2c
	s_waitcnt lgkmcnt(0)
	s_and_b32 s3, s3, 0xffff
	s_cmp_lg_u32 s3, 1
	s_cbranch_scc1 .LBB1_7
; %bb.1:
	v_sub_u32_e32 v1, 0x1ffe, v0
	v_lshrrev_b32_e32 v1, 1, v1
	v_add_u32_e32 v2, 1, v1
	v_lshlrev_b32_e32 v4, 2, v0
	v_and_b32_e32 v3, 0x1ff8, v2
	v_add_u32_e32 v6, 64, v4
	s_mov_b32 s6, 0
	s_mov_b64 s[4:5], 0
	v_mov_b32_e32 v5, 0
	s_mov_b32 s7, 0
.LBB1_2:                                ; =>This Inner Loop Header: Depth=1
	s_add_i32 s7, s7, 8
	v_lshl_add_u32 v7, s6, 2, v4
	s_add_i32 s6, s6, 16
	v_add_u32_e32 v8, 64, v6
	v_cmp_eq_u32_e32 vcc, s7, v3
	v_mov_b32_e32 v1, v6
	s_or_b64 s[4:5], vcc, s[4:5]
	v_mov_b32_e32 v6, v8
	ds_write2_b32 v7, v5, v5 offset1:1
	ds_write2_b32 v7, v5, v5 offset0:2 offset1:3
	ds_write2_b32 v7, v5, v5 offset0:4 offset1:5
	ds_write2_b32 v7, v5, v5 offset0:6 offset1:7
	ds_write2_b32 v7, v5, v5 offset0:8 offset1:9
	ds_write2_b32 v7, v5, v5 offset0:10 offset1:11
	ds_write2_b32 v7, v5, v5 offset0:12 offset1:13
	ds_write2_b32 v7, v5, v5 offset0:14 offset1:15
	s_andn2_b64 exec, exec, s[4:5]
	s_cbranch_execnz .LBB1_2
; %bb.3:
	s_or_b64 exec, exec, s[4:5]
	v_and_b32_e32 v2, 7, v2
	v_cmp_ne_u32_e32 vcc, 0, v2
	s_and_saveexec_b64 s[4:5], vcc
	s_cbranch_execz .LBB1_6
; %bb.4:
	v_sub_u32_e32 v2, 0, v2
	s_mov_b64 s[6:7], 0
	v_mov_b32_e32 v3, 0
.LBB1_5:                                ; =>This Inner Loop Header: Depth=1
	v_add_co_u32_e32 v2, vcc, 1, v2
	ds_write2_b32 v1, v3, v3 offset1:1
	s_or_b64 s[6:7], vcc, s[6:7]
	v_add_u32_e32 v1, 8, v1
	s_andn2_b64 exec, exec, s[6:7]
	s_cbranch_execnz .LBB1_5
.LBB1_6:
	s_or_b64 exec, exec, s[4:5]
	v_sub_u32_e32 v2, 0x2000, v0
	v_and_b32_e32 v3, 0x3ffe, v2
	v_add_u32_e32 v1, v0, v3
	v_cmp_ne_u32_e64 s[6:7], v2, v3
	s_and_saveexec_b64 s[4:5], s[6:7]
	s_cbranch_execnz .LBB1_8
	s_branch .LBB1_10
.LBB1_7:
	s_mov_b64 s[6:7], -1
	v_mov_b32_e32 v1, v0
	s_and_saveexec_b64 s[4:5], s[6:7]
	s_cbranch_execz .LBB1_10
.LBB1_8:
	v_lshlrev_b32_e32 v2, 2, v1
	s_lshl_b32 s8, s3, 2
	s_mov_b64 s[6:7], 0
	v_mov_b32_e32 v3, 0
	s_movk_i32 s9, 0x1fff
.LBB1_9:                                ; =>This Inner Loop Header: Depth=1
	v_add_u32_e32 v1, s3, v1
	v_cmp_lt_u32_e32 vcc, s9, v1
	ds_write_b32 v2, v3
	s_or_b64 s[6:7], vcc, s[6:7]
	v_add_u32_e32 v2, s8, v2
	s_andn2_b64 exec, exec, s[6:7]
	s_cbranch_execnz .LBB1_9
.LBB1_10:
	s_or_b64 exec, exec, s[4:5]
	s_load_dwordx2 s[4:5], s[0:1], 0x18
	s_waitcnt lgkmcnt(0)
	s_barrier
	s_cmp_lt_i32 s4, 1
	s_cbranch_scc1 .LBB1_13
; %bb.11:
	s_load_dwordx2 s[6:7], s[0:1], 0x0
	v_and_b32_e32 v1, 63, v0
	v_lshlrev_b32_e32 v1, 2, v1
	s_waitcnt lgkmcnt(0)
	global_load_dword v2, v1, s[6:7]
	v_mov_b32_e32 v1, 0
	.p2align	5, , 4
.LBB1_12:                               ; =>This Inner Loop Header: Depth=1
	s_waitcnt vmcnt(0)
	;;#ASMSTART
	ds_read_b32 v3, v2
	;;#ASMEND
	;;#ASMSTART
	ds_read_b32 v4, v2
	;;#ASMEND
	;;#ASMSTART
	ds_read_b32 v5, v2
	;;#ASMEND
	;;#ASMSTART
	ds_read_b32 v6, v2
	;;#ASMEND
	;;#ASMSTART
	ds_read_b32 v7, v2
	;;#ASMEND
	;;#ASMSTART
	ds_read_b32 v8, v2
	;;#ASMEND
	;;#ASMSTART
	ds_read_b32 v9, v2
	;;#ASMEND
	;;#ASMSTART
	ds_read_b32 v10, v2
	;;#ASMEND
	s_add_i32 s4, s4, -1
	;;#ASMSTART
	s_waitcnt lgkmcnt(0)
	;;#ASMEND
	s_cmp_lg_u32 s4, 0
	v_xor_b32_e32 v3, v4, v3
	v_xor_b32_e32 v3, v5, v3
	v_xor_b32_e32 v3, v6, v3
	v_xor_b32_e32 v3, v7, v3
	v_xor_b32_e32 v3, v8, v3
	v_xor_b32_e32 v3, v9, v3
	v_xor_b32_e32 v4, v10, v3
	v_bitop3_b32 v3, v10, s5, v3 bitop3:0x48
	v_xor_b32_e32 v1, v4, v1
	v_add_u32_e32 v2, v3, v2
	s_cbranch_scc1 .LBB1_12
	s_branch .LBB1_14
.LBB1_13:
	v_mov_b32_e32 v1, 0
.LBB1_14:
	s_load_dwordx2 s[0:1], s[0:1], 0x10
	s_mul_i32 s2, s2, s3
	v_add_u32_e32 v2, s2, v0
	v_mov_b32_e32 v3, 0
	s_waitcnt lgkmcnt(0)
	v_lshl_add_u64 v[2:3], v[2:3], 2, s[0:1]
	global_store_dword v[2:3], v1, off
	s_endpgm
.Lfunc_end1:
	.size	_Z5benchILi0ELi0ELi8ELi0ELi0EEvPKiS1_Piii, .Lfunc_end1-_Z5benchILi0ELi0ELi8ELi0ELi0EEvPKiS1_Piii
	.cfi_endproc
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel _Z5benchILi0ELi0ELi8ELi0ELi0EEvPKiS1_Piii
		.amdhsa_group_segment_fixed_size 32768
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size 288
		.amdhsa_user_sgpr_count 2
		.amdhsa_user_sgpr_dispatch_ptr 0
		.amdhsa_user_sgpr_queue_ptr 0
		.amdhsa_user_sgpr_kernarg_segment_ptr 1
		.amdhsa_user_sgpr_dispatch_id 0
		.amdhsa_user_sgpr_kernarg_preload_length 0
		.amdhsa_user_sgpr_kernarg_preload_offset 0
		.amdhsa_user_sgpr_private_segment_size 0
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_enable_private_segment 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 81
		.amdhsa_next_free_sgpr 96
		.amdhsa_accum_offset 12
		.amdhsa_reserve_vcc 1
		.amdhsa_float_round_mode_32 0
		.amdhsa_float_round_mode_16_64 0
		.amdhsa_float_denorm_mode_32 3
		.amdhsa_float_denorm_mode_16_64 3
		.amdhsa_dx10_clamp 1
		.amdhsa_ieee_mode 1
		.amdhsa_fp16_overflow 0
		.amdhsa_tg_split 0
		.amdhsa_exception_fp_ieee_invalid_op 0
		.amdhsa_exception_fp_denorm_src 0
		.amdhsa_exception_fp_ieee_div_zero 0
		.amdhsa_exception_fp_ieee_overflow 0
		.amdhsa_exception_fp_ieee_underflow 0
		.amdhsa_exception_fp_ieee_inexact 0
		.amdhsa_exception_int_div_zero 0
	.end_amdhsa_kernel
	.section	.text._Z5benchILi0ELi0ELi8ELi0ELi0EEvPKiS1_Piii,"axG",@progbits,_Z5benchILi0ELi0ELi8ELi0ELi0EEvPKiS1_Piii,comdat
                                        ; -- End function
	.set .L_Z5benchILi0ELi0ELi8ELi0ELi0EEvPKiS1_Piii.num_vgpr, 11
	.set .L_Z5benchILi0ELi0ELi8ELi0ELi0EEvPKiS1_Piii.num_agpr, 0
	.set .L_Z5benchILi0ELi0ELi8ELi0ELi0EEvPKiS1_Piii.numbered_sgpr, 10
	.set .L_Z5benchILi0ELi0ELi8ELi0ELi0EEvPKiS1_Piii.num_named_barrier, 0
	.set .L_Z5benchILi0ELi0ELi8ELi0ELi0EEvPKiS1_Piii.private_seg_size, 0
	.set .L_Z5benchILi0ELi0ELi8ELi0ELi0EEvPKiS1_Piii.uses_vcc, 1
	.set .L_Z5benchILi0ELi0ELi8ELi0ELi0EEvPKiS1_Piii.uses_flat_scratch, 0
	.set .L_Z5benchILi0ELi0ELi8ELi0ELi0EEvPKiS1_Piii.has_dyn_sized_stack, 0
	.set .L_Z5benchILi0ELi0ELi8ELi0ELi0EEvPKiS1_Piii.has_recursion, 0
	.set .L_Z5benchILi0ELi0ELi8ELi0ELi0EEvPKiS1_Piii.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 672
; TotalNumSgprs: 16
; NumVgprs: 11
; NumAgprs: 0
; TotalNumVgprs: 11
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 32768 bytes/workgroup (compile time only)
; SGPRBlocks: 12
; VGPRBlocks: 10
; NumSGPRsForWavesPerEU: 102
; NumVGPRsForWavesPerEU: 81
; AccumOffset: 12
; Occupancy: 5
; WaveLimiterHint : 0
; COMPUTE_PGM_RSRC2:SCRATCH_EN: 0
; COMPUTE_PGM_RSRC2:USER_SGPR: 2
; COMPUTE_PGM_RSRC2:TRAP_HANDLER: 0
; COMPUTE_PGM_RSRC2:TGID_X_EN: 1
; COMPUTE_PGM_RSRC2:TGID_Y_EN: 0
; COMPUTE_PGM_RSRC2:TGID_Z_EN: 0
; COMPUTE_PGM_RSRC2:TIDIG_COMP_CNT: 0
; COMPUTE_PGM_RSRC3_GFX90A:ACCUM_OFFSET: 2
; COMPUTE_PGM_RSRC3_GFX90A:TG_SPLIT: 0
	.section	.text._Z5benchILi1ELi0ELi1ELi0ELi0EEvPKiS1_Piii,"axG",@progbits,_Z5benchILi1ELi0ELi1ELi0ELi0EEvPKiS1_Piii,comdat
	.protected	_Z5benchILi1ELi0ELi1ELi0ELi0EEvPKiS1_Piii ; -- Begin function _Z5benchILi1ELi0ELi1ELi0ELi0EEvPKiS1_Piii
	.globl	_Z5benchILi1ELi0ELi1ELi0ELi0EEvPKiS1_Piii
	.p2align	8
	.type	_Z5benchILi1ELi0ELi1ELi0ELi0EEvPKiS1_Piii,@function
_Z5benchILi1ELi0ELi1ELi0ELi0EEvPKiS1_Piii: ; @_Z5benchILi1ELi0ELi1ELi0ELi0EEvPKiS1_Piii
	.cfi_startproc
; %bb.0:
	.cfi_escape 0x0f, 0x04, 0x30, 0x36, 0xe9, 0x02 ; CFA is 0 in private_wave aspace
	.cfi_undefined 16
	s_load_dword s3, s[0:1], 0x2c
	s_waitcnt lgkmcnt(0)
	s_and_b32 s3, s3, 0xffff
	s_cmp_lg_u32 s3, 1
	s_cbranch_scc1 .LBB2_7
; %bb.1:
	v_sub_u32_e32 v1, 0x1ffe, v0
	v_lshrrev_b32_e32 v1, 1, v1
	v_add_u32_e32 v2, 1, v1
	v_lshlrev_b32_e32 v4, 2, v0
	v_and_b32_e32 v3, 0x1ff8, v2
	v_add_u32_e32 v6, 64, v4
	s_mov_b32 s6, 0
	s_mov_b64 s[4:5], 0
	v_mov_b32_e32 v5, 0
	s_mov_b32 s7, 0
.LBB2_2:                                ; =>This Inner Loop Header: Depth=1
	s_add_i32 s7, s7, 8
	v_lshl_add_u32 v7, s6, 2, v4
	s_add_i32 s6, s6, 16
	v_add_u32_e32 v8, 64, v6
	v_cmp_eq_u32_e32 vcc, s7, v3
	v_mov_b32_e32 v1, v6
	s_or_b64 s[4:5], vcc, s[4:5]
	v_mov_b32_e32 v6, v8
	ds_write2_b32 v7, v5, v5 offset1:1
	ds_write2_b32 v7, v5, v5 offset0:2 offset1:3
	ds_write2_b32 v7, v5, v5 offset0:4 offset1:5
	ds_write2_b32 v7, v5, v5 offset0:6 offset1:7
	ds_write2_b32 v7, v5, v5 offset0:8 offset1:9
	ds_write2_b32 v7, v5, v5 offset0:10 offset1:11
	ds_write2_b32 v7, v5, v5 offset0:12 offset1:13
	ds_write2_b32 v7, v5, v5 offset0:14 offset1:15
	s_andn2_b64 exec, exec, s[4:5]
	s_cbranch_execnz .LBB2_2
; %bb.3:
	s_or_b64 exec, exec, s[4:5]
	v_and_b32_e32 v2, 7, v2
	v_cmp_ne_u32_e32 vcc, 0, v2
	s_and_saveexec_b64 s[4:5], vcc
	s_cbranch_execz .LBB2_6
; %bb.4:
	v_sub_u32_e32 v2, 0, v2
	s_mov_b64 s[6:7], 0
	v_mov_b32_e32 v3, 0
.LBB2_5:                                ; =>This Inner Loop Header: Depth=1
	v_add_co_u32_e32 v2, vcc, 1, v2
	ds_write2_b32 v1, v3, v3 offset1:1
	s_or_b64 s[6:7], vcc, s[6:7]
	v_add_u32_e32 v1, 8, v1
	s_andn2_b64 exec, exec, s[6:7]
	s_cbranch_execnz .LBB2_5
.LBB2_6:
	s_or_b64 exec, exec, s[4:5]
	v_sub_u32_e32 v2, 0x2000, v0
	v_and_b32_e32 v3, 0x3ffe, v2
	v_add_u32_e32 v1, v0, v3
	v_cmp_ne_u32_e64 s[6:7], v2, v3
	s_and_saveexec_b64 s[4:5], s[6:7]
	s_cbranch_execnz .LBB2_8
	s_branch .LBB2_10
.LBB2_7:
	s_mov_b64 s[6:7], -1
	v_mov_b32_e32 v1, v0
	s_and_saveexec_b64 s[4:5], s[6:7]
	s_cbranch_execz .LBB2_10
.LBB2_8:
	v_lshlrev_b32_e32 v2, 2, v1
	s_lshl_b32 s8, s3, 2
	s_mov_b64 s[6:7], 0
	v_mov_b32_e32 v3, 0
	s_movk_i32 s9, 0x1fff
.LBB2_9:                                ; =>This Inner Loop Header: Depth=1
	v_add_u32_e32 v1, s3, v1
	v_cmp_lt_u32_e32 vcc, s9, v1
	ds_write_b32 v2, v3
	s_or_b64 s[6:7], vcc, s[6:7]
	v_add_u32_e32 v2, s8, v2
	s_andn2_b64 exec, exec, s[6:7]
	s_cbranch_execnz .LBB2_9
.LBB2_10:
	s_or_b64 exec, exec, s[4:5]
	s_load_dwordx2 s[4:5], s[0:1], 0x18
	s_waitcnt lgkmcnt(0)
	s_barrier
	s_cmp_lt_i32 s4, 1
	s_cbranch_scc1 .LBB2_13
; %bb.11:
	s_load_dwordx2 s[6:7], s[0:1], 0x0
	v_and_b32_e32 v1, 63, v0
	v_lshlrev_b32_e32 v1, 2, v1
	s_waitcnt lgkmcnt(0)
	global_load_dword v2, v1, s[6:7]
	v_mov_b32_e32 v1, 0
	.p2align	5, , 4
.LBB2_12:                               ; =>This Inner Loop Header: Depth=1
	s_waitcnt vmcnt(0)
	;;#ASMSTART
	ds_read_u16 v3, v2
	;;#ASMEND
	s_add_i32 s4, s4, -1
	;;#ASMSTART
	s_waitcnt lgkmcnt(0)
	;;#ASMEND
	s_cmp_lg_u32 s4, 0
	v_xor_b32_e32 v1, v3, v1
	v_and_b32_e32 v3, s5, v3
	v_add_u32_e32 v2, v3, v2
	s_cbranch_scc1 .LBB2_12
	s_branch .LBB2_14
.LBB2_13:
	v_mov_b32_e32 v1, 0
.LBB2_14:
	s_load_dwordx2 s[0:1], s[0:1], 0x10
	s_mul_i32 s2, s2, s3
	v_add_u32_e32 v2, s2, v0
	v_mov_b32_e32 v3, 0
	s_waitcnt lgkmcnt(0)
	v_lshl_add_u64 v[2:3], v[2:3], 2, s[0:1]
	global_store_dword v[2:3], v1, off
	s_endpgm
.Lfunc_end2:
	.size	_Z5benchILi1ELi0ELi1ELi0ELi0EEvPKiS1_Piii, .Lfunc_end2-_Z5benchILi1ELi0ELi1ELi0ELi0EEvPKiS1_Piii
	.cfi_endproc
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel _Z5benchILi1ELi0ELi1ELi0ELi0EEvPKiS1_Piii
		.amdhsa_group_segment_fixed_size 32768
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size 288
		.amdhsa_user_sgpr_count 2
		.amdhsa_user_sgpr_dispatch_ptr 0
		.amdhsa_user_sgpr_queue_ptr 0
		.amdhsa_user_sgpr_kernarg_segment_ptr 1
		.amdhsa_user_sgpr_dispatch_id 0
		.amdhsa_user_sgpr_kernarg_preload_length 0
		.amdhsa_user_sgpr_kernarg_preload_offset 0
		.amdhsa_user_sgpr_private_segment_size 0
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_enable_private_segment 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 81
		.amdhsa_next_free_sgpr 96
		.amdhsa_accum_offset 12
		.amdhsa_reserve_vcc 1
		.amdhsa_float_round_mode_32 0
		.amdhsa_float_round_mode_16_64 0
		.amdhsa_float_denorm_mode_32 3
		.amdhsa_float_denorm_mode_16_64 3
		.amdhsa_dx10_clamp 1
		.amdhsa_ieee_mode 1
		.amdhsa_fp16_overflow 0
		.amdhsa_tg_split 0
		.amdhsa_exception_fp_ieee_invalid_op 0
		.amdhsa_exception_fp_denorm_src 0
		.amdhsa_exception_fp_ieee_div_zero 0
		.amdhsa_exception_fp_ieee_overflow 0
		.amdhsa_exception_fp_ieee_underflow 0
		.amdhsa_exception_fp_ieee_inexact 0
		.amdhsa_exception_int_div_zero 0
	.end_amdhsa_kernel
	.section	.text._Z5benchILi1ELi0ELi1ELi0ELi0EEvPKiS1_Piii,"axG",@progbits,_Z5benchILi1ELi0ELi1ELi0ELi0EEvPKiS1_Piii,comdat
                                        ; -- End function
	.set .L_Z5benchILi1ELi0ELi1ELi0ELi0EEvPKiS1_Piii.num_vgpr, 9
	.set .L_Z5benchILi1ELi0ELi1ELi0ELi0EEvPKiS1_Piii.num_agpr, 0
	.set .L_Z5benchILi1ELi0ELi1ELi0ELi0EEvPKiS1_Piii.numbered_sgpr, 10
	.set .L_Z5benchILi1ELi0ELi1ELi0ELi0EEvPKiS1_Piii.num_named_barrier, 0
	.set .L_Z5benchILi1ELi0ELi1ELi0ELi0EEvPKiS1_Piii.private_seg_size, 0
	.set .L_Z5benchILi1ELi0ELi1ELi0ELi0EEvPKiS1_Piii.uses_vcc, 1
	.set .L_Z5benchILi1ELi0ELi1ELi0ELi0EEvPKiS1_Piii.uses_flat_scratch, 0
	.set .L_Z5benchILi1ELi0ELi1ELi0ELi0EEvPKiS1_Piii.has_dyn_sized_stack, 0
	.set .L_Z5benchILi1ELi0ELi1ELi0ELi0EEvPKiS1_Piii.has_recursion, 0
	.set .L_Z5benchILi1ELi0ELi1ELi0ELi0EEvPKiS1_Piii.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 528
; TotalNumSgprs: 16
; NumVgprs: 9
; NumAgprs: 0
; TotalNumVgprs: 9
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 32768 bytes/workgroup (compile time only)
; SGPRBlocks: 12
; VGPRBlocks: 10
; NumSGPRsForWavesPerEU: 102
; NumVGPRsForWavesPerEU: 81
; AccumOffset: 12
; Occupancy: 5
; WaveLimiterHint : 0
; COMPUTE_PGM_RSRC2:SCRATCH_EN: 0
; COMPUTE_PGM_RSRC2:USER_SGPR: 2
; COMPUTE_PGM_RSRC2:TRAP_HANDLER: 0
; COMPUTE_PGM_RSRC2:TGID_X_EN: 1
; COMPUTE_PGM_RSRC2:TGID_Y_EN: 0
; COMPUTE_PGM_RSRC2:TGID_Z_EN: 0
; COMPUTE_PGM_RSRC2:TIDIG_COMP_CNT: 0
; COMPUTE_PGM_RSRC3_GFX90A:ACCUM_OFFSET: 2
; COMPUTE_PGM_RSRC3_GFX90A:TG_SPLIT: 0
	.section	.text._Z5benchILi1ELi0ELi8ELi0ELi0EEvPKiS1_Piii,"axG",@progbits,_Z5benchILi1ELi0ELi8ELi0ELi0EEvPKiS1_Piii,comdat
	.protected	_Z5benchILi1ELi0ELi8ELi0ELi0EEvPKiS1_Piii ; -- Begin function _Z5benchILi1ELi0ELi8ELi0ELi0EEvPKiS1_Piii
	.globl	_Z5benchILi1ELi0ELi8ELi0ELi0EEvPKiS1_Piii
	.p2align	8
	.type	_Z5benchILi1ELi0ELi8ELi0ELi0EEvPKiS1_Piii,@function
_Z5benchILi1ELi0ELi8ELi0ELi0EEvPKiS1_Piii: ; @_Z5benchILi1ELi0ELi8ELi0ELi0EEvPKiS1_Piii
	.cfi_startproc
; %bb.0:
	.cfi_escape 0x0f, 0x04, 0x30, 0x36, 0xe9, 0x02 ; CFA is 0 in private_wave aspace
	.cfi_undefined 16
	s_load_dword s3, s[0:1], 0x2c
	s_waitcnt lgkmcnt(0)
	s_and_b32 s3, s3, 0xffff
	s_cmp_lg_u32 s3, 1
	s_cbranch_scc1 .LBB3_7
; %bb.1:
	v_sub_u32_e32 v1, 0x1ffe, v0
	v_lshrrev_b32_e32 v1, 1, v1
	v_add_u32_e32 v2, 1, v1
	v_lshlrev_b32_e32 v4, 2, v0
	v_and_b32_e32 v3, 0x1ff8, v2
	v_add_u32_e32 v6, 64, v4
	s_mov_b32 s6, 0
	s_mov_b64 s[4:5], 0
	v_mov_b32_e32 v5, 0
	s_mov_b32 s7, 0
.LBB3_2:                                ; =>This Inner Loop Header: Depth=1
	s_add_i32 s7, s7, 8
	v_lshl_add_u32 v7, s6, 2, v4
	s_add_i32 s6, s6, 16
	v_add_u32_e32 v8, 64, v6
	v_cmp_eq_u32_e32 vcc, s7, v3
	v_mov_b32_e32 v1, v6
	s_or_b64 s[4:5], vcc, s[4:5]
	v_mov_b32_e32 v6, v8
	ds_write2_b32 v7, v5, v5 offset1:1
	ds_write2_b32 v7, v5, v5 offset0:2 offset1:3
	ds_write2_b32 v7, v5, v5 offset0:4 offset1:5
	ds_write2_b32 v7, v5, v5 offset0:6 offset1:7
	ds_write2_b32 v7, v5, v5 offset0:8 offset1:9
	ds_write2_b32 v7, v5, v5 offset0:10 offset1:11
	ds_write2_b32 v7, v5, v5 offset0:12 offset1:13
	ds_write2_b32 v7, v5, v5 offset0:14 offset1:15
	s_andn2_b64 exec, exec, s[4:5]
	s_cbranch_execnz .LBB3_2
; %bb.3:
	s_or_b64 exec, exec, s[4:5]
	v_and_b32_e32 v2, 7, v2
	v_cmp_ne_u32_e32 vcc, 0, v2
	s_and_saveexec_b64 s[4:5], vcc
	s_cbranch_execz .LBB3_6
; %bb.4:
	v_sub_u32_e32 v2, 0, v2
	s_mov_b64 s[6:7], 0
	v_mov_b32_e32 v3, 0
.LBB3_5:                                ; =>This Inner Loop Header: Depth=1
	v_add_co_u32_e32 v2, vcc, 1, v2
	ds_write2_b32 v1, v3, v3 offset1:1
	s_or_b64 s[6:7], vcc, s[6:7]
	v_add_u32_e32 v1, 8, v1
	s_andn2_b64 exec, exec, s[6:7]
	s_cbranch_execnz .LBB3_5
.LBB3_6:
	s_or_b64 exec, exec, s[4:5]
	v_sub_u32_e32 v2, 0x2000, v0
	v_and_b32_e32 v3, 0x3ffe, v2
	v_add_u32_e32 v1, v0, v3
	v_cmp_ne_u32_e64 s[6:7], v2, v3
	s_and_saveexec_b64 s[4:5], s[6:7]
	s_cbranch_execnz .LBB3_8
	s_branch .LBB3_10
.LBB3_7:
	s_mov_b64 s[6:7], -1
	v_mov_b32_e32 v1, v0
	s_and_saveexec_b64 s[4:5], s[6:7]
	s_cbranch_execz .LBB3_10
.LBB3_8:
	v_lshlrev_b32_e32 v2, 2, v1
	s_lshl_b32 s8, s3, 2
	s_mov_b64 s[6:7], 0
	v_mov_b32_e32 v3, 0
	s_movk_i32 s9, 0x1fff
.LBB3_9:                                ; =>This Inner Loop Header: Depth=1
	v_add_u32_e32 v1, s3, v1
	v_cmp_lt_u32_e32 vcc, s9, v1
	ds_write_b32 v2, v3
	s_or_b64 s[6:7], vcc, s[6:7]
	v_add_u32_e32 v2, s8, v2
	s_andn2_b64 exec, exec, s[6:7]
	s_cbranch_execnz .LBB3_9
.LBB3_10:
	s_or_b64 exec, exec, s[4:5]
	s_load_dwordx2 s[4:5], s[0:1], 0x18
	s_waitcnt lgkmcnt(0)
	s_barrier
	s_cmp_lt_i32 s4, 1
	s_cbranch_scc1 .LBB3_13
; %bb.11:
	s_load_dwordx2 s[6:7], s[0:1], 0x0
	v_and_b32_e32 v1, 63, v0
	v_lshlrev_b32_e32 v1, 2, v1
	s_waitcnt lgkmcnt(0)
	global_load_dword v2, v1, s[6:7]
	v_mov_b32_e32 v1, 0
	.p2align	5, , 4
.LBB3_12:                               ; =>This Inner Loop Header: Depth=1
	s_waitcnt vmcnt(0)
	;;#ASMSTART
	ds_read_u16 v3, v2
	;;#ASMEND
	;;#ASMSTART
	ds_read_u16 v4, v2
	;;#ASMEND
	;;#ASMSTART
	ds_read_u16 v5, v2
	;;#ASMEND
	;;#ASMSTART
	ds_read_u16 v6, v2
	;;#ASMEND
	;;#ASMSTART
	ds_read_u16 v7, v2
	;;#ASMEND
	;;#ASMSTART
	ds_read_u16 v8, v2
	;;#ASMEND
	;;#ASMSTART
	ds_read_u16 v9, v2
	;;#ASMEND
	;;#ASMSTART
	ds_read_u16 v10, v2
	;;#ASMEND
	s_add_i32 s4, s4, -1
	;;#ASMSTART
	s_waitcnt lgkmcnt(0)
	;;#ASMEND
	s_cmp_lg_u32 s4, 0
	v_xor_b32_e32 v3, v4, v3
	v_xor_b32_e32 v3, v5, v3
	v_xor_b32_e32 v3, v6, v3
	v_xor_b32_e32 v3, v7, v3
	v_xor_b32_e32 v3, v8, v3
	v_xor_b32_e32 v3, v9, v3
	v_xor_b32_e32 v4, v10, v3
	v_bitop3_b32 v3, v10, s5, v3 bitop3:0x48
	v_xor_b32_e32 v1, v4, v1
	v_add_u32_e32 v2, v3, v2
	s_cbranch_scc1 .LBB3_12
	s_branch .LBB3_14
.LBB3_13:
	v_mov_b32_e32 v1, 0
.LBB3_14:
	s_load_dwordx2 s[0:1], s[0:1], 0x10
	s_mul_i32 s2, s2, s3
	v_add_u32_e32 v2, s2, v0
	v_mov_b32_e32 v3, 0
	s_waitcnt lgkmcnt(0)
	v_lshl_add_u64 v[2:3], v[2:3], 2, s[0:1]
	global_store_dword v[2:3], v1, off
	s_endpgm
.Lfunc_end3:
	.size	_Z5benchILi1ELi0ELi8ELi0ELi0EEvPKiS1_Piii, .Lfunc_end3-_Z5benchILi1ELi0ELi8ELi0ELi0EEvPKiS1_Piii
	.cfi_endproc
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel _Z5benchILi1ELi0ELi8ELi0ELi0EEvPKiS1_Piii
		.amdhsa_group_segment_fixed_size 32768
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size 288
		.amdhsa_user_sgpr_count 2
		.amdhsa_user_sgpr_dispatch_ptr 0
		.amdhsa_user_sgpr_queue_ptr 0
		.amdhsa_user_sgpr_kernarg_segment_ptr 1
		.amdhsa_user_sgpr_dispatch_id 0
		.amdhsa_user_sgpr_kernarg_preload_length 0
		.amdhsa_user_sgpr_kernarg_preload_offset 0
		.amdhsa_user_sgpr_private_segment_size 0
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_enable_private_segment 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 81
		.amdhsa_next_free_sgpr 96
		.amdhsa_accum_offset 12
		.amdhsa_reserve_vcc 1
		.amdhsa_float_round_mode_32 0
		.amdhsa_float_round_mode_16_64 0
		.amdhsa_float_denorm_mode_32 3
		.amdhsa_float_denorm_mode_16_64 3
		.amdhsa_dx10_clamp 1
		.amdhsa_ieee_mode 1
		.amdhsa_fp16_overflow 0
		.amdhsa_tg_split 0
		.amdhsa_exception_fp_ieee_invalid_op 0
		.amdhsa_exception_fp_denorm_src 0
		.amdhsa_exception_fp_ieee_div_zero 0
		.amdhsa_exception_fp_ieee_overflow 0
		.amdhsa_exception_fp_ieee_underflow 0
		.amdhsa_exception_fp_ieee_inexact 0
		.amdhsa_exception_int_div_zero 0
	.end_amdhsa_kernel
	.section	.text._Z5benchILi1ELi0ELi8ELi0ELi0EEvPKiS1_Piii,"axG",@progbits,_Z5benchILi1ELi0ELi8ELi0ELi0EEvPKiS1_Piii,comdat
                                        ; -- End function
	.set .L_Z5benchILi1ELi0ELi8ELi0ELi0EEvPKiS1_Piii.num_vgpr, 11
	.set .L_Z5benchILi1ELi0ELi8ELi0ELi0EEvPKiS1_Piii.num_agpr, 0
	.set .L_Z5benchILi1ELi0ELi8ELi0ELi0EEvPKiS1_Piii.numbered_sgpr, 10
	.set .L_Z5benchILi1ELi0ELi8ELi0ELi0EEvPKiS1_Piii.num_named_barrier, 0
	.set .L_Z5benchILi1ELi0ELi8ELi0ELi0EEvPKiS1_Piii.private_seg_size, 0
	.set .L_Z5benchILi1ELi0ELi8ELi0ELi0EEvPKiS1_Piii.uses_vcc, 1
	.set .L_Z5benchILi1ELi0ELi8ELi0ELi0EEvPKiS1_Piii.uses_flat_scratch, 0
	.set .L_Z5benchILi1ELi0ELi8ELi0ELi0EEvPKiS1_Piii.has_dyn_sized_stack, 0
	.set .L_Z5benchILi1ELi0ELi8ELi0ELi0EEvPKiS1_Piii.has_recursion, 0
	.set .L_Z5benchILi1ELi0ELi8ELi0ELi0EEvPKiS1_Piii.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 672
; TotalNumSgprs: 16
; NumVgprs: 11
; NumAgprs: 0
; TotalNumVgprs: 11
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 32768 bytes/workgroup (compile time only)
; SGPRBlocks: 12
; VGPRBlocks: 10
; NumSGPRsForWavesPerEU: 102
; NumVGPRsForWavesPerEU: 81
; AccumOffset: 12
; Occupancy: 5
; WaveLimiterHint : 0
; COMPUTE_PGM_RSRC2:SCRATCH_EN: 0
; COMPUTE_PGM_RSRC2:USER_SGPR: 2
; COMPUTE_PGM_RSRC2:TRAP_HANDLER: 0
; COMPUTE_PGM_RSRC2:TGID_X_EN: 1
; COMPUTE_PGM_RSRC2:TGID_Y_EN: 0
; COMPUTE_PGM_RSRC2:TGID_Z_EN: 0
; COMPUTE_PGM_RSRC2:TIDIG_COMP_CNT: 0
; COMPUTE_PGM_RSRC3_GFX90A:ACCUM_OFFSET: 2
; COMPUTE_PGM_RSRC3_GFX90A:TG_SPLIT: 0
	.section	.text._Z5benchILi2ELi0ELi1ELi0ELi0EEvPKiS1_Piii,"axG",@progbits,_Z5benchILi2ELi0ELi1ELi0ELi0EEvPKiS1_Piii,comdat
	.protected	_Z5benchILi2ELi0ELi1ELi0ELi0EEvPKiS1_Piii ; -- Begin function _Z5benchILi2ELi0ELi1ELi0ELi0EEvPKiS1_Piii
	.globl	_Z5benchILi2ELi0ELi1ELi0ELi0EEvPKiS1_Piii
	.p2align	8
	.type	_Z5benchILi2ELi0ELi1ELi0ELi0EEvPKiS1_Piii,@function
_Z5benchILi2ELi0ELi1ELi0ELi0EEvPKiS1_Piii: ; @_Z5benchILi2ELi0ELi1ELi0ELi0EEvPKiS1_Piii
	.cfi_startproc
; %bb.0:
	.cfi_escape 0x0f, 0x04, 0x30, 0x36, 0xe9, 0x02 ; CFA is 0 in private_wave aspace
	.cfi_undefined 16
	s_load_dword s3, s[0:1], 0x2c
	s_waitcnt lgkmcnt(0)
	s_and_b32 s3, s3, 0xffff
	s_cmp_lg_u32 s3, 1
	s_cbranch_scc1 .LBB4_7
; %bb.1:
	v_sub_u32_e32 v1, 0x1ffe, v0
	v_lshrrev_b32_e32 v1, 1, v1
	v_add_u32_e32 v2, 1, v1
	v_lshlrev_b32_e32 v4, 2, v0
	v_and_b32_e32 v3, 0x1ff8, v2
	v_add_u32_e32 v6, 64, v4
	s_mov_b32 s6, 0
	s_mov_b64 s[4:5], 0
	v_mov_b32_e32 v5, 0
	s_mov_b32 s7, 0
.LBB4_2:                                ; =>This Inner Loop Header: Depth=1
	s_add_i32 s7, s7, 8
	v_lshl_add_u32 v7, s6, 2, v4
	s_add_i32 s6, s6, 16
	v_add_u32_e32 v8, 64, v6
	v_cmp_eq_u32_e32 vcc, s7, v3
	v_mov_b32_e32 v1, v6
	s_or_b64 s[4:5], vcc, s[4:5]
	v_mov_b32_e32 v6, v8
	ds_write2_b32 v7, v5, v5 offset1:1
	ds_write2_b32 v7, v5, v5 offset0:2 offset1:3
	ds_write2_b32 v7, v5, v5 offset0:4 offset1:5
	ds_write2_b32 v7, v5, v5 offset0:6 offset1:7
	ds_write2_b32 v7, v5, v5 offset0:8 offset1:9
	ds_write2_b32 v7, v5, v5 offset0:10 offset1:11
	ds_write2_b32 v7, v5, v5 offset0:12 offset1:13
	ds_write2_b32 v7, v5, v5 offset0:14 offset1:15
	s_andn2_b64 exec, exec, s[4:5]
	s_cbranch_execnz .LBB4_2
; %bb.3:
	s_or_b64 exec, exec, s[4:5]
	v_and_b32_e32 v2, 7, v2
	v_cmp_ne_u32_e32 vcc, 0, v2
	s_and_saveexec_b64 s[4:5], vcc
	s_cbranch_execz .LBB4_6
; %bb.4:
	v_sub_u32_e32 v2, 0, v2
	s_mov_b64 s[6:7], 0
	v_mov_b32_e32 v3, 0
.LBB4_5:                                ; =>This Inner Loop Header: Depth=1
	v_add_co_u32_e32 v2, vcc, 1, v2
	ds_write2_b32 v1, v3, v3 offset1:1
	s_or_b64 s[6:7], vcc, s[6:7]
	v_add_u32_e32 v1, 8, v1
	s_andn2_b64 exec, exec, s[6:7]
	s_cbranch_execnz .LBB4_5
.LBB4_6:
	s_or_b64 exec, exec, s[4:5]
	v_sub_u32_e32 v2, 0x2000, v0
	v_and_b32_e32 v3, 0x3ffe, v2
	v_add_u32_e32 v1, v0, v3
	v_cmp_ne_u32_e64 s[6:7], v2, v3
	s_and_saveexec_b64 s[4:5], s[6:7]
	s_cbranch_execnz .LBB4_8
	s_branch .LBB4_10
.LBB4_7:
	s_mov_b64 s[6:7], -1
	v_mov_b32_e32 v1, v0
	s_and_saveexec_b64 s[4:5], s[6:7]
	s_cbranch_execz .LBB4_10
.LBB4_8:
	v_lshlrev_b32_e32 v2, 2, v1
	s_lshl_b32 s8, s3, 2
	s_mov_b64 s[6:7], 0
	v_mov_b32_e32 v3, 0
	s_movk_i32 s9, 0x1fff
.LBB4_9:                                ; =>This Inner Loop Header: Depth=1
	v_add_u32_e32 v1, s3, v1
	v_cmp_lt_u32_e32 vcc, s9, v1
	ds_write_b32 v2, v3
	s_or_b64 s[6:7], vcc, s[6:7]
	v_add_u32_e32 v2, s8, v2
	s_andn2_b64 exec, exec, s[6:7]
	s_cbranch_execnz .LBB4_9
.LBB4_10:
	s_or_b64 exec, exec, s[4:5]
	s_load_dwordx2 s[4:5], s[0:1], 0x18
	s_waitcnt lgkmcnt(0)
	s_barrier
	s_cmp_lt_i32 s4, 1
	s_cbranch_scc1 .LBB4_13
; %bb.11:
	s_load_dwordx2 s[6:7], s[0:1], 0x0
	v_and_b32_e32 v1, 63, v0
	v_lshlrev_b32_e32 v1, 2, v1
	s_waitcnt lgkmcnt(0)
	global_load_dword v2, v1, s[6:7]
	v_mov_b32_e32 v1, 0
	.p2align	5, , 4
.LBB4_12:                               ; =>This Inner Loop Header: Depth=1
	s_waitcnt vmcnt(0)
	;;#ASMSTART
	ds_read_b64 v[4:5], v2
	;;#ASMEND
	s_add_i32 s4, s4, -1
	;;#ASMSTART
	s_waitcnt lgkmcnt(0)
	;;#ASMEND
	s_cmp_lg_u32 s4, 0
	v_xor_b32_e32 v3, v4, v5
	v_bitop3_b32 v4, v4, s5, v5 bitop3:0x48
	v_xor_b32_e32 v1, v3, v1
	v_add_u32_e32 v2, v4, v2
	s_cbranch_scc1 .LBB4_12
	s_branch .LBB4_14
.LBB4_13:
	v_mov_b32_e32 v1, 0
.LBB4_14:
	s_load_dwordx2 s[0:1], s[0:1], 0x10
	s_mul_i32 s2, s2, s3
	v_add_u32_e32 v2, s2, v0
	v_mov_b32_e32 v3, 0
	s_waitcnt lgkmcnt(0)
	v_lshl_add_u64 v[2:3], v[2:3], 2, s[0:1]
	global_store_dword v[2:3], v1, off
	s_endpgm
.Lfunc_end4:
	.size	_Z5benchILi2ELi0ELi1ELi0ELi0EEvPKiS1_Piii, .Lfunc_end4-_Z5benchILi2ELi0ELi1ELi0ELi0EEvPKiS1_Piii
	.cfi_endproc
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel _Z5benchILi2ELi0ELi1ELi0ELi0EEvPKiS1_Piii
		.amdhsa_group_segment_fixed_size 32768
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size 288
		.amdhsa_user_sgpr_count 2
		.amdhsa_user_sgpr_dispatch_ptr 0
		.amdhsa_user_sgpr_queue_ptr 0
		.amdhsa_user_sgpr_kernarg_segment_ptr 1
		.amdhsa_user_sgpr_dispatch_id 0
		.amdhsa_user_sgpr_kernarg_preload_length 0
		.amdhsa_user_sgpr_kernarg_preload_offset 0
		.amdhsa_user_sgpr_private_segment_size 0
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_enable_private_segment 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 81
		.amdhsa_next_free_sgpr 96
		.amdhsa_accum_offset 12
		.amdhsa_reserve_vcc 1
		.amdhsa_float_round_mode_32 0
		.amdhsa_float_round_mode_16_64 0
		.amdhsa_float_denorm_mode_32 3
		.amdhsa_float_denorm_mode_16_64 3
		.amdhsa_dx10_clamp 1
		.amdhsa_ieee_mode 1
		.amdhsa_fp16_overflow 0
		.amdhsa_tg_split 0
		.amdhsa_exception_fp_ieee_invalid_op 0
		.amdhsa_exception_fp_denorm_src 0
		.amdhsa_exception_fp_ieee_div_zero 0
		.amdhsa_exception_fp_ieee_overflow 0
		.amdhsa_exception_fp_ieee_underflow 0
		.amdhsa_exception_fp_ieee_inexact 0
		.amdhsa_exception_int_div_zero 0
	.end_amdhsa_kernel
	.section	.text._Z5benchILi2ELi0ELi1ELi0ELi0EEvPKiS1_Piii,"axG",@progbits,_Z5benchILi2ELi0ELi1ELi0ELi0EEvPKiS1_Piii,comdat
                                        ; -- End function
	.set .L_Z5benchILi2ELi0ELi1ELi0ELi0EEvPKiS1_Piii.num_vgpr, 9
	.set .L_Z5benchILi2ELi0ELi1ELi0ELi0EEvPKiS1_Piii.num_agpr, 0
	.set .L_Z5benchILi2ELi0ELi1ELi0ELi0EEvPKiS1_Piii.numbered_sgpr, 10
	.set .L_Z5benchILi2ELi0ELi1ELi0ELi0EEvPKiS1_Piii.num_named_barrier, 0
	.set .L_Z5benchILi2ELi0ELi1ELi0ELi0EEvPKiS1_Piii.private_seg_size, 0
	.set .L_Z5benchILi2ELi0ELi1ELi0ELi0EEvPKiS1_Piii.uses_vcc, 1
	.set .L_Z5benchILi2ELi0ELi1ELi0ELi0EEvPKiS1_Piii.uses_flat_scratch, 0
	.set .L_Z5benchILi2ELi0ELi1ELi0ELi0EEvPKiS1_Piii.has_dyn_sized_stack, 0
	.set .L_Z5benchILi2ELi0ELi1ELi0ELi0EEvPKiS1_Piii.has_recursion, 0
	.set .L_Z5benchILi2ELi0ELi1ELi0ELi0EEvPKiS1_Piii.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 536
; TotalNumSgprs: 16
; NumVgprs: 9
; NumAgprs: 0
; TotalNumVgprs: 9
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 32768 bytes/workgroup (compile time only)
; SGPRBlocks: 12
; VGPRBlocks: 10
; NumSGPRsForWavesPerEU: 102
; NumVGPRsForWavesPerEU: 81
; AccumOffset: 12
; Occupancy: 5
; WaveLimiterHint : 0
; COMPUTE_PGM_RSRC2:SCRATCH_EN: 0
; COMPUTE_PGM_RSRC2:USER_SGPR: 2
; COMPUTE_PGM_RSRC2:TRAP_HANDLER: 0
; COMPUTE_PGM_RSRC2:TGID_X_EN: 1
; COMPUTE_PGM_RSRC2:TGID_Y_EN: 0
; COMPUTE_PGM_RSRC2:TGID_Z_EN: 0
; COMPUTE_PGM_RSRC2:TIDIG_COMP_CNT: 0
; COMPUTE_PGM_RSRC3_GFX90A:ACCUM_OFFSET: 2
; COMPUTE_PGM_RSRC3_GFX90A:TG_SPLIT: 0
	.section	.text._Z5benchILi2ELi0ELi8ELi0ELi0EEvPKiS1_Piii,"axG",@progbits,_Z5benchILi2ELi0ELi8ELi0ELi0EEvPKiS1_Piii,comdat
	.protected	_Z5benchILi2ELi0ELi8ELi0ELi0EEvPKiS1_Piii ; -- Begin function _Z5benchILi2ELi0ELi8ELi0ELi0EEvPKiS1_Piii
	.globl	_Z5benchILi2ELi0ELi8ELi0ELi0EEvPKiS1_Piii
	.p2align	8
	.type	_Z5benchILi2ELi0ELi8ELi0ELi0EEvPKiS1_Piii,@function
_Z5benchILi2ELi0ELi8ELi0ELi0EEvPKiS1_Piii: ; @_Z5benchILi2ELi0ELi8ELi0ELi0EEvPKiS1_Piii
	.cfi_startproc
; %bb.0:
	.cfi_escape 0x0f, 0x04, 0x30, 0x36, 0xe9, 0x02 ; CFA is 0 in private_wave aspace
	.cfi_undefined 16
	s_load_dword s3, s[0:1], 0x2c
	s_waitcnt lgkmcnt(0)
	s_and_b32 s3, s3, 0xffff
	s_cmp_lg_u32 s3, 1
	s_cbranch_scc1 .LBB5_7
; %bb.1:
	v_sub_u32_e32 v1, 0x1ffe, v0
	v_lshrrev_b32_e32 v1, 1, v1
	v_add_u32_e32 v2, 1, v1
	v_lshlrev_b32_e32 v4, 2, v0
	v_and_b32_e32 v3, 0x1ff8, v2
	v_add_u32_e32 v6, 64, v4
	s_mov_b32 s6, 0
	s_mov_b64 s[4:5], 0
	v_mov_b32_e32 v5, 0
	s_mov_b32 s7, 0
.LBB5_2:                                ; =>This Inner Loop Header: Depth=1
	s_add_i32 s7, s7, 8
	v_lshl_add_u32 v7, s6, 2, v4
	s_add_i32 s6, s6, 16
	v_add_u32_e32 v8, 64, v6
	v_cmp_eq_u32_e32 vcc, s7, v3
	v_mov_b32_e32 v1, v6
	s_or_b64 s[4:5], vcc, s[4:5]
	v_mov_b32_e32 v6, v8
	ds_write2_b32 v7, v5, v5 offset1:1
	ds_write2_b32 v7, v5, v5 offset0:2 offset1:3
	ds_write2_b32 v7, v5, v5 offset0:4 offset1:5
	ds_write2_b32 v7, v5, v5 offset0:6 offset1:7
	ds_write2_b32 v7, v5, v5 offset0:8 offset1:9
	ds_write2_b32 v7, v5, v5 offset0:10 offset1:11
	ds_write2_b32 v7, v5, v5 offset0:12 offset1:13
	ds_write2_b32 v7, v5, v5 offset0:14 offset1:15
	s_andn2_b64 exec, exec, s[4:5]
	s_cbranch_execnz .LBB5_2
; %bb.3:
	s_or_b64 exec, exec, s[4:5]
	v_and_b32_e32 v2, 7, v2
	v_cmp_ne_u32_e32 vcc, 0, v2
	s_and_saveexec_b64 s[4:5], vcc
	s_cbranch_execz .LBB5_6
; %bb.4:
	v_sub_u32_e32 v2, 0, v2
	s_mov_b64 s[6:7], 0
	v_mov_b32_e32 v3, 0
.LBB5_5:                                ; =>This Inner Loop Header: Depth=1
	v_add_co_u32_e32 v2, vcc, 1, v2
	ds_write2_b32 v1, v3, v3 offset1:1
	s_or_b64 s[6:7], vcc, s[6:7]
	v_add_u32_e32 v1, 8, v1
	s_andn2_b64 exec, exec, s[6:7]
	s_cbranch_execnz .LBB5_5
.LBB5_6:
	s_or_b64 exec, exec, s[4:5]
	v_sub_u32_e32 v2, 0x2000, v0
	v_and_b32_e32 v3, 0x3ffe, v2
	v_add_u32_e32 v1, v0, v3
	v_cmp_ne_u32_e64 s[6:7], v2, v3
	s_and_saveexec_b64 s[4:5], s[6:7]
	s_cbranch_execnz .LBB5_8
	s_branch .LBB5_10
.LBB5_7:
	s_mov_b64 s[6:7], -1
	v_mov_b32_e32 v1, v0
	s_and_saveexec_b64 s[4:5], s[6:7]
	s_cbranch_execz .LBB5_10
.LBB5_8:
	v_lshlrev_b32_e32 v2, 2, v1
	s_lshl_b32 s8, s3, 2
	s_mov_b64 s[6:7], 0
	v_mov_b32_e32 v3, 0
	s_movk_i32 s9, 0x1fff
.LBB5_9:                                ; =>This Inner Loop Header: Depth=1
	v_add_u32_e32 v1, s3, v1
	v_cmp_lt_u32_e32 vcc, s9, v1
	ds_write_b32 v2, v3
	s_or_b64 s[6:7], vcc, s[6:7]
	v_add_u32_e32 v2, s8, v2
	s_andn2_b64 exec, exec, s[6:7]
	s_cbranch_execnz .LBB5_9
.LBB5_10:
	s_or_b64 exec, exec, s[4:5]
	s_load_dwordx2 s[4:5], s[0:1], 0x18
	s_waitcnt lgkmcnt(0)
	s_barrier
	s_cmp_lt_i32 s4, 1
	s_cbranch_scc1 .LBB5_13
; %bb.11:
	s_load_dwordx2 s[6:7], s[0:1], 0x0
	v_and_b32_e32 v1, 63, v0
	v_lshlrev_b32_e32 v1, 2, v1
	s_waitcnt lgkmcnt(0)
	global_load_dword v2, v1, s[6:7]
	v_mov_b32_e32 v1, 0
	.p2align	5, , 4
.LBB5_12:                               ; =>This Inner Loop Header: Depth=1
	s_waitcnt vmcnt(0)
	;;#ASMSTART
	ds_read_b64 v[4:5], v2
	;;#ASMEND
	;;#ASMSTART
	ds_read_b64 v[6:7], v2
	;;#ASMEND
	;;#ASMSTART
	ds_read_b64 v[8:9], v2
	;;#ASMEND
	;;#ASMSTART
	ds_read_b64 v[10:11], v2
	;;#ASMEND
	;;#ASMSTART
	ds_read_b64 v[12:13], v2
	;;#ASMEND
	;;#ASMSTART
	ds_read_b64 v[14:15], v2
	;;#ASMEND
	;;#ASMSTART
	ds_read_b64 v[16:17], v2
	;;#ASMEND
	;;#ASMSTART
	ds_read_b64 v[18:19], v2
	;;#ASMEND
	s_add_i32 s4, s4, -1
	;;#ASMSTART
	s_waitcnt lgkmcnt(0)
	;;#ASMEND
	s_cmp_lg_u32 s4, 0
	v_xor_b32_e32 v3, v5, v4
	v_xor_b32_e32 v3, v7, v3
	v_xor_b32_e32 v3, v3, v6
	v_xor_b32_e32 v3, v9, v3
	v_xor_b32_e32 v3, v3, v8
	v_xor_b32_e32 v3, v11, v3
	v_xor_b32_e32 v3, v3, v10
	v_xor_b32_e32 v3, v13, v3
	v_xor_b32_e32 v3, v3, v12
	v_xor_b32_e32 v3, v15, v3
	v_xor_b32_e32 v3, v3, v14
	v_xor_b32_e32 v3, v17, v3
	v_xor_b32_e32 v3, v3, v16
	v_xor_b32_e32 v3, v19, v3
	v_xor_b32_e32 v4, v3, v18
	v_bitop3_b32 v3, v3, s5, v18 bitop3:0x48
	v_xor_b32_e32 v1, v4, v1
	v_add_u32_e32 v2, v3, v2
	s_cbranch_scc1 .LBB5_12
	s_branch .LBB5_14
.LBB5_13:
	v_mov_b32_e32 v1, 0
.LBB5_14:
	s_load_dwordx2 s[0:1], s[0:1], 0x10
	s_mul_i32 s2, s2, s3
	v_add_u32_e32 v2, s2, v0
	v_mov_b32_e32 v3, 0
	s_waitcnt lgkmcnt(0)
	v_lshl_add_u64 v[2:3], v[2:3], 2, s[0:1]
	global_store_dword v[2:3], v1, off
	s_endpgm
.Lfunc_end5:
	.size	_Z5benchILi2ELi0ELi8ELi0ELi0EEvPKiS1_Piii, .Lfunc_end5-_Z5benchILi2ELi0ELi8ELi0ELi0EEvPKiS1_Piii
	.cfi_endproc
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel _Z5benchILi2ELi0ELi8ELi0ELi0EEvPKiS1_Piii
		.amdhsa_group_segment_fixed_size 32768
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size 288
		.amdhsa_user_sgpr_count 2
		.amdhsa_user_sgpr_dispatch_ptr 0
		.amdhsa_user_sgpr_queue_ptr 0
		.amdhsa_user_sgpr_kernarg_segment_ptr 1
		.amdhsa_user_sgpr_dispatch_id 0
		.amdhsa_user_sgpr_kernarg_preload_length 0
		.amdhsa_user_sgpr_kernarg_preload_offset 0
		.amdhsa_user_sgpr_private_segment_size 0
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_enable_private_segment 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 81
		.amdhsa_next_free_sgpr 96
		.amdhsa_accum_offset 20
		.amdhsa_reserve_vcc 1
		.amdhsa_float_round_mode_32 0
		.amdhsa_float_round_mode_16_64 0
		.amdhsa_float_denorm_mode_32 3
		.amdhsa_float_denorm_mode_16_64 3
		.amdhsa_dx10_clamp 1
		.amdhsa_ieee_mode 1
		.amdhsa_fp16_overflow 0
		.amdhsa_tg_split 0
		.amdhsa_exception_fp_ieee_invalid_op 0
		.amdhsa_exception_fp_denorm_src 0
		.amdhsa_exception_fp_ieee_div_zero 0
		.amdhsa_exception_fp_ieee_overflow 0
		.amdhsa_exception_fp_ieee_underflow 0
		.amdhsa_exception_fp_ieee_inexact 0
		.amdhsa_exception_int_div_zero 0
	.end_amdhsa_kernel
	.section	.text._Z5benchILi2ELi0ELi8ELi0ELi0EEvPKiS1_Piii,"axG",@progbits,_Z5benchILi2ELi0ELi8ELi0ELi0EEvPKiS1_Piii,comdat
                                        ; -- End function
	.set .L_Z5benchILi2ELi0ELi8ELi0ELi0EEvPKiS1_Piii.num_vgpr, 20
	.set .L_Z5benchILi2ELi0ELi8ELi0ELi0EEvPKiS1_Piii.num_agpr, 0
	.set .L_Z5benchILi2ELi0ELi8ELi0ELi0EEvPKiS1_Piii.numbered_sgpr, 10
	.set .L_Z5benchILi2ELi0ELi8ELi0ELi0EEvPKiS1_Piii.num_named_barrier, 0
	.set .L_Z5benchILi2ELi0ELi8ELi0ELi0EEvPKiS1_Piii.private_seg_size, 0
	.set .L_Z5benchILi2ELi0ELi8ELi0ELi0EEvPKiS1_Piii.uses_vcc, 1
	.set .L_Z5benchILi2ELi0ELi8ELi0ELi0EEvPKiS1_Piii.uses_flat_scratch, 0
	.set .L_Z5benchILi2ELi0ELi8ELi0ELi0EEvPKiS1_Piii.has_dyn_sized_stack, 0
	.set .L_Z5benchILi2ELi0ELi8ELi0ELi0EEvPKiS1_Piii.has_recursion, 0
	.set .L_Z5benchILi2ELi0ELi8ELi0ELi0EEvPKiS1_Piii.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 704
; TotalNumSgprs: 16
; NumVgprs: 20
; NumAgprs: 0
; TotalNumVgprs: 20
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 32768 bytes/workgroup (compile time only)
; SGPRBlocks: 12
; VGPRBlocks: 10
; NumSGPRsForWavesPerEU: 102
; NumVGPRsForWavesPerEU: 81
; AccumOffset: 20
; Occupancy: 5
; WaveLimiterHint : 0
; COMPUTE_PGM_RSRC2:SCRATCH_EN: 0
; COMPUTE_PGM_RSRC2:USER_SGPR: 2
; COMPUTE_PGM_RSRC2:TRAP_HANDLER: 0
; COMPUTE_PGM_RSRC2:TGID_X_EN: 1
; COMPUTE_PGM_RSRC2:TGID_Y_EN: 0
; COMPUTE_PGM_RSRC2:TGID_Z_EN: 0
; COMPUTE_PGM_RSRC2:TIDIG_COMP_CNT: 0
; COMPUTE_PGM_RSRC3_GFX90A:ACCUM_OFFSET: 4
; COMPUTE_PGM_RSRC3_GFX90A:TG_SPLIT: 0
	.section	.text._Z5benchILi3ELi0ELi1ELi0ELi0EEvPKiS1_Piii,"axG",@progbits,_Z5benchILi3ELi0ELi1ELi0ELi0EEvPKiS1_Piii,comdat
	.protected	_Z5benchILi3ELi0ELi1ELi0ELi0EEvPKiS1_Piii ; -- Begin function _Z5benchILi3ELi0ELi1ELi0ELi0EEvPKiS1_Piii
	.globl	_Z5benchILi3ELi0ELi1ELi0ELi0EEvPKiS1_Piii
	.p2align	8
	.type	_Z5benchILi3ELi0ELi1ELi0ELi0EEvPKiS1_Piii,@function
_Z5benchILi3ELi0ELi1ELi0ELi0EEvPKiS1_Piii: ; @_Z5benchILi3ELi0ELi1ELi0ELi0EEvPKiS1_Piii
	.cfi_startproc
; %bb.0:
	.cfi_escape 0x0f, 0x04, 0x30, 0x36, 0xe9, 0x02 ; CFA is 0 in private_wave aspace
	.cfi_undefined 16
	s_load_dword s3, s[0:1], 0x2c
	s_waitcnt lgkmcnt(0)
	s_and_b32 s3, s3, 0xffff
	s_cmp_lg_u32 s3, 1
	s_cbranch_scc1 .LBB6_7
; %bb.1:
	v_sub_u32_e32 v1, 0x1ffe, v0
	v_lshrrev_b32_e32 v1, 1, v1
	v_add_u32_e32 v2, 1, v1
	v_lshlrev_b32_e32 v4, 2, v0
	v_and_b32_e32 v3, 0x1ff8, v2
	v_add_u32_e32 v6, 64, v4
	s_mov_b32 s6, 0
	s_mov_b64 s[4:5], 0
	v_mov_b32_e32 v5, 0
	s_mov_b32 s7, 0
.LBB6_2:                                ; =>This Inner Loop Header: Depth=1
	s_add_i32 s7, s7, 8
	v_lshl_add_u32 v7, s6, 2, v4
	s_add_i32 s6, s6, 16
	v_add_u32_e32 v8, 64, v6
	v_cmp_eq_u32_e32 vcc, s7, v3
	v_mov_b32_e32 v1, v6
	s_or_b64 s[4:5], vcc, s[4:5]
	v_mov_b32_e32 v6, v8
	ds_write2_b32 v7, v5, v5 offset1:1
	ds_write2_b32 v7, v5, v5 offset0:2 offset1:3
	ds_write2_b32 v7, v5, v5 offset0:4 offset1:5
	ds_write2_b32 v7, v5, v5 offset0:6 offset1:7
	ds_write2_b32 v7, v5, v5 offset0:8 offset1:9
	ds_write2_b32 v7, v5, v5 offset0:10 offset1:11
	ds_write2_b32 v7, v5, v5 offset0:12 offset1:13
	ds_write2_b32 v7, v5, v5 offset0:14 offset1:15
	s_andn2_b64 exec, exec, s[4:5]
	s_cbranch_execnz .LBB6_2
; %bb.3:
	s_or_b64 exec, exec, s[4:5]
	v_and_b32_e32 v2, 7, v2
	v_cmp_ne_u32_e32 vcc, 0, v2
	s_and_saveexec_b64 s[4:5], vcc
	s_cbranch_execz .LBB6_6
; %bb.4:
	v_sub_u32_e32 v2, 0, v2
	s_mov_b64 s[6:7], 0
	v_mov_b32_e32 v3, 0
.LBB6_5:                                ; =>This Inner Loop Header: Depth=1
	v_add_co_u32_e32 v2, vcc, 1, v2
	ds_write2_b32 v1, v3, v3 offset1:1
	s_or_b64 s[6:7], vcc, s[6:7]
	v_add_u32_e32 v1, 8, v1
	s_andn2_b64 exec, exec, s[6:7]
	s_cbranch_execnz .LBB6_5
.LBB6_6:
	s_or_b64 exec, exec, s[4:5]
	v_sub_u32_e32 v2, 0x2000, v0
	v_and_b32_e32 v3, 0x3ffe, v2
	v_add_u32_e32 v1, v0, v3
	v_cmp_ne_u32_e64 s[6:7], v2, v3
	s_and_saveexec_b64 s[4:5], s[6:7]
	s_cbranch_execnz .LBB6_8
	s_branch .LBB6_10
.LBB6_7:
	s_mov_b64 s[6:7], -1
	v_mov_b32_e32 v1, v0
	s_and_saveexec_b64 s[4:5], s[6:7]
	s_cbranch_execz .LBB6_10
.LBB6_8:
	v_lshlrev_b32_e32 v2, 2, v1
	s_lshl_b32 s8, s3, 2
	s_mov_b64 s[6:7], 0
	v_mov_b32_e32 v3, 0
	s_movk_i32 s9, 0x1fff
.LBB6_9:                                ; =>This Inner Loop Header: Depth=1
	v_add_u32_e32 v1, s3, v1
	v_cmp_lt_u32_e32 vcc, s9, v1
	ds_write_b32 v2, v3
	s_or_b64 s[6:7], vcc, s[6:7]
	v_add_u32_e32 v2, s8, v2
	s_andn2_b64 exec, exec, s[6:7]
	s_cbranch_execnz .LBB6_9
.LBB6_10:
	s_or_b64 exec, exec, s[4:5]
	s_load_dwordx2 s[4:5], s[0:1], 0x18
	s_waitcnt lgkmcnt(0)
	s_barrier
	s_cmp_lt_i32 s4, 1
	s_cbranch_scc1 .LBB6_13
; %bb.11:
	s_load_dwordx2 s[6:7], s[0:1], 0x0
	v_and_b32_e32 v1, 63, v0
	v_lshlrev_b32_e32 v1, 2, v1
	s_waitcnt lgkmcnt(0)
	global_load_dword v2, v1, s[6:7]
	v_mov_b32_e32 v1, 0
	.p2align	5, , 4
.LBB6_12:                               ; =>This Inner Loop Header: Depth=1
	s_waitcnt vmcnt(0)
	;;#ASMSTART
	ds_read_b128 v[4:7], v2
	;;#ASMEND
	s_add_i32 s4, s4, -1
	;;#ASMSTART
	s_waitcnt lgkmcnt(0)
	;;#ASMEND
	s_cmp_lg_u32 s4, 0
	v_xor_b32_e32 v3, v4, v7
	v_bitop3_b32 v4, v4, s5, v7 bitop3:0x48
	v_xor_b32_e32 v1, v3, v1
	v_add_u32_e32 v2, v4, v2
	s_cbranch_scc1 .LBB6_12
	s_branch .LBB6_14
.LBB6_13:
	v_mov_b32_e32 v1, 0
.LBB6_14:
	s_load_dwordx2 s[0:1], s[0:1], 0x10
	s_mul_i32 s2, s2, s3
	v_add_u32_e32 v2, s2, v0
	v_mov_b32_e32 v3, 0
	s_waitcnt lgkmcnt(0)
	v_lshl_add_u64 v[2:3], v[2:3], 2, s[0:1]
	global_store_dword v[2:3], v1, off
	s_endpgm
.Lfunc_end6:
	.size	_Z5benchILi3ELi0ELi1ELi0ELi0EEvPKiS1_Piii, .Lfunc_end6-_Z5benchILi3ELi0ELi1ELi0ELi0EEvPKiS1_Piii
	.cfi_endproc
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel _Z5benchILi3ELi0ELi1ELi0ELi0EEvPKiS1_Piii
		.amdhsa_group_segment_fixed_size 32768
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size 288
		.amdhsa_user_sgpr_count 2
		.amdhsa_user_sgpr_dispatch_ptr 0
		.amdhsa_user_sgpr_queue_ptr 0
		.amdhsa_user_sgpr_kernarg_segment_ptr 1
		.amdhsa_user_sgpr_dispatch_id 0
		.amdhsa_user_sgpr_kernarg_preload_length 0
		.amdhsa_user_sgpr_kernarg_preload_offset 0
		.amdhsa_user_sgpr_private_segment_size 0
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_enable_private_segment 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 81
		.amdhsa_next_free_sgpr 96
		.amdhsa_accum_offset 12
		.amdhsa_reserve_vcc 1
		.amdhsa_float_round_mode_32 0
		.amdhsa_float_round_mode_16_64 0
		.amdhsa_float_denorm_mode_32 3
		.amdhsa_float_denorm_mode_16_64 3
		.amdhsa_dx10_clamp 1
		.amdhsa_ieee_mode 1
		.amdhsa_fp16_overflow 0
		.amdhsa_tg_split 0
		.amdhsa_exception_fp_ieee_invalid_op 0
		.amdhsa_exception_fp_denorm_src 0
		.amdhsa_exception_fp_ieee_div_zero 0
		.amdhsa_exception_fp_ieee_overflow 0
		.amdhsa_exception_fp_ieee_underflow 0
		.amdhsa_exception_fp_ieee_inexact 0
		.amdhsa_exception_int_div_zero 0
	.end_amdhsa_kernel
	.section	.text._Z5benchILi3ELi0ELi1ELi0ELi0EEvPKiS1_Piii,"axG",@progbits,_Z5benchILi3ELi0ELi1ELi0ELi0EEvPKiS1_Piii,comdat
                                        ; -- End function
	.set .L_Z5benchILi3ELi0ELi1ELi0ELi0EEvPKiS1_Piii.num_vgpr, 9
	.set .L_Z5benchILi3ELi0ELi1ELi0ELi0EEvPKiS1_Piii.num_agpr, 0
	.set .L_Z5benchILi3ELi0ELi1ELi0ELi0EEvPKiS1_Piii.numbered_sgpr, 10
	.set .L_Z5benchILi3ELi0ELi1ELi0ELi0EEvPKiS1_Piii.num_named_barrier, 0
	.set .L_Z5benchILi3ELi0ELi1ELi0ELi0EEvPKiS1_Piii.private_seg_size, 0
	.set .L_Z5benchILi3ELi0ELi1ELi0ELi0EEvPKiS1_Piii.uses_vcc, 1
	.set .L_Z5benchILi3ELi0ELi1ELi0ELi0EEvPKiS1_Piii.uses_flat_scratch, 0
	.set .L_Z5benchILi3ELi0ELi1ELi0ELi0EEvPKiS1_Piii.has_dyn_sized_stack, 0
	.set .L_Z5benchILi3ELi0ELi1ELi0ELi0EEvPKiS1_Piii.has_recursion, 0
	.set .L_Z5benchILi3ELi0ELi1ELi0ELi0EEvPKiS1_Piii.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 536
; TotalNumSgprs: 16
; NumVgprs: 9
; NumAgprs: 0
; TotalNumVgprs: 9
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 32768 bytes/workgroup (compile time only)
; SGPRBlocks: 12
; VGPRBlocks: 10
; NumSGPRsForWavesPerEU: 102
; NumVGPRsForWavesPerEU: 81
; AccumOffset: 12
; Occupancy: 5
; WaveLimiterHint : 0
; COMPUTE_PGM_RSRC2:SCRATCH_EN: 0
; COMPUTE_PGM_RSRC2:USER_SGPR: 2
; COMPUTE_PGM_RSRC2:TRAP_HANDLER: 0
; COMPUTE_PGM_RSRC2:TGID_X_EN: 1
; COMPUTE_PGM_RSRC2:TGID_Y_EN: 0
; COMPUTE_PGM_RSRC2:TGID_Z_EN: 0
; COMPUTE_PGM_RSRC2:TIDIG_COMP_CNT: 0
; COMPUTE_PGM_RSRC3_GFX90A:ACCUM_OFFSET: 2
; COMPUTE_PGM_RSRC3_GFX90A:TG_SPLIT: 0
	.section	.text._Z5benchILi3ELi0ELi8ELi0ELi0EEvPKiS1_Piii,"axG",@progbits,_Z5benchILi3ELi0ELi8ELi0ELi0EEvPKiS1_Piii,comdat
	.protected	_Z5benchILi3ELi0ELi8ELi0ELi0EEvPKiS1_Piii ; -- Begin function _Z5benchILi3ELi0ELi8ELi0ELi0EEvPKiS1_Piii
	.globl	_Z5benchILi3ELi0ELi8ELi0ELi0EEvPKiS1_Piii
	.p2align	8
	.type	_Z5benchILi3ELi0ELi8ELi0ELi0EEvPKiS1_Piii,@function
_Z5benchILi3ELi0ELi8ELi0ELi0EEvPKiS1_Piii: ; @_Z5benchILi3ELi0ELi8ELi0ELi0EEvPKiS1_Piii
	.cfi_startproc
; %bb.0:
	.cfi_escape 0x0f, 0x04, 0x30, 0x36, 0xe9, 0x02 ; CFA is 0 in private_wave aspace
	.cfi_undefined 16
	s_load_dword s3, s[0:1], 0x2c
	s_waitcnt lgkmcnt(0)
	s_and_b32 s3, s3, 0xffff
	s_cmp_lg_u32 s3, 1
	s_cbranch_scc1 .LBB7_7
; %bb.1:
	v_sub_u32_e32 v1, 0x1ffe, v0
	v_lshrrev_b32_e32 v1, 1, v1
	v_add_u32_e32 v2, 1, v1
	v_lshlrev_b32_e32 v4, 2, v0
	v_and_b32_e32 v3, 0x1ff8, v2
	v_add_u32_e32 v6, 64, v4
	s_mov_b32 s6, 0
	s_mov_b64 s[4:5], 0
	v_mov_b32_e32 v5, 0
	s_mov_b32 s7, 0
.LBB7_2:                                ; =>This Inner Loop Header: Depth=1
	s_add_i32 s7, s7, 8
	v_lshl_add_u32 v7, s6, 2, v4
	s_add_i32 s6, s6, 16
	v_add_u32_e32 v8, 64, v6
	v_cmp_eq_u32_e32 vcc, s7, v3
	v_mov_b32_e32 v1, v6
	s_or_b64 s[4:5], vcc, s[4:5]
	v_mov_b32_e32 v6, v8
	ds_write2_b32 v7, v5, v5 offset1:1
	ds_write2_b32 v7, v5, v5 offset0:2 offset1:3
	ds_write2_b32 v7, v5, v5 offset0:4 offset1:5
	ds_write2_b32 v7, v5, v5 offset0:6 offset1:7
	ds_write2_b32 v7, v5, v5 offset0:8 offset1:9
	ds_write2_b32 v7, v5, v5 offset0:10 offset1:11
	ds_write2_b32 v7, v5, v5 offset0:12 offset1:13
	ds_write2_b32 v7, v5, v5 offset0:14 offset1:15
	s_andn2_b64 exec, exec, s[4:5]
	s_cbranch_execnz .LBB7_2
; %bb.3:
	s_or_b64 exec, exec, s[4:5]
	v_and_b32_e32 v2, 7, v2
	v_cmp_ne_u32_e32 vcc, 0, v2
	s_and_saveexec_b64 s[4:5], vcc
	s_cbranch_execz .LBB7_6
; %bb.4:
	v_sub_u32_e32 v2, 0, v2
	s_mov_b64 s[6:7], 0
	v_mov_b32_e32 v3, 0
.LBB7_5:                                ; =>This Inner Loop Header: Depth=1
	v_add_co_u32_e32 v2, vcc, 1, v2
	ds_write2_b32 v1, v3, v3 offset1:1
	s_or_b64 s[6:7], vcc, s[6:7]
	v_add_u32_e32 v1, 8, v1
	s_andn2_b64 exec, exec, s[6:7]
	s_cbranch_execnz .LBB7_5
.LBB7_6:
	s_or_b64 exec, exec, s[4:5]
	v_sub_u32_e32 v2, 0x2000, v0
	v_and_b32_e32 v3, 0x3ffe, v2
	v_add_u32_e32 v1, v0, v3
	v_cmp_ne_u32_e64 s[6:7], v2, v3
	s_and_saveexec_b64 s[4:5], s[6:7]
	s_cbranch_execnz .LBB7_8
	s_branch .LBB7_10
.LBB7_7:
	s_mov_b64 s[6:7], -1
	v_mov_b32_e32 v1, v0
	s_and_saveexec_b64 s[4:5], s[6:7]
	s_cbranch_execz .LBB7_10
.LBB7_8:
	v_lshlrev_b32_e32 v2, 2, v1
	s_lshl_b32 s8, s3, 2
	s_mov_b64 s[6:7], 0
	v_mov_b32_e32 v3, 0
	s_movk_i32 s9, 0x1fff
.LBB7_9:                                ; =>This Inner Loop Header: Depth=1
	v_add_u32_e32 v1, s3, v1
	v_cmp_lt_u32_e32 vcc, s9, v1
	ds_write_b32 v2, v3
	s_or_b64 s[6:7], vcc, s[6:7]
	v_add_u32_e32 v2, s8, v2
	s_andn2_b64 exec, exec, s[6:7]
	s_cbranch_execnz .LBB7_9
.LBB7_10:
	s_or_b64 exec, exec, s[4:5]
	s_load_dwordx2 s[4:5], s[0:1], 0x18
	s_waitcnt lgkmcnt(0)
	s_barrier
	s_cmp_lt_i32 s4, 1
	s_cbranch_scc1 .LBB7_13
; %bb.11:
	s_load_dwordx2 s[6:7], s[0:1], 0x0
	v_and_b32_e32 v1, 63, v0
	v_lshlrev_b32_e32 v1, 2, v1
	s_waitcnt lgkmcnt(0)
	global_load_dword v2, v1, s[6:7]
	v_mov_b32_e32 v1, 0
	.p2align	5, , 4
.LBB7_12:                               ; =>This Inner Loop Header: Depth=1
	s_waitcnt vmcnt(0)
	;;#ASMSTART
	ds_read_b128 v[4:7], v2
	;;#ASMEND
	;;#ASMSTART
	ds_read_b128 v[8:11], v2
	;;#ASMEND
	;;#ASMSTART
	ds_read_b128 v[12:15], v2
	;;#ASMEND
	;;#ASMSTART
	ds_read_b128 v[16:19], v2
	;;#ASMEND
	;;#ASMSTART
	ds_read_b128 v[20:23], v2
	;;#ASMEND
	;;#ASMSTART
	ds_read_b128 v[24:27], v2
	;;#ASMEND
	;;#ASMSTART
	ds_read_b128 v[28:31], v2
	;;#ASMEND
	;;#ASMSTART
	ds_read_b128 v[32:35], v2
	;;#ASMEND
	s_add_i32 s4, s4, -1
	;;#ASMSTART
	s_waitcnt lgkmcnt(0)
	;;#ASMEND
	s_cmp_lg_u32 s4, 0
	v_xor_b32_e32 v3, v7, v4
	v_xor_b32_e32 v3, v11, v3
	v_xor_b32_e32 v3, v3, v8
	v_xor_b32_e32 v3, v15, v3
	v_xor_b32_e32 v3, v3, v12
	v_xor_b32_e32 v3, v19, v3
	v_xor_b32_e32 v3, v3, v16
	v_xor_b32_e32 v3, v23, v3
	v_xor_b32_e32 v3, v3, v20
	v_xor_b32_e32 v3, v27, v3
	v_xor_b32_e32 v3, v3, v24
	v_xor_b32_e32 v3, v31, v3
	v_xor_b32_e32 v3, v3, v28
	v_xor_b32_e32 v3, v35, v3
	v_xor_b32_e32 v4, v3, v32
	v_bitop3_b32 v3, v3, s5, v32 bitop3:0x48
	v_xor_b32_e32 v1, v4, v1
	v_add_u32_e32 v2, v3, v2
	s_cbranch_scc1 .LBB7_12
	s_branch .LBB7_14
.LBB7_13:
	v_mov_b32_e32 v1, 0
.LBB7_14:
	s_load_dwordx2 s[0:1], s[0:1], 0x10
	s_mul_i32 s2, s2, s3
	v_add_u32_e32 v2, s2, v0
	v_mov_b32_e32 v3, 0
	s_waitcnt lgkmcnt(0)
	v_lshl_add_u64 v[2:3], v[2:3], 2, s[0:1]
	global_store_dword v[2:3], v1, off
	s_endpgm
.Lfunc_end7:
	.size	_Z5benchILi3ELi0ELi8ELi0ELi0EEvPKiS1_Piii, .Lfunc_end7-_Z5benchILi3ELi0ELi8ELi0ELi0EEvPKiS1_Piii
	.cfi_endproc
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel _Z5benchILi3ELi0ELi8ELi0ELi0EEvPKiS1_Piii
		.amdhsa_group_segment_fixed_size 32768
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size 288
		.amdhsa_user_sgpr_count 2
		.amdhsa_user_sgpr_dispatch_ptr 0
		.amdhsa_user_sgpr_queue_ptr 0
		.amdhsa_user_sgpr_kernarg_segment_ptr 1
		.amdhsa_user_sgpr_dispatch_id 0
		.amdhsa_user_sgpr_kernarg_preload_length 0
		.amdhsa_user_sgpr_kernarg_preload_offset 0
		.amdhsa_user_sgpr_private_segment_size 0
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_enable_private_segment 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 81
		.amdhsa_next_free_sgpr 96
		.amdhsa_accum_offset 36
		.amdhsa_reserve_vcc 1
		.amdhsa_float_round_mode_32 0
		.amdhsa_float_round_mode_16_64 0
		.amdhsa_float_denorm_mode_32 3
		.amdhsa_float_denorm_mode_16_64 3
		.amdhsa_dx10_clamp 1
		.amdhsa_ieee_mode 1
		.amdhsa_fp16_overflow 0
		.amdhsa_tg_split 0
		.amdhsa_exception_fp_ieee_invalid_op 0
		.amdhsa_exception_fp_denorm_src 0
		.amdhsa_exception_fp_ieee_div_zero 0
		.amdhsa_exception_fp_ieee_overflow 0
		.amdhsa_exception_fp_ieee_underflow 0
		.amdhsa_exception_fp_ieee_inexact 0
		.amdhsa_exception_int_div_zero 0
	.end_amdhsa_kernel
	.section	.text._Z5benchILi3ELi0ELi8ELi0ELi0EEvPKiS1_Piii,"axG",@progbits,_Z5benchILi3ELi0ELi8ELi0ELi0EEvPKiS1_Piii,comdat
                                        ; -- End function
	.set .L_Z5benchILi3ELi0ELi8ELi0ELi0EEvPKiS1_Piii.num_vgpr, 36
	.set .L_Z5benchILi3ELi0ELi8ELi0ELi0EEvPKiS1_Piii.num_agpr, 0
	.set .L_Z5benchILi3ELi0ELi8ELi0ELi0EEvPKiS1_Piii.numbered_sgpr, 10
	.set .L_Z5benchILi3ELi0ELi8ELi0ELi0EEvPKiS1_Piii.num_named_barrier, 0
	.set .L_Z5benchILi3ELi0ELi8ELi0ELi0EEvPKiS1_Piii.private_seg_size, 0
	.set .L_Z5benchILi3ELi0ELi8ELi0ELi0EEvPKiS1_Piii.uses_vcc, 1
	.set .L_Z5benchILi3ELi0ELi8ELi0ELi0EEvPKiS1_Piii.uses_flat_scratch, 0
	.set .L_Z5benchILi3ELi0ELi8ELi0ELi0EEvPKiS1_Piii.has_dyn_sized_stack, 0
	.set .L_Z5benchILi3ELi0ELi8ELi0ELi0EEvPKiS1_Piii.has_recursion, 0
	.set .L_Z5benchILi3ELi0ELi8ELi0ELi0EEvPKiS1_Piii.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 704
; TotalNumSgprs: 16
; NumVgprs: 36
; NumAgprs: 0
; TotalNumVgprs: 36
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 32768 bytes/workgroup (compile time only)
; SGPRBlocks: 12
; VGPRBlocks: 10
; NumSGPRsForWavesPerEU: 102
; NumVGPRsForWavesPerEU: 81
; AccumOffset: 36
; Occupancy: 5
; WaveLimiterHint : 0
; COMPUTE_PGM_RSRC2:SCRATCH_EN: 0
; COMPUTE_PGM_RSRC2:USER_SGPR: 2
; COMPUTE_PGM_RSRC2:TRAP_HANDLER: 0
; COMPUTE_PGM_RSRC2:TGID_X_EN: 1
; COMPUTE_PGM_RSRC2:TGID_Y_EN: 0
; COMPUTE_PGM_RSRC2:TGID_Z_EN: 0
; COMPUTE_PGM_RSRC2:TIDIG_COMP_CNT: 0
; COMPUTE_PGM_RSRC3_GFX90A:ACCUM_OFFSET: 8
; COMPUTE_PGM_RSRC3_GFX90A:TG_SPLIT: 0
	.section	.text._Z5benchILi4ELi1ELi1ELi0ELi0EEvPKiS1_Piii,"axG",@progbits,_Z5benchILi4ELi1ELi1ELi0ELi0EEvPKiS1_Piii,comdat
	.protected	_Z5benchILi4ELi1ELi1ELi0ELi0EEvPKiS1_Piii ; -- Begin function _Z5benchILi4ELi1ELi1ELi0ELi0EEvPKiS1_Piii
	.globl	_Z5benchILi4ELi1ELi1ELi0ELi0EEvPKiS1_Piii
	.p2align	8
	.type	_Z5benchILi4ELi1ELi1ELi0ELi0EEvPKiS1_Piii,@function
_Z5benchILi4ELi1ELi1ELi0ELi0EEvPKiS1_Piii: ; @_Z5benchILi4ELi1ELi1ELi0ELi0EEvPKiS1_Piii
	.cfi_startproc
; %bb.0:
	.cfi_escape 0x0f, 0x04, 0x30, 0x36, 0xe9, 0x02 ; CFA is 0 in private_wave aspace
	.cfi_undefined 16
	s_load_dword s3, s[0:1], 0x2c
	s_waitcnt lgkmcnt(0)
	s_and_b32 s3, s3, 0xffff
	s_cmp_lg_u32 s3, 1
	s_cbranch_scc1 .LBB8_7
; %bb.1:
	v_sub_u32_e32 v1, 0x1ffe, v0
	v_lshrrev_b32_e32 v1, 1, v1
	v_add_u32_e32 v2, 1, v1
	v_lshlrev_b32_e32 v4, 2, v0
	v_and_b32_e32 v3, 0x1ff8, v2
	v_add_u32_e32 v6, 64, v4
	s_mov_b32 s6, 0
	s_mov_b64 s[4:5], 0
	v_mov_b32_e32 v5, 0
	s_mov_b32 s7, 0
.LBB8_2:                                ; =>This Inner Loop Header: Depth=1
	s_add_i32 s7, s7, 8
	v_lshl_add_u32 v7, s6, 2, v4
	s_add_i32 s6, s6, 16
	v_add_u32_e32 v8, 64, v6
	v_cmp_eq_u32_e32 vcc, s7, v3
	v_mov_b32_e32 v1, v6
	s_or_b64 s[4:5], vcc, s[4:5]
	v_mov_b32_e32 v6, v8
	ds_write2_b32 v7, v5, v5 offset1:1
	ds_write2_b32 v7, v5, v5 offset0:2 offset1:3
	ds_write2_b32 v7, v5, v5 offset0:4 offset1:5
	ds_write2_b32 v7, v5, v5 offset0:6 offset1:7
	ds_write2_b32 v7, v5, v5 offset0:8 offset1:9
	ds_write2_b32 v7, v5, v5 offset0:10 offset1:11
	ds_write2_b32 v7, v5, v5 offset0:12 offset1:13
	ds_write2_b32 v7, v5, v5 offset0:14 offset1:15
	s_andn2_b64 exec, exec, s[4:5]
	s_cbranch_execnz .LBB8_2
; %bb.3:
	s_or_b64 exec, exec, s[4:5]
	v_and_b32_e32 v2, 7, v2
	v_cmp_ne_u32_e32 vcc, 0, v2
	s_and_saveexec_b64 s[4:5], vcc
	s_cbranch_execz .LBB8_6
; %bb.4:
	v_sub_u32_e32 v2, 0, v2
	s_mov_b64 s[6:7], 0
	v_mov_b32_e32 v3, 0
.LBB8_5:                                ; =>This Inner Loop Header: Depth=1
	v_add_co_u32_e32 v2, vcc, 1, v2
	ds_write2_b32 v1, v3, v3 offset1:1
	s_or_b64 s[6:7], vcc, s[6:7]
	v_add_u32_e32 v1, 8, v1
	s_andn2_b64 exec, exec, s[6:7]
	s_cbranch_execnz .LBB8_5
.LBB8_6:
	s_or_b64 exec, exec, s[4:5]
	v_sub_u32_e32 v2, 0x2000, v0
	v_and_b32_e32 v3, 0x3ffe, v2
	v_add_u32_e32 v1, v0, v3
	v_cmp_ne_u32_e64 s[6:7], v2, v3
	s_and_saveexec_b64 s[4:5], s[6:7]
	s_cbranch_execnz .LBB8_8
	s_branch .LBB8_10
.LBB8_7:
	s_mov_b64 s[6:7], -1
	v_mov_b32_e32 v1, v0
	s_and_saveexec_b64 s[4:5], s[6:7]
	s_cbranch_execz .LBB8_10
.LBB8_8:
	v_lshlrev_b32_e32 v2, 2, v1
	s_lshl_b32 s8, s3, 2
	s_mov_b64 s[6:7], 0
	v_mov_b32_e32 v3, 0
	s_movk_i32 s9, 0x1fff
.LBB8_9:                                ; =>This Inner Loop Header: Depth=1
	v_add_u32_e32 v1, s3, v1
	v_cmp_lt_u32_e32 vcc, s9, v1
	ds_write_b32 v2, v3
	s_or_b64 s[6:7], vcc, s[6:7]
	v_add_u32_e32 v2, s8, v2
	s_andn2_b64 exec, exec, s[6:7]
	s_cbranch_execnz .LBB8_9
.LBB8_10:
	s_or_b64 exec, exec, s[4:5]
	s_load_dwordx2 s[4:5], s[0:1], 0x18
	s_waitcnt lgkmcnt(0)
	s_barrier
	s_cmp_lt_i32 s4, 1
	s_cbranch_scc1 .LBB8_13
; %bb.11:
	s_load_dwordx2 s[6:7], s[0:1], 0x0
	v_and_b32_e32 v1, 63, v0
	v_lshlrev_b32_e32 v1, 2, v1
	s_waitcnt lgkmcnt(0)
	global_load_dword v2, v1, s[6:7]
	v_mov_b32_e32 v1, 0
	.p2align	5, , 4
.LBB8_12:                               ; =>This Inner Loop Header: Depth=1
	s_waitcnt vmcnt(0)
	;;#ASMSTART
	ds_read2_b32 v[4:5], v2 offset1:1
	;;#ASMEND
	s_add_i32 s4, s4, -1
	;;#ASMSTART
	s_waitcnt lgkmcnt(0)
	;;#ASMEND
	s_cmp_lg_u32 s4, 0
	v_xor_b32_e32 v3, v4, v5
	v_bitop3_b32 v4, v4, s5, v5 bitop3:0x48
	v_xor_b32_e32 v1, v3, v1
	v_add_u32_e32 v2, v4, v2
	s_cbranch_scc1 .LBB8_12
	s_branch .LBB8_14
.LBB8_13:
	v_mov_b32_e32 v1, 0
.LBB8_14:
	s_load_dwordx2 s[0:1], s[0:1], 0x10
	s_mul_i32 s2, s2, s3
	v_add_u32_e32 v2, s2, v0
	v_mov_b32_e32 v3, 0
	s_waitcnt lgkmcnt(0)
	v_lshl_add_u64 v[2:3], v[2:3], 2, s[0:1]
	global_store_dword v[2:3], v1, off
	s_endpgm
.Lfunc_end8:
	.size	_Z5benchILi4ELi1ELi1ELi0ELi0EEvPKiS1_Piii, .Lfunc_end8-_Z5benchILi4ELi1ELi1ELi0ELi0EEvPKiS1_Piii
	.cfi_endproc
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel _Z5benchILi4ELi1ELi1ELi0ELi0EEvPKiS1_Piii
		.amdhsa_group_segment_fixed_size 32768
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size 288
		.amdhsa_user_sgpr_count 2
		.amdhsa_user_sgpr_dispatch_ptr 0
		.amdhsa_user_sgpr_queue_ptr 0
		.amdhsa_user_sgpr_kernarg_segment_ptr 1
		.amdhsa_user_sgpr_dispatch_id 0
		.amdhsa_user_sgpr_kernarg_preload_length 0
		.amdhsa_user_sgpr_kernarg_preload_offset 0
		.amdhsa_user_sgpr_private_segment_size 0
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_enable_private_segment 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 81
		.amdhsa_next_free_sgpr 96
		.amdhsa_accum_offset 12
		.amdhsa_reserve_vcc 1
		.amdhsa_float_round_mode_32 0
		.amdhsa_float_round_mode_16_64 0
		.amdhsa_float_denorm_mode_32 3
		.amdhsa_float_denorm_mode_16_64 3
		.amdhsa_dx10_clamp 1
		.amdhsa_ieee_mode 1
		.amdhsa_fp16_overflow 0
		.amdhsa_tg_split 0
		.amdhsa_exception_fp_ieee_invalid_op 0
		.amdhsa_exception_fp_denorm_src 0
		.amdhsa_exception_fp_ieee_div_zero 0
		.amdhsa_exception_fp_ieee_overflow 0
		.amdhsa_exception_fp_ieee_underflow 0
		.amdhsa_exception_fp_ieee_inexact 0
		.amdhsa_exception_int_div_zero 0
	.end_amdhsa_kernel
	.section	.text._Z5benchILi4ELi1ELi1ELi0ELi0EEvPKiS1_Piii,"axG",@progbits,_Z5benchILi4ELi1ELi1ELi0ELi0EEvPKiS1_Piii,comdat
                                        ; -- End function
	.set .L_Z5benchILi4ELi1ELi1ELi0ELi0EEvPKiS1_Piii.num_vgpr, 9
	.set .L_Z5benchILi4ELi1ELi1ELi0ELi0EEvPKiS1_Piii.num_agpr, 0
	.set .L_Z5benchILi4ELi1ELi1ELi0ELi0EEvPKiS1_Piii.numbered_sgpr, 10
	.set .L_Z5benchILi4ELi1ELi1ELi0ELi0EEvPKiS1_Piii.num_named_barrier, 0
	.set .L_Z5benchILi4ELi1ELi1ELi0ELi0EEvPKiS1_Piii.private_seg_size, 0
	.set .L_Z5benchILi4ELi1ELi1ELi0ELi0EEvPKiS1_Piii.uses_vcc, 1
	.set .L_Z5benchILi4ELi1ELi1ELi0ELi0EEvPKiS1_Piii.uses_flat_scratch, 0
	.set .L_Z5benchILi4ELi1ELi1ELi0ELi0EEvPKiS1_Piii.has_dyn_sized_stack, 0
	.set .L_Z5benchILi4ELi1ELi1ELi0ELi0EEvPKiS1_Piii.has_recursion, 0
	.set .L_Z5benchILi4ELi1ELi1ELi0ELi0EEvPKiS1_Piii.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 536
; TotalNumSgprs: 16
; NumVgprs: 9
; NumAgprs: 0
; TotalNumVgprs: 9
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 32768 bytes/workgroup (compile time only)
; SGPRBlocks: 12
; VGPRBlocks: 10
; NumSGPRsForWavesPerEU: 102
; NumVGPRsForWavesPerEU: 81
; AccumOffset: 12
; Occupancy: 5
; WaveLimiterHint : 0
; COMPUTE_PGM_RSRC2:SCRATCH_EN: 0
; COMPUTE_PGM_RSRC2:USER_SGPR: 2
; COMPUTE_PGM_RSRC2:TRAP_HANDLER: 0
; COMPUTE_PGM_RSRC2:TGID_X_EN: 1
; COMPUTE_PGM_RSRC2:TGID_Y_EN: 0
; COMPUTE_PGM_RSRC2:TGID_Z_EN: 0
; COMPUTE_PGM_RSRC2:TIDIG_COMP_CNT: 0
; COMPUTE_PGM_RSRC3_GFX90A:ACCUM_OFFSET: 2
; COMPUTE_PGM_RSRC3_GFX90A:TG_SPLIT: 0
	.section	.text._Z5benchILi4ELi1ELi8ELi0ELi0EEvPKiS1_Piii,"axG",@progbits,_Z5benchILi4ELi1ELi8ELi0ELi0EEvPKiS1_Piii,comdat
	.protected	_Z5benchILi4ELi1ELi8ELi0ELi0EEvPKiS1_Piii ; -- Begin function _Z5benchILi4ELi1ELi8ELi0ELi0EEvPKiS1_Piii
	.globl	_Z5benchILi4ELi1ELi8ELi0ELi0EEvPKiS1_Piii
	.p2align	8
	.type	_Z5benchILi4ELi1ELi8ELi0ELi0EEvPKiS1_Piii,@function
_Z5benchILi4ELi1ELi8ELi0ELi0EEvPKiS1_Piii: ; @_Z5benchILi4ELi1ELi8ELi0ELi0EEvPKiS1_Piii
	.cfi_startproc
; %bb.0:
	.cfi_escape 0x0f, 0x04, 0x30, 0x36, 0xe9, 0x02 ; CFA is 0 in private_wave aspace
	.cfi_undefined 16
	s_load_dword s3, s[0:1], 0x2c
	s_waitcnt lgkmcnt(0)
	s_and_b32 s3, s3, 0xffff
	s_cmp_lg_u32 s3, 1
	s_cbranch_scc1 .LBB9_7
; %bb.1:
	v_sub_u32_e32 v1, 0x1ffe, v0
	v_lshrrev_b32_e32 v1, 1, v1
	v_add_u32_e32 v2, 1, v1
	v_lshlrev_b32_e32 v4, 2, v0
	v_and_b32_e32 v3, 0x1ff8, v2
	v_add_u32_e32 v6, 64, v4
	s_mov_b32 s6, 0
	s_mov_b64 s[4:5], 0
	v_mov_b32_e32 v5, 0
	s_mov_b32 s7, 0
.LBB9_2:                                ; =>This Inner Loop Header: Depth=1
	s_add_i32 s7, s7, 8
	v_lshl_add_u32 v7, s6, 2, v4
	s_add_i32 s6, s6, 16
	v_add_u32_e32 v8, 64, v6
	v_cmp_eq_u32_e32 vcc, s7, v3
	v_mov_b32_e32 v1, v6
	s_or_b64 s[4:5], vcc, s[4:5]
	v_mov_b32_e32 v6, v8
	ds_write2_b32 v7, v5, v5 offset1:1
	ds_write2_b32 v7, v5, v5 offset0:2 offset1:3
	ds_write2_b32 v7, v5, v5 offset0:4 offset1:5
	ds_write2_b32 v7, v5, v5 offset0:6 offset1:7
	ds_write2_b32 v7, v5, v5 offset0:8 offset1:9
	ds_write2_b32 v7, v5, v5 offset0:10 offset1:11
	ds_write2_b32 v7, v5, v5 offset0:12 offset1:13
	ds_write2_b32 v7, v5, v5 offset0:14 offset1:15
	s_andn2_b64 exec, exec, s[4:5]
	s_cbranch_execnz .LBB9_2
; %bb.3:
	s_or_b64 exec, exec, s[4:5]
	v_and_b32_e32 v2, 7, v2
	v_cmp_ne_u32_e32 vcc, 0, v2
	s_and_saveexec_b64 s[4:5], vcc
	s_cbranch_execz .LBB9_6
; %bb.4:
	v_sub_u32_e32 v2, 0, v2
	s_mov_b64 s[6:7], 0
	v_mov_b32_e32 v3, 0
.LBB9_5:                                ; =>This Inner Loop Header: Depth=1
	v_add_co_u32_e32 v2, vcc, 1, v2
	ds_write2_b32 v1, v3, v3 offset1:1
	s_or_b64 s[6:7], vcc, s[6:7]
	v_add_u32_e32 v1, 8, v1
	s_andn2_b64 exec, exec, s[6:7]
	s_cbranch_execnz .LBB9_5
.LBB9_6:
	s_or_b64 exec, exec, s[4:5]
	v_sub_u32_e32 v2, 0x2000, v0
	v_and_b32_e32 v3, 0x3ffe, v2
	v_add_u32_e32 v1, v0, v3
	v_cmp_ne_u32_e64 s[6:7], v2, v3
	s_and_saveexec_b64 s[4:5], s[6:7]
	s_cbranch_execnz .LBB9_8
	s_branch .LBB9_10
.LBB9_7:
	s_mov_b64 s[6:7], -1
	v_mov_b32_e32 v1, v0
	s_and_saveexec_b64 s[4:5], s[6:7]
	s_cbranch_execz .LBB9_10
.LBB9_8:
	v_lshlrev_b32_e32 v2, 2, v1
	s_lshl_b32 s8, s3, 2
	s_mov_b64 s[6:7], 0
	v_mov_b32_e32 v3, 0
	s_movk_i32 s9, 0x1fff
.LBB9_9:                                ; =>This Inner Loop Header: Depth=1
	v_add_u32_e32 v1, s3, v1
	v_cmp_lt_u32_e32 vcc, s9, v1
	ds_write_b32 v2, v3
	s_or_b64 s[6:7], vcc, s[6:7]
	v_add_u32_e32 v2, s8, v2
	s_andn2_b64 exec, exec, s[6:7]
	s_cbranch_execnz .LBB9_9
.LBB9_10:
	s_or_b64 exec, exec, s[4:5]
	s_load_dwordx2 s[4:5], s[0:1], 0x18
	s_waitcnt lgkmcnt(0)
	s_barrier
	s_cmp_lt_i32 s4, 1
	s_cbranch_scc1 .LBB9_13
; %bb.11:
	s_load_dwordx2 s[6:7], s[0:1], 0x0
	v_and_b32_e32 v1, 63, v0
	v_lshlrev_b32_e32 v1, 2, v1
	s_waitcnt lgkmcnt(0)
	global_load_dword v2, v1, s[6:7]
	v_mov_b32_e32 v1, 0
	.p2align	5, , 4
.LBB9_12:                               ; =>This Inner Loop Header: Depth=1
	s_waitcnt vmcnt(0)
	;;#ASMSTART
	ds_read2_b32 v[4:5], v2 offset1:1
	;;#ASMEND
	;;#ASMSTART
	ds_read2_b32 v[6:7], v2 offset1:1
	;;#ASMEND
	;;#ASMSTART
	ds_read2_b32 v[8:9], v2 offset1:1
	;;#ASMEND
	;;#ASMSTART
	ds_read2_b32 v[10:11], v2 offset1:1
	;;#ASMEND
	;;#ASMSTART
	ds_read2_b32 v[12:13], v2 offset1:1
	;;#ASMEND
	;;#ASMSTART
	ds_read2_b32 v[14:15], v2 offset1:1
	;;#ASMEND
	;;#ASMSTART
	ds_read2_b32 v[16:17], v2 offset1:1
	;;#ASMEND
	;;#ASMSTART
	ds_read2_b32 v[18:19], v2 offset1:1
	;;#ASMEND
	s_add_i32 s4, s4, -1
	;;#ASMSTART
	s_waitcnt lgkmcnt(0)
	;;#ASMEND
	s_cmp_lg_u32 s4, 0
	v_xor_b32_e32 v3, v5, v4
	v_xor_b32_e32 v3, v7, v3
	v_xor_b32_e32 v3, v3, v6
	v_xor_b32_e32 v3, v9, v3
	v_xor_b32_e32 v3, v3, v8
	v_xor_b32_e32 v3, v11, v3
	v_xor_b32_e32 v3, v3, v10
	v_xor_b32_e32 v3, v13, v3
	v_xor_b32_e32 v3, v3, v12
	v_xor_b32_e32 v3, v15, v3
	v_xor_b32_e32 v3, v3, v14
	v_xor_b32_e32 v3, v17, v3
	v_xor_b32_e32 v3, v3, v16
	v_xor_b32_e32 v3, v19, v3
	v_xor_b32_e32 v4, v3, v18
	v_bitop3_b32 v3, v3, s5, v18 bitop3:0x48
	v_xor_b32_e32 v1, v4, v1
	v_add_u32_e32 v2, v3, v2
	s_cbranch_scc1 .LBB9_12
	s_branch .LBB9_14
.LBB9_13:
	v_mov_b32_e32 v1, 0
.LBB9_14:
	s_load_dwordx2 s[0:1], s[0:1], 0x10
	s_mul_i32 s2, s2, s3
	v_add_u32_e32 v2, s2, v0
	v_mov_b32_e32 v3, 0
	s_waitcnt lgkmcnt(0)
	v_lshl_add_u64 v[2:3], v[2:3], 2, s[0:1]
	global_store_dword v[2:3], v1, off
	s_endpgm
.Lfunc_end9:
	.size	_Z5benchILi4ELi1ELi8ELi0ELi0EEvPKiS1_Piii, .Lfunc_end9-_Z5benchILi4ELi1ELi8ELi0ELi0EEvPKiS1_Piii
	.cfi_endproc
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel _Z5benchILi4ELi1ELi8ELi0ELi0EEvPKiS1_Piii
		.amdhsa_group_segment_fixed_size 32768
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size 288
		.amdhsa_user_sgpr_count 2
		.amdhsa_user_sgpr_dispatch_ptr 0
		.amdhsa_user_sgpr_queue_ptr 0
		.amdhsa_user_sgpr_kernarg_segment_ptr 1
		.amdhsa_user_sgpr_dispatch_id 0
		.amdhsa_user_sgpr_kernarg_preload_length 0
		.amdhsa_user_sgpr_kernarg_preload_offset 0
		.amdhsa_user_sgpr_private_segment_size 0
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_enable_private_segment 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 81
		.amdhsa_next_free_sgpr 96
		.amdhsa_accum_offset 20
		.amdhsa_reserve_vcc 1
		.amdhsa_float_round_mode_32 0
		.amdhsa_float_round_mode_16_64 0
		.amdhsa_float_denorm_mode_32 3
		.amdhsa_float_denorm_mode_16_64 3
		.amdhsa_dx10_clamp 1
		.amdhsa_ieee_mode 1
		.amdhsa_fp16_overflow 0
		.amdhsa_tg_split 0
		.amdhsa_exception_fp_ieee_invalid_op 0
		.amdhsa_exception_fp_denorm_src 0
		.amdhsa_exception_fp_ieee_div_zero 0
		.amdhsa_exception_fp_ieee_overflow 0
		.amdhsa_exception_fp_ieee_underflow 0
		.amdhsa_exception_fp_ieee_inexact 0
		.amdhsa_exception_int_div_zero 0
	.end_amdhsa_kernel
	.section	.text._Z5benchILi4ELi1ELi8ELi0ELi0EEvPKiS1_Piii,"axG",@progbits,_Z5benchILi4ELi1ELi8ELi0ELi0EEvPKiS1_Piii,comdat
                                        ; -- End function
	.set .L_Z5benchILi4ELi1ELi8ELi0ELi0EEvPKiS1_Piii.num_vgpr, 20
	.set .L_Z5benchILi4ELi1ELi8ELi0ELi0EEvPKiS1_Piii.num_agpr, 0
	.set .L_Z5benchILi4ELi1ELi8ELi0ELi0EEvPKiS1_Piii.numbered_sgpr, 10
	.set .L_Z5benchILi4ELi1ELi8ELi0ELi0EEvPKiS1_Piii.num_named_barrier, 0
	.set .L_Z5benchILi4ELi1ELi8ELi0ELi0EEvPKiS1_Piii.private_seg_size, 0
	.set .L_Z5benchILi4ELi1ELi8ELi0ELi0EEvPKiS1_Piii.uses_vcc, 1
	.set .L_Z5benchILi4ELi1ELi8ELi0ELi0EEvPKiS1_Piii.uses_flat_scratch, 0
	.set .L_Z5benchILi4ELi1ELi8ELi0ELi0EEvPKiS1_Piii.has_dyn_sized_stack, 0
	.set .L_Z5benchILi4ELi1ELi8ELi0ELi0EEvPKiS1_Piii.has_recursion, 0
	.set .L_Z5benchILi4ELi1ELi8ELi0ELi0EEvPKiS1_Piii.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 704
; TotalNumSgprs: 16
; NumVgprs: 20
; NumAgprs: 0
; TotalNumVgprs: 20
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 32768 bytes/workgroup (compile time only)
; SGPRBlocks: 12
; VGPRBlocks: 10
; NumSGPRsForWavesPerEU: 102
; NumVGPRsForWavesPerEU: 81
; AccumOffset: 20
; Occupancy: 5
; WaveLimiterHint : 0
; COMPUTE_PGM_RSRC2:SCRATCH_EN: 0
; COMPUTE_PGM_RSRC2:USER_SGPR: 2
; COMPUTE_PGM_RSRC2:TRAP_HANDLER: 0
; COMPUTE_PGM_RSRC2:TGID_X_EN: 1
; COMPUTE_PGM_RSRC2:TGID_Y_EN: 0
; COMPUTE_PGM_RSRC2:TGID_Z_EN: 0
; COMPUTE_PGM_RSRC2:TIDIG_COMP_CNT: 0
; COMPUTE_PGM_RSRC3_GFX90A:ACCUM_OFFSET: 4
; COMPUTE_PGM_RSRC3_GFX90A:TG_SPLIT: 0
	.section	.text._Z5benchILi4ELi32ELi1ELi0ELi0EEvPKiS1_Piii,"axG",@progbits,_Z5benchILi4ELi32ELi1ELi0ELi0EEvPKiS1_Piii,comdat
	.protected	_Z5benchILi4ELi32ELi1ELi0ELi0EEvPKiS1_Piii ; -- Begin function _Z5benchILi4ELi32ELi1ELi0ELi0EEvPKiS1_Piii
	.globl	_Z5benchILi4ELi32ELi1ELi0ELi0EEvPKiS1_Piii
	.p2align	8
	.type	_Z5benchILi4ELi32ELi1ELi0ELi0EEvPKiS1_Piii,@function
_Z5benchILi4ELi32ELi1ELi0ELi0EEvPKiS1_Piii: ; @_Z5benchILi4ELi32ELi1ELi0ELi0EEvPKiS1_Piii
	.cfi_startproc
; %bb.0:
	.cfi_escape 0x0f, 0x04, 0x30, 0x36, 0xe9, 0x02 ; CFA is 0 in private_wave aspace
	.cfi_undefined 16
	s_load_dword s3, s[0:1], 0x2c
	s_waitcnt lgkmcnt(0)
	s_and_b32 s3, s3, 0xffff
	s_cmp_lg_u32 s3, 1
	s_cbranch_scc1 .LBB10_7
; %bb.1:
	v_sub_u32_e32 v1, 0x1ffe, v0
	v_lshrrev_b32_e32 v1, 1, v1
	v_add_u32_e32 v2, 1, v1
	v_lshlrev_b32_e32 v4, 2, v0
	v_and_b32_e32 v3, 0x1ff8, v2
	v_add_u32_e32 v6, 64, v4
	s_mov_b32 s6, 0
	s_mov_b64 s[4:5], 0
	v_mov_b32_e32 v5, 0
	s_mov_b32 s7, 0
.LBB10_2:                               ; =>This Inner Loop Header: Depth=1
	s_add_i32 s7, s7, 8
	v_lshl_add_u32 v7, s6, 2, v4
	s_add_i32 s6, s6, 16
	v_add_u32_e32 v8, 64, v6
	v_cmp_eq_u32_e32 vcc, s7, v3
	v_mov_b32_e32 v1, v6
	s_or_b64 s[4:5], vcc, s[4:5]
	v_mov_b32_e32 v6, v8
	ds_write2_b32 v7, v5, v5 offset1:1
	ds_write2_b32 v7, v5, v5 offset0:2 offset1:3
	ds_write2_b32 v7, v5, v5 offset0:4 offset1:5
	ds_write2_b32 v7, v5, v5 offset0:6 offset1:7
	ds_write2_b32 v7, v5, v5 offset0:8 offset1:9
	ds_write2_b32 v7, v5, v5 offset0:10 offset1:11
	ds_write2_b32 v7, v5, v5 offset0:12 offset1:13
	ds_write2_b32 v7, v5, v5 offset0:14 offset1:15
	s_andn2_b64 exec, exec, s[4:5]
	s_cbranch_execnz .LBB10_2
; %bb.3:
	s_or_b64 exec, exec, s[4:5]
	v_and_b32_e32 v2, 7, v2
	v_cmp_ne_u32_e32 vcc, 0, v2
	s_and_saveexec_b64 s[4:5], vcc
	s_cbranch_execz .LBB10_6
; %bb.4:
	v_sub_u32_e32 v2, 0, v2
	s_mov_b64 s[6:7], 0
	v_mov_b32_e32 v3, 0
.LBB10_5:                               ; =>This Inner Loop Header: Depth=1
	v_add_co_u32_e32 v2, vcc, 1, v2
	ds_write2_b32 v1, v3, v3 offset1:1
	s_or_b64 s[6:7], vcc, s[6:7]
	v_add_u32_e32 v1, 8, v1
	s_andn2_b64 exec, exec, s[6:7]
	s_cbranch_execnz .LBB10_5
.LBB10_6:
	s_or_b64 exec, exec, s[4:5]
	v_sub_u32_e32 v2, 0x2000, v0
	v_and_b32_e32 v3, 0x3ffe, v2
	v_add_u32_e32 v1, v0, v3
	v_cmp_ne_u32_e64 s[6:7], v2, v3
	s_and_saveexec_b64 s[4:5], s[6:7]
	s_cbranch_execnz .LBB10_8
	s_branch .LBB10_10
.LBB10_7:
	s_mov_b64 s[6:7], -1
	v_mov_b32_e32 v1, v0
	s_and_saveexec_b64 s[4:5], s[6:7]
	s_cbranch_execz .LBB10_10
.LBB10_8:
	v_lshlrev_b32_e32 v2, 2, v1
	s_lshl_b32 s8, s3, 2
	s_mov_b64 s[6:7], 0
	v_mov_b32_e32 v3, 0
	s_movk_i32 s9, 0x1fff
.LBB10_9:                               ; =>This Inner Loop Header: Depth=1
	v_add_u32_e32 v1, s3, v1
	v_cmp_lt_u32_e32 vcc, s9, v1
	ds_write_b32 v2, v3
	s_or_b64 s[6:7], vcc, s[6:7]
	v_add_u32_e32 v2, s8, v2
	s_andn2_b64 exec, exec, s[6:7]
	s_cbranch_execnz .LBB10_9
.LBB10_10:
	s_or_b64 exec, exec, s[4:5]
	s_load_dwordx2 s[4:5], s[0:1], 0x18
	s_waitcnt lgkmcnt(0)
	s_barrier
	s_cmp_lt_i32 s4, 1
	s_cbranch_scc1 .LBB10_13
; %bb.11:
	s_load_dwordx2 s[6:7], s[0:1], 0x0
	v_and_b32_e32 v1, 63, v0
	v_lshlrev_b32_e32 v1, 2, v1
	s_waitcnt lgkmcnt(0)
	global_load_dword v2, v1, s[6:7]
	v_mov_b32_e32 v1, 0
	.p2align	5, , 4
.LBB10_12:                              ; =>This Inner Loop Header: Depth=1
	s_waitcnt vmcnt(0)
	;;#ASMSTART
	ds_read2_b32 v[4:5], v2 offset1:32
	;;#ASMEND
	s_add_i32 s4, s4, -1
	;;#ASMSTART
	s_waitcnt lgkmcnt(0)
	;;#ASMEND
	s_cmp_lg_u32 s4, 0
	v_xor_b32_e32 v3, v4, v5
	v_bitop3_b32 v4, v4, s5, v5 bitop3:0x48
	v_xor_b32_e32 v1, v3, v1
	v_add_u32_e32 v2, v4, v2
	s_cbranch_scc1 .LBB10_12
	s_branch .LBB10_14
.LBB10_13:
	v_mov_b32_e32 v1, 0
.LBB10_14:
	s_load_dwordx2 s[0:1], s[0:1], 0x10
	s_mul_i32 s2, s2, s3
	v_add_u32_e32 v2, s2, v0
	v_mov_b32_e32 v3, 0
	s_waitcnt lgkmcnt(0)
	v_lshl_add_u64 v[2:3], v[2:3], 2, s[0:1]
	global_store_dword v[2:3], v1, off
	s_endpgm
.Lfunc_end10:
	.size	_Z5benchILi4ELi32ELi1ELi0ELi0EEvPKiS1_Piii, .Lfunc_end10-_Z5benchILi4ELi32ELi1ELi0ELi0EEvPKiS1_Piii
	.cfi_endproc
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel _Z5benchILi4ELi32ELi1ELi0ELi0EEvPKiS1_Piii
		.amdhsa_group_segment_fixed_size 32768
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size 288
		.amdhsa_user_sgpr_count 2
		.amdhsa_user_sgpr_dispatch_ptr 0
		.amdhsa_user_sgpr_queue_ptr 0
		.amdhsa_user_sgpr_kernarg_segment_ptr 1
		.amdhsa_user_sgpr_dispatch_id 0
		.amdhsa_user_sgpr_kernarg_preload_length 0
		.amdhsa_user_sgpr_kernarg_preload_offset 0
		.amdhsa_user_sgpr_private_segment_size 0
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_enable_private_segment 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 81
		.amdhsa_next_free_sgpr 96
		.amdhsa_accum_offset 12
		.amdhsa_reserve_vcc 1
		.amdhsa_float_round_mode_32 0
		.amdhsa_float_round_mode_16_64 0
		.amdhsa_float_denorm_mode_32 3
		.amdhsa_float_denorm_mode_16_64 3
		.amdhsa_dx10_clamp 1
		.amdhsa_ieee_mode 1
		.amdhsa_fp16_overflow 0
		.amdhsa_tg_split 0
		.amdhsa_exception_fp_ieee_invalid_op 0
		.amdhsa_exception_fp_denorm_src 0
		.amdhsa_exception_fp_ieee_div_zero 0
		.amdhsa_exception_fp_ieee_overflow 0
		.amdhsa_exception_fp_ieee_underflow 0
		.amdhsa_exception_fp_ieee_inexact 0
		.amdhsa_exception_int_div_zero 0
	.end_amdhsa_kernel
	.section	.text._Z5benchILi4ELi32ELi1ELi0ELi0EEvPKiS1_Piii,"axG",@progbits,_Z5benchILi4ELi32ELi1ELi0ELi0EEvPKiS1_Piii,comdat
                                        ; -- End function
	.set .L_Z5benchILi4ELi32ELi1ELi0ELi0EEvPKiS1_Piii.num_vgpr, 9
	.set .L_Z5benchILi4ELi32ELi1ELi0ELi0EEvPKiS1_Piii.num_agpr, 0
	.set .L_Z5benchILi4ELi32ELi1ELi0ELi0EEvPKiS1_Piii.numbered_sgpr, 10
	.set .L_Z5benchILi4ELi32ELi1ELi0ELi0EEvPKiS1_Piii.num_named_barrier, 0
	.set .L_Z5benchILi4ELi32ELi1ELi0ELi0EEvPKiS1_Piii.private_seg_size, 0
	.set .L_Z5benchILi4ELi32ELi1ELi0ELi0EEvPKiS1_Piii.uses_vcc, 1
	.set .L_Z5benchILi4ELi32ELi1ELi0ELi0EEvPKiS1_Piii.uses_flat_scratch, 0
	.set .L_Z5benchILi4ELi32ELi1ELi0ELi0EEvPKiS1_Piii.has_dyn_sized_stack, 0
	.set .L_Z5benchILi4ELi32ELi1ELi0ELi0EEvPKiS1_Piii.has_recursion, 0
	.set .L_Z5benchILi4ELi32ELi1ELi0ELi0EEvPKiS1_Piii.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 536
; TotalNumSgprs: 16
; NumVgprs: 9
; NumAgprs: 0
; TotalNumVgprs: 9
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 32768 bytes/workgroup (compile time only)
; SGPRBlocks: 12
; VGPRBlocks: 10
; NumSGPRsForWavesPerEU: 102
; NumVGPRsForWavesPerEU: 81
; AccumOffset: 12
; Occupancy: 5
; WaveLimiterHint : 0
; COMPUTE_PGM_RSRC2:SCRATCH_EN: 0
; COMPUTE_PGM_RSRC2:USER_SGPR: 2
; COMPUTE_PGM_RSRC2:TRAP_HANDLER: 0
; COMPUTE_PGM_RSRC2:TGID_X_EN: 1
; COMPUTE_PGM_RSRC2:TGID_Y_EN: 0
; COMPUTE_PGM_RSRC2:TGID_Z_EN: 0
; COMPUTE_PGM_RSRC2:TIDIG_COMP_CNT: 0
; COMPUTE_PGM_RSRC3_GFX90A:ACCUM_OFFSET: 2
; COMPUTE_PGM_RSRC3_GFX90A:TG_SPLIT: 0
	.section	.text._Z5benchILi4ELi32ELi8ELi0ELi0EEvPKiS1_Piii,"axG",@progbits,_Z5benchILi4ELi32ELi8ELi0ELi0EEvPKiS1_Piii,comdat
	.protected	_Z5benchILi4ELi32ELi8ELi0ELi0EEvPKiS1_Piii ; -- Begin function _Z5benchILi4ELi32ELi8ELi0ELi0EEvPKiS1_Piii
	.globl	_Z5benchILi4ELi32ELi8ELi0ELi0EEvPKiS1_Piii
	.p2align	8
	.type	_Z5benchILi4ELi32ELi8ELi0ELi0EEvPKiS1_Piii,@function
_Z5benchILi4ELi32ELi8ELi0ELi0EEvPKiS1_Piii: ; @_Z5benchILi4ELi32ELi8ELi0ELi0EEvPKiS1_Piii
	.cfi_startproc
; %bb.0:
	.cfi_escape 0x0f, 0x04, 0x30, 0x36, 0xe9, 0x02 ; CFA is 0 in private_wave aspace
	.cfi_undefined 16
	s_load_dword s3, s[0:1], 0x2c
	s_waitcnt lgkmcnt(0)
	s_and_b32 s3, s3, 0xffff
	s_cmp_lg_u32 s3, 1
	s_cbranch_scc1 .LBB11_7
; %bb.1:
	v_sub_u32_e32 v1, 0x1ffe, v0
	v_lshrrev_b32_e32 v1, 1, v1
	v_add_u32_e32 v2, 1, v1
	v_lshlrev_b32_e32 v4, 2, v0
	v_and_b32_e32 v3, 0x1ff8, v2
	v_add_u32_e32 v6, 64, v4
	s_mov_b32 s6, 0
	s_mov_b64 s[4:5], 0
	v_mov_b32_e32 v5, 0
	s_mov_b32 s7, 0
.LBB11_2:                               ; =>This Inner Loop Header: Depth=1
	s_add_i32 s7, s7, 8
	v_lshl_add_u32 v7, s6, 2, v4
	s_add_i32 s6, s6, 16
	v_add_u32_e32 v8, 64, v6
	v_cmp_eq_u32_e32 vcc, s7, v3
	v_mov_b32_e32 v1, v6
	s_or_b64 s[4:5], vcc, s[4:5]
	v_mov_b32_e32 v6, v8
	ds_write2_b32 v7, v5, v5 offset1:1
	ds_write2_b32 v7, v5, v5 offset0:2 offset1:3
	ds_write2_b32 v7, v5, v5 offset0:4 offset1:5
	ds_write2_b32 v7, v5, v5 offset0:6 offset1:7
	ds_write2_b32 v7, v5, v5 offset0:8 offset1:9
	ds_write2_b32 v7, v5, v5 offset0:10 offset1:11
	ds_write2_b32 v7, v5, v5 offset0:12 offset1:13
	ds_write2_b32 v7, v5, v5 offset0:14 offset1:15
	s_andn2_b64 exec, exec, s[4:5]
	s_cbranch_execnz .LBB11_2
; %bb.3:
	s_or_b64 exec, exec, s[4:5]
	v_and_b32_e32 v2, 7, v2
	v_cmp_ne_u32_e32 vcc, 0, v2
	s_and_saveexec_b64 s[4:5], vcc
	s_cbranch_execz .LBB11_6
; %bb.4:
	v_sub_u32_e32 v2, 0, v2
	s_mov_b64 s[6:7], 0
	v_mov_b32_e32 v3, 0
.LBB11_5:                               ; =>This Inner Loop Header: Depth=1
	v_add_co_u32_e32 v2, vcc, 1, v2
	ds_write2_b32 v1, v3, v3 offset1:1
	s_or_b64 s[6:7], vcc, s[6:7]
	v_add_u32_e32 v1, 8, v1
	s_andn2_b64 exec, exec, s[6:7]
	s_cbranch_execnz .LBB11_5
.LBB11_6:
	s_or_b64 exec, exec, s[4:5]
	v_sub_u32_e32 v2, 0x2000, v0
	v_and_b32_e32 v3, 0x3ffe, v2
	v_add_u32_e32 v1, v0, v3
	v_cmp_ne_u32_e64 s[6:7], v2, v3
	s_and_saveexec_b64 s[4:5], s[6:7]
	s_cbranch_execnz .LBB11_8
	s_branch .LBB11_10
.LBB11_7:
	s_mov_b64 s[6:7], -1
	v_mov_b32_e32 v1, v0
	s_and_saveexec_b64 s[4:5], s[6:7]
	s_cbranch_execz .LBB11_10
.LBB11_8:
	v_lshlrev_b32_e32 v2, 2, v1
	s_lshl_b32 s8, s3, 2
	s_mov_b64 s[6:7], 0
	v_mov_b32_e32 v3, 0
	s_movk_i32 s9, 0x1fff
.LBB11_9:                               ; =>This Inner Loop Header: Depth=1
	v_add_u32_e32 v1, s3, v1
	v_cmp_lt_u32_e32 vcc, s9, v1
	ds_write_b32 v2, v3
	s_or_b64 s[6:7], vcc, s[6:7]
	v_add_u32_e32 v2, s8, v2
	s_andn2_b64 exec, exec, s[6:7]
	s_cbranch_execnz .LBB11_9
.LBB11_10:
	s_or_b64 exec, exec, s[4:5]
	s_load_dwordx2 s[4:5], s[0:1], 0x18
	s_waitcnt lgkmcnt(0)
	s_barrier
	s_cmp_lt_i32 s4, 1
	s_cbranch_scc1 .LBB11_13
; %bb.11:
	s_load_dwordx2 s[6:7], s[0:1], 0x0
	v_and_b32_e32 v1, 63, v0
	v_lshlrev_b32_e32 v1, 2, v1
	s_waitcnt lgkmcnt(0)
	global_load_dword v2, v1, s[6:7]
	v_mov_b32_e32 v1, 0
	.p2align	5, , 4
.LBB11_12:                              ; =>This Inner Loop Header: Depth=1
	s_waitcnt vmcnt(0)
	;;#ASMSTART
	ds_read2_b32 v[4:5], v2 offset1:32
	;;#ASMEND
	;;#ASMSTART
	ds_read2_b32 v[6:7], v2 offset1:32
	;;#ASMEND
	;;#ASMSTART
	ds_read2_b32 v[8:9], v2 offset1:32
	;;#ASMEND
	;;#ASMSTART
	ds_read2_b32 v[10:11], v2 offset1:32
	;;#ASMEND
	;;#ASMSTART
	ds_read2_b32 v[12:13], v2 offset1:32
	;;#ASMEND
	;;#ASMSTART
	ds_read2_b32 v[14:15], v2 offset1:32
	;;#ASMEND
	;;#ASMSTART
	ds_read2_b32 v[16:17], v2 offset1:32
	;;#ASMEND
	;;#ASMSTART
	ds_read2_b32 v[18:19], v2 offset1:32
	;;#ASMEND
	s_add_i32 s4, s4, -1
	;;#ASMSTART
	s_waitcnt lgkmcnt(0)
	;;#ASMEND
	s_cmp_lg_u32 s4, 0
	v_xor_b32_e32 v3, v5, v4
	v_xor_b32_e32 v3, v7, v3
	v_xor_b32_e32 v3, v3, v6
	v_xor_b32_e32 v3, v9, v3
	v_xor_b32_e32 v3, v3, v8
	v_xor_b32_e32 v3, v11, v3
	v_xor_b32_e32 v3, v3, v10
	v_xor_b32_e32 v3, v13, v3
	v_xor_b32_e32 v3, v3, v12
	v_xor_b32_e32 v3, v15, v3
	v_xor_b32_e32 v3, v3, v14
	v_xor_b32_e32 v3, v17, v3
	v_xor_b32_e32 v3, v3, v16
	v_xor_b32_e32 v3, v19, v3
	v_xor_b32_e32 v4, v3, v18
	v_bitop3_b32 v3, v3, s5, v18 bitop3:0x48
	v_xor_b32_e32 v1, v4, v1
	v_add_u32_e32 v2, v3, v2
	s_cbranch_scc1 .LBB11_12
	s_branch .LBB11_14
.LBB11_13:
	v_mov_b32_e32 v1, 0
.LBB11_14:
	s_load_dwordx2 s[0:1], s[0:1], 0x10
	s_mul_i32 s2, s2, s3
	v_add_u32_e32 v2, s2, v0
	v_mov_b32_e32 v3, 0
	s_waitcnt lgkmcnt(0)
	v_lshl_add_u64 v[2:3], v[2:3], 2, s[0:1]
	global_store_dword v[2:3], v1, off
	s_endpgm
.Lfunc_end11:
	.size	_Z5benchILi4ELi32ELi8ELi0ELi0EEvPKiS1_Piii, .Lfunc_end11-_Z5benchILi4ELi32ELi8ELi0ELi0EEvPKiS1_Piii
	.cfi_endproc
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel _Z5benchILi4ELi32ELi8ELi0ELi0EEvPKiS1_Piii
		.amdhsa_group_segment_fixed_size 32768
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size 288
		.amdhsa_user_sgpr_count 2
		.amdhsa_user_sgpr_dispatch_ptr 0
		.amdhsa_user_sgpr_queue_ptr 0
		.amdhsa_user_sgpr_kernarg_segment_ptr 1
		.amdhsa_user_sgpr_dispatch_id 0
		.amdhsa_user_sgpr_kernarg_preload_length 0
		.amdhsa_user_sgpr_kernarg_preload_offset 0
		.amdhsa_user_sgpr_private_segment_size 0
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_enable_private_segment 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 81
		.amdhsa_next_free_sgpr 96
		.amdhsa_accum_offset 20
		.amdhsa_reserve_vcc 1
		.amdhsa_float_round_mode_32 0
		.amdhsa_float_round_mode_16_64 0
		.amdhsa_float_denorm_mode_32 3
		.amdhsa_float_denorm_mode_16_64 3
		.amdhsa_dx10_clamp 1
		.amdhsa_ieee_mode 1
		.amdhsa_fp16_overflow 0
		.amdhsa_tg_split 0
		.amdhsa_exception_fp_ieee_invalid_op 0
		.amdhsa_exception_fp_denorm_src 0
		.amdhsa_exception_fp_ieee_div_zero 0
		.amdhsa_exception_fp_ieee_overflow 0
		.amdhsa_exception_fp_ieee_underflow 0
		.amdhsa_exception_fp_ieee_inexact 0
		.amdhsa_exception_int_div_zero 0
	.end_amdhsa_kernel
	.section	.text._Z5benchILi4ELi32ELi8ELi0ELi0EEvPKiS1_Piii,"axG",@progbits,_Z5benchILi4ELi32ELi8ELi0ELi0EEvPKiS1_Piii,comdat
                                        ; -- End function
	.set .L_Z5benchILi4ELi32ELi8ELi0ELi0EEvPKiS1_Piii.num_vgpr, 20
	.set .L_Z5benchILi4ELi32ELi8ELi0ELi0EEvPKiS1_Piii.num_agpr, 0
	.set .L_Z5benchILi4ELi32ELi8ELi0ELi0EEvPKiS1_Piii.numbered_sgpr, 10
	.set .L_Z5benchILi4ELi32ELi8ELi0ELi0EEvPKiS1_Piii.num_named_barrier, 0
	.set .L_Z5benchILi4ELi32ELi8ELi0ELi0EEvPKiS1_Piii.private_seg_size, 0
	.set .L_Z5benchILi4ELi32ELi8ELi0ELi0EEvPKiS1_Piii.uses_vcc, 1
	.set .L_Z5benchILi4ELi32ELi8ELi0ELi0EEvPKiS1_Piii.uses_flat_scratch, 0
	.set .L_Z5benchILi4ELi32ELi8ELi0ELi0EEvPKiS1_Piii.has_dyn_sized_stack, 0
	.set .L_Z5benchILi4ELi32ELi8ELi0ELi0EEvPKiS1_Piii.has_recursion, 0
	.set .L_Z5benchILi4ELi32ELi8ELi0ELi0EEvPKiS1_Piii.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 704
; TotalNumSgprs: 16
; NumVgprs: 20
; NumAgprs: 0
; TotalNumVgprs: 20
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 32768 bytes/workgroup (compile time only)
; SGPRBlocks: 12
; VGPRBlocks: 10
; NumSGPRsForWavesPerEU: 102
; NumVGPRsForWavesPerEU: 81
; AccumOffset: 20
; Occupancy: 5
; WaveLimiterHint : 0
; COMPUTE_PGM_RSRC2:SCRATCH_EN: 0
; COMPUTE_PGM_RSRC2:USER_SGPR: 2
; COMPUTE_PGM_RSRC2:TRAP_HANDLER: 0
; COMPUTE_PGM_RSRC2:TGID_X_EN: 1
; COMPUTE_PGM_RSRC2:TGID_Y_EN: 0
; COMPUTE_PGM_RSRC2:TGID_Z_EN: 0
; COMPUTE_PGM_RSRC2:TIDIG_COMP_CNT: 0
; COMPUTE_PGM_RSRC3_GFX90A:ACCUM_OFFSET: 4
; COMPUTE_PGM_RSRC3_GFX90A:TG_SPLIT: 0
	.section	.text._Z5benchILi4ELi64ELi1ELi0ELi0EEvPKiS1_Piii,"axG",@progbits,_Z5benchILi4ELi64ELi1ELi0ELi0EEvPKiS1_Piii,comdat
	.protected	_Z5benchILi4ELi64ELi1ELi0ELi0EEvPKiS1_Piii ; -- Begin function _Z5benchILi4ELi64ELi1ELi0ELi0EEvPKiS1_Piii
	.globl	_Z5benchILi4ELi64ELi1ELi0ELi0EEvPKiS1_Piii
	.p2align	8
	.type	_Z5benchILi4ELi64ELi1ELi0ELi0EEvPKiS1_Piii,@function
_Z5benchILi4ELi64ELi1ELi0ELi0EEvPKiS1_Piii: ; @_Z5benchILi4ELi64ELi1ELi0ELi0EEvPKiS1_Piii
	.cfi_startproc
; %bb.0:
	.cfi_escape 0x0f, 0x04, 0x30, 0x36, 0xe9, 0x02 ; CFA is 0 in private_wave aspace
	.cfi_undefined 16
	s_load_dword s3, s[0:1], 0x2c
	s_waitcnt lgkmcnt(0)
	s_and_b32 s3, s3, 0xffff
	s_cmp_lg_u32 s3, 1
	s_cbranch_scc1 .LBB12_7
; %bb.1:
	v_sub_u32_e32 v1, 0x1ffe, v0
	v_lshrrev_b32_e32 v1, 1, v1
	v_add_u32_e32 v2, 1, v1
	v_lshlrev_b32_e32 v4, 2, v0
	v_and_b32_e32 v3, 0x1ff8, v2
	v_add_u32_e32 v6, 64, v4
	s_mov_b32 s6, 0
	s_mov_b64 s[4:5], 0
	v_mov_b32_e32 v5, 0
	s_mov_b32 s7, 0
.LBB12_2:                               ; =>This Inner Loop Header: Depth=1
	s_add_i32 s7, s7, 8
	v_lshl_add_u32 v7, s6, 2, v4
	s_add_i32 s6, s6, 16
	v_add_u32_e32 v8, 64, v6
	v_cmp_eq_u32_e32 vcc, s7, v3
	v_mov_b32_e32 v1, v6
	s_or_b64 s[4:5], vcc, s[4:5]
	v_mov_b32_e32 v6, v8
	ds_write2_b32 v7, v5, v5 offset1:1
	ds_write2_b32 v7, v5, v5 offset0:2 offset1:3
	ds_write2_b32 v7, v5, v5 offset0:4 offset1:5
	ds_write2_b32 v7, v5, v5 offset0:6 offset1:7
	ds_write2_b32 v7, v5, v5 offset0:8 offset1:9
	ds_write2_b32 v7, v5, v5 offset0:10 offset1:11
	ds_write2_b32 v7, v5, v5 offset0:12 offset1:13
	ds_write2_b32 v7, v5, v5 offset0:14 offset1:15
	s_andn2_b64 exec, exec, s[4:5]
	s_cbranch_execnz .LBB12_2
; %bb.3:
	s_or_b64 exec, exec, s[4:5]
	v_and_b32_e32 v2, 7, v2
	v_cmp_ne_u32_e32 vcc, 0, v2
	s_and_saveexec_b64 s[4:5], vcc
	s_cbranch_execz .LBB12_6
; %bb.4:
	v_sub_u32_e32 v2, 0, v2
	s_mov_b64 s[6:7], 0
	v_mov_b32_e32 v3, 0
.LBB12_5:                               ; =>This Inner Loop Header: Depth=1
	v_add_co_u32_e32 v2, vcc, 1, v2
	ds_write2_b32 v1, v3, v3 offset1:1
	s_or_b64 s[6:7], vcc, s[6:7]
	v_add_u32_e32 v1, 8, v1
	s_andn2_b64 exec, exec, s[6:7]
	s_cbranch_execnz .LBB12_5
.LBB12_6:
	s_or_b64 exec, exec, s[4:5]
	v_sub_u32_e32 v2, 0x2000, v0
	v_and_b32_e32 v3, 0x3ffe, v2
	v_add_u32_e32 v1, v0, v3
	v_cmp_ne_u32_e64 s[6:7], v2, v3
	s_and_saveexec_b64 s[4:5], s[6:7]
	s_cbranch_execnz .LBB12_8
	s_branch .LBB12_10
.LBB12_7:
	s_mov_b64 s[6:7], -1
	v_mov_b32_e32 v1, v0
	s_and_saveexec_b64 s[4:5], s[6:7]
	s_cbranch_execz .LBB12_10
.LBB12_8:
	v_lshlrev_b32_e32 v2, 2, v1
	s_lshl_b32 s8, s3, 2
	s_mov_b64 s[6:7], 0
	v_mov_b32_e32 v3, 0
	s_movk_i32 s9, 0x1fff
.LBB12_9:                               ; =>This Inner Loop Header: Depth=1
	v_add_u32_e32 v1, s3, v1
	v_cmp_lt_u32_e32 vcc, s9, v1
	ds_write_b32 v2, v3
	s_or_b64 s[6:7], vcc, s[6:7]
	v_add_u32_e32 v2, s8, v2
	s_andn2_b64 exec, exec, s[6:7]
	s_cbranch_execnz .LBB12_9
.LBB12_10:
	s_or_b64 exec, exec, s[4:5]
	s_load_dwordx2 s[4:5], s[0:1], 0x18
	s_waitcnt lgkmcnt(0)
	s_barrier
	s_cmp_lt_i32 s4, 1
	s_cbranch_scc1 .LBB12_13
; %bb.11:
	s_load_dwordx2 s[6:7], s[0:1], 0x0
	v_and_b32_e32 v1, 63, v0
	v_lshlrev_b32_e32 v1, 2, v1
	s_waitcnt lgkmcnt(0)
	global_load_dword v2, v1, s[6:7]
	v_mov_b32_e32 v1, 0
	.p2align	5, , 4
.LBB12_12:                              ; =>This Inner Loop Header: Depth=1
	s_waitcnt vmcnt(0)
	;;#ASMSTART
	ds_read2_b32 v[4:5], v2 offset1:64
	;;#ASMEND
	s_add_i32 s4, s4, -1
	;;#ASMSTART
	s_waitcnt lgkmcnt(0)
	;;#ASMEND
	s_cmp_lg_u32 s4, 0
	v_xor_b32_e32 v3, v4, v5
	v_bitop3_b32 v4, v4, s5, v5 bitop3:0x48
	v_xor_b32_e32 v1, v3, v1
	v_add_u32_e32 v2, v4, v2
	s_cbranch_scc1 .LBB12_12
	s_branch .LBB12_14
.LBB12_13:
	v_mov_b32_e32 v1, 0
.LBB12_14:
	s_load_dwordx2 s[0:1], s[0:1], 0x10
	s_mul_i32 s2, s2, s3
	v_add_u32_e32 v2, s2, v0
	v_mov_b32_e32 v3, 0
	s_waitcnt lgkmcnt(0)
	v_lshl_add_u64 v[2:3], v[2:3], 2, s[0:1]
	global_store_dword v[2:3], v1, off
	s_endpgm
.Lfunc_end12:
	.size	_Z5benchILi4ELi64ELi1ELi0ELi0EEvPKiS1_Piii, .Lfunc_end12-_Z5benchILi4ELi64ELi1ELi0ELi0EEvPKiS1_Piii
	.cfi_endproc
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel _Z5benchILi4ELi64ELi1ELi0ELi0EEvPKiS1_Piii
		.amdhsa_group_segment_fixed_size 32768
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size 288
		.amdhsa_user_sgpr_count 2
		.amdhsa_user_sgpr_dispatch_ptr 0
		.amdhsa_user_sgpr_queue_ptr 0
		.amdhsa_user_sgpr_kernarg_segment_ptr 1
		.amdhsa_user_sgpr_dispatch_id 0
		.amdhsa_user_sgpr_kernarg_preload_length 0
		.amdhsa_user_sgpr_kernarg_preload_offset 0
		.amdhsa_user_sgpr_private_segment_size 0
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_enable_private_segment 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 81
		.amdhsa_next_free_sgpr 96
		.amdhsa_accum_offset 12
		.amdhsa_reserve_vcc 1
		.amdhsa_float_round_mode_32 0
		.amdhsa_float_round_mode_16_64 0
		.amdhsa_float_denorm_mode_32 3
		.amdhsa_float_denorm_mode_16_64 3
		.amdhsa_dx10_clamp 1
		.amdhsa_ieee_mode 1
		.amdhsa_fp16_overflow 0
		.amdhsa_tg_split 0
		.amdhsa_exception_fp_ieee_invalid_op 0
		.amdhsa_exception_fp_denorm_src 0
		.amdhsa_exception_fp_ieee_div_zero 0
		.amdhsa_exception_fp_ieee_overflow 0
		.amdhsa_exception_fp_ieee_underflow 0
		.amdhsa_exception_fp_ieee_inexact 0
		.amdhsa_exception_int_div_zero 0
	.end_amdhsa_kernel
	.section	.text._Z5benchILi4ELi64ELi1ELi0ELi0EEvPKiS1_Piii,"axG",@progbits,_Z5benchILi4ELi64ELi1ELi0ELi0EEvPKiS1_Piii,comdat
                                        ; -- End function
	.set .L_Z5benchILi4ELi64ELi1ELi0ELi0EEvPKiS1_Piii.num_vgpr, 9
	.set .L_Z5benchILi4ELi64ELi1ELi0ELi0EEvPKiS1_Piii.num_agpr, 0
	.set .L_Z5benchILi4ELi64ELi1ELi0ELi0EEvPKiS1_Piii.numbered_sgpr, 10
	.set .L_Z5benchILi4ELi64ELi1ELi0ELi0EEvPKiS1_Piii.num_named_barrier, 0
	.set .L_Z5benchILi4ELi64ELi1ELi0ELi0EEvPKiS1_Piii.private_seg_size, 0
	.set .L_Z5benchILi4ELi64ELi1ELi0ELi0EEvPKiS1_Piii.uses_vcc, 1
	.set .L_Z5benchILi4ELi64ELi1ELi0ELi0EEvPKiS1_Piii.uses_flat_scratch, 0
	.set .L_Z5benchILi4ELi64ELi1ELi0ELi0EEvPKiS1_Piii.has_dyn_sized_stack, 0
	.set .L_Z5benchILi4ELi64ELi1ELi0ELi0EEvPKiS1_Piii.has_recursion, 0
	.set .L_Z5benchILi4ELi64ELi1ELi0ELi0EEvPKiS1_Piii.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 536
; TotalNumSgprs: 16
; NumVgprs: 9
; NumAgprs: 0
; TotalNumVgprs: 9
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 32768 bytes/workgroup (compile time only)
; SGPRBlocks: 12
; VGPRBlocks: 10
; NumSGPRsForWavesPerEU: 102
; NumVGPRsForWavesPerEU: 81
; AccumOffset: 12
; Occupancy: 5
; WaveLimiterHint : 0
; COMPUTE_PGM_RSRC2:SCRATCH_EN: 0
; COMPUTE_PGM_RSRC2:USER_SGPR: 2
; COMPUTE_PGM_RSRC2:TRAP_HANDLER: 0
; COMPUTE_PGM_RSRC2:TGID_X_EN: 1
; COMPUTE_PGM_RSRC2:TGID_Y_EN: 0
; COMPUTE_PGM_RSRC2:TGID_Z_EN: 0
; COMPUTE_PGM_RSRC2:TIDIG_COMP_CNT: 0
; COMPUTE_PGM_RSRC3_GFX90A:ACCUM_OFFSET: 2
; COMPUTE_PGM_RSRC3_GFX90A:TG_SPLIT: 0
	.section	.text._Z5benchILi4ELi64ELi8ELi0ELi0EEvPKiS1_Piii,"axG",@progbits,_Z5benchILi4ELi64ELi8ELi0ELi0EEvPKiS1_Piii,comdat
	.protected	_Z5benchILi4ELi64ELi8ELi0ELi0EEvPKiS1_Piii ; -- Begin function _Z5benchILi4ELi64ELi8ELi0ELi0EEvPKiS1_Piii
	.globl	_Z5benchILi4ELi64ELi8ELi0ELi0EEvPKiS1_Piii
	.p2align	8
	.type	_Z5benchILi4ELi64ELi8ELi0ELi0EEvPKiS1_Piii,@function
_Z5benchILi4ELi64ELi8ELi0ELi0EEvPKiS1_Piii: ; @_Z5benchILi4ELi64ELi8ELi0ELi0EEvPKiS1_Piii
	.cfi_startproc
; %bb.0:
	.cfi_escape 0x0f, 0x04, 0x30, 0x36, 0xe9, 0x02 ; CFA is 0 in private_wave aspace
	.cfi_undefined 16
	s_load_dword s3, s[0:1], 0x2c
	s_waitcnt lgkmcnt(0)
	s_and_b32 s3, s3, 0xffff
	s_cmp_lg_u32 s3, 1
	s_cbranch_scc1 .LBB13_7
; %bb.1:
	v_sub_u32_e32 v1, 0x1ffe, v0
	v_lshrrev_b32_e32 v1, 1, v1
	v_add_u32_e32 v2, 1, v1
	v_lshlrev_b32_e32 v4, 2, v0
	v_and_b32_e32 v3, 0x1ff8, v2
	v_add_u32_e32 v6, 64, v4
	s_mov_b32 s6, 0
	s_mov_b64 s[4:5], 0
	v_mov_b32_e32 v5, 0
	s_mov_b32 s7, 0
.LBB13_2:                               ; =>This Inner Loop Header: Depth=1
	s_add_i32 s7, s7, 8
	v_lshl_add_u32 v7, s6, 2, v4
	s_add_i32 s6, s6, 16
	v_add_u32_e32 v8, 64, v6
	v_cmp_eq_u32_e32 vcc, s7, v3
	v_mov_b32_e32 v1, v6
	s_or_b64 s[4:5], vcc, s[4:5]
	v_mov_b32_e32 v6, v8
	ds_write2_b32 v7, v5, v5 offset1:1
	ds_write2_b32 v7, v5, v5 offset0:2 offset1:3
	ds_write2_b32 v7, v5, v5 offset0:4 offset1:5
	ds_write2_b32 v7, v5, v5 offset0:6 offset1:7
	ds_write2_b32 v7, v5, v5 offset0:8 offset1:9
	ds_write2_b32 v7, v5, v5 offset0:10 offset1:11
	ds_write2_b32 v7, v5, v5 offset0:12 offset1:13
	ds_write2_b32 v7, v5, v5 offset0:14 offset1:15
	s_andn2_b64 exec, exec, s[4:5]
	s_cbranch_execnz .LBB13_2
; %bb.3:
	s_or_b64 exec, exec, s[4:5]
	v_and_b32_e32 v2, 7, v2
	v_cmp_ne_u32_e32 vcc, 0, v2
	s_and_saveexec_b64 s[4:5], vcc
	s_cbranch_execz .LBB13_6
; %bb.4:
	v_sub_u32_e32 v2, 0, v2
	s_mov_b64 s[6:7], 0
	v_mov_b32_e32 v3, 0
.LBB13_5:                               ; =>This Inner Loop Header: Depth=1
	v_add_co_u32_e32 v2, vcc, 1, v2
	ds_write2_b32 v1, v3, v3 offset1:1
	s_or_b64 s[6:7], vcc, s[6:7]
	v_add_u32_e32 v1, 8, v1
	s_andn2_b64 exec, exec, s[6:7]
	s_cbranch_execnz .LBB13_5
.LBB13_6:
	s_or_b64 exec, exec, s[4:5]
	v_sub_u32_e32 v2, 0x2000, v0
	v_and_b32_e32 v3, 0x3ffe, v2
	v_add_u32_e32 v1, v0, v3
	v_cmp_ne_u32_e64 s[6:7], v2, v3
	s_and_saveexec_b64 s[4:5], s[6:7]
	s_cbranch_execnz .LBB13_8
	s_branch .LBB13_10
.LBB13_7:
	s_mov_b64 s[6:7], -1
	v_mov_b32_e32 v1, v0
	s_and_saveexec_b64 s[4:5], s[6:7]
	s_cbranch_execz .LBB13_10
.LBB13_8:
	v_lshlrev_b32_e32 v2, 2, v1
	s_lshl_b32 s8, s3, 2
	s_mov_b64 s[6:7], 0
	v_mov_b32_e32 v3, 0
	s_movk_i32 s9, 0x1fff
.LBB13_9:                               ; =>This Inner Loop Header: Depth=1
	v_add_u32_e32 v1, s3, v1
	v_cmp_lt_u32_e32 vcc, s9, v1
	ds_write_b32 v2, v3
	s_or_b64 s[6:7], vcc, s[6:7]
	v_add_u32_e32 v2, s8, v2
	s_andn2_b64 exec, exec, s[6:7]
	s_cbranch_execnz .LBB13_9
.LBB13_10:
	s_or_b64 exec, exec, s[4:5]
	s_load_dwordx2 s[4:5], s[0:1], 0x18
	s_waitcnt lgkmcnt(0)
	s_barrier
	s_cmp_lt_i32 s4, 1
	s_cbranch_scc1 .LBB13_13
; %bb.11:
	s_load_dwordx2 s[6:7], s[0:1], 0x0
	v_and_b32_e32 v1, 63, v0
	v_lshlrev_b32_e32 v1, 2, v1
	s_waitcnt lgkmcnt(0)
	global_load_dword v2, v1, s[6:7]
	v_mov_b32_e32 v1, 0
	.p2align	5, , 4
.LBB13_12:                              ; =>This Inner Loop Header: Depth=1
	s_waitcnt vmcnt(0)
	;;#ASMSTART
	ds_read2_b32 v[4:5], v2 offset1:64
	;;#ASMEND
	;;#ASMSTART
	ds_read2_b32 v[6:7], v2 offset1:64
	;;#ASMEND
	;;#ASMSTART
	ds_read2_b32 v[8:9], v2 offset1:64
	;;#ASMEND
	;;#ASMSTART
	ds_read2_b32 v[10:11], v2 offset1:64
	;;#ASMEND
	;;#ASMSTART
	ds_read2_b32 v[12:13], v2 offset1:64
	;;#ASMEND
	;;#ASMSTART
	ds_read2_b32 v[14:15], v2 offset1:64
	;;#ASMEND
	;;#ASMSTART
	ds_read2_b32 v[16:17], v2 offset1:64
	;;#ASMEND
	;;#ASMSTART
	ds_read2_b32 v[18:19], v2 offset1:64
	;;#ASMEND
	s_add_i32 s4, s4, -1
	;;#ASMSTART
	s_waitcnt lgkmcnt(0)
	;;#ASMEND
	s_cmp_lg_u32 s4, 0
	v_xor_b32_e32 v3, v5, v4
	v_xor_b32_e32 v3, v7, v3
	v_xor_b32_e32 v3, v3, v6
	v_xor_b32_e32 v3, v9, v3
	v_xor_b32_e32 v3, v3, v8
	v_xor_b32_e32 v3, v11, v3
	v_xor_b32_e32 v3, v3, v10
	v_xor_b32_e32 v3, v13, v3
	v_xor_b32_e32 v3, v3, v12
	v_xor_b32_e32 v3, v15, v3
	v_xor_b32_e32 v3, v3, v14
	v_xor_b32_e32 v3, v17, v3
	v_xor_b32_e32 v3, v3, v16
	v_xor_b32_e32 v3, v19, v3
	v_xor_b32_e32 v4, v3, v18
	v_bitop3_b32 v3, v3, s5, v18 bitop3:0x48
	v_xor_b32_e32 v1, v4, v1
	v_add_u32_e32 v2, v3, v2
	s_cbranch_scc1 .LBB13_12
	s_branch .LBB13_14
.LBB13_13:
	v_mov_b32_e32 v1, 0
.LBB13_14:
	s_load_dwordx2 s[0:1], s[0:1], 0x10
	s_mul_i32 s2, s2, s3
	v_add_u32_e32 v2, s2, v0
	v_mov_b32_e32 v3, 0
	s_waitcnt lgkmcnt(0)
	v_lshl_add_u64 v[2:3], v[2:3], 2, s[0:1]
	global_store_dword v[2:3], v1, off
	s_endpgm
.Lfunc_end13:
	.size	_Z5benchILi4ELi64ELi8ELi0ELi0EEvPKiS1_Piii, .Lfunc_end13-_Z5benchILi4ELi64ELi8ELi0ELi0EEvPKiS1_Piii
	.cfi_endproc
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel _Z5benchILi4ELi64ELi8ELi0ELi0EEvPKiS1_Piii
		.amdhsa_group_segment_fixed_size 32768
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size 288
		.amdhsa_user_sgpr_count 2
		.amdhsa_user_sgpr_dispatch_ptr 0
		.amdhsa_user_sgpr_queue_ptr 0
		.amdhsa_user_sgpr_kernarg_segment_ptr 1
		.amdhsa_user_sgpr_dispatch_id 0
		.amdhsa_user_sgpr_kernarg_preload_length 0
		.amdhsa_user_sgpr_kernarg_preload_offset 0
		.amdhsa_user_sgpr_private_segment_size 0
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_enable_private_segment 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 81
		.amdhsa_next_free_sgpr 96
		.amdhsa_accum_offset 20
		.amdhsa_reserve_vcc 1
		.amdhsa_float_round_mode_32 0
		.amdhsa_float_round_mode_16_64 0
		.amdhsa_float_denorm_mode_32 3
		.amdhsa_float_denorm_mode_16_64 3
		.amdhsa_dx10_clamp 1
		.amdhsa_ieee_mode 1
		.amdhsa_fp16_overflow 0
		.amdhsa_tg_split 0
		.amdhsa_exception_fp_ieee_invalid_op 0
		.amdhsa_exception_fp_denorm_src 0
		.amdhsa_exception_fp_ieee_div_zero 0
		.amdhsa_exception_fp_ieee_overflow 0
		.amdhsa_exception_fp_ieee_underflow 0
		.amdhsa_exception_fp_ieee_inexact 0
		.amdhsa_exception_int_div_zero 0
	.end_amdhsa_kernel
	.section	.text._Z5benchILi4ELi64ELi8ELi0ELi0EEvPKiS1_Piii,"axG",@progbits,_Z5benchILi4ELi64ELi8ELi0ELi0EEvPKiS1_Piii,comdat
                                        ; -- End function
	.set .L_Z5benchILi4ELi64ELi8ELi0ELi0EEvPKiS1_Piii.num_vgpr, 20
	.set .L_Z5benchILi4ELi64ELi8ELi0ELi0EEvPKiS1_Piii.num_agpr, 0
	.set .L_Z5benchILi4ELi64ELi8ELi0ELi0EEvPKiS1_Piii.numbered_sgpr, 10
	.set .L_Z5benchILi4ELi64ELi8ELi0ELi0EEvPKiS1_Piii.num_named_barrier, 0
	.set .L_Z5benchILi4ELi64ELi8ELi0ELi0EEvPKiS1_Piii.private_seg_size, 0
	.set .L_Z5benchILi4ELi64ELi8ELi0ELi0EEvPKiS1_Piii.uses_vcc, 1
	.set .L_Z5benchILi4ELi64ELi8ELi0ELi0EEvPKiS1_Piii.uses_flat_scratch, 0
	.set .L_Z5benchILi4ELi64ELi8ELi0ELi0EEvPKiS1_Piii.has_dyn_sized_stack, 0
	.set .L_Z5benchILi4ELi64ELi8ELi0ELi0EEvPKiS1_Piii.has_recursion, 0
	.set .L_Z5benchILi4ELi64ELi8ELi0ELi0EEvPKiS1_Piii.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 704
; TotalNumSgprs: 16
; NumVgprs: 20
; NumAgprs: 0
; TotalNumVgprs: 20
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 32768 bytes/workgroup (compile time only)
; SGPRBlocks: 12
; VGPRBlocks: 10
; NumSGPRsForWavesPerEU: 102
; NumVGPRsForWavesPerEU: 81
; AccumOffset: 20
; Occupancy: 5
; WaveLimiterHint : 0
; COMPUTE_PGM_RSRC2:SCRATCH_EN: 0
; COMPUTE_PGM_RSRC2:USER_SGPR: 2
; COMPUTE_PGM_RSRC2:TRAP_HANDLER: 0
; COMPUTE_PGM_RSRC2:TGID_X_EN: 1
; COMPUTE_PGM_RSRC2:TGID_Y_EN: 0
; COMPUTE_PGM_RSRC2:TGID_Z_EN: 0
; COMPUTE_PGM_RSRC2:TIDIG_COMP_CNT: 0
; COMPUTE_PGM_RSRC3_GFX90A:ACCUM_OFFSET: 4
; COMPUTE_PGM_RSRC3_GFX90A:TG_SPLIT: 0
	.section	.text._Z5benchILi4ELi128ELi1ELi0ELi0EEvPKiS1_Piii,"axG",@progbits,_Z5benchILi4ELi128ELi1ELi0ELi0EEvPKiS1_Piii,comdat
	.protected	_Z5benchILi4ELi128ELi1ELi0ELi0EEvPKiS1_Piii ; -- Begin function _Z5benchILi4ELi128ELi1ELi0ELi0EEvPKiS1_Piii
	.globl	_Z5benchILi4ELi128ELi1ELi0ELi0EEvPKiS1_Piii
	.p2align	8
	.type	_Z5benchILi4ELi128ELi1ELi0ELi0EEvPKiS1_Piii,@function
_Z5benchILi4ELi128ELi1ELi0ELi0EEvPKiS1_Piii: ; @_Z5benchILi4ELi128ELi1ELi0ELi0EEvPKiS1_Piii
	.cfi_startproc
; %bb.0:
	.cfi_escape 0x0f, 0x04, 0x30, 0x36, 0xe9, 0x02 ; CFA is 0 in private_wave aspace
	.cfi_undefined 16
	s_load_dword s3, s[0:1], 0x2c
	s_waitcnt lgkmcnt(0)
	s_and_b32 s3, s3, 0xffff
	s_cmp_lg_u32 s3, 1
	s_cbranch_scc1 .LBB14_7
; %bb.1:
	v_sub_u32_e32 v1, 0x1ffe, v0
	v_lshrrev_b32_e32 v1, 1, v1
	v_add_u32_e32 v2, 1, v1
	v_lshlrev_b32_e32 v4, 2, v0
	v_and_b32_e32 v3, 0x1ff8, v2
	v_add_u32_e32 v6, 64, v4
	s_mov_b32 s6, 0
	s_mov_b64 s[4:5], 0
	v_mov_b32_e32 v5, 0
	s_mov_b32 s7, 0
.LBB14_2:                               ; =>This Inner Loop Header: Depth=1
	s_add_i32 s7, s7, 8
	v_lshl_add_u32 v7, s6, 2, v4
	s_add_i32 s6, s6, 16
	v_add_u32_e32 v8, 64, v6
	v_cmp_eq_u32_e32 vcc, s7, v3
	v_mov_b32_e32 v1, v6
	s_or_b64 s[4:5], vcc, s[4:5]
	v_mov_b32_e32 v6, v8
	ds_write2_b32 v7, v5, v5 offset1:1
	ds_write2_b32 v7, v5, v5 offset0:2 offset1:3
	ds_write2_b32 v7, v5, v5 offset0:4 offset1:5
	ds_write2_b32 v7, v5, v5 offset0:6 offset1:7
	ds_write2_b32 v7, v5, v5 offset0:8 offset1:9
	ds_write2_b32 v7, v5, v5 offset0:10 offset1:11
	ds_write2_b32 v7, v5, v5 offset0:12 offset1:13
	ds_write2_b32 v7, v5, v5 offset0:14 offset1:15
	s_andn2_b64 exec, exec, s[4:5]
	s_cbranch_execnz .LBB14_2
; %bb.3:
	s_or_b64 exec, exec, s[4:5]
	v_and_b32_e32 v2, 7, v2
	v_cmp_ne_u32_e32 vcc, 0, v2
	s_and_saveexec_b64 s[4:5], vcc
	s_cbranch_execz .LBB14_6
; %bb.4:
	v_sub_u32_e32 v2, 0, v2
	s_mov_b64 s[6:7], 0
	v_mov_b32_e32 v3, 0
.LBB14_5:                               ; =>This Inner Loop Header: Depth=1
	v_add_co_u32_e32 v2, vcc, 1, v2
	ds_write2_b32 v1, v3, v3 offset1:1
	s_or_b64 s[6:7], vcc, s[6:7]
	v_add_u32_e32 v1, 8, v1
	s_andn2_b64 exec, exec, s[6:7]
	s_cbranch_execnz .LBB14_5
.LBB14_6:
	s_or_b64 exec, exec, s[4:5]
	v_sub_u32_e32 v2, 0x2000, v0
	v_and_b32_e32 v3, 0x3ffe, v2
	v_add_u32_e32 v1, v0, v3
	v_cmp_ne_u32_e64 s[6:7], v2, v3
	s_and_saveexec_b64 s[4:5], s[6:7]
	s_cbranch_execnz .LBB14_8
	s_branch .LBB14_10
.LBB14_7:
	s_mov_b64 s[6:7], -1
	v_mov_b32_e32 v1, v0
	s_and_saveexec_b64 s[4:5], s[6:7]
	s_cbranch_execz .LBB14_10
.LBB14_8:
	v_lshlrev_b32_e32 v2, 2, v1
	s_lshl_b32 s8, s3, 2
	s_mov_b64 s[6:7], 0
	v_mov_b32_e32 v3, 0
	s_movk_i32 s9, 0x1fff
.LBB14_9:                               ; =>This Inner Loop Header: Depth=1
	v_add_u32_e32 v1, s3, v1
	v_cmp_lt_u32_e32 vcc, s9, v1
	ds_write_b32 v2, v3
	s_or_b64 s[6:7], vcc, s[6:7]
	v_add_u32_e32 v2, s8, v2
	s_andn2_b64 exec, exec, s[6:7]
	s_cbranch_execnz .LBB14_9
.LBB14_10:
	s_or_b64 exec, exec, s[4:5]
	s_load_dwordx2 s[4:5], s[0:1], 0x18
	s_waitcnt lgkmcnt(0)
	s_barrier
	s_cmp_lt_i32 s4, 1
	s_cbranch_scc1 .LBB14_13
; %bb.11:
	s_load_dwordx2 s[6:7], s[0:1], 0x0
	v_and_b32_e32 v1, 63, v0
	v_lshlrev_b32_e32 v1, 2, v1
	s_waitcnt lgkmcnt(0)
	global_load_dword v2, v1, s[6:7]
	v_mov_b32_e32 v1, 0
	.p2align	5, , 4
.LBB14_12:                              ; =>This Inner Loop Header: Depth=1
	s_waitcnt vmcnt(0)
	;;#ASMSTART
	ds_read2_b32 v[4:5], v2 offset1:0x80
	;;#ASMEND
	s_add_i32 s4, s4, -1
	;;#ASMSTART
	s_waitcnt lgkmcnt(0)
	;;#ASMEND
	s_cmp_lg_u32 s4, 0
	v_xor_b32_e32 v3, v4, v5
	v_bitop3_b32 v4, v4, s5, v5 bitop3:0x48
	v_xor_b32_e32 v1, v3, v1
	v_add_u32_e32 v2, v4, v2
	s_cbranch_scc1 .LBB14_12
	s_branch .LBB14_14
.LBB14_13:
	v_mov_b32_e32 v1, 0
.LBB14_14:
	s_load_dwordx2 s[0:1], s[0:1], 0x10
	s_mul_i32 s2, s2, s3
	v_add_u32_e32 v2, s2, v0
	v_mov_b32_e32 v3, 0
	s_waitcnt lgkmcnt(0)
	v_lshl_add_u64 v[2:3], v[2:3], 2, s[0:1]
	global_store_dword v[2:3], v1, off
	s_endpgm
.Lfunc_end14:
	.size	_Z5benchILi4ELi128ELi1ELi0ELi0EEvPKiS1_Piii, .Lfunc_end14-_Z5benchILi4ELi128ELi1ELi0ELi0EEvPKiS1_Piii
	.cfi_endproc
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel _Z5benchILi4ELi128ELi1ELi0ELi0EEvPKiS1_Piii
		.amdhsa_group_segment_fixed_size 32768
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size 288
		.amdhsa_user_sgpr_count 2
		.amdhsa_user_sgpr_dispatch_ptr 0
		.amdhsa_user_sgpr_queue_ptr 0
		.amdhsa_user_sgpr_kernarg_segment_ptr 1
		.amdhsa_user_sgpr_dispatch_id 0
		.amdhsa_user_sgpr_kernarg_preload_length 0
		.amdhsa_user_sgpr_kernarg_preload_offset 0
		.amdhsa_user_sgpr_private_segment_size 0
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_enable_private_segment 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 81
		.amdhsa_next_free_sgpr 96
		.amdhsa_accum_offset 12
		.amdhsa_reserve_vcc 1
		.amdhsa_float_round_mode_32 0
		.amdhsa_float_round_mode_16_64 0
		.amdhsa_float_denorm_mode_32 3
		.amdhsa_float_denorm_mode_16_64 3
		.amdhsa_dx10_clamp 1
		.amdhsa_ieee_mode 1
		.amdhsa_fp16_overflow 0
		.amdhsa_tg_split 0
		.amdhsa_exception_fp_ieee_invalid_op 0
		.amdhsa_exception_fp_denorm_src 0
		.amdhsa_exception_fp_ieee_div_zero 0
		.amdhsa_exception_fp_ieee_overflow 0
		.amdhsa_exception_fp_ieee_underflow 0
		.amdhsa_exception_fp_ieee_inexact 0
		.amdhsa_exception_int_div_zero 0
	.end_amdhsa_kernel
	.section	.text._Z5benchILi4ELi128ELi1ELi0ELi0EEvPKiS1_Piii,"axG",@progbits,_Z5benchILi4ELi128ELi1ELi0ELi0EEvPKiS1_Piii,comdat
                                        ; -- End function
	.set .L_Z5benchILi4ELi128ELi1ELi0ELi0EEvPKiS1_Piii.num_vgpr, 9
	.set .L_Z5benchILi4ELi128ELi1ELi0ELi0EEvPKiS1_Piii.num_agpr, 0
	.set .L_Z5benchILi4ELi128ELi1ELi0ELi0EEvPKiS1_Piii.numbered_sgpr, 10
	.set .L_Z5benchILi4ELi128ELi1ELi0ELi0EEvPKiS1_Piii.num_named_barrier, 0
	.set .L_Z5benchILi4ELi128ELi1ELi0ELi0EEvPKiS1_Piii.private_seg_size, 0
	.set .L_Z5benchILi4ELi128ELi1ELi0ELi0EEvPKiS1_Piii.uses_vcc, 1
	.set .L_Z5benchILi4ELi128ELi1ELi0ELi0EEvPKiS1_Piii.uses_flat_scratch, 0
	.set .L_Z5benchILi4ELi128ELi1ELi0ELi0EEvPKiS1_Piii.has_dyn_sized_stack, 0
	.set .L_Z5benchILi4ELi128ELi1ELi0ELi0EEvPKiS1_Piii.has_recursion, 0
	.set .L_Z5benchILi4ELi128ELi1ELi0ELi0EEvPKiS1_Piii.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 536
; TotalNumSgprs: 16
; NumVgprs: 9
; NumAgprs: 0
; TotalNumVgprs: 9
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 32768 bytes/workgroup (compile time only)
; SGPRBlocks: 12
; VGPRBlocks: 10
; NumSGPRsForWavesPerEU: 102
; NumVGPRsForWavesPerEU: 81
; AccumOffset: 12
; Occupancy: 5
; WaveLimiterHint : 0
; COMPUTE_PGM_RSRC2:SCRATCH_EN: 0
; COMPUTE_PGM_RSRC2:USER_SGPR: 2
; COMPUTE_PGM_RSRC2:TRAP_HANDLER: 0
; COMPUTE_PGM_RSRC2:TGID_X_EN: 1
; COMPUTE_PGM_RSRC2:TGID_Y_EN: 0
; COMPUTE_PGM_RSRC2:TGID_Z_EN: 0
; COMPUTE_PGM_RSRC2:TIDIG_COMP_CNT: 0
; COMPUTE_PGM_RSRC3_GFX90A:ACCUM_OFFSET: 2
; COMPUTE_PGM_RSRC3_GFX90A:TG_SPLIT: 0
	.section	.text._Z5benchILi4ELi128ELi8ELi0ELi0EEvPKiS1_Piii,"axG",@progbits,_Z5benchILi4ELi128ELi8ELi0ELi0EEvPKiS1_Piii,comdat
	.protected	_Z5benchILi4ELi128ELi8ELi0ELi0EEvPKiS1_Piii ; -- Begin function _Z5benchILi4ELi128ELi8ELi0ELi0EEvPKiS1_Piii
	.globl	_Z5benchILi4ELi128ELi8ELi0ELi0EEvPKiS1_Piii
	.p2align	8
	.type	_Z5benchILi4ELi128ELi8ELi0ELi0EEvPKiS1_Piii,@function
_Z5benchILi4ELi128ELi8ELi0ELi0EEvPKiS1_Piii: ; @_Z5benchILi4ELi128ELi8ELi0ELi0EEvPKiS1_Piii
	.cfi_startproc
; %bb.0:
	.cfi_escape 0x0f, 0x04, 0x30, 0x36, 0xe9, 0x02 ; CFA is 0 in private_wave aspace
	.cfi_undefined 16
	s_load_dword s3, s[0:1], 0x2c
	s_waitcnt lgkmcnt(0)
	s_and_b32 s3, s3, 0xffff
	s_cmp_lg_u32 s3, 1
	s_cbranch_scc1 .LBB15_7
; %bb.1:
	v_sub_u32_e32 v1, 0x1ffe, v0
	v_lshrrev_b32_e32 v1, 1, v1
	v_add_u32_e32 v2, 1, v1
	v_lshlrev_b32_e32 v4, 2, v0
	v_and_b32_e32 v3, 0x1ff8, v2
	v_add_u32_e32 v6, 64, v4
	s_mov_b32 s6, 0
	s_mov_b64 s[4:5], 0
	v_mov_b32_e32 v5, 0
	s_mov_b32 s7, 0
.LBB15_2:                               ; =>This Inner Loop Header: Depth=1
	s_add_i32 s7, s7, 8
	v_lshl_add_u32 v7, s6, 2, v4
	s_add_i32 s6, s6, 16
	v_add_u32_e32 v8, 64, v6
	v_cmp_eq_u32_e32 vcc, s7, v3
	v_mov_b32_e32 v1, v6
	s_or_b64 s[4:5], vcc, s[4:5]
	v_mov_b32_e32 v6, v8
	ds_write2_b32 v7, v5, v5 offset1:1
	ds_write2_b32 v7, v5, v5 offset0:2 offset1:3
	ds_write2_b32 v7, v5, v5 offset0:4 offset1:5
	ds_write2_b32 v7, v5, v5 offset0:6 offset1:7
	ds_write2_b32 v7, v5, v5 offset0:8 offset1:9
	ds_write2_b32 v7, v5, v5 offset0:10 offset1:11
	ds_write2_b32 v7, v5, v5 offset0:12 offset1:13
	ds_write2_b32 v7, v5, v5 offset0:14 offset1:15
	s_andn2_b64 exec, exec, s[4:5]
	s_cbranch_execnz .LBB15_2
; %bb.3:
	s_or_b64 exec, exec, s[4:5]
	v_and_b32_e32 v2, 7, v2
	v_cmp_ne_u32_e32 vcc, 0, v2
	s_and_saveexec_b64 s[4:5], vcc
	s_cbranch_execz .LBB15_6
; %bb.4:
	v_sub_u32_e32 v2, 0, v2
	s_mov_b64 s[6:7], 0
	v_mov_b32_e32 v3, 0
.LBB15_5:                               ; =>This Inner Loop Header: Depth=1
	v_add_co_u32_e32 v2, vcc, 1, v2
	ds_write2_b32 v1, v3, v3 offset1:1
	s_or_b64 s[6:7], vcc, s[6:7]
	v_add_u32_e32 v1, 8, v1
	s_andn2_b64 exec, exec, s[6:7]
	s_cbranch_execnz .LBB15_5
.LBB15_6:
	s_or_b64 exec, exec, s[4:5]
	v_sub_u32_e32 v2, 0x2000, v0
	v_and_b32_e32 v3, 0x3ffe, v2
	v_add_u32_e32 v1, v0, v3
	v_cmp_ne_u32_e64 s[6:7], v2, v3
	s_and_saveexec_b64 s[4:5], s[6:7]
	s_cbranch_execnz .LBB15_8
	s_branch .LBB15_10
.LBB15_7:
	s_mov_b64 s[6:7], -1
	v_mov_b32_e32 v1, v0
	s_and_saveexec_b64 s[4:5], s[6:7]
	s_cbranch_execz .LBB15_10
.LBB15_8:
	v_lshlrev_b32_e32 v2, 2, v1
	s_lshl_b32 s8, s3, 2
	s_mov_b64 s[6:7], 0
	v_mov_b32_e32 v3, 0
	s_movk_i32 s9, 0x1fff
.LBB15_9:                               ; =>This Inner Loop Header: Depth=1
	v_add_u32_e32 v1, s3, v1
	v_cmp_lt_u32_e32 vcc, s9, v1
	ds_write_b32 v2, v3
	s_or_b64 s[6:7], vcc, s[6:7]
	v_add_u32_e32 v2, s8, v2
	s_andn2_b64 exec, exec, s[6:7]
	s_cbranch_execnz .LBB15_9
.LBB15_10:
	s_or_b64 exec, exec, s[4:5]
	s_load_dwordx2 s[4:5], s[0:1], 0x18
	s_waitcnt lgkmcnt(0)
	s_barrier
	s_cmp_lt_i32 s4, 1
	s_cbranch_scc1 .LBB15_13
; %bb.11:
	s_load_dwordx2 s[6:7], s[0:1], 0x0
	v_and_b32_e32 v1, 63, v0
	v_lshlrev_b32_e32 v1, 2, v1
	s_waitcnt lgkmcnt(0)
	global_load_dword v2, v1, s[6:7]
	v_mov_b32_e32 v1, 0
	.p2align	5, , 4
.LBB15_12:                              ; =>This Inner Loop Header: Depth=1
	s_waitcnt vmcnt(0)
	;;#ASMSTART
	ds_read2_b32 v[4:5], v2 offset1:0x80
	;;#ASMEND
	;;#ASMSTART
	ds_read2_b32 v[6:7], v2 offset1:0x80
	;;#ASMEND
	;;#ASMSTART
	ds_read2_b32 v[8:9], v2 offset1:0x80
	;;#ASMEND
	;;#ASMSTART
	ds_read2_b32 v[10:11], v2 offset1:0x80
	;;#ASMEND
	;;#ASMSTART
	ds_read2_b32 v[12:13], v2 offset1:0x80
	;;#ASMEND
	;;#ASMSTART
	ds_read2_b32 v[14:15], v2 offset1:0x80
	;;#ASMEND
	;;#ASMSTART
	ds_read2_b32 v[16:17], v2 offset1:0x80
	;;#ASMEND
	;;#ASMSTART
	ds_read2_b32 v[18:19], v2 offset1:0x80
	;;#ASMEND
	s_add_i32 s4, s4, -1
	;;#ASMSTART
	s_waitcnt lgkmcnt(0)
	;;#ASMEND
	s_cmp_lg_u32 s4, 0
	v_xor_b32_e32 v3, v5, v4
	v_xor_b32_e32 v3, v7, v3
	v_xor_b32_e32 v3, v3, v6
	v_xor_b32_e32 v3, v9, v3
	v_xor_b32_e32 v3, v3, v8
	v_xor_b32_e32 v3, v11, v3
	v_xor_b32_e32 v3, v3, v10
	v_xor_b32_e32 v3, v13, v3
	v_xor_b32_e32 v3, v3, v12
	v_xor_b32_e32 v3, v15, v3
	v_xor_b32_e32 v3, v3, v14
	v_xor_b32_e32 v3, v17, v3
	v_xor_b32_e32 v3, v3, v16
	v_xor_b32_e32 v3, v19, v3
	v_xor_b32_e32 v4, v3, v18
	v_bitop3_b32 v3, v3, s5, v18 bitop3:0x48
	v_xor_b32_e32 v1, v4, v1
	v_add_u32_e32 v2, v3, v2
	s_cbranch_scc1 .LBB15_12
	s_branch .LBB15_14
.LBB15_13:
	v_mov_b32_e32 v1, 0
.LBB15_14:
	s_load_dwordx2 s[0:1], s[0:1], 0x10
	s_mul_i32 s2, s2, s3
	v_add_u32_e32 v2, s2, v0
	v_mov_b32_e32 v3, 0
	s_waitcnt lgkmcnt(0)
	v_lshl_add_u64 v[2:3], v[2:3], 2, s[0:1]
	global_store_dword v[2:3], v1, off
	s_endpgm
.Lfunc_end15:
	.size	_Z5benchILi4ELi128ELi8ELi0ELi0EEvPKiS1_Piii, .Lfunc_end15-_Z5benchILi4ELi128ELi8ELi0ELi0EEvPKiS1_Piii
	.cfi_endproc
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel _Z5benchILi4ELi128ELi8ELi0ELi0EEvPKiS1_Piii
		.amdhsa_group_segment_fixed_size 32768
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size 288
		.amdhsa_user_sgpr_count 2
		.amdhsa_user_sgpr_dispatch_ptr 0
		.amdhsa_user_sgpr_queue_ptr 0
		.amdhsa_user_sgpr_kernarg_segment_ptr 1
		.amdhsa_user_sgpr_dispatch_id 0
		.amdhsa_user_sgpr_kernarg_preload_length 0
		.amdhsa_user_sgpr_kernarg_preload_offset 0
		.amdhsa_user_sgpr_private_segment_size 0
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_enable_private_segment 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 81
		.amdhsa_next_free_sgpr 96
		.amdhsa_accum_offset 20
		.amdhsa_reserve_vcc 1
		.amdhsa_float_round_mode_32 0
		.amdhsa_float_round_mode_16_64 0
		.amdhsa_float_denorm_mode_32 3
		.amdhsa_float_denorm_mode_16_64 3
		.amdhsa_dx10_clamp 1
		.amdhsa_ieee_mode 1
		.amdhsa_fp16_overflow 0
		.amdhsa_tg_split 0
		.amdhsa_exception_fp_ieee_invalid_op 0
		.amdhsa_exception_fp_denorm_src 0
		.amdhsa_exception_fp_ieee_div_zero 0
		.amdhsa_exception_fp_ieee_overflow 0
		.amdhsa_exception_fp_ieee_underflow 0
		.amdhsa_exception_fp_ieee_inexact 0
		.amdhsa_exception_int_div_zero 0
	.end_amdhsa_kernel
	.section	.text._Z5benchILi4ELi128ELi8ELi0ELi0EEvPKiS1_Piii,"axG",@progbits,_Z5benchILi4ELi128ELi8ELi0ELi0EEvPKiS1_Piii,comdat
                                        ; -- End function
	.set .L_Z5benchILi4ELi128ELi8ELi0ELi0EEvPKiS1_Piii.num_vgpr, 20
	.set .L_Z5benchILi4ELi128ELi8ELi0ELi0EEvPKiS1_Piii.num_agpr, 0
	.set .L_Z5benchILi4ELi128ELi8ELi0ELi0EEvPKiS1_Piii.numbered_sgpr, 10
	.set .L_Z5benchILi4ELi128ELi8ELi0ELi0EEvPKiS1_Piii.num_named_barrier, 0
	.set .L_Z5benchILi4ELi128ELi8ELi0ELi0EEvPKiS1_Piii.private_seg_size, 0
	.set .L_Z5benchILi4ELi128ELi8ELi0ELi0EEvPKiS1_Piii.uses_vcc, 1
	.set .L_Z5benchILi4ELi128ELi8ELi0ELi0EEvPKiS1_Piii.uses_flat_scratch, 0
	.set .L_Z5benchILi4ELi128ELi8ELi0ELi0EEvPKiS1_Piii.has_dyn_sized_stack, 0
	.set .L_Z5benchILi4ELi128ELi8ELi0ELi0EEvPKiS1_Piii.has_recursion, 0
	.set .L_Z5benchILi4ELi128ELi8ELi0ELi0EEvPKiS1_Piii.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 704
; TotalNumSgprs: 16
; NumVgprs: 20
; NumAgprs: 0
; TotalNumVgprs: 20
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 32768 bytes/workgroup (compile time only)
; SGPRBlocks: 12
; VGPRBlocks: 10
; NumSGPRsForWavesPerEU: 102
; NumVGPRsForWavesPerEU: 81
; AccumOffset: 20
; Occupancy: 5
; WaveLimiterHint : 0
; COMPUTE_PGM_RSRC2:SCRATCH_EN: 0
; COMPUTE_PGM_RSRC2:USER_SGPR: 2
; COMPUTE_PGM_RSRC2:TRAP_HANDLER: 0
; COMPUTE_PGM_RSRC2:TGID_X_EN: 1
; COMPUTE_PGM_RSRC2:TGID_Y_EN: 0
; COMPUTE_PGM_RSRC2:TGID_Z_EN: 0
; COMPUTE_PGM_RSRC2:TIDIG_COMP_CNT: 0
; COMPUTE_PGM_RSRC3_GFX90A:ACCUM_OFFSET: 4
; COMPUTE_PGM_RSRC3_GFX90A:TG_SPLIT: 0
	.section	.text._Z5benchILi4ELi192ELi1ELi0ELi0EEvPKiS1_Piii,"axG",@progbits,_Z5benchILi4ELi192ELi1ELi0ELi0EEvPKiS1_Piii,comdat
	.protected	_Z5benchILi4ELi192ELi1ELi0ELi0EEvPKiS1_Piii ; -- Begin function _Z5benchILi4ELi192ELi1ELi0ELi0EEvPKiS1_Piii
	.globl	_Z5benchILi4ELi192ELi1ELi0ELi0EEvPKiS1_Piii
	.p2align	8
	.type	_Z5benchILi4ELi192ELi1ELi0ELi0EEvPKiS1_Piii,@function
_Z5benchILi4ELi192ELi1ELi0ELi0EEvPKiS1_Piii: ; @_Z5benchILi4ELi192ELi1ELi0ELi0EEvPKiS1_Piii
	.cfi_startproc
; %bb.0:
	.cfi_escape 0x0f, 0x04, 0x30, 0x36, 0xe9, 0x02 ; CFA is 0 in private_wave aspace
	.cfi_undefined 16
	s_load_dword s3, s[0:1], 0x2c
	s_waitcnt lgkmcnt(0)
	s_and_b32 s3, s3, 0xffff
	s_cmp_lg_u32 s3, 1
	s_cbranch_scc1 .LBB16_7
; %bb.1:
	v_sub_u32_e32 v1, 0x1ffe, v0
	v_lshrrev_b32_e32 v1, 1, v1
	v_add_u32_e32 v2, 1, v1
	v_lshlrev_b32_e32 v4, 2, v0
	v_and_b32_e32 v3, 0x1ff8, v2
	v_add_u32_e32 v6, 64, v4
	s_mov_b32 s6, 0
	s_mov_b64 s[4:5], 0
	v_mov_b32_e32 v5, 0
	s_mov_b32 s7, 0
.LBB16_2:                               ; =>This Inner Loop Header: Depth=1
	s_add_i32 s7, s7, 8
	v_lshl_add_u32 v7, s6, 2, v4
	s_add_i32 s6, s6, 16
	v_add_u32_e32 v8, 64, v6
	v_cmp_eq_u32_e32 vcc, s7, v3
	v_mov_b32_e32 v1, v6
	s_or_b64 s[4:5], vcc, s[4:5]
	v_mov_b32_e32 v6, v8
	ds_write2_b32 v7, v5, v5 offset1:1
	ds_write2_b32 v7, v5, v5 offset0:2 offset1:3
	ds_write2_b32 v7, v5, v5 offset0:4 offset1:5
	ds_write2_b32 v7, v5, v5 offset0:6 offset1:7
	ds_write2_b32 v7, v5, v5 offset0:8 offset1:9
	ds_write2_b32 v7, v5, v5 offset0:10 offset1:11
	ds_write2_b32 v7, v5, v5 offset0:12 offset1:13
	ds_write2_b32 v7, v5, v5 offset0:14 offset1:15
	s_andn2_b64 exec, exec, s[4:5]
	s_cbranch_execnz .LBB16_2
; %bb.3:
	s_or_b64 exec, exec, s[4:5]
	v_and_b32_e32 v2, 7, v2
	v_cmp_ne_u32_e32 vcc, 0, v2
	s_and_saveexec_b64 s[4:5], vcc
	s_cbranch_execz .LBB16_6
; %bb.4:
	v_sub_u32_e32 v2, 0, v2
	s_mov_b64 s[6:7], 0
	v_mov_b32_e32 v3, 0
.LBB16_5:                               ; =>This Inner Loop Header: Depth=1
	v_add_co_u32_e32 v2, vcc, 1, v2
	ds_write2_b32 v1, v3, v3 offset1:1
	s_or_b64 s[6:7], vcc, s[6:7]
	v_add_u32_e32 v1, 8, v1
	s_andn2_b64 exec, exec, s[6:7]
	s_cbranch_execnz .LBB16_5
.LBB16_6:
	s_or_b64 exec, exec, s[4:5]
	v_sub_u32_e32 v2, 0x2000, v0
	v_and_b32_e32 v3, 0x3ffe, v2
	v_add_u32_e32 v1, v0, v3
	v_cmp_ne_u32_e64 s[6:7], v2, v3
	s_and_saveexec_b64 s[4:5], s[6:7]
	s_cbranch_execnz .LBB16_8
	s_branch .LBB16_10
.LBB16_7:
	s_mov_b64 s[6:7], -1
	v_mov_b32_e32 v1, v0
	s_and_saveexec_b64 s[4:5], s[6:7]
	s_cbranch_execz .LBB16_10
.LBB16_8:
	v_lshlrev_b32_e32 v2, 2, v1
	s_lshl_b32 s8, s3, 2
	s_mov_b64 s[6:7], 0
	v_mov_b32_e32 v3, 0
	s_movk_i32 s9, 0x1fff
.LBB16_9:                               ; =>This Inner Loop Header: Depth=1
	v_add_u32_e32 v1, s3, v1
	v_cmp_lt_u32_e32 vcc, s9, v1
	ds_write_b32 v2, v3
	s_or_b64 s[6:7], vcc, s[6:7]
	v_add_u32_e32 v2, s8, v2
	s_andn2_b64 exec, exec, s[6:7]
	s_cbranch_execnz .LBB16_9
.LBB16_10:
	s_or_b64 exec, exec, s[4:5]
	s_load_dwordx2 s[4:5], s[0:1], 0x18
	s_waitcnt lgkmcnt(0)
	s_barrier
	s_cmp_lt_i32 s4, 1
	s_cbranch_scc1 .LBB16_13
; %bb.11:
	s_load_dwordx2 s[6:7], s[0:1], 0x0
	v_and_b32_e32 v1, 63, v0
	v_lshlrev_b32_e32 v1, 2, v1
	s_waitcnt lgkmcnt(0)
	global_load_dword v2, v1, s[6:7]
	v_mov_b32_e32 v1, 0
	.p2align	5, , 4
.LBB16_12:                              ; =>This Inner Loop Header: Depth=1
	s_waitcnt vmcnt(0)
	;;#ASMSTART
	ds_read2_b32 v[4:5], v2 offset1:0xc0
	;;#ASMEND
	s_add_i32 s4, s4, -1
	;;#ASMSTART
	s_waitcnt lgkmcnt(0)
	;;#ASMEND
	s_cmp_lg_u32 s4, 0
	v_xor_b32_e32 v3, v4, v5
	v_bitop3_b32 v4, v4, s5, v5 bitop3:0x48
	v_xor_b32_e32 v1, v3, v1
	v_add_u32_e32 v2, v4, v2
	s_cbranch_scc1 .LBB16_12
	s_branch .LBB16_14
.LBB16_13:
	v_mov_b32_e32 v1, 0
.LBB16_14:
	s_load_dwordx2 s[0:1], s[0:1], 0x10
	s_mul_i32 s2, s2, s3
	v_add_u32_e32 v2, s2, v0
	v_mov_b32_e32 v3, 0
	s_waitcnt lgkmcnt(0)
	v_lshl_add_u64 v[2:3], v[2:3], 2, s[0:1]
	global_store_dword v[2:3], v1, off
	s_endpgm
.Lfunc_end16:
	.size	_Z5benchILi4ELi192ELi1ELi0ELi0EEvPKiS1_Piii, .Lfunc_end16-_Z5benchILi4ELi192ELi1ELi0ELi0EEvPKiS1_Piii
	.cfi_endproc
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel _Z5benchILi4ELi192ELi1ELi0ELi0EEvPKiS1_Piii
		.amdhsa_group_segment_fixed_size 32768
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size 288
		.amdhsa_user_sgpr_count 2
		.amdhsa_user_sgpr_dispatch_ptr 0
		.amdhsa_user_sgpr_queue_ptr 0
		.amdhsa_user_sgpr_kernarg_segment_ptr 1
		.amdhsa_user_sgpr_dispatch_id 0
		.amdhsa_user_sgpr_kernarg_preload_length 0
		.amdhsa_user_sgpr_kernarg_preload_offset 0
		.amdhsa_user_sgpr_private_segment_size 0
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_enable_private_segment 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 81
		.amdhsa_next_free_sgpr 96
		.amdhsa_accum_offset 12
		.amdhsa_reserve_vcc 1
		.amdhsa_float_round_mode_32 0
		.amdhsa_float_round_mode_16_64 0
		.amdhsa_float_denorm_mode_32 3
		.amdhsa_float_denorm_mode_16_64 3
		.amdhsa_dx10_clamp 1
		.amdhsa_ieee_mode 1
		.amdhsa_fp16_overflow 0
		.amdhsa_tg_split 0
		.amdhsa_exception_fp_ieee_invalid_op 0
		.amdhsa_exception_fp_denorm_src 0
		.amdhsa_exception_fp_ieee_div_zero 0
		.amdhsa_exception_fp_ieee_overflow 0
		.amdhsa_exception_fp_ieee_underflow 0
		.amdhsa_exception_fp_ieee_inexact 0
		.amdhsa_exception_int_div_zero 0
	.end_amdhsa_kernel
	.section	.text._Z5benchILi4ELi192ELi1ELi0ELi0EEvPKiS1_Piii,"axG",@progbits,_Z5benchILi4ELi192ELi1ELi0ELi0EEvPKiS1_Piii,comdat
                                        ; -- End function
	.set .L_Z5benchILi4ELi192ELi1ELi0ELi0EEvPKiS1_Piii.num_vgpr, 9
	.set .L_Z5benchILi4ELi192ELi1ELi0ELi0EEvPKiS1_Piii.num_agpr, 0
	.set .L_Z5benchILi4ELi192ELi1ELi0ELi0EEvPKiS1_Piii.numbered_sgpr, 10
	.set .L_Z5benchILi4ELi192ELi1ELi0ELi0EEvPKiS1_Piii.num_named_barrier, 0
	.set .L_Z5benchILi4ELi192ELi1ELi0ELi0EEvPKiS1_Piii.private_seg_size, 0
	.set .L_Z5benchILi4ELi192ELi1ELi0ELi0EEvPKiS1_Piii.uses_vcc, 1
	.set .L_Z5benchILi4ELi192ELi1ELi0ELi0EEvPKiS1_Piii.uses_flat_scratch, 0
	.set .L_Z5benchILi4ELi192ELi1ELi0ELi0EEvPKiS1_Piii.has_dyn_sized_stack, 0
	.set .L_Z5benchILi4ELi192ELi1ELi0ELi0EEvPKiS1_Piii.has_recursion, 0
	.set .L_Z5benchILi4ELi192ELi1ELi0ELi0EEvPKiS1_Piii.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 536
; TotalNumSgprs: 16
; NumVgprs: 9
; NumAgprs: 0
; TotalNumVgprs: 9
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 32768 bytes/workgroup (compile time only)
; SGPRBlocks: 12
; VGPRBlocks: 10
; NumSGPRsForWavesPerEU: 102
; NumVGPRsForWavesPerEU: 81
; AccumOffset: 12
; Occupancy: 5
; WaveLimiterHint : 0
; COMPUTE_PGM_RSRC2:SCRATCH_EN: 0
; COMPUTE_PGM_RSRC2:USER_SGPR: 2
; COMPUTE_PGM_RSRC2:TRAP_HANDLER: 0
; COMPUTE_PGM_RSRC2:TGID_X_EN: 1
; COMPUTE_PGM_RSRC2:TGID_Y_EN: 0
; COMPUTE_PGM_RSRC2:TGID_Z_EN: 0
; COMPUTE_PGM_RSRC2:TIDIG_COMP_CNT: 0
; COMPUTE_PGM_RSRC3_GFX90A:ACCUM_OFFSET: 2
; COMPUTE_PGM_RSRC3_GFX90A:TG_SPLIT: 0
	.section	.text._Z5benchILi4ELi192ELi8ELi0ELi0EEvPKiS1_Piii,"axG",@progbits,_Z5benchILi4ELi192ELi8ELi0ELi0EEvPKiS1_Piii,comdat
	.protected	_Z5benchILi4ELi192ELi8ELi0ELi0EEvPKiS1_Piii ; -- Begin function _Z5benchILi4ELi192ELi8ELi0ELi0EEvPKiS1_Piii
	.globl	_Z5benchILi4ELi192ELi8ELi0ELi0EEvPKiS1_Piii
	.p2align	8
	.type	_Z5benchILi4ELi192ELi8ELi0ELi0EEvPKiS1_Piii,@function
_Z5benchILi4ELi192ELi8ELi0ELi0EEvPKiS1_Piii: ; @_Z5benchILi4ELi192ELi8ELi0ELi0EEvPKiS1_Piii
	.cfi_startproc
; %bb.0:
	.cfi_escape 0x0f, 0x04, 0x30, 0x36, 0xe9, 0x02 ; CFA is 0 in private_wave aspace
	.cfi_undefined 16
	s_load_dword s3, s[0:1], 0x2c
	s_waitcnt lgkmcnt(0)
	s_and_b32 s3, s3, 0xffff
	s_cmp_lg_u32 s3, 1
	s_cbranch_scc1 .LBB17_7
; %bb.1:
	v_sub_u32_e32 v1, 0x1ffe, v0
	v_lshrrev_b32_e32 v1, 1, v1
	v_add_u32_e32 v2, 1, v1
	v_lshlrev_b32_e32 v4, 2, v0
	v_and_b32_e32 v3, 0x1ff8, v2
	v_add_u32_e32 v6, 64, v4
	s_mov_b32 s6, 0
	s_mov_b64 s[4:5], 0
	v_mov_b32_e32 v5, 0
	s_mov_b32 s7, 0
.LBB17_2:                               ; =>This Inner Loop Header: Depth=1
	s_add_i32 s7, s7, 8
	v_lshl_add_u32 v7, s6, 2, v4
	s_add_i32 s6, s6, 16
	v_add_u32_e32 v8, 64, v6
	v_cmp_eq_u32_e32 vcc, s7, v3
	v_mov_b32_e32 v1, v6
	s_or_b64 s[4:5], vcc, s[4:5]
	v_mov_b32_e32 v6, v8
	ds_write2_b32 v7, v5, v5 offset1:1
	ds_write2_b32 v7, v5, v5 offset0:2 offset1:3
	ds_write2_b32 v7, v5, v5 offset0:4 offset1:5
	ds_write2_b32 v7, v5, v5 offset0:6 offset1:7
	ds_write2_b32 v7, v5, v5 offset0:8 offset1:9
	ds_write2_b32 v7, v5, v5 offset0:10 offset1:11
	ds_write2_b32 v7, v5, v5 offset0:12 offset1:13
	ds_write2_b32 v7, v5, v5 offset0:14 offset1:15
	s_andn2_b64 exec, exec, s[4:5]
	s_cbranch_execnz .LBB17_2
; %bb.3:
	s_or_b64 exec, exec, s[4:5]
	v_and_b32_e32 v2, 7, v2
	v_cmp_ne_u32_e32 vcc, 0, v2
	s_and_saveexec_b64 s[4:5], vcc
	s_cbranch_execz .LBB17_6
; %bb.4:
	v_sub_u32_e32 v2, 0, v2
	s_mov_b64 s[6:7], 0
	v_mov_b32_e32 v3, 0
.LBB17_5:                               ; =>This Inner Loop Header: Depth=1
	v_add_co_u32_e32 v2, vcc, 1, v2
	ds_write2_b32 v1, v3, v3 offset1:1
	s_or_b64 s[6:7], vcc, s[6:7]
	v_add_u32_e32 v1, 8, v1
	s_andn2_b64 exec, exec, s[6:7]
	s_cbranch_execnz .LBB17_5
.LBB17_6:
	s_or_b64 exec, exec, s[4:5]
	v_sub_u32_e32 v2, 0x2000, v0
	v_and_b32_e32 v3, 0x3ffe, v2
	v_add_u32_e32 v1, v0, v3
	v_cmp_ne_u32_e64 s[6:7], v2, v3
	s_and_saveexec_b64 s[4:5], s[6:7]
	s_cbranch_execnz .LBB17_8
	s_branch .LBB17_10
.LBB17_7:
	s_mov_b64 s[6:7], -1
	v_mov_b32_e32 v1, v0
	s_and_saveexec_b64 s[4:5], s[6:7]
	s_cbranch_execz .LBB17_10
.LBB17_8:
	v_lshlrev_b32_e32 v2, 2, v1
	s_lshl_b32 s8, s3, 2
	s_mov_b64 s[6:7], 0
	v_mov_b32_e32 v3, 0
	s_movk_i32 s9, 0x1fff
.LBB17_9:                               ; =>This Inner Loop Header: Depth=1
	v_add_u32_e32 v1, s3, v1
	v_cmp_lt_u32_e32 vcc, s9, v1
	ds_write_b32 v2, v3
	s_or_b64 s[6:7], vcc, s[6:7]
	v_add_u32_e32 v2, s8, v2
	s_andn2_b64 exec, exec, s[6:7]
	s_cbranch_execnz .LBB17_9
.LBB17_10:
	s_or_b64 exec, exec, s[4:5]
	s_load_dwordx2 s[4:5], s[0:1], 0x18
	s_waitcnt lgkmcnt(0)
	s_barrier
	s_cmp_lt_i32 s4, 1
	s_cbranch_scc1 .LBB17_13
; %bb.11:
	s_load_dwordx2 s[6:7], s[0:1], 0x0
	v_and_b32_e32 v1, 63, v0
	v_lshlrev_b32_e32 v1, 2, v1
	s_waitcnt lgkmcnt(0)
	global_load_dword v2, v1, s[6:7]
	v_mov_b32_e32 v1, 0
	.p2align	5, , 4
.LBB17_12:                              ; =>This Inner Loop Header: Depth=1
	s_waitcnt vmcnt(0)
	;;#ASMSTART
	ds_read2_b32 v[4:5], v2 offset1:0xc0
	;;#ASMEND
	;;#ASMSTART
	ds_read2_b32 v[6:7], v2 offset1:0xc0
	;;#ASMEND
	;;#ASMSTART
	ds_read2_b32 v[8:9], v2 offset1:0xc0
	;;#ASMEND
	;;#ASMSTART
	ds_read2_b32 v[10:11], v2 offset1:0xc0
	;;#ASMEND
	;;#ASMSTART
	ds_read2_b32 v[12:13], v2 offset1:0xc0
	;;#ASMEND
	;;#ASMSTART
	ds_read2_b32 v[14:15], v2 offset1:0xc0
	;;#ASMEND
	;;#ASMSTART
	ds_read2_b32 v[16:17], v2 offset1:0xc0
	;;#ASMEND
	;;#ASMSTART
	ds_read2_b32 v[18:19], v2 offset1:0xc0
	;;#ASMEND
	s_add_i32 s4, s4, -1
	;;#ASMSTART
	s_waitcnt lgkmcnt(0)
	;;#ASMEND
	s_cmp_lg_u32 s4, 0
	v_xor_b32_e32 v3, v5, v4
	v_xor_b32_e32 v3, v7, v3
	v_xor_b32_e32 v3, v3, v6
	v_xor_b32_e32 v3, v9, v3
	v_xor_b32_e32 v3, v3, v8
	v_xor_b32_e32 v3, v11, v3
	v_xor_b32_e32 v3, v3, v10
	v_xor_b32_e32 v3, v13, v3
	v_xor_b32_e32 v3, v3, v12
	v_xor_b32_e32 v3, v15, v3
	v_xor_b32_e32 v3, v3, v14
	v_xor_b32_e32 v3, v17, v3
	v_xor_b32_e32 v3, v3, v16
	v_xor_b32_e32 v3, v19, v3
	v_xor_b32_e32 v4, v3, v18
	v_bitop3_b32 v3, v3, s5, v18 bitop3:0x48
	v_xor_b32_e32 v1, v4, v1
	v_add_u32_e32 v2, v3, v2
	s_cbranch_scc1 .LBB17_12
	s_branch .LBB17_14
.LBB17_13:
	v_mov_b32_e32 v1, 0
.LBB17_14:
	s_load_dwordx2 s[0:1], s[0:1], 0x10
	s_mul_i32 s2, s2, s3
	v_add_u32_e32 v2, s2, v0
	v_mov_b32_e32 v3, 0
	s_waitcnt lgkmcnt(0)
	v_lshl_add_u64 v[2:3], v[2:3], 2, s[0:1]
	global_store_dword v[2:3], v1, off
	s_endpgm
.Lfunc_end17:
	.size	_Z5benchILi4ELi192ELi8ELi0ELi0EEvPKiS1_Piii, .Lfunc_end17-_Z5benchILi4ELi192ELi8ELi0ELi0EEvPKiS1_Piii
	.cfi_endproc
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel _Z5benchILi4ELi192ELi8ELi0ELi0EEvPKiS1_Piii
		.amdhsa_group_segment_fixed_size 32768
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size 288
		.amdhsa_user_sgpr_count 2
		.amdhsa_user_sgpr_dispatch_ptr 0
		.amdhsa_user_sgpr_queue_ptr 0
		.amdhsa_user_sgpr_kernarg_segment_ptr 1
		.amdhsa_user_sgpr_dispatch_id 0
		.amdhsa_user_sgpr_kernarg_preload_length 0
		.amdhsa_user_sgpr_kernarg_preload_offset 0
		.amdhsa_user_sgpr_private_segment_size 0
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_enable_private_segment 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 81
		.amdhsa_next_free_sgpr 96
		.amdhsa_accum_offset 20
		.amdhsa_reserve_vcc 1
		.amdhsa_float_round_mode_32 0
		.amdhsa_float_round_mode_16_64 0
		.amdhsa_float_denorm_mode_32 3
		.amdhsa_float_denorm_mode_16_64 3
		.amdhsa_dx10_clamp 1
		.amdhsa_ieee_mode 1
		.amdhsa_fp16_overflow 0
		.amdhsa_tg_split 0
		.amdhsa_exception_fp_ieee_invalid_op 0
		.amdhsa_exception_fp_denorm_src 0
		.amdhsa_exception_fp_ieee_div_zero 0
		.amdhsa_exception_fp_ieee_overflow 0
		.amdhsa_exception_fp_ieee_underflow 0
		.amdhsa_exception_fp_ieee_inexact 0
		.amdhsa_exception_int_div_zero 0
	.end_amdhsa_kernel
	.section	.text._Z5benchILi4ELi192ELi8ELi0ELi0EEvPKiS1_Piii,"axG",@progbits,_Z5benchILi4ELi192ELi8ELi0ELi0EEvPKiS1_Piii,comdat
                                        ; -- End function
	.set .L_Z5benchILi4ELi192ELi8ELi0ELi0EEvPKiS1_Piii.num_vgpr, 20
	.set .L_Z5benchILi4ELi192ELi8ELi0ELi0EEvPKiS1_Piii.num_agpr, 0
	.set .L_Z5benchILi4ELi192ELi8ELi0ELi0EEvPKiS1_Piii.numbered_sgpr, 10
	.set .L_Z5benchILi4ELi192ELi8ELi0ELi0EEvPKiS1_Piii.num_named_barrier, 0
	.set .L_Z5benchILi4ELi192ELi8ELi0ELi0EEvPKiS1_Piii.private_seg_size, 0
	.set .L_Z5benchILi4ELi192ELi8ELi0ELi0EEvPKiS1_Piii.uses_vcc, 1
	.set .L_Z5benchILi4ELi192ELi8ELi0ELi0EEvPKiS1_Piii.uses_flat_scratch, 0
	.set .L_Z5benchILi4ELi192ELi8ELi0ELi0EEvPKiS1_Piii.has_dyn_sized_stack, 0
	.set .L_Z5benchILi4ELi192ELi8ELi0ELi0EEvPKiS1_Piii.has_recursion, 0
	.set .L_Z5benchILi4ELi192ELi8ELi0ELi0EEvPKiS1_Piii.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 704
; TotalNumSgprs: 16
; NumVgprs: 20
; NumAgprs: 0
; TotalNumVgprs: 20
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 32768 bytes/workgroup (compile time only)
; SGPRBlocks: 12
; VGPRBlocks: 10
; NumSGPRsForWavesPerEU: 102
; NumVGPRsForWavesPerEU: 81
; AccumOffset: 20
; Occupancy: 5
; WaveLimiterHint : 0
; COMPUTE_PGM_RSRC2:SCRATCH_EN: 0
; COMPUTE_PGM_RSRC2:USER_SGPR: 2
; COMPUTE_PGM_RSRC2:TRAP_HANDLER: 0
; COMPUTE_PGM_RSRC2:TGID_X_EN: 1
; COMPUTE_PGM_RSRC2:TGID_Y_EN: 0
; COMPUTE_PGM_RSRC2:TGID_Z_EN: 0
; COMPUTE_PGM_RSRC2:TIDIG_COMP_CNT: 0
; COMPUTE_PGM_RSRC3_GFX90A:ACCUM_OFFSET: 4
; COMPUTE_PGM_RSRC3_GFX90A:TG_SPLIT: 0
	.section	.text._Z5benchILi5ELi1ELi1ELi0ELi0EEvPKiS1_Piii,"axG",@progbits,_Z5benchILi5ELi1ELi1ELi0ELi0EEvPKiS1_Piii,comdat
	.protected	_Z5benchILi5ELi1ELi1ELi0ELi0EEvPKiS1_Piii ; -- Begin function _Z5benchILi5ELi1ELi1ELi0ELi0EEvPKiS1_Piii
	.globl	_Z5benchILi5ELi1ELi1ELi0ELi0EEvPKiS1_Piii
	.p2align	8
	.type	_Z5benchILi5ELi1ELi1ELi0ELi0EEvPKiS1_Piii,@function
_Z5benchILi5ELi1ELi1ELi0ELi0EEvPKiS1_Piii: ; @_Z5benchILi5ELi1ELi1ELi0ELi0EEvPKiS1_Piii
	.cfi_startproc
; %bb.0:
	.cfi_escape 0x0f, 0x04, 0x30, 0x36, 0xe9, 0x02 ; CFA is 0 in private_wave aspace
	.cfi_undefined 16
	s_load_dword s3, s[0:1], 0x2c
	s_waitcnt lgkmcnt(0)
	s_and_b32 s3, s3, 0xffff
	s_cmp_lg_u32 s3, 1
	s_cbranch_scc1 .LBB18_7
; %bb.1:
	v_sub_u32_e32 v1, 0x1ffe, v0
	v_lshrrev_b32_e32 v1, 1, v1
	v_add_u32_e32 v2, 1, v1
	v_lshlrev_b32_e32 v4, 2, v0
	v_and_b32_e32 v3, 0x1ff8, v2
	v_add_u32_e32 v6, 64, v4
	s_mov_b32 s6, 0
	s_mov_b64 s[4:5], 0
	v_mov_b32_e32 v5, 0
	s_mov_b32 s7, 0
.LBB18_2:                               ; =>This Inner Loop Header: Depth=1
	s_add_i32 s7, s7, 8
	v_lshl_add_u32 v7, s6, 2, v4
	s_add_i32 s6, s6, 16
	v_add_u32_e32 v8, 64, v6
	v_cmp_eq_u32_e32 vcc, s7, v3
	v_mov_b32_e32 v1, v6
	s_or_b64 s[4:5], vcc, s[4:5]
	v_mov_b32_e32 v6, v8
	ds_write2_b32 v7, v5, v5 offset1:1
	ds_write2_b32 v7, v5, v5 offset0:2 offset1:3
	ds_write2_b32 v7, v5, v5 offset0:4 offset1:5
	ds_write2_b32 v7, v5, v5 offset0:6 offset1:7
	ds_write2_b32 v7, v5, v5 offset0:8 offset1:9
	ds_write2_b32 v7, v5, v5 offset0:10 offset1:11
	ds_write2_b32 v7, v5, v5 offset0:12 offset1:13
	ds_write2_b32 v7, v5, v5 offset0:14 offset1:15
	s_andn2_b64 exec, exec, s[4:5]
	s_cbranch_execnz .LBB18_2
; %bb.3:
	s_or_b64 exec, exec, s[4:5]
	v_and_b32_e32 v2, 7, v2
	v_cmp_ne_u32_e32 vcc, 0, v2
	s_and_saveexec_b64 s[4:5], vcc
	s_cbranch_execz .LBB18_6
; %bb.4:
	v_sub_u32_e32 v2, 0, v2
	s_mov_b64 s[6:7], 0
	v_mov_b32_e32 v3, 0
.LBB18_5:                               ; =>This Inner Loop Header: Depth=1
	v_add_co_u32_e32 v2, vcc, 1, v2
	ds_write2_b32 v1, v3, v3 offset1:1
	s_or_b64 s[6:7], vcc, s[6:7]
	v_add_u32_e32 v1, 8, v1
	s_andn2_b64 exec, exec, s[6:7]
	s_cbranch_execnz .LBB18_5
.LBB18_6:
	s_or_b64 exec, exec, s[4:5]
	v_sub_u32_e32 v2, 0x2000, v0
	v_and_b32_e32 v3, 0x3ffe, v2
	v_add_u32_e32 v1, v0, v3
	v_cmp_ne_u32_e64 s[6:7], v2, v3
	s_and_saveexec_b64 s[4:5], s[6:7]
	s_cbranch_execnz .LBB18_8
	s_branch .LBB18_10
.LBB18_7:
	s_mov_b64 s[6:7], -1
	v_mov_b32_e32 v1, v0
	s_and_saveexec_b64 s[4:5], s[6:7]
	s_cbranch_execz .LBB18_10
.LBB18_8:
	v_lshlrev_b32_e32 v2, 2, v1
	s_lshl_b32 s8, s3, 2
	s_mov_b64 s[6:7], 0
	v_mov_b32_e32 v3, 0
	s_movk_i32 s9, 0x1fff
.LBB18_9:                               ; =>This Inner Loop Header: Depth=1
	v_add_u32_e32 v1, s3, v1
	v_cmp_lt_u32_e32 vcc, s9, v1
	ds_write_b32 v2, v3
	s_or_b64 s[6:7], vcc, s[6:7]
	v_add_u32_e32 v2, s8, v2
	s_andn2_b64 exec, exec, s[6:7]
	s_cbranch_execnz .LBB18_9
.LBB18_10:
	s_or_b64 exec, exec, s[4:5]
	s_load_dwordx2 s[4:5], s[0:1], 0x18
	s_waitcnt lgkmcnt(0)
	s_barrier
	s_cmp_lt_i32 s4, 1
	s_cbranch_scc1 .LBB18_13
; %bb.11:
	s_load_dwordx2 s[6:7], s[0:1], 0x0
	v_and_b32_e32 v1, 63, v0
	v_lshlrev_b32_e32 v1, 2, v1
	s_waitcnt lgkmcnt(0)
	global_load_dword v2, v1, s[6:7]
	v_mov_b32_e32 v1, 0
	.p2align	5, , 4
.LBB18_12:                              ; =>This Inner Loop Header: Depth=1
	s_waitcnt vmcnt(0)
	;;#ASMSTART
	ds_read2_b64 v[4:7], v2 offset1:1
	;;#ASMEND
	s_add_i32 s4, s4, -1
	;;#ASMSTART
	s_waitcnt lgkmcnt(0)
	;;#ASMEND
	s_cmp_lg_u32 s4, 0
	v_xor_b32_e32 v3, v4, v7
	v_bitop3_b32 v4, v4, s5, v7 bitop3:0x48
	v_xor_b32_e32 v1, v3, v1
	v_add_u32_e32 v2, v4, v2
	s_cbranch_scc1 .LBB18_12
	s_branch .LBB18_14
.LBB18_13:
	v_mov_b32_e32 v1, 0
.LBB18_14:
	s_load_dwordx2 s[0:1], s[0:1], 0x10
	s_mul_i32 s2, s2, s3
	v_add_u32_e32 v2, s2, v0
	v_mov_b32_e32 v3, 0
	s_waitcnt lgkmcnt(0)
	v_lshl_add_u64 v[2:3], v[2:3], 2, s[0:1]
	global_store_dword v[2:3], v1, off
	s_endpgm
.Lfunc_end18:
	.size	_Z5benchILi5ELi1ELi1ELi0ELi0EEvPKiS1_Piii, .Lfunc_end18-_Z5benchILi5ELi1ELi1ELi0ELi0EEvPKiS1_Piii
	.cfi_endproc
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel _Z5benchILi5ELi1ELi1ELi0ELi0EEvPKiS1_Piii
		.amdhsa_group_segment_fixed_size 32768
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size 288
		.amdhsa_user_sgpr_count 2
		.amdhsa_user_sgpr_dispatch_ptr 0
		.amdhsa_user_sgpr_queue_ptr 0
		.amdhsa_user_sgpr_kernarg_segment_ptr 1
		.amdhsa_user_sgpr_dispatch_id 0
		.amdhsa_user_sgpr_kernarg_preload_length 0
		.amdhsa_user_sgpr_kernarg_preload_offset 0
		.amdhsa_user_sgpr_private_segment_size 0
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_enable_private_segment 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 81
		.amdhsa_next_free_sgpr 96
		.amdhsa_accum_offset 12
		.amdhsa_reserve_vcc 1
		.amdhsa_float_round_mode_32 0
		.amdhsa_float_round_mode_16_64 0
		.amdhsa_float_denorm_mode_32 3
		.amdhsa_float_denorm_mode_16_64 3
		.amdhsa_dx10_clamp 1
		.amdhsa_ieee_mode 1
		.amdhsa_fp16_overflow 0
		.amdhsa_tg_split 0
		.amdhsa_exception_fp_ieee_invalid_op 0
		.amdhsa_exception_fp_denorm_src 0
		.amdhsa_exception_fp_ieee_div_zero 0
		.amdhsa_exception_fp_ieee_overflow 0
		.amdhsa_exception_fp_ieee_underflow 0
		.amdhsa_exception_fp_ieee_inexact 0
		.amdhsa_exception_int_div_zero 0
	.end_amdhsa_kernel
	.section	.text._Z5benchILi5ELi1ELi1ELi0ELi0EEvPKiS1_Piii,"axG",@progbits,_Z5benchILi5ELi1ELi1ELi0ELi0EEvPKiS1_Piii,comdat
                                        ; -- End function
	.set .L_Z5benchILi5ELi1ELi1ELi0ELi0EEvPKiS1_Piii.num_vgpr, 9
	.set .L_Z5benchILi5ELi1ELi1ELi0ELi0EEvPKiS1_Piii.num_agpr, 0
	.set .L_Z5benchILi5ELi1ELi1ELi0ELi0EEvPKiS1_Piii.numbered_sgpr, 10
	.set .L_Z5benchILi5ELi1ELi1ELi0ELi0EEvPKiS1_Piii.num_named_barrier, 0
	.set .L_Z5benchILi5ELi1ELi1ELi0ELi0EEvPKiS1_Piii.private_seg_size, 0
	.set .L_Z5benchILi5ELi1ELi1ELi0ELi0EEvPKiS1_Piii.uses_vcc, 1
	.set .L_Z5benchILi5ELi1ELi1ELi0ELi0EEvPKiS1_Piii.uses_flat_scratch, 0
	.set .L_Z5benchILi5ELi1ELi1ELi0ELi0EEvPKiS1_Piii.has_dyn_sized_stack, 0
	.set .L_Z5benchILi5ELi1ELi1ELi0ELi0EEvPKiS1_Piii.has_recursion, 0
	.set .L_Z5benchILi5ELi1ELi1ELi0ELi0EEvPKiS1_Piii.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 536
; TotalNumSgprs: 16
; NumVgprs: 9
; NumAgprs: 0
; TotalNumVgprs: 9
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 32768 bytes/workgroup (compile time only)
; SGPRBlocks: 12
; VGPRBlocks: 10
; NumSGPRsForWavesPerEU: 102
; NumVGPRsForWavesPerEU: 81
; AccumOffset: 12
; Occupancy: 5
; WaveLimiterHint : 0
; COMPUTE_PGM_RSRC2:SCRATCH_EN: 0
; COMPUTE_PGM_RSRC2:USER_SGPR: 2
; COMPUTE_PGM_RSRC2:TRAP_HANDLER: 0
; COMPUTE_PGM_RSRC2:TGID_X_EN: 1
; COMPUTE_PGM_RSRC2:TGID_Y_EN: 0
; COMPUTE_PGM_RSRC2:TGID_Z_EN: 0
; COMPUTE_PGM_RSRC2:TIDIG_COMP_CNT: 0
; COMPUTE_PGM_RSRC3_GFX90A:ACCUM_OFFSET: 2
; COMPUTE_PGM_RSRC3_GFX90A:TG_SPLIT: 0
	.section	.text._Z5benchILi5ELi1ELi8ELi0ELi0EEvPKiS1_Piii,"axG",@progbits,_Z5benchILi5ELi1ELi8ELi0ELi0EEvPKiS1_Piii,comdat
	.protected	_Z5benchILi5ELi1ELi8ELi0ELi0EEvPKiS1_Piii ; -- Begin function _Z5benchILi5ELi1ELi8ELi0ELi0EEvPKiS1_Piii
	.globl	_Z5benchILi5ELi1ELi8ELi0ELi0EEvPKiS1_Piii
	.p2align	8
	.type	_Z5benchILi5ELi1ELi8ELi0ELi0EEvPKiS1_Piii,@function
_Z5benchILi5ELi1ELi8ELi0ELi0EEvPKiS1_Piii: ; @_Z5benchILi5ELi1ELi8ELi0ELi0EEvPKiS1_Piii
	.cfi_startproc
; %bb.0:
	.cfi_escape 0x0f, 0x04, 0x30, 0x36, 0xe9, 0x02 ; CFA is 0 in private_wave aspace
	.cfi_undefined 16
	s_load_dword s3, s[0:1], 0x2c
	s_waitcnt lgkmcnt(0)
	s_and_b32 s3, s3, 0xffff
	s_cmp_lg_u32 s3, 1
	s_cbranch_scc1 .LBB19_7
; %bb.1:
	v_sub_u32_e32 v1, 0x1ffe, v0
	v_lshrrev_b32_e32 v1, 1, v1
	v_add_u32_e32 v2, 1, v1
	v_lshlrev_b32_e32 v4, 2, v0
	v_and_b32_e32 v3, 0x1ff8, v2
	v_add_u32_e32 v6, 64, v4
	s_mov_b32 s6, 0
	s_mov_b64 s[4:5], 0
	v_mov_b32_e32 v5, 0
	s_mov_b32 s7, 0
.LBB19_2:                               ; =>This Inner Loop Header: Depth=1
	s_add_i32 s7, s7, 8
	v_lshl_add_u32 v7, s6, 2, v4
	s_add_i32 s6, s6, 16
	v_add_u32_e32 v8, 64, v6
	v_cmp_eq_u32_e32 vcc, s7, v3
	v_mov_b32_e32 v1, v6
	s_or_b64 s[4:5], vcc, s[4:5]
	v_mov_b32_e32 v6, v8
	ds_write2_b32 v7, v5, v5 offset1:1
	ds_write2_b32 v7, v5, v5 offset0:2 offset1:3
	ds_write2_b32 v7, v5, v5 offset0:4 offset1:5
	ds_write2_b32 v7, v5, v5 offset0:6 offset1:7
	ds_write2_b32 v7, v5, v5 offset0:8 offset1:9
	ds_write2_b32 v7, v5, v5 offset0:10 offset1:11
	ds_write2_b32 v7, v5, v5 offset0:12 offset1:13
	ds_write2_b32 v7, v5, v5 offset0:14 offset1:15
	s_andn2_b64 exec, exec, s[4:5]
	s_cbranch_execnz .LBB19_2
; %bb.3:
	s_or_b64 exec, exec, s[4:5]
	v_and_b32_e32 v2, 7, v2
	v_cmp_ne_u32_e32 vcc, 0, v2
	s_and_saveexec_b64 s[4:5], vcc
	s_cbranch_execz .LBB19_6
; %bb.4:
	v_sub_u32_e32 v2, 0, v2
	s_mov_b64 s[6:7], 0
	v_mov_b32_e32 v3, 0
.LBB19_5:                               ; =>This Inner Loop Header: Depth=1
	v_add_co_u32_e32 v2, vcc, 1, v2
	ds_write2_b32 v1, v3, v3 offset1:1
	s_or_b64 s[6:7], vcc, s[6:7]
	v_add_u32_e32 v1, 8, v1
	s_andn2_b64 exec, exec, s[6:7]
	s_cbranch_execnz .LBB19_5
.LBB19_6:
	s_or_b64 exec, exec, s[4:5]
	v_sub_u32_e32 v2, 0x2000, v0
	v_and_b32_e32 v3, 0x3ffe, v2
	v_add_u32_e32 v1, v0, v3
	v_cmp_ne_u32_e64 s[6:7], v2, v3
	s_and_saveexec_b64 s[4:5], s[6:7]
	s_cbranch_execnz .LBB19_8
	s_branch .LBB19_10
.LBB19_7:
	s_mov_b64 s[6:7], -1
	v_mov_b32_e32 v1, v0
	s_and_saveexec_b64 s[4:5], s[6:7]
	s_cbranch_execz .LBB19_10
.LBB19_8:
	v_lshlrev_b32_e32 v2, 2, v1
	s_lshl_b32 s8, s3, 2
	s_mov_b64 s[6:7], 0
	v_mov_b32_e32 v3, 0
	s_movk_i32 s9, 0x1fff
.LBB19_9:                               ; =>This Inner Loop Header: Depth=1
	v_add_u32_e32 v1, s3, v1
	v_cmp_lt_u32_e32 vcc, s9, v1
	ds_write_b32 v2, v3
	s_or_b64 s[6:7], vcc, s[6:7]
	v_add_u32_e32 v2, s8, v2
	s_andn2_b64 exec, exec, s[6:7]
	s_cbranch_execnz .LBB19_9
.LBB19_10:
	s_or_b64 exec, exec, s[4:5]
	s_load_dwordx2 s[4:5], s[0:1], 0x18
	s_waitcnt lgkmcnt(0)
	s_barrier
	s_cmp_lt_i32 s4, 1
	s_cbranch_scc1 .LBB19_13
; %bb.11:
	s_load_dwordx2 s[6:7], s[0:1], 0x0
	v_and_b32_e32 v1, 63, v0
	v_lshlrev_b32_e32 v1, 2, v1
	s_waitcnt lgkmcnt(0)
	global_load_dword v2, v1, s[6:7]
	v_mov_b32_e32 v1, 0
	.p2align	5, , 4
.LBB19_12:                              ; =>This Inner Loop Header: Depth=1
	s_waitcnt vmcnt(0)
	;;#ASMSTART
	ds_read2_b64 v[4:7], v2 offset1:1
	;;#ASMEND
	;;#ASMSTART
	ds_read2_b64 v[8:11], v2 offset1:1
	;;#ASMEND
	;;#ASMSTART
	ds_read2_b64 v[12:15], v2 offset1:1
	;;#ASMEND
	;;#ASMSTART
	ds_read2_b64 v[16:19], v2 offset1:1
	;;#ASMEND
	;;#ASMSTART
	ds_read2_b64 v[20:23], v2 offset1:1
	;;#ASMEND
	;;#ASMSTART
	ds_read2_b64 v[24:27], v2 offset1:1
	;;#ASMEND
	;;#ASMSTART
	ds_read2_b64 v[28:31], v2 offset1:1
	;;#ASMEND
	;;#ASMSTART
	ds_read2_b64 v[32:35], v2 offset1:1
	;;#ASMEND
	s_add_i32 s4, s4, -1
	;;#ASMSTART
	s_waitcnt lgkmcnt(0)
	;;#ASMEND
	s_cmp_lg_u32 s4, 0
	v_xor_b32_e32 v3, v7, v4
	v_xor_b32_e32 v3, v11, v3
	v_xor_b32_e32 v3, v3, v8
	v_xor_b32_e32 v3, v15, v3
	v_xor_b32_e32 v3, v3, v12
	v_xor_b32_e32 v3, v19, v3
	v_xor_b32_e32 v3, v3, v16
	v_xor_b32_e32 v3, v23, v3
	v_xor_b32_e32 v3, v3, v20
	v_xor_b32_e32 v3, v27, v3
	v_xor_b32_e32 v3, v3, v24
	v_xor_b32_e32 v3, v31, v3
	v_xor_b32_e32 v3, v3, v28
	v_xor_b32_e32 v3, v35, v3
	v_xor_b32_e32 v4, v3, v32
	v_bitop3_b32 v3, v3, s5, v32 bitop3:0x48
	v_xor_b32_e32 v1, v4, v1
	v_add_u32_e32 v2, v3, v2
	s_cbranch_scc1 .LBB19_12
	s_branch .LBB19_14
.LBB19_13:
	v_mov_b32_e32 v1, 0
.LBB19_14:
	s_load_dwordx2 s[0:1], s[0:1], 0x10
	s_mul_i32 s2, s2, s3
	v_add_u32_e32 v2, s2, v0
	v_mov_b32_e32 v3, 0
	s_waitcnt lgkmcnt(0)
	v_lshl_add_u64 v[2:3], v[2:3], 2, s[0:1]
	global_store_dword v[2:3], v1, off
	s_endpgm
.Lfunc_end19:
	.size	_Z5benchILi5ELi1ELi8ELi0ELi0EEvPKiS1_Piii, .Lfunc_end19-_Z5benchILi5ELi1ELi8ELi0ELi0EEvPKiS1_Piii
	.cfi_endproc
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel _Z5benchILi5ELi1ELi8ELi0ELi0EEvPKiS1_Piii
		.amdhsa_group_segment_fixed_size 32768
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size 288
		.amdhsa_user_sgpr_count 2
		.amdhsa_user_sgpr_dispatch_ptr 0
		.amdhsa_user_sgpr_queue_ptr 0
		.amdhsa_user_sgpr_kernarg_segment_ptr 1
		.amdhsa_user_sgpr_dispatch_id 0
		.amdhsa_user_sgpr_kernarg_preload_length 0
		.amdhsa_user_sgpr_kernarg_preload_offset 0
		.amdhsa_user_sgpr_private_segment_size 0
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_enable_private_segment 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 81
		.amdhsa_next_free_sgpr 96
		.amdhsa_accum_offset 36
		.amdhsa_reserve_vcc 1
		.amdhsa_float_round_mode_32 0
		.amdhsa_float_round_mode_16_64 0
		.amdhsa_float_denorm_mode_32 3
		.amdhsa_float_denorm_mode_16_64 3
		.amdhsa_dx10_clamp 1
		.amdhsa_ieee_mode 1
		.amdhsa_fp16_overflow 0
		.amdhsa_tg_split 0
		.amdhsa_exception_fp_ieee_invalid_op 0
		.amdhsa_exception_fp_denorm_src 0
		.amdhsa_exception_fp_ieee_div_zero 0
		.amdhsa_exception_fp_ieee_overflow 0
		.amdhsa_exception_fp_ieee_underflow 0
		.amdhsa_exception_fp_ieee_inexact 0
		.amdhsa_exception_int_div_zero 0
	.end_amdhsa_kernel
	.section	.text._Z5benchILi5ELi1ELi8ELi0ELi0EEvPKiS1_Piii,"axG",@progbits,_Z5benchILi5ELi1ELi8ELi0ELi0EEvPKiS1_Piii,comdat
                                        ; -- End function
	.set .L_Z5benchILi5ELi1ELi8ELi0ELi0EEvPKiS1_Piii.num_vgpr, 36
	.set .L_Z5benchILi5ELi1ELi8ELi0ELi0EEvPKiS1_Piii.num_agpr, 0
	.set .L_Z5benchILi5ELi1ELi8ELi0ELi0EEvPKiS1_Piii.numbered_sgpr, 10
	.set .L_Z5benchILi5ELi1ELi8ELi0ELi0EEvPKiS1_Piii.num_named_barrier, 0
	.set .L_Z5benchILi5ELi1ELi8ELi0ELi0EEvPKiS1_Piii.private_seg_size, 0
	.set .L_Z5benchILi5ELi1ELi8ELi0ELi0EEvPKiS1_Piii.uses_vcc, 1
	.set .L_Z5benchILi5ELi1ELi8ELi0ELi0EEvPKiS1_Piii.uses_flat_scratch, 0
	.set .L_Z5benchILi5ELi1ELi8ELi0ELi0EEvPKiS1_Piii.has_dyn_sized_stack, 0
	.set .L_Z5benchILi5ELi1ELi8ELi0ELi0EEvPKiS1_Piii.has_recursion, 0
	.set .L_Z5benchILi5ELi1ELi8ELi0ELi0EEvPKiS1_Piii.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 704
; TotalNumSgprs: 16
; NumVgprs: 36
; NumAgprs: 0
; TotalNumVgprs: 36
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 32768 bytes/workgroup (compile time only)
; SGPRBlocks: 12
; VGPRBlocks: 10
; NumSGPRsForWavesPerEU: 102
; NumVGPRsForWavesPerEU: 81
; AccumOffset: 36
; Occupancy: 5
; WaveLimiterHint : 0
; COMPUTE_PGM_RSRC2:SCRATCH_EN: 0
; COMPUTE_PGM_RSRC2:USER_SGPR: 2
; COMPUTE_PGM_RSRC2:TRAP_HANDLER: 0
; COMPUTE_PGM_RSRC2:TGID_X_EN: 1
; COMPUTE_PGM_RSRC2:TGID_Y_EN: 0
; COMPUTE_PGM_RSRC2:TGID_Z_EN: 0
; COMPUTE_PGM_RSRC2:TIDIG_COMP_CNT: 0
; COMPUTE_PGM_RSRC3_GFX90A:ACCUM_OFFSET: 8
; COMPUTE_PGM_RSRC3_GFX90A:TG_SPLIT: 0
	.section	.text._Z5benchILi5ELi16ELi1ELi0ELi0EEvPKiS1_Piii,"axG",@progbits,_Z5benchILi5ELi16ELi1ELi0ELi0EEvPKiS1_Piii,comdat
	.protected	_Z5benchILi5ELi16ELi1ELi0ELi0EEvPKiS1_Piii ; -- Begin function _Z5benchILi5ELi16ELi1ELi0ELi0EEvPKiS1_Piii
	.globl	_Z5benchILi5ELi16ELi1ELi0ELi0EEvPKiS1_Piii
	.p2align	8
	.type	_Z5benchILi5ELi16ELi1ELi0ELi0EEvPKiS1_Piii,@function
_Z5benchILi5ELi16ELi1ELi0ELi0EEvPKiS1_Piii: ; @_Z5benchILi5ELi16ELi1ELi0ELi0EEvPKiS1_Piii
	.cfi_startproc
; %bb.0:
	.cfi_escape 0x0f, 0x04, 0x30, 0x36, 0xe9, 0x02 ; CFA is 0 in private_wave aspace
	.cfi_undefined 16
	s_load_dword s3, s[0:1], 0x2c
	s_waitcnt lgkmcnt(0)
	s_and_b32 s3, s3, 0xffff
	s_cmp_lg_u32 s3, 1
	s_cbranch_scc1 .LBB20_7
; %bb.1:
	v_sub_u32_e32 v1, 0x1ffe, v0
	v_lshrrev_b32_e32 v1, 1, v1
	v_add_u32_e32 v2, 1, v1
	v_lshlrev_b32_e32 v4, 2, v0
	v_and_b32_e32 v3, 0x1ff8, v2
	v_add_u32_e32 v6, 64, v4
	s_mov_b32 s6, 0
	s_mov_b64 s[4:5], 0
	v_mov_b32_e32 v5, 0
	s_mov_b32 s7, 0
.LBB20_2:                               ; =>This Inner Loop Header: Depth=1
	s_add_i32 s7, s7, 8
	v_lshl_add_u32 v7, s6, 2, v4
	s_add_i32 s6, s6, 16
	v_add_u32_e32 v8, 64, v6
	v_cmp_eq_u32_e32 vcc, s7, v3
	v_mov_b32_e32 v1, v6
	s_or_b64 s[4:5], vcc, s[4:5]
	v_mov_b32_e32 v6, v8
	ds_write2_b32 v7, v5, v5 offset1:1
	ds_write2_b32 v7, v5, v5 offset0:2 offset1:3
	ds_write2_b32 v7, v5, v5 offset0:4 offset1:5
	ds_write2_b32 v7, v5, v5 offset0:6 offset1:7
	ds_write2_b32 v7, v5, v5 offset0:8 offset1:9
	ds_write2_b32 v7, v5, v5 offset0:10 offset1:11
	ds_write2_b32 v7, v5, v5 offset0:12 offset1:13
	ds_write2_b32 v7, v5, v5 offset0:14 offset1:15
	s_andn2_b64 exec, exec, s[4:5]
	s_cbranch_execnz .LBB20_2
; %bb.3:
	s_or_b64 exec, exec, s[4:5]
	v_and_b32_e32 v2, 7, v2
	v_cmp_ne_u32_e32 vcc, 0, v2
	s_and_saveexec_b64 s[4:5], vcc
	s_cbranch_execz .LBB20_6
; %bb.4:
	v_sub_u32_e32 v2, 0, v2
	s_mov_b64 s[6:7], 0
	v_mov_b32_e32 v3, 0
.LBB20_5:                               ; =>This Inner Loop Header: Depth=1
	v_add_co_u32_e32 v2, vcc, 1, v2
	ds_write2_b32 v1, v3, v3 offset1:1
	s_or_b64 s[6:7], vcc, s[6:7]
	v_add_u32_e32 v1, 8, v1
	s_andn2_b64 exec, exec, s[6:7]
	s_cbranch_execnz .LBB20_5
.LBB20_6:
	s_or_b64 exec, exec, s[4:5]
	v_sub_u32_e32 v2, 0x2000, v0
	v_and_b32_e32 v3, 0x3ffe, v2
	v_add_u32_e32 v1, v0, v3
	v_cmp_ne_u32_e64 s[6:7], v2, v3
	s_and_saveexec_b64 s[4:5], s[6:7]
	s_cbranch_execnz .LBB20_8
	s_branch .LBB20_10
.LBB20_7:
	s_mov_b64 s[6:7], -1
	v_mov_b32_e32 v1, v0
	s_and_saveexec_b64 s[4:5], s[6:7]
	s_cbranch_execz .LBB20_10
.LBB20_8:
	v_lshlrev_b32_e32 v2, 2, v1
	s_lshl_b32 s8, s3, 2
	s_mov_b64 s[6:7], 0
	v_mov_b32_e32 v3, 0
	s_movk_i32 s9, 0x1fff
.LBB20_9:                               ; =>This Inner Loop Header: Depth=1
	v_add_u32_e32 v1, s3, v1
	v_cmp_lt_u32_e32 vcc, s9, v1
	ds_write_b32 v2, v3
	s_or_b64 s[6:7], vcc, s[6:7]
	v_add_u32_e32 v2, s8, v2
	s_andn2_b64 exec, exec, s[6:7]
	s_cbranch_execnz .LBB20_9
.LBB20_10:
	s_or_b64 exec, exec, s[4:5]
	s_load_dwordx2 s[4:5], s[0:1], 0x18
	s_waitcnt lgkmcnt(0)
	s_barrier
	s_cmp_lt_i32 s4, 1
	s_cbranch_scc1 .LBB20_13
; %bb.11:
	s_load_dwordx2 s[6:7], s[0:1], 0x0
	v_and_b32_e32 v1, 63, v0
	v_lshlrev_b32_e32 v1, 2, v1
	s_waitcnt lgkmcnt(0)
	global_load_dword v2, v1, s[6:7]
	v_mov_b32_e32 v1, 0
	.p2align	5, , 4
.LBB20_12:                              ; =>This Inner Loop Header: Depth=1
	s_waitcnt vmcnt(0)
	;;#ASMSTART
	ds_read2_b64 v[4:7], v2 offset1:16
	;;#ASMEND
	s_add_i32 s4, s4, -1
	;;#ASMSTART
	s_waitcnt lgkmcnt(0)
	;;#ASMEND
	s_cmp_lg_u32 s4, 0
	v_xor_b32_e32 v3, v4, v7
	v_bitop3_b32 v4, v4, s5, v7 bitop3:0x48
	v_xor_b32_e32 v1, v3, v1
	v_add_u32_e32 v2, v4, v2
	s_cbranch_scc1 .LBB20_12
	s_branch .LBB20_14
.LBB20_13:
	v_mov_b32_e32 v1, 0
.LBB20_14:
	s_load_dwordx2 s[0:1], s[0:1], 0x10
	s_mul_i32 s2, s2, s3
	v_add_u32_e32 v2, s2, v0
	v_mov_b32_e32 v3, 0
	s_waitcnt lgkmcnt(0)
	v_lshl_add_u64 v[2:3], v[2:3], 2, s[0:1]
	global_store_dword v[2:3], v1, off
	s_endpgm
.Lfunc_end20:
	.size	_Z5benchILi5ELi16ELi1ELi0ELi0EEvPKiS1_Piii, .Lfunc_end20-_Z5benchILi5ELi16ELi1ELi0ELi0EEvPKiS1_Piii
	.cfi_endproc
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel _Z5benchILi5ELi16ELi1ELi0ELi0EEvPKiS1_Piii
		.amdhsa_group_segment_fixed_size 32768
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size 288
		.amdhsa_user_sgpr_count 2
		.amdhsa_user_sgpr_dispatch_ptr 0
		.amdhsa_user_sgpr_queue_ptr 0
		.amdhsa_user_sgpr_kernarg_segment_ptr 1
		.amdhsa_user_sgpr_dispatch_id 0
		.amdhsa_user_sgpr_kernarg_preload_length 0
		.amdhsa_user_sgpr_kernarg_preload_offset 0
		.amdhsa_user_sgpr_private_segment_size 0
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_enable_private_segment 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 81
		.amdhsa_next_free_sgpr 96
		.amdhsa_accum_offset 12
		.amdhsa_reserve_vcc 1
		.amdhsa_float_round_mode_32 0
		.amdhsa_float_round_mode_16_64 0
		.amdhsa_float_denorm_mode_32 3
		.amdhsa_float_denorm_mode_16_64 3
		.amdhsa_dx10_clamp 1
		.amdhsa_ieee_mode 1
		.amdhsa_fp16_overflow 0
		.amdhsa_tg_split 0
		.amdhsa_exception_fp_ieee_invalid_op 0
		.amdhsa_exception_fp_denorm_src 0
		.amdhsa_exception_fp_ieee_div_zero 0
		.amdhsa_exception_fp_ieee_overflow 0
		.amdhsa_exception_fp_ieee_underflow 0
		.amdhsa_exception_fp_ieee_inexact 0
		.amdhsa_exception_int_div_zero 0
	.end_amdhsa_kernel
	.section	.text._Z5benchILi5ELi16ELi1ELi0ELi0EEvPKiS1_Piii,"axG",@progbits,_Z5benchILi5ELi16ELi1ELi0ELi0EEvPKiS1_Piii,comdat
                                        ; -- End function
	.set .L_Z5benchILi5ELi16ELi1ELi0ELi0EEvPKiS1_Piii.num_vgpr, 9
	.set .L_Z5benchILi5ELi16ELi1ELi0ELi0EEvPKiS1_Piii.num_agpr, 0
	.set .L_Z5benchILi5ELi16ELi1ELi0ELi0EEvPKiS1_Piii.numbered_sgpr, 10
	.set .L_Z5benchILi5ELi16ELi1ELi0ELi0EEvPKiS1_Piii.num_named_barrier, 0
	.set .L_Z5benchILi5ELi16ELi1ELi0ELi0EEvPKiS1_Piii.private_seg_size, 0
	.set .L_Z5benchILi5ELi16ELi1ELi0ELi0EEvPKiS1_Piii.uses_vcc, 1
	.set .L_Z5benchILi5ELi16ELi1ELi0ELi0EEvPKiS1_Piii.uses_flat_scratch, 0
	.set .L_Z5benchILi5ELi16ELi1ELi0ELi0EEvPKiS1_Piii.has_dyn_sized_stack, 0
	.set .L_Z5benchILi5ELi16ELi1ELi0ELi0EEvPKiS1_Piii.has_recursion, 0
	.set .L_Z5benchILi5ELi16ELi1ELi0ELi0EEvPKiS1_Piii.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 536
; TotalNumSgprs: 16
; NumVgprs: 9
; NumAgprs: 0
; TotalNumVgprs: 9
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 32768 bytes/workgroup (compile time only)
; SGPRBlocks: 12
; VGPRBlocks: 10
; NumSGPRsForWavesPerEU: 102
; NumVGPRsForWavesPerEU: 81
; AccumOffset: 12
; Occupancy: 5
; WaveLimiterHint : 0
; COMPUTE_PGM_RSRC2:SCRATCH_EN: 0
; COMPUTE_PGM_RSRC2:USER_SGPR: 2
; COMPUTE_PGM_RSRC2:TRAP_HANDLER: 0
; COMPUTE_PGM_RSRC2:TGID_X_EN: 1
; COMPUTE_PGM_RSRC2:TGID_Y_EN: 0
; COMPUTE_PGM_RSRC2:TGID_Z_EN: 0
; COMPUTE_PGM_RSRC2:TIDIG_COMP_CNT: 0
; COMPUTE_PGM_RSRC3_GFX90A:ACCUM_OFFSET: 2
; COMPUTE_PGM_RSRC3_GFX90A:TG_SPLIT: 0
	.section	.text._Z5benchILi5ELi16ELi8ELi0ELi0EEvPKiS1_Piii,"axG",@progbits,_Z5benchILi5ELi16ELi8ELi0ELi0EEvPKiS1_Piii,comdat
	.protected	_Z5benchILi5ELi16ELi8ELi0ELi0EEvPKiS1_Piii ; -- Begin function _Z5benchILi5ELi16ELi8ELi0ELi0EEvPKiS1_Piii
	.globl	_Z5benchILi5ELi16ELi8ELi0ELi0EEvPKiS1_Piii
	.p2align	8
	.type	_Z5benchILi5ELi16ELi8ELi0ELi0EEvPKiS1_Piii,@function
_Z5benchILi5ELi16ELi8ELi0ELi0EEvPKiS1_Piii: ; @_Z5benchILi5ELi16ELi8ELi0ELi0EEvPKiS1_Piii
	.cfi_startproc
; %bb.0:
	.cfi_escape 0x0f, 0x04, 0x30, 0x36, 0xe9, 0x02 ; CFA is 0 in private_wave aspace
	.cfi_undefined 16
	s_load_dword s3, s[0:1], 0x2c
	s_waitcnt lgkmcnt(0)
	s_and_b32 s3, s3, 0xffff
	s_cmp_lg_u32 s3, 1
	s_cbranch_scc1 .LBB21_7
; %bb.1:
	v_sub_u32_e32 v1, 0x1ffe, v0
	v_lshrrev_b32_e32 v1, 1, v1
	v_add_u32_e32 v2, 1, v1
	v_lshlrev_b32_e32 v4, 2, v0
	v_and_b32_e32 v3, 0x1ff8, v2
	v_add_u32_e32 v6, 64, v4
	s_mov_b32 s6, 0
	s_mov_b64 s[4:5], 0
	v_mov_b32_e32 v5, 0
	s_mov_b32 s7, 0
.LBB21_2:                               ; =>This Inner Loop Header: Depth=1
	s_add_i32 s7, s7, 8
	v_lshl_add_u32 v7, s6, 2, v4
	s_add_i32 s6, s6, 16
	v_add_u32_e32 v8, 64, v6
	v_cmp_eq_u32_e32 vcc, s7, v3
	v_mov_b32_e32 v1, v6
	s_or_b64 s[4:5], vcc, s[4:5]
	v_mov_b32_e32 v6, v8
	ds_write2_b32 v7, v5, v5 offset1:1
	ds_write2_b32 v7, v5, v5 offset0:2 offset1:3
	ds_write2_b32 v7, v5, v5 offset0:4 offset1:5
	ds_write2_b32 v7, v5, v5 offset0:6 offset1:7
	ds_write2_b32 v7, v5, v5 offset0:8 offset1:9
	ds_write2_b32 v7, v5, v5 offset0:10 offset1:11
	ds_write2_b32 v7, v5, v5 offset0:12 offset1:13
	ds_write2_b32 v7, v5, v5 offset0:14 offset1:15
	s_andn2_b64 exec, exec, s[4:5]
	s_cbranch_execnz .LBB21_2
; %bb.3:
	s_or_b64 exec, exec, s[4:5]
	v_and_b32_e32 v2, 7, v2
	v_cmp_ne_u32_e32 vcc, 0, v2
	s_and_saveexec_b64 s[4:5], vcc
	s_cbranch_execz .LBB21_6
; %bb.4:
	v_sub_u32_e32 v2, 0, v2
	s_mov_b64 s[6:7], 0
	v_mov_b32_e32 v3, 0
.LBB21_5:                               ; =>This Inner Loop Header: Depth=1
	v_add_co_u32_e32 v2, vcc, 1, v2
	ds_write2_b32 v1, v3, v3 offset1:1
	s_or_b64 s[6:7], vcc, s[6:7]
	v_add_u32_e32 v1, 8, v1
	s_andn2_b64 exec, exec, s[6:7]
	s_cbranch_execnz .LBB21_5
.LBB21_6:
	s_or_b64 exec, exec, s[4:5]
	v_sub_u32_e32 v2, 0x2000, v0
	v_and_b32_e32 v3, 0x3ffe, v2
	v_add_u32_e32 v1, v0, v3
	v_cmp_ne_u32_e64 s[6:7], v2, v3
	s_and_saveexec_b64 s[4:5], s[6:7]
	s_cbranch_execnz .LBB21_8
	s_branch .LBB21_10
.LBB21_7:
	s_mov_b64 s[6:7], -1
	v_mov_b32_e32 v1, v0
	s_and_saveexec_b64 s[4:5], s[6:7]
	s_cbranch_execz .LBB21_10
.LBB21_8:
	v_lshlrev_b32_e32 v2, 2, v1
	s_lshl_b32 s8, s3, 2
	s_mov_b64 s[6:7], 0
	v_mov_b32_e32 v3, 0
	s_movk_i32 s9, 0x1fff
.LBB21_9:                               ; =>This Inner Loop Header: Depth=1
	v_add_u32_e32 v1, s3, v1
	v_cmp_lt_u32_e32 vcc, s9, v1
	ds_write_b32 v2, v3
	s_or_b64 s[6:7], vcc, s[6:7]
	v_add_u32_e32 v2, s8, v2
	s_andn2_b64 exec, exec, s[6:7]
	s_cbranch_execnz .LBB21_9
.LBB21_10:
	s_or_b64 exec, exec, s[4:5]
	s_load_dwordx2 s[4:5], s[0:1], 0x18
	s_waitcnt lgkmcnt(0)
	s_barrier
	s_cmp_lt_i32 s4, 1
	s_cbranch_scc1 .LBB21_13
; %bb.11:
	s_load_dwordx2 s[6:7], s[0:1], 0x0
	v_and_b32_e32 v1, 63, v0
	v_lshlrev_b32_e32 v1, 2, v1
	s_waitcnt lgkmcnt(0)
	global_load_dword v2, v1, s[6:7]
	v_mov_b32_e32 v1, 0
	.p2align	5, , 4
.LBB21_12:                              ; =>This Inner Loop Header: Depth=1
	s_waitcnt vmcnt(0)
	;;#ASMSTART
	ds_read2_b64 v[4:7], v2 offset1:16
	;;#ASMEND
	;;#ASMSTART
	ds_read2_b64 v[8:11], v2 offset1:16
	;;#ASMEND
	;;#ASMSTART
	ds_read2_b64 v[12:15], v2 offset1:16
	;;#ASMEND
	;;#ASMSTART
	ds_read2_b64 v[16:19], v2 offset1:16
	;;#ASMEND
	;;#ASMSTART
	ds_read2_b64 v[20:23], v2 offset1:16
	;;#ASMEND
	;;#ASMSTART
	ds_read2_b64 v[24:27], v2 offset1:16
	;;#ASMEND
	;;#ASMSTART
	ds_read2_b64 v[28:31], v2 offset1:16
	;;#ASMEND
	;;#ASMSTART
	ds_read2_b64 v[32:35], v2 offset1:16
	;;#ASMEND
	s_add_i32 s4, s4, -1
	;;#ASMSTART
	s_waitcnt lgkmcnt(0)
	;;#ASMEND
	s_cmp_lg_u32 s4, 0
	v_xor_b32_e32 v3, v7, v4
	v_xor_b32_e32 v3, v11, v3
	v_xor_b32_e32 v3, v3, v8
	v_xor_b32_e32 v3, v15, v3
	v_xor_b32_e32 v3, v3, v12
	v_xor_b32_e32 v3, v19, v3
	v_xor_b32_e32 v3, v3, v16
	v_xor_b32_e32 v3, v23, v3
	v_xor_b32_e32 v3, v3, v20
	v_xor_b32_e32 v3, v27, v3
	v_xor_b32_e32 v3, v3, v24
	v_xor_b32_e32 v3, v31, v3
	v_xor_b32_e32 v3, v3, v28
	v_xor_b32_e32 v3, v35, v3
	v_xor_b32_e32 v4, v3, v32
	v_bitop3_b32 v3, v3, s5, v32 bitop3:0x48
	v_xor_b32_e32 v1, v4, v1
	v_add_u32_e32 v2, v3, v2
	s_cbranch_scc1 .LBB21_12
	s_branch .LBB21_14
.LBB21_13:
	v_mov_b32_e32 v1, 0
.LBB21_14:
	s_load_dwordx2 s[0:1], s[0:1], 0x10
	s_mul_i32 s2, s2, s3
	v_add_u32_e32 v2, s2, v0
	v_mov_b32_e32 v3, 0
	s_waitcnt lgkmcnt(0)
	v_lshl_add_u64 v[2:3], v[2:3], 2, s[0:1]
	global_store_dword v[2:3], v1, off
	s_endpgm
.Lfunc_end21:
	.size	_Z5benchILi5ELi16ELi8ELi0ELi0EEvPKiS1_Piii, .Lfunc_end21-_Z5benchILi5ELi16ELi8ELi0ELi0EEvPKiS1_Piii
	.cfi_endproc
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel _Z5benchILi5ELi16ELi8ELi0ELi0EEvPKiS1_Piii
		.amdhsa_group_segment_fixed_size 32768
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size 288
		.amdhsa_user_sgpr_count 2
		.amdhsa_user_sgpr_dispatch_ptr 0
		.amdhsa_user_sgpr_queue_ptr 0
		.amdhsa_user_sgpr_kernarg_segment_ptr 1
		.amdhsa_user_sgpr_dispatch_id 0
		.amdhsa_user_sgpr_kernarg_preload_length 0
		.amdhsa_user_sgpr_kernarg_preload_offset 0
		.amdhsa_user_sgpr_private_segment_size 0
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_enable_private_segment 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 81
		.amdhsa_next_free_sgpr 96
		.amdhsa_accum_offset 36
		.amdhsa_reserve_vcc 1
		.amdhsa_float_round_mode_32 0
		.amdhsa_float_round_mode_16_64 0
		.amdhsa_float_denorm_mode_32 3
		.amdhsa_float_denorm_mode_16_64 3
		.amdhsa_dx10_clamp 1
		.amdhsa_ieee_mode 1
		.amdhsa_fp16_overflow 0
		.amdhsa_tg_split 0
		.amdhsa_exception_fp_ieee_invalid_op 0
		.amdhsa_exception_fp_denorm_src 0
		.amdhsa_exception_fp_ieee_div_zero 0
		.amdhsa_exception_fp_ieee_overflow 0
		.amdhsa_exception_fp_ieee_underflow 0
		.amdhsa_exception_fp_ieee_inexact 0
		.amdhsa_exception_int_div_zero 0
	.end_amdhsa_kernel
	.section	.text._Z5benchILi5ELi16ELi8ELi0ELi0EEvPKiS1_Piii,"axG",@progbits,_Z5benchILi5ELi16ELi8ELi0ELi0EEvPKiS1_Piii,comdat
                                        ; -- End function
	.set .L_Z5benchILi5ELi16ELi8ELi0ELi0EEvPKiS1_Piii.num_vgpr, 36
	.set .L_Z5benchILi5ELi16ELi8ELi0ELi0EEvPKiS1_Piii.num_agpr, 0
	.set .L_Z5benchILi5ELi16ELi8ELi0ELi0EEvPKiS1_Piii.numbered_sgpr, 10
	.set .L_Z5benchILi5ELi16ELi8ELi0ELi0EEvPKiS1_Piii.num_named_barrier, 0
	.set .L_Z5benchILi5ELi16ELi8ELi0ELi0EEvPKiS1_Piii.private_seg_size, 0
	.set .L_Z5benchILi5ELi16ELi8ELi0ELi0EEvPKiS1_Piii.uses_vcc, 1
	.set .L_Z5benchILi5ELi16ELi8ELi0ELi0EEvPKiS1_Piii.uses_flat_scratch, 0
	.set .L_Z5benchILi5ELi16ELi8ELi0ELi0EEvPKiS1_Piii.has_dyn_sized_stack, 0
	.set .L_Z5benchILi5ELi16ELi8ELi0ELi0EEvPKiS1_Piii.has_recursion, 0
	.set .L_Z5benchILi5ELi16ELi8ELi0ELi0EEvPKiS1_Piii.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 704
; TotalNumSgprs: 16
; NumVgprs: 36
; NumAgprs: 0
; TotalNumVgprs: 36
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 32768 bytes/workgroup (compile time only)
; SGPRBlocks: 12
; VGPRBlocks: 10
; NumSGPRsForWavesPerEU: 102
; NumVGPRsForWavesPerEU: 81
; AccumOffset: 36
; Occupancy: 5
; WaveLimiterHint : 0
; COMPUTE_PGM_RSRC2:SCRATCH_EN: 0
; COMPUTE_PGM_RSRC2:USER_SGPR: 2
; COMPUTE_PGM_RSRC2:TRAP_HANDLER: 0
; COMPUTE_PGM_RSRC2:TGID_X_EN: 1
; COMPUTE_PGM_RSRC2:TGID_Y_EN: 0
; COMPUTE_PGM_RSRC2:TGID_Z_EN: 0
; COMPUTE_PGM_RSRC2:TIDIG_COMP_CNT: 0
; COMPUTE_PGM_RSRC3_GFX90A:ACCUM_OFFSET: 8
; COMPUTE_PGM_RSRC3_GFX90A:TG_SPLIT: 0
	.section	.text._Z5benchILi5ELi32ELi1ELi0ELi0EEvPKiS1_Piii,"axG",@progbits,_Z5benchILi5ELi32ELi1ELi0ELi0EEvPKiS1_Piii,comdat
	.protected	_Z5benchILi5ELi32ELi1ELi0ELi0EEvPKiS1_Piii ; -- Begin function _Z5benchILi5ELi32ELi1ELi0ELi0EEvPKiS1_Piii
	.globl	_Z5benchILi5ELi32ELi1ELi0ELi0EEvPKiS1_Piii
	.p2align	8
	.type	_Z5benchILi5ELi32ELi1ELi0ELi0EEvPKiS1_Piii,@function
_Z5benchILi5ELi32ELi1ELi0ELi0EEvPKiS1_Piii: ; @_Z5benchILi5ELi32ELi1ELi0ELi0EEvPKiS1_Piii
	.cfi_startproc
; %bb.0:
	.cfi_escape 0x0f, 0x04, 0x30, 0x36, 0xe9, 0x02 ; CFA is 0 in private_wave aspace
	.cfi_undefined 16
	s_load_dword s3, s[0:1], 0x2c
	s_waitcnt lgkmcnt(0)
	s_and_b32 s3, s3, 0xffff
	s_cmp_lg_u32 s3, 1
	s_cbranch_scc1 .LBB22_7
; %bb.1:
	v_sub_u32_e32 v1, 0x1ffe, v0
	v_lshrrev_b32_e32 v1, 1, v1
	v_add_u32_e32 v2, 1, v1
	v_lshlrev_b32_e32 v4, 2, v0
	v_and_b32_e32 v3, 0x1ff8, v2
	v_add_u32_e32 v6, 64, v4
	s_mov_b32 s6, 0
	s_mov_b64 s[4:5], 0
	v_mov_b32_e32 v5, 0
	s_mov_b32 s7, 0
.LBB22_2:                               ; =>This Inner Loop Header: Depth=1
	s_add_i32 s7, s7, 8
	v_lshl_add_u32 v7, s6, 2, v4
	s_add_i32 s6, s6, 16
	v_add_u32_e32 v8, 64, v6
	v_cmp_eq_u32_e32 vcc, s7, v3
	v_mov_b32_e32 v1, v6
	s_or_b64 s[4:5], vcc, s[4:5]
	v_mov_b32_e32 v6, v8
	ds_write2_b32 v7, v5, v5 offset1:1
	ds_write2_b32 v7, v5, v5 offset0:2 offset1:3
	ds_write2_b32 v7, v5, v5 offset0:4 offset1:5
	ds_write2_b32 v7, v5, v5 offset0:6 offset1:7
	ds_write2_b32 v7, v5, v5 offset0:8 offset1:9
	ds_write2_b32 v7, v5, v5 offset0:10 offset1:11
	ds_write2_b32 v7, v5, v5 offset0:12 offset1:13
	ds_write2_b32 v7, v5, v5 offset0:14 offset1:15
	s_andn2_b64 exec, exec, s[4:5]
	s_cbranch_execnz .LBB22_2
; %bb.3:
	s_or_b64 exec, exec, s[4:5]
	v_and_b32_e32 v2, 7, v2
	v_cmp_ne_u32_e32 vcc, 0, v2
	s_and_saveexec_b64 s[4:5], vcc
	s_cbranch_execz .LBB22_6
; %bb.4:
	v_sub_u32_e32 v2, 0, v2
	s_mov_b64 s[6:7], 0
	v_mov_b32_e32 v3, 0
.LBB22_5:                               ; =>This Inner Loop Header: Depth=1
	v_add_co_u32_e32 v2, vcc, 1, v2
	ds_write2_b32 v1, v3, v3 offset1:1
	s_or_b64 s[6:7], vcc, s[6:7]
	v_add_u32_e32 v1, 8, v1
	s_andn2_b64 exec, exec, s[6:7]
	s_cbranch_execnz .LBB22_5
.LBB22_6:
	s_or_b64 exec, exec, s[4:5]
	v_sub_u32_e32 v2, 0x2000, v0
	v_and_b32_e32 v3, 0x3ffe, v2
	v_add_u32_e32 v1, v0, v3
	v_cmp_ne_u32_e64 s[6:7], v2, v3
	s_and_saveexec_b64 s[4:5], s[6:7]
	s_cbranch_execnz .LBB22_8
	s_branch .LBB22_10
.LBB22_7:
	s_mov_b64 s[6:7], -1
	v_mov_b32_e32 v1, v0
	s_and_saveexec_b64 s[4:5], s[6:7]
	s_cbranch_execz .LBB22_10
.LBB22_8:
	v_lshlrev_b32_e32 v2, 2, v1
	s_lshl_b32 s8, s3, 2
	s_mov_b64 s[6:7], 0
	v_mov_b32_e32 v3, 0
	s_movk_i32 s9, 0x1fff
.LBB22_9:                               ; =>This Inner Loop Header: Depth=1
	v_add_u32_e32 v1, s3, v1
	v_cmp_lt_u32_e32 vcc, s9, v1
	ds_write_b32 v2, v3
	s_or_b64 s[6:7], vcc, s[6:7]
	v_add_u32_e32 v2, s8, v2
	s_andn2_b64 exec, exec, s[6:7]
	s_cbranch_execnz .LBB22_9
.LBB22_10:
	s_or_b64 exec, exec, s[4:5]
	s_load_dwordx2 s[4:5], s[0:1], 0x18
	s_waitcnt lgkmcnt(0)
	s_barrier
	s_cmp_lt_i32 s4, 1
	s_cbranch_scc1 .LBB22_13
; %bb.11:
	s_load_dwordx2 s[6:7], s[0:1], 0x0
	v_and_b32_e32 v1, 63, v0
	v_lshlrev_b32_e32 v1, 2, v1
	s_waitcnt lgkmcnt(0)
	global_load_dword v2, v1, s[6:7]
	v_mov_b32_e32 v1, 0
	.p2align	5, , 4
.LBB22_12:                              ; =>This Inner Loop Header: Depth=1
	s_waitcnt vmcnt(0)
	;;#ASMSTART
	ds_read2_b64 v[4:7], v2 offset1:32
	;;#ASMEND
	s_add_i32 s4, s4, -1
	;;#ASMSTART
	s_waitcnt lgkmcnt(0)
	;;#ASMEND
	s_cmp_lg_u32 s4, 0
	v_xor_b32_e32 v3, v4, v7
	v_bitop3_b32 v4, v4, s5, v7 bitop3:0x48
	v_xor_b32_e32 v1, v3, v1
	v_add_u32_e32 v2, v4, v2
	s_cbranch_scc1 .LBB22_12
	s_branch .LBB22_14
.LBB22_13:
	v_mov_b32_e32 v1, 0
.LBB22_14:
	s_load_dwordx2 s[0:1], s[0:1], 0x10
	s_mul_i32 s2, s2, s3
	v_add_u32_e32 v2, s2, v0
	v_mov_b32_e32 v3, 0
	s_waitcnt lgkmcnt(0)
	v_lshl_add_u64 v[2:3], v[2:3], 2, s[0:1]
	global_store_dword v[2:3], v1, off
	s_endpgm
.Lfunc_end22:
	.size	_Z5benchILi5ELi32ELi1ELi0ELi0EEvPKiS1_Piii, .Lfunc_end22-_Z5benchILi5ELi32ELi1ELi0ELi0EEvPKiS1_Piii
	.cfi_endproc
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel _Z5benchILi5ELi32ELi1ELi0ELi0EEvPKiS1_Piii
		.amdhsa_group_segment_fixed_size 32768
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size 288
		.amdhsa_user_sgpr_count 2
		.amdhsa_user_sgpr_dispatch_ptr 0
		.amdhsa_user_sgpr_queue_ptr 0
		.amdhsa_user_sgpr_kernarg_segment_ptr 1
		.amdhsa_user_sgpr_dispatch_id 0
		.amdhsa_user_sgpr_kernarg_preload_length 0
		.amdhsa_user_sgpr_kernarg_preload_offset 0
		.amdhsa_user_sgpr_private_segment_size 0
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_enable_private_segment 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 81
		.amdhsa_next_free_sgpr 96
		.amdhsa_accum_offset 12
		.amdhsa_reserve_vcc 1
		.amdhsa_float_round_mode_32 0
		.amdhsa_float_round_mode_16_64 0
		.amdhsa_float_denorm_mode_32 3
		.amdhsa_float_denorm_mode_16_64 3
		.amdhsa_dx10_clamp 1
		.amdhsa_ieee_mode 1
		.amdhsa_fp16_overflow 0
		.amdhsa_tg_split 0
		.amdhsa_exception_fp_ieee_invalid_op 0
		.amdhsa_exception_fp_denorm_src 0
		.amdhsa_exception_fp_ieee_div_zero 0
		.amdhsa_exception_fp_ieee_overflow 0
		.amdhsa_exception_fp_ieee_underflow 0
		.amdhsa_exception_fp_ieee_inexact 0
		.amdhsa_exception_int_div_zero 0
	.end_amdhsa_kernel
	.section	.text._Z5benchILi5ELi32ELi1ELi0ELi0EEvPKiS1_Piii,"axG",@progbits,_Z5benchILi5ELi32ELi1ELi0ELi0EEvPKiS1_Piii,comdat
                                        ; -- End function
	.set .L_Z5benchILi5ELi32ELi1ELi0ELi0EEvPKiS1_Piii.num_vgpr, 9
	.set .L_Z5benchILi5ELi32ELi1ELi0ELi0EEvPKiS1_Piii.num_agpr, 0
	.set .L_Z5benchILi5ELi32ELi1ELi0ELi0EEvPKiS1_Piii.numbered_sgpr, 10
	.set .L_Z5benchILi5ELi32ELi1ELi0ELi0EEvPKiS1_Piii.num_named_barrier, 0
	.set .L_Z5benchILi5ELi32ELi1ELi0ELi0EEvPKiS1_Piii.private_seg_size, 0
	.set .L_Z5benchILi5ELi32ELi1ELi0ELi0EEvPKiS1_Piii.uses_vcc, 1
	.set .L_Z5benchILi5ELi32ELi1ELi0ELi0EEvPKiS1_Piii.uses_flat_scratch, 0
	.set .L_Z5benchILi5ELi32ELi1ELi0ELi0EEvPKiS1_Piii.has_dyn_sized_stack, 0
	.set .L_Z5benchILi5ELi32ELi1ELi0ELi0EEvPKiS1_Piii.has_recursion, 0
	.set .L_Z5benchILi5ELi32ELi1ELi0ELi0EEvPKiS1_Piii.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 536
; TotalNumSgprs: 16
; NumVgprs: 9
; NumAgprs: 0
; TotalNumVgprs: 9
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 32768 bytes/workgroup (compile time only)
; SGPRBlocks: 12
; VGPRBlocks: 10
; NumSGPRsForWavesPerEU: 102
; NumVGPRsForWavesPerEU: 81
; AccumOffset: 12
; Occupancy: 5
; WaveLimiterHint : 0
; COMPUTE_PGM_RSRC2:SCRATCH_EN: 0
; COMPUTE_PGM_RSRC2:USER_SGPR: 2
; COMPUTE_PGM_RSRC2:TRAP_HANDLER: 0
; COMPUTE_PGM_RSRC2:TGID_X_EN: 1
; COMPUTE_PGM_RSRC2:TGID_Y_EN: 0
; COMPUTE_PGM_RSRC2:TGID_Z_EN: 0
; COMPUTE_PGM_RSRC2:TIDIG_COMP_CNT: 0
; COMPUTE_PGM_RSRC3_GFX90A:ACCUM_OFFSET: 2
; COMPUTE_PGM_RSRC3_GFX90A:TG_SPLIT: 0
	.section	.text._Z5benchILi5ELi32ELi8ELi0ELi0EEvPKiS1_Piii,"axG",@progbits,_Z5benchILi5ELi32ELi8ELi0ELi0EEvPKiS1_Piii,comdat
	.protected	_Z5benchILi5ELi32ELi8ELi0ELi0EEvPKiS1_Piii ; -- Begin function _Z5benchILi5ELi32ELi8ELi0ELi0EEvPKiS1_Piii
	.globl	_Z5benchILi5ELi32ELi8ELi0ELi0EEvPKiS1_Piii
	.p2align	8
	.type	_Z5benchILi5ELi32ELi8ELi0ELi0EEvPKiS1_Piii,@function
_Z5benchILi5ELi32ELi8ELi0ELi0EEvPKiS1_Piii: ; @_Z5benchILi5ELi32ELi8ELi0ELi0EEvPKiS1_Piii
	.cfi_startproc
; %bb.0:
	.cfi_escape 0x0f, 0x04, 0x30, 0x36, 0xe9, 0x02 ; CFA is 0 in private_wave aspace
	.cfi_undefined 16
	s_load_dword s3, s[0:1], 0x2c
	s_waitcnt lgkmcnt(0)
	s_and_b32 s3, s3, 0xffff
	s_cmp_lg_u32 s3, 1
	s_cbranch_scc1 .LBB23_7
; %bb.1:
	v_sub_u32_e32 v1, 0x1ffe, v0
	v_lshrrev_b32_e32 v1, 1, v1
	v_add_u32_e32 v2, 1, v1
	v_lshlrev_b32_e32 v4, 2, v0
	v_and_b32_e32 v3, 0x1ff8, v2
	v_add_u32_e32 v6, 64, v4
	s_mov_b32 s6, 0
	s_mov_b64 s[4:5], 0
	v_mov_b32_e32 v5, 0
	s_mov_b32 s7, 0
.LBB23_2:                               ; =>This Inner Loop Header: Depth=1
	s_add_i32 s7, s7, 8
	v_lshl_add_u32 v7, s6, 2, v4
	s_add_i32 s6, s6, 16
	v_add_u32_e32 v8, 64, v6
	v_cmp_eq_u32_e32 vcc, s7, v3
	v_mov_b32_e32 v1, v6
	s_or_b64 s[4:5], vcc, s[4:5]
	v_mov_b32_e32 v6, v8
	ds_write2_b32 v7, v5, v5 offset1:1
	ds_write2_b32 v7, v5, v5 offset0:2 offset1:3
	ds_write2_b32 v7, v5, v5 offset0:4 offset1:5
	ds_write2_b32 v7, v5, v5 offset0:6 offset1:7
	ds_write2_b32 v7, v5, v5 offset0:8 offset1:9
	ds_write2_b32 v7, v5, v5 offset0:10 offset1:11
	ds_write2_b32 v7, v5, v5 offset0:12 offset1:13
	ds_write2_b32 v7, v5, v5 offset0:14 offset1:15
	s_andn2_b64 exec, exec, s[4:5]
	s_cbranch_execnz .LBB23_2
; %bb.3:
	s_or_b64 exec, exec, s[4:5]
	v_and_b32_e32 v2, 7, v2
	v_cmp_ne_u32_e32 vcc, 0, v2
	s_and_saveexec_b64 s[4:5], vcc
	s_cbranch_execz .LBB23_6
; %bb.4:
	v_sub_u32_e32 v2, 0, v2
	s_mov_b64 s[6:7], 0
	v_mov_b32_e32 v3, 0
.LBB23_5:                               ; =>This Inner Loop Header: Depth=1
	v_add_co_u32_e32 v2, vcc, 1, v2
	ds_write2_b32 v1, v3, v3 offset1:1
	s_or_b64 s[6:7], vcc, s[6:7]
	v_add_u32_e32 v1, 8, v1
	s_andn2_b64 exec, exec, s[6:7]
	s_cbranch_execnz .LBB23_5
.LBB23_6:
	s_or_b64 exec, exec, s[4:5]
	v_sub_u32_e32 v2, 0x2000, v0
	v_and_b32_e32 v3, 0x3ffe, v2
	v_add_u32_e32 v1, v0, v3
	v_cmp_ne_u32_e64 s[6:7], v2, v3
	s_and_saveexec_b64 s[4:5], s[6:7]
	s_cbranch_execnz .LBB23_8
	s_branch .LBB23_10
.LBB23_7:
	s_mov_b64 s[6:7], -1
	v_mov_b32_e32 v1, v0
	s_and_saveexec_b64 s[4:5], s[6:7]
	s_cbranch_execz .LBB23_10
.LBB23_8:
	v_lshlrev_b32_e32 v2, 2, v1
	s_lshl_b32 s8, s3, 2
	s_mov_b64 s[6:7], 0
	v_mov_b32_e32 v3, 0
	s_movk_i32 s9, 0x1fff
.LBB23_9:                               ; =>This Inner Loop Header: Depth=1
	v_add_u32_e32 v1, s3, v1
	v_cmp_lt_u32_e32 vcc, s9, v1
	ds_write_b32 v2, v3
	s_or_b64 s[6:7], vcc, s[6:7]
	v_add_u32_e32 v2, s8, v2
	s_andn2_b64 exec, exec, s[6:7]
	s_cbranch_execnz .LBB23_9
.LBB23_10:
	s_or_b64 exec, exec, s[4:5]
	s_load_dwordx2 s[4:5], s[0:1], 0x18
	s_waitcnt lgkmcnt(0)
	s_barrier
	s_cmp_lt_i32 s4, 1
	s_cbranch_scc1 .LBB23_13
; %bb.11:
	s_load_dwordx2 s[6:7], s[0:1], 0x0
	v_and_b32_e32 v1, 63, v0
	v_lshlrev_b32_e32 v1, 2, v1
	s_waitcnt lgkmcnt(0)
	global_load_dword v2, v1, s[6:7]
	v_mov_b32_e32 v1, 0
	.p2align	5, , 4
.LBB23_12:                              ; =>This Inner Loop Header: Depth=1
	s_waitcnt vmcnt(0)
	;;#ASMSTART
	ds_read2_b64 v[4:7], v2 offset1:32
	;;#ASMEND
	;;#ASMSTART
	ds_read2_b64 v[8:11], v2 offset1:32
	;;#ASMEND
	;;#ASMSTART
	ds_read2_b64 v[12:15], v2 offset1:32
	;;#ASMEND
	;;#ASMSTART
	ds_read2_b64 v[16:19], v2 offset1:32
	;;#ASMEND
	;;#ASMSTART
	ds_read2_b64 v[20:23], v2 offset1:32
	;;#ASMEND
	;;#ASMSTART
	ds_read2_b64 v[24:27], v2 offset1:32
	;;#ASMEND
	;;#ASMSTART
	ds_read2_b64 v[28:31], v2 offset1:32
	;;#ASMEND
	;;#ASMSTART
	ds_read2_b64 v[32:35], v2 offset1:32
	;;#ASMEND
	s_add_i32 s4, s4, -1
	;;#ASMSTART
	s_waitcnt lgkmcnt(0)
	;;#ASMEND
	s_cmp_lg_u32 s4, 0
	v_xor_b32_e32 v3, v7, v4
	v_xor_b32_e32 v3, v11, v3
	v_xor_b32_e32 v3, v3, v8
	v_xor_b32_e32 v3, v15, v3
	v_xor_b32_e32 v3, v3, v12
	v_xor_b32_e32 v3, v19, v3
	v_xor_b32_e32 v3, v3, v16
	v_xor_b32_e32 v3, v23, v3
	v_xor_b32_e32 v3, v3, v20
	v_xor_b32_e32 v3, v27, v3
	v_xor_b32_e32 v3, v3, v24
	v_xor_b32_e32 v3, v31, v3
	v_xor_b32_e32 v3, v3, v28
	v_xor_b32_e32 v3, v35, v3
	v_xor_b32_e32 v4, v3, v32
	v_bitop3_b32 v3, v3, s5, v32 bitop3:0x48
	v_xor_b32_e32 v1, v4, v1
	v_add_u32_e32 v2, v3, v2
	s_cbranch_scc1 .LBB23_12
	s_branch .LBB23_14
.LBB23_13:
	v_mov_b32_e32 v1, 0
.LBB23_14:
	s_load_dwordx2 s[0:1], s[0:1], 0x10
	s_mul_i32 s2, s2, s3
	v_add_u32_e32 v2, s2, v0
	v_mov_b32_e32 v3, 0
	s_waitcnt lgkmcnt(0)
	v_lshl_add_u64 v[2:3], v[2:3], 2, s[0:1]
	global_store_dword v[2:3], v1, off
	s_endpgm
.Lfunc_end23:
	.size	_Z5benchILi5ELi32ELi8ELi0ELi0EEvPKiS1_Piii, .Lfunc_end23-_Z5benchILi5ELi32ELi8ELi0ELi0EEvPKiS1_Piii
	.cfi_endproc
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel _Z5benchILi5ELi32ELi8ELi0ELi0EEvPKiS1_Piii
		.amdhsa_group_segment_fixed_size 32768
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size 288
		.amdhsa_user_sgpr_count 2
		.amdhsa_user_sgpr_dispatch_ptr 0
		.amdhsa_user_sgpr_queue_ptr 0
		.amdhsa_user_sgpr_kernarg_segment_ptr 1
		.amdhsa_user_sgpr_dispatch_id 0
		.amdhsa_user_sgpr_kernarg_preload_length 0
		.amdhsa_user_sgpr_kernarg_preload_offset 0
		.amdhsa_user_sgpr_private_segment_size 0
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_enable_private_segment 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 81
		.amdhsa_next_free_sgpr 96
		.amdhsa_accum_offset 36
		.amdhsa_reserve_vcc 1
		.amdhsa_float_round_mode_32 0
		.amdhsa_float_round_mode_16_64 0
		.amdhsa_float_denorm_mode_32 3
		.amdhsa_float_denorm_mode_16_64 3
		.amdhsa_dx10_clamp 1
		.amdhsa_ieee_mode 1
		.amdhsa_fp16_overflow 0
		.amdhsa_tg_split 0
		.amdhsa_exception_fp_ieee_invalid_op 0
		.amdhsa_exception_fp_denorm_src 0
		.amdhsa_exception_fp_ieee_div_zero 0
		.amdhsa_exception_fp_ieee_overflow 0
		.amdhsa_exception_fp_ieee_underflow 0
		.amdhsa_exception_fp_ieee_inexact 0
		.amdhsa_exception_int_div_zero 0
	.end_amdhsa_kernel
	.section	.text._Z5benchILi5ELi32ELi8ELi0ELi0EEvPKiS1_Piii,"axG",@progbits,_Z5benchILi5ELi32ELi8ELi0ELi0EEvPKiS1_Piii,comdat
                                        ; -- End function
	.set .L_Z5benchILi5ELi32ELi8ELi0ELi0EEvPKiS1_Piii.num_vgpr, 36
	.set .L_Z5benchILi5ELi32ELi8ELi0ELi0EEvPKiS1_Piii.num_agpr, 0
	.set .L_Z5benchILi5ELi32ELi8ELi0ELi0EEvPKiS1_Piii.numbered_sgpr, 10
	.set .L_Z5benchILi5ELi32ELi8ELi0ELi0EEvPKiS1_Piii.num_named_barrier, 0
	.set .L_Z5benchILi5ELi32ELi8ELi0ELi0EEvPKiS1_Piii.private_seg_size, 0
	.set .L_Z5benchILi5ELi32ELi8ELi0ELi0EEvPKiS1_Piii.uses_vcc, 1
	.set .L_Z5benchILi5ELi32ELi8ELi0ELi0EEvPKiS1_Piii.uses_flat_scratch, 0
	.set .L_Z5benchILi5ELi32ELi8ELi0ELi0EEvPKiS1_Piii.has_dyn_sized_stack, 0
	.set .L_Z5benchILi5ELi32ELi8ELi0ELi0EEvPKiS1_Piii.has_recursion, 0
	.set .L_Z5benchILi5ELi32ELi8ELi0ELi0EEvPKiS1_Piii.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 704
; TotalNumSgprs: 16
; NumVgprs: 36
; NumAgprs: 0
; TotalNumVgprs: 36
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 32768 bytes/workgroup (compile time only)
; SGPRBlocks: 12
; VGPRBlocks: 10
; NumSGPRsForWavesPerEU: 102
; NumVGPRsForWavesPerEU: 81
; AccumOffset: 36
; Occupancy: 5
; WaveLimiterHint : 0
; COMPUTE_PGM_RSRC2:SCRATCH_EN: 0
; COMPUTE_PGM_RSRC2:USER_SGPR: 2
; COMPUTE_PGM_RSRC2:TRAP_HANDLER: 0
; COMPUTE_PGM_RSRC2:TGID_X_EN: 1
; COMPUTE_PGM_RSRC2:TGID_Y_EN: 0
; COMPUTE_PGM_RSRC2:TGID_Z_EN: 0
; COMPUTE_PGM_RSRC2:TIDIG_COMP_CNT: 0
; COMPUTE_PGM_RSRC3_GFX90A:ACCUM_OFFSET: 8
; COMPUTE_PGM_RSRC3_GFX90A:TG_SPLIT: 0
	.section	.text._Z5benchILi5ELi64ELi1ELi0ELi0EEvPKiS1_Piii,"axG",@progbits,_Z5benchILi5ELi64ELi1ELi0ELi0EEvPKiS1_Piii,comdat
	.protected	_Z5benchILi5ELi64ELi1ELi0ELi0EEvPKiS1_Piii ; -- Begin function _Z5benchILi5ELi64ELi1ELi0ELi0EEvPKiS1_Piii
	.globl	_Z5benchILi5ELi64ELi1ELi0ELi0EEvPKiS1_Piii
	.p2align	8
	.type	_Z5benchILi5ELi64ELi1ELi0ELi0EEvPKiS1_Piii,@function
_Z5benchILi5ELi64ELi1ELi0ELi0EEvPKiS1_Piii: ; @_Z5benchILi5ELi64ELi1ELi0ELi0EEvPKiS1_Piii
	.cfi_startproc
; %bb.0:
	.cfi_escape 0x0f, 0x04, 0x30, 0x36, 0xe9, 0x02 ; CFA is 0 in private_wave aspace
	.cfi_undefined 16
	s_load_dword s3, s[0:1], 0x2c
	s_waitcnt lgkmcnt(0)
	s_and_b32 s3, s3, 0xffff
	s_cmp_lg_u32 s3, 1
	s_cbranch_scc1 .LBB24_7
; %bb.1:
	v_sub_u32_e32 v1, 0x1ffe, v0
	v_lshrrev_b32_e32 v1, 1, v1
	v_add_u32_e32 v2, 1, v1
	v_lshlrev_b32_e32 v4, 2, v0
	v_and_b32_e32 v3, 0x1ff8, v2
	v_add_u32_e32 v6, 64, v4
	s_mov_b32 s6, 0
	s_mov_b64 s[4:5], 0
	v_mov_b32_e32 v5, 0
	s_mov_b32 s7, 0
.LBB24_2:                               ; =>This Inner Loop Header: Depth=1
	s_add_i32 s7, s7, 8
	v_lshl_add_u32 v7, s6, 2, v4
	s_add_i32 s6, s6, 16
	v_add_u32_e32 v8, 64, v6
	v_cmp_eq_u32_e32 vcc, s7, v3
	v_mov_b32_e32 v1, v6
	s_or_b64 s[4:5], vcc, s[4:5]
	v_mov_b32_e32 v6, v8
	ds_write2_b32 v7, v5, v5 offset1:1
	ds_write2_b32 v7, v5, v5 offset0:2 offset1:3
	ds_write2_b32 v7, v5, v5 offset0:4 offset1:5
	ds_write2_b32 v7, v5, v5 offset0:6 offset1:7
	ds_write2_b32 v7, v5, v5 offset0:8 offset1:9
	ds_write2_b32 v7, v5, v5 offset0:10 offset1:11
	ds_write2_b32 v7, v5, v5 offset0:12 offset1:13
	ds_write2_b32 v7, v5, v5 offset0:14 offset1:15
	s_andn2_b64 exec, exec, s[4:5]
	s_cbranch_execnz .LBB24_2
; %bb.3:
	s_or_b64 exec, exec, s[4:5]
	v_and_b32_e32 v2, 7, v2
	v_cmp_ne_u32_e32 vcc, 0, v2
	s_and_saveexec_b64 s[4:5], vcc
	s_cbranch_execz .LBB24_6
; %bb.4:
	v_sub_u32_e32 v2, 0, v2
	s_mov_b64 s[6:7], 0
	v_mov_b32_e32 v3, 0
.LBB24_5:                               ; =>This Inner Loop Header: Depth=1
	v_add_co_u32_e32 v2, vcc, 1, v2
	ds_write2_b32 v1, v3, v3 offset1:1
	s_or_b64 s[6:7], vcc, s[6:7]
	v_add_u32_e32 v1, 8, v1
	s_andn2_b64 exec, exec, s[6:7]
	s_cbranch_execnz .LBB24_5
.LBB24_6:
	s_or_b64 exec, exec, s[4:5]
	v_sub_u32_e32 v2, 0x2000, v0
	v_and_b32_e32 v3, 0x3ffe, v2
	v_add_u32_e32 v1, v0, v3
	v_cmp_ne_u32_e64 s[6:7], v2, v3
	s_and_saveexec_b64 s[4:5], s[6:7]
	s_cbranch_execnz .LBB24_8
	s_branch .LBB24_10
.LBB24_7:
	s_mov_b64 s[6:7], -1
	v_mov_b32_e32 v1, v0
	s_and_saveexec_b64 s[4:5], s[6:7]
	s_cbranch_execz .LBB24_10
.LBB24_8:
	v_lshlrev_b32_e32 v2, 2, v1
	s_lshl_b32 s8, s3, 2
	s_mov_b64 s[6:7], 0
	v_mov_b32_e32 v3, 0
	s_movk_i32 s9, 0x1fff
.LBB24_9:                               ; =>This Inner Loop Header: Depth=1
	v_add_u32_e32 v1, s3, v1
	v_cmp_lt_u32_e32 vcc, s9, v1
	ds_write_b32 v2, v3
	s_or_b64 s[6:7], vcc, s[6:7]
	v_add_u32_e32 v2, s8, v2
	s_andn2_b64 exec, exec, s[6:7]
	s_cbranch_execnz .LBB24_9
.LBB24_10:
	s_or_b64 exec, exec, s[4:5]
	s_load_dwordx2 s[4:5], s[0:1], 0x18
	s_waitcnt lgkmcnt(0)
	s_barrier
	s_cmp_lt_i32 s4, 1
	s_cbranch_scc1 .LBB24_13
; %bb.11:
	s_load_dwordx2 s[6:7], s[0:1], 0x0
	v_and_b32_e32 v1, 63, v0
	v_lshlrev_b32_e32 v1, 2, v1
	s_waitcnt lgkmcnt(0)
	global_load_dword v2, v1, s[6:7]
	v_mov_b32_e32 v1, 0
	.p2align	5, , 4
.LBB24_12:                              ; =>This Inner Loop Header: Depth=1
	s_waitcnt vmcnt(0)
	;;#ASMSTART
	ds_read2_b64 v[4:7], v2 offset1:64
	;;#ASMEND
	s_add_i32 s4, s4, -1
	;;#ASMSTART
	s_waitcnt lgkmcnt(0)
	;;#ASMEND
	s_cmp_lg_u32 s4, 0
	v_xor_b32_e32 v3, v4, v7
	v_bitop3_b32 v4, v4, s5, v7 bitop3:0x48
	v_xor_b32_e32 v1, v3, v1
	v_add_u32_e32 v2, v4, v2
	s_cbranch_scc1 .LBB24_12
	s_branch .LBB24_14
.LBB24_13:
	v_mov_b32_e32 v1, 0
.LBB24_14:
	s_load_dwordx2 s[0:1], s[0:1], 0x10
	s_mul_i32 s2, s2, s3
	v_add_u32_e32 v2, s2, v0
	v_mov_b32_e32 v3, 0
	s_waitcnt lgkmcnt(0)
	v_lshl_add_u64 v[2:3], v[2:3], 2, s[0:1]
	global_store_dword v[2:3], v1, off
	s_endpgm
.Lfunc_end24:
	.size	_Z5benchILi5ELi64ELi1ELi0ELi0EEvPKiS1_Piii, .Lfunc_end24-_Z5benchILi5ELi64ELi1ELi0ELi0EEvPKiS1_Piii
	.cfi_endproc
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel _Z5benchILi5ELi64ELi1ELi0ELi0EEvPKiS1_Piii
		.amdhsa_group_segment_fixed_size 32768
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size 288
		.amdhsa_user_sgpr_count 2
		.amdhsa_user_sgpr_dispatch_ptr 0
		.amdhsa_user_sgpr_queue_ptr 0
		.amdhsa_user_sgpr_kernarg_segment_ptr 1
		.amdhsa_user_sgpr_dispatch_id 0
		.amdhsa_user_sgpr_kernarg_preload_length 0
		.amdhsa_user_sgpr_kernarg_preload_offset 0
		.amdhsa_user_sgpr_private_segment_size 0
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_enable_private_segment 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 81
		.amdhsa_next_free_sgpr 96
		.amdhsa_accum_offset 12
		.amdhsa_reserve_vcc 1
		.amdhsa_float_round_mode_32 0
		.amdhsa_float_round_mode_16_64 0
		.amdhsa_float_denorm_mode_32 3
		.amdhsa_float_denorm_mode_16_64 3
		.amdhsa_dx10_clamp 1
		.amdhsa_ieee_mode 1
		.amdhsa_fp16_overflow 0
		.amdhsa_tg_split 0
		.amdhsa_exception_fp_ieee_invalid_op 0
		.amdhsa_exception_fp_denorm_src 0
		.amdhsa_exception_fp_ieee_div_zero 0
		.amdhsa_exception_fp_ieee_overflow 0
		.amdhsa_exception_fp_ieee_underflow 0
		.amdhsa_exception_fp_ieee_inexact 0
		.amdhsa_exception_int_div_zero 0
	.end_amdhsa_kernel
	.section	.text._Z5benchILi5ELi64ELi1ELi0ELi0EEvPKiS1_Piii,"axG",@progbits,_Z5benchILi5ELi64ELi1ELi0ELi0EEvPKiS1_Piii,comdat
                                        ; -- End function
	.set .L_Z5benchILi5ELi64ELi1ELi0ELi0EEvPKiS1_Piii.num_vgpr, 9
	.set .L_Z5benchILi5ELi64ELi1ELi0ELi0EEvPKiS1_Piii.num_agpr, 0
	.set .L_Z5benchILi5ELi64ELi1ELi0ELi0EEvPKiS1_Piii.numbered_sgpr, 10
	.set .L_Z5benchILi5ELi64ELi1ELi0ELi0EEvPKiS1_Piii.num_named_barrier, 0
	.set .L_Z5benchILi5ELi64ELi1ELi0ELi0EEvPKiS1_Piii.private_seg_size, 0
	.set .L_Z5benchILi5ELi64ELi1ELi0ELi0EEvPKiS1_Piii.uses_vcc, 1
	.set .L_Z5benchILi5ELi64ELi1ELi0ELi0EEvPKiS1_Piii.uses_flat_scratch, 0
	.set .L_Z5benchILi5ELi64ELi1ELi0ELi0EEvPKiS1_Piii.has_dyn_sized_stack, 0
	.set .L_Z5benchILi5ELi64ELi1ELi0ELi0EEvPKiS1_Piii.has_recursion, 0
	.set .L_Z5benchILi5ELi64ELi1ELi0ELi0EEvPKiS1_Piii.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 536
; TotalNumSgprs: 16
; NumVgprs: 9
; NumAgprs: 0
; TotalNumVgprs: 9
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 32768 bytes/workgroup (compile time only)
; SGPRBlocks: 12
; VGPRBlocks: 10
; NumSGPRsForWavesPerEU: 102
; NumVGPRsForWavesPerEU: 81
; AccumOffset: 12
; Occupancy: 5
; WaveLimiterHint : 0
; COMPUTE_PGM_RSRC2:SCRATCH_EN: 0
; COMPUTE_PGM_RSRC2:USER_SGPR: 2
; COMPUTE_PGM_RSRC2:TRAP_HANDLER: 0
; COMPUTE_PGM_RSRC2:TGID_X_EN: 1
; COMPUTE_PGM_RSRC2:TGID_Y_EN: 0
; COMPUTE_PGM_RSRC2:TGID_Z_EN: 0
; COMPUTE_PGM_RSRC2:TIDIG_COMP_CNT: 0
; COMPUTE_PGM_RSRC3_GFX90A:ACCUM_OFFSET: 2
; COMPUTE_PGM_RSRC3_GFX90A:TG_SPLIT: 0
	.section	.text._Z5benchILi5ELi64ELi8ELi0ELi0EEvPKiS1_Piii,"axG",@progbits,_Z5benchILi5ELi64ELi8ELi0ELi0EEvPKiS1_Piii,comdat
	.protected	_Z5benchILi5ELi64ELi8ELi0ELi0EEvPKiS1_Piii ; -- Begin function _Z5benchILi5ELi64ELi8ELi0ELi0EEvPKiS1_Piii
	.globl	_Z5benchILi5ELi64ELi8ELi0ELi0EEvPKiS1_Piii
	.p2align	8
	.type	_Z5benchILi5ELi64ELi8ELi0ELi0EEvPKiS1_Piii,@function
_Z5benchILi5ELi64ELi8ELi0ELi0EEvPKiS1_Piii: ; @_Z5benchILi5ELi64ELi8ELi0ELi0EEvPKiS1_Piii
	.cfi_startproc
; %bb.0:
	.cfi_escape 0x0f, 0x04, 0x30, 0x36, 0xe9, 0x02 ; CFA is 0 in private_wave aspace
	.cfi_undefined 16
	s_load_dword s3, s[0:1], 0x2c
	s_waitcnt lgkmcnt(0)
	s_and_b32 s3, s3, 0xffff
	s_cmp_lg_u32 s3, 1
	s_cbranch_scc1 .LBB25_7
; %bb.1:
	v_sub_u32_e32 v1, 0x1ffe, v0
	v_lshrrev_b32_e32 v1, 1, v1
	v_add_u32_e32 v2, 1, v1
	v_lshlrev_b32_e32 v4, 2, v0
	v_and_b32_e32 v3, 0x1ff8, v2
	v_add_u32_e32 v6, 64, v4
	s_mov_b32 s6, 0
	s_mov_b64 s[4:5], 0
	v_mov_b32_e32 v5, 0
	s_mov_b32 s7, 0
.LBB25_2:                               ; =>This Inner Loop Header: Depth=1
	s_add_i32 s7, s7, 8
	v_lshl_add_u32 v7, s6, 2, v4
	s_add_i32 s6, s6, 16
	v_add_u32_e32 v8, 64, v6
	v_cmp_eq_u32_e32 vcc, s7, v3
	v_mov_b32_e32 v1, v6
	s_or_b64 s[4:5], vcc, s[4:5]
	v_mov_b32_e32 v6, v8
	ds_write2_b32 v7, v5, v5 offset1:1
	ds_write2_b32 v7, v5, v5 offset0:2 offset1:3
	ds_write2_b32 v7, v5, v5 offset0:4 offset1:5
	ds_write2_b32 v7, v5, v5 offset0:6 offset1:7
	ds_write2_b32 v7, v5, v5 offset0:8 offset1:9
	ds_write2_b32 v7, v5, v5 offset0:10 offset1:11
	ds_write2_b32 v7, v5, v5 offset0:12 offset1:13
	ds_write2_b32 v7, v5, v5 offset0:14 offset1:15
	s_andn2_b64 exec, exec, s[4:5]
	s_cbranch_execnz .LBB25_2
; %bb.3:
	s_or_b64 exec, exec, s[4:5]
	v_and_b32_e32 v2, 7, v2
	v_cmp_ne_u32_e32 vcc, 0, v2
	s_and_saveexec_b64 s[4:5], vcc
	s_cbranch_execz .LBB25_6
; %bb.4:
	v_sub_u32_e32 v2, 0, v2
	s_mov_b64 s[6:7], 0
	v_mov_b32_e32 v3, 0
.LBB25_5:                               ; =>This Inner Loop Header: Depth=1
	v_add_co_u32_e32 v2, vcc, 1, v2
	ds_write2_b32 v1, v3, v3 offset1:1
	s_or_b64 s[6:7], vcc, s[6:7]
	v_add_u32_e32 v1, 8, v1
	s_andn2_b64 exec, exec, s[6:7]
	s_cbranch_execnz .LBB25_5
.LBB25_6:
	s_or_b64 exec, exec, s[4:5]
	v_sub_u32_e32 v2, 0x2000, v0
	v_and_b32_e32 v3, 0x3ffe, v2
	v_add_u32_e32 v1, v0, v3
	v_cmp_ne_u32_e64 s[6:7], v2, v3
	s_and_saveexec_b64 s[4:5], s[6:7]
	s_cbranch_execnz .LBB25_8
	s_branch .LBB25_10
.LBB25_7:
	s_mov_b64 s[6:7], -1
	v_mov_b32_e32 v1, v0
	s_and_saveexec_b64 s[4:5], s[6:7]
	s_cbranch_execz .LBB25_10
.LBB25_8:
	v_lshlrev_b32_e32 v2, 2, v1
	s_lshl_b32 s8, s3, 2
	s_mov_b64 s[6:7], 0
	v_mov_b32_e32 v3, 0
	s_movk_i32 s9, 0x1fff
.LBB25_9:                               ; =>This Inner Loop Header: Depth=1
	v_add_u32_e32 v1, s3, v1
	v_cmp_lt_u32_e32 vcc, s9, v1
	ds_write_b32 v2, v3
	s_or_b64 s[6:7], vcc, s[6:7]
	v_add_u32_e32 v2, s8, v2
	s_andn2_b64 exec, exec, s[6:7]
	s_cbranch_execnz .LBB25_9
.LBB25_10:
	s_or_b64 exec, exec, s[4:5]
	s_load_dwordx2 s[4:5], s[0:1], 0x18
	s_waitcnt lgkmcnt(0)
	s_barrier
	s_cmp_lt_i32 s4, 1
	s_cbranch_scc1 .LBB25_13
; %bb.11:
	s_load_dwordx2 s[6:7], s[0:1], 0x0
	v_and_b32_e32 v1, 63, v0
	v_lshlrev_b32_e32 v1, 2, v1
	s_waitcnt lgkmcnt(0)
	global_load_dword v2, v1, s[6:7]
	v_mov_b32_e32 v1, 0
	.p2align	5, , 4
.LBB25_12:                              ; =>This Inner Loop Header: Depth=1
	s_waitcnt vmcnt(0)
	;;#ASMSTART
	ds_read2_b64 v[4:7], v2 offset1:64
	;;#ASMEND
	;;#ASMSTART
	ds_read2_b64 v[8:11], v2 offset1:64
	;;#ASMEND
	;;#ASMSTART
	ds_read2_b64 v[12:15], v2 offset1:64
	;;#ASMEND
	;;#ASMSTART
	ds_read2_b64 v[16:19], v2 offset1:64
	;;#ASMEND
	;;#ASMSTART
	ds_read2_b64 v[20:23], v2 offset1:64
	;;#ASMEND
	;;#ASMSTART
	ds_read2_b64 v[24:27], v2 offset1:64
	;;#ASMEND
	;;#ASMSTART
	ds_read2_b64 v[28:31], v2 offset1:64
	;;#ASMEND
	;;#ASMSTART
	ds_read2_b64 v[32:35], v2 offset1:64
	;;#ASMEND
	s_add_i32 s4, s4, -1
	;;#ASMSTART
	s_waitcnt lgkmcnt(0)
	;;#ASMEND
	s_cmp_lg_u32 s4, 0
	v_xor_b32_e32 v3, v7, v4
	v_xor_b32_e32 v3, v11, v3
	v_xor_b32_e32 v3, v3, v8
	v_xor_b32_e32 v3, v15, v3
	v_xor_b32_e32 v3, v3, v12
	v_xor_b32_e32 v3, v19, v3
	v_xor_b32_e32 v3, v3, v16
	v_xor_b32_e32 v3, v23, v3
	v_xor_b32_e32 v3, v3, v20
	v_xor_b32_e32 v3, v27, v3
	v_xor_b32_e32 v3, v3, v24
	v_xor_b32_e32 v3, v31, v3
	v_xor_b32_e32 v3, v3, v28
	v_xor_b32_e32 v3, v35, v3
	v_xor_b32_e32 v4, v3, v32
	v_bitop3_b32 v3, v3, s5, v32 bitop3:0x48
	v_xor_b32_e32 v1, v4, v1
	v_add_u32_e32 v2, v3, v2
	s_cbranch_scc1 .LBB25_12
	s_branch .LBB25_14
.LBB25_13:
	v_mov_b32_e32 v1, 0
.LBB25_14:
	s_load_dwordx2 s[0:1], s[0:1], 0x10
	s_mul_i32 s2, s2, s3
	v_add_u32_e32 v2, s2, v0
	v_mov_b32_e32 v3, 0
	s_waitcnt lgkmcnt(0)
	v_lshl_add_u64 v[2:3], v[2:3], 2, s[0:1]
	global_store_dword v[2:3], v1, off
	s_endpgm
.Lfunc_end25:
	.size	_Z5benchILi5ELi64ELi8ELi0ELi0EEvPKiS1_Piii, .Lfunc_end25-_Z5benchILi5ELi64ELi8ELi0ELi0EEvPKiS1_Piii
	.cfi_endproc
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel _Z5benchILi5ELi64ELi8ELi0ELi0EEvPKiS1_Piii
		.amdhsa_group_segment_fixed_size 32768
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size 288
		.amdhsa_user_sgpr_count 2
		.amdhsa_user_sgpr_dispatch_ptr 0
		.amdhsa_user_sgpr_queue_ptr 0
		.amdhsa_user_sgpr_kernarg_segment_ptr 1
		.amdhsa_user_sgpr_dispatch_id 0
		.amdhsa_user_sgpr_kernarg_preload_length 0
		.amdhsa_user_sgpr_kernarg_preload_offset 0
		.amdhsa_user_sgpr_private_segment_size 0
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_enable_private_segment 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 81
		.amdhsa_next_free_sgpr 96
		.amdhsa_accum_offset 36
		.amdhsa_reserve_vcc 1
		.amdhsa_float_round_mode_32 0
		.amdhsa_float_round_mode_16_64 0
		.amdhsa_float_denorm_mode_32 3
		.amdhsa_float_denorm_mode_16_64 3
		.amdhsa_dx10_clamp 1
		.amdhsa_ieee_mode 1
		.amdhsa_fp16_overflow 0
		.amdhsa_tg_split 0
		.amdhsa_exception_fp_ieee_invalid_op 0
		.amdhsa_exception_fp_denorm_src 0
		.amdhsa_exception_fp_ieee_div_zero 0
		.amdhsa_exception_fp_ieee_overflow 0
		.amdhsa_exception_fp_ieee_underflow 0
		.amdhsa_exception_fp_ieee_inexact 0
		.amdhsa_exception_int_div_zero 0
	.end_amdhsa_kernel
	.section	.text._Z5benchILi5ELi64ELi8ELi0ELi0EEvPKiS1_Piii,"axG",@progbits,_Z5benchILi5ELi64ELi8ELi0ELi0EEvPKiS1_Piii,comdat
                                        ; -- End function
	.set .L_Z5benchILi5ELi64ELi8ELi0ELi0EEvPKiS1_Piii.num_vgpr, 36
	.set .L_Z5benchILi5ELi64ELi8ELi0ELi0EEvPKiS1_Piii.num_agpr, 0
	.set .L_Z5benchILi5ELi64ELi8ELi0ELi0EEvPKiS1_Piii.numbered_sgpr, 10
	.set .L_Z5benchILi5ELi64ELi8ELi0ELi0EEvPKiS1_Piii.num_named_barrier, 0
	.set .L_Z5benchILi5ELi64ELi8ELi0ELi0EEvPKiS1_Piii.private_seg_size, 0
	.set .L_Z5benchILi5ELi64ELi8ELi0ELi0EEvPKiS1_Piii.uses_vcc, 1
	.set .L_Z5benchILi5ELi64ELi8ELi0ELi0EEvPKiS1_Piii.uses_flat_scratch, 0
	.set .L_Z5benchILi5ELi64ELi8ELi0ELi0EEvPKiS1_Piii.has_dyn_sized_stack, 0
	.set .L_Z5benchILi5ELi64ELi8ELi0ELi0EEvPKiS1_Piii.has_recursion, 0
	.set .L_Z5benchILi5ELi64ELi8ELi0ELi0EEvPKiS1_Piii.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 704
; TotalNumSgprs: 16
; NumVgprs: 36
; NumAgprs: 0
; TotalNumVgprs: 36
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 32768 bytes/workgroup (compile time only)
; SGPRBlocks: 12
; VGPRBlocks: 10
; NumSGPRsForWavesPerEU: 102
; NumVGPRsForWavesPerEU: 81
; AccumOffset: 36
; Occupancy: 5
; WaveLimiterHint : 0
; COMPUTE_PGM_RSRC2:SCRATCH_EN: 0
; COMPUTE_PGM_RSRC2:USER_SGPR: 2
; COMPUTE_PGM_RSRC2:TRAP_HANDLER: 0
; COMPUTE_PGM_RSRC2:TGID_X_EN: 1
; COMPUTE_PGM_RSRC2:TGID_Y_EN: 0
; COMPUTE_PGM_RSRC2:TGID_Z_EN: 0
; COMPUTE_PGM_RSRC2:TIDIG_COMP_CNT: 0
; COMPUTE_PGM_RSRC3_GFX90A:ACCUM_OFFSET: 8
; COMPUTE_PGM_RSRC3_GFX90A:TG_SPLIT: 0
	.section	.text._Z5benchILi5ELi128ELi1ELi0ELi0EEvPKiS1_Piii,"axG",@progbits,_Z5benchILi5ELi128ELi1ELi0ELi0EEvPKiS1_Piii,comdat
	.protected	_Z5benchILi5ELi128ELi1ELi0ELi0EEvPKiS1_Piii ; -- Begin function _Z5benchILi5ELi128ELi1ELi0ELi0EEvPKiS1_Piii
	.globl	_Z5benchILi5ELi128ELi1ELi0ELi0EEvPKiS1_Piii
	.p2align	8
	.type	_Z5benchILi5ELi128ELi1ELi0ELi0EEvPKiS1_Piii,@function
_Z5benchILi5ELi128ELi1ELi0ELi0EEvPKiS1_Piii: ; @_Z5benchILi5ELi128ELi1ELi0ELi0EEvPKiS1_Piii
	.cfi_startproc
; %bb.0:
	.cfi_escape 0x0f, 0x04, 0x30, 0x36, 0xe9, 0x02 ; CFA is 0 in private_wave aspace
	.cfi_undefined 16
	s_load_dword s3, s[0:1], 0x2c
	s_waitcnt lgkmcnt(0)
	s_and_b32 s3, s3, 0xffff
	s_cmp_lg_u32 s3, 1
	s_cbranch_scc1 .LBB26_7
; %bb.1:
	v_sub_u32_e32 v1, 0x1ffe, v0
	v_lshrrev_b32_e32 v1, 1, v1
	v_add_u32_e32 v2, 1, v1
	v_lshlrev_b32_e32 v4, 2, v0
	v_and_b32_e32 v3, 0x1ff8, v2
	v_add_u32_e32 v6, 64, v4
	s_mov_b32 s6, 0
	s_mov_b64 s[4:5], 0
	v_mov_b32_e32 v5, 0
	s_mov_b32 s7, 0
.LBB26_2:                               ; =>This Inner Loop Header: Depth=1
	s_add_i32 s7, s7, 8
	v_lshl_add_u32 v7, s6, 2, v4
	s_add_i32 s6, s6, 16
	v_add_u32_e32 v8, 64, v6
	v_cmp_eq_u32_e32 vcc, s7, v3
	v_mov_b32_e32 v1, v6
	s_or_b64 s[4:5], vcc, s[4:5]
	v_mov_b32_e32 v6, v8
	ds_write2_b32 v7, v5, v5 offset1:1
	ds_write2_b32 v7, v5, v5 offset0:2 offset1:3
	ds_write2_b32 v7, v5, v5 offset0:4 offset1:5
	ds_write2_b32 v7, v5, v5 offset0:6 offset1:7
	ds_write2_b32 v7, v5, v5 offset0:8 offset1:9
	ds_write2_b32 v7, v5, v5 offset0:10 offset1:11
	ds_write2_b32 v7, v5, v5 offset0:12 offset1:13
	ds_write2_b32 v7, v5, v5 offset0:14 offset1:15
	s_andn2_b64 exec, exec, s[4:5]
	s_cbranch_execnz .LBB26_2
; %bb.3:
	s_or_b64 exec, exec, s[4:5]
	v_and_b32_e32 v2, 7, v2
	v_cmp_ne_u32_e32 vcc, 0, v2
	s_and_saveexec_b64 s[4:5], vcc
	s_cbranch_execz .LBB26_6
; %bb.4:
	v_sub_u32_e32 v2, 0, v2
	s_mov_b64 s[6:7], 0
	v_mov_b32_e32 v3, 0
.LBB26_5:                               ; =>This Inner Loop Header: Depth=1
	v_add_co_u32_e32 v2, vcc, 1, v2
	ds_write2_b32 v1, v3, v3 offset1:1
	s_or_b64 s[6:7], vcc, s[6:7]
	v_add_u32_e32 v1, 8, v1
	s_andn2_b64 exec, exec, s[6:7]
	s_cbranch_execnz .LBB26_5
.LBB26_6:
	s_or_b64 exec, exec, s[4:5]
	v_sub_u32_e32 v2, 0x2000, v0
	v_and_b32_e32 v3, 0x3ffe, v2
	v_add_u32_e32 v1, v0, v3
	v_cmp_ne_u32_e64 s[6:7], v2, v3
	s_and_saveexec_b64 s[4:5], s[6:7]
	s_cbranch_execnz .LBB26_8
	s_branch .LBB26_10
.LBB26_7:
	s_mov_b64 s[6:7], -1
	v_mov_b32_e32 v1, v0
	s_and_saveexec_b64 s[4:5], s[6:7]
	s_cbranch_execz .LBB26_10
.LBB26_8:
	v_lshlrev_b32_e32 v2, 2, v1
	s_lshl_b32 s8, s3, 2
	s_mov_b64 s[6:7], 0
	v_mov_b32_e32 v3, 0
	s_movk_i32 s9, 0x1fff
.LBB26_9:                               ; =>This Inner Loop Header: Depth=1
	v_add_u32_e32 v1, s3, v1
	v_cmp_lt_u32_e32 vcc, s9, v1
	ds_write_b32 v2, v3
	s_or_b64 s[6:7], vcc, s[6:7]
	v_add_u32_e32 v2, s8, v2
	s_andn2_b64 exec, exec, s[6:7]
	s_cbranch_execnz .LBB26_9
.LBB26_10:
	s_or_b64 exec, exec, s[4:5]
	s_load_dwordx2 s[4:5], s[0:1], 0x18
	s_waitcnt lgkmcnt(0)
	s_barrier
	s_cmp_lt_i32 s4, 1
	s_cbranch_scc1 .LBB26_13
; %bb.11:
	s_load_dwordx2 s[6:7], s[0:1], 0x0
	v_and_b32_e32 v1, 63, v0
	v_lshlrev_b32_e32 v1, 2, v1
	s_waitcnt lgkmcnt(0)
	global_load_dword v2, v1, s[6:7]
	v_mov_b32_e32 v1, 0
	.p2align	5, , 4
.LBB26_12:                              ; =>This Inner Loop Header: Depth=1
	s_waitcnt vmcnt(0)
	;;#ASMSTART
	ds_read2_b64 v[4:7], v2 offset1:0x80
	;;#ASMEND
	s_add_i32 s4, s4, -1
	;;#ASMSTART
	s_waitcnt lgkmcnt(0)
	;;#ASMEND
	s_cmp_lg_u32 s4, 0
	v_xor_b32_e32 v3, v4, v7
	v_bitop3_b32 v4, v4, s5, v7 bitop3:0x48
	v_xor_b32_e32 v1, v3, v1
	v_add_u32_e32 v2, v4, v2
	s_cbranch_scc1 .LBB26_12
	s_branch .LBB26_14
.LBB26_13:
	v_mov_b32_e32 v1, 0
.LBB26_14:
	s_load_dwordx2 s[0:1], s[0:1], 0x10
	s_mul_i32 s2, s2, s3
	v_add_u32_e32 v2, s2, v0
	v_mov_b32_e32 v3, 0
	s_waitcnt lgkmcnt(0)
	v_lshl_add_u64 v[2:3], v[2:3], 2, s[0:1]
	global_store_dword v[2:3], v1, off
	s_endpgm
.Lfunc_end26:
	.size	_Z5benchILi5ELi128ELi1ELi0ELi0EEvPKiS1_Piii, .Lfunc_end26-_Z5benchILi5ELi128ELi1ELi0ELi0EEvPKiS1_Piii
	.cfi_endproc
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel _Z5benchILi5ELi128ELi1ELi0ELi0EEvPKiS1_Piii
		.amdhsa_group_segment_fixed_size 32768
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size 288
		.amdhsa_user_sgpr_count 2
		.amdhsa_user_sgpr_dispatch_ptr 0
		.amdhsa_user_sgpr_queue_ptr 0
		.amdhsa_user_sgpr_kernarg_segment_ptr 1
		.amdhsa_user_sgpr_dispatch_id 0
		.amdhsa_user_sgpr_kernarg_preload_length 0
		.amdhsa_user_sgpr_kernarg_preload_offset 0
		.amdhsa_user_sgpr_private_segment_size 0
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_enable_private_segment 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 81
		.amdhsa_next_free_sgpr 96
		.amdhsa_accum_offset 12
		.amdhsa_reserve_vcc 1
		.amdhsa_float_round_mode_32 0
		.amdhsa_float_round_mode_16_64 0
		.amdhsa_float_denorm_mode_32 3
		.amdhsa_float_denorm_mode_16_64 3
		.amdhsa_dx10_clamp 1
		.amdhsa_ieee_mode 1
		.amdhsa_fp16_overflow 0
		.amdhsa_tg_split 0
		.amdhsa_exception_fp_ieee_invalid_op 0
		.amdhsa_exception_fp_denorm_src 0
		.amdhsa_exception_fp_ieee_div_zero 0
		.amdhsa_exception_fp_ieee_overflow 0
		.amdhsa_exception_fp_ieee_underflow 0
		.amdhsa_exception_fp_ieee_inexact 0
		.amdhsa_exception_int_div_zero 0
	.end_amdhsa_kernel
	.section	.text._Z5benchILi5ELi128ELi1ELi0ELi0EEvPKiS1_Piii,"axG",@progbits,_Z5benchILi5ELi128ELi1ELi0ELi0EEvPKiS1_Piii,comdat
                                        ; -- End function
	.set .L_Z5benchILi5ELi128ELi1ELi0ELi0EEvPKiS1_Piii.num_vgpr, 9
	.set .L_Z5benchILi5ELi128ELi1ELi0ELi0EEvPKiS1_Piii.num_agpr, 0
	.set .L_Z5benchILi5ELi128ELi1ELi0ELi0EEvPKiS1_Piii.numbered_sgpr, 10
	.set .L_Z5benchILi5ELi128ELi1ELi0ELi0EEvPKiS1_Piii.num_named_barrier, 0
	.set .L_Z5benchILi5ELi128ELi1ELi0ELi0EEvPKiS1_Piii.private_seg_size, 0
	.set .L_Z5benchILi5ELi128ELi1ELi0ELi0EEvPKiS1_Piii.uses_vcc, 1
	.set .L_Z5benchILi5ELi128ELi1ELi0ELi0EEvPKiS1_Piii.uses_flat_scratch, 0
	.set .L_Z5benchILi5ELi128ELi1ELi0ELi0EEvPKiS1_Piii.has_dyn_sized_stack, 0
	.set .L_Z5benchILi5ELi128ELi1ELi0ELi0EEvPKiS1_Piii.has_recursion, 0
	.set .L_Z5benchILi5ELi128ELi1ELi0ELi0EEvPKiS1_Piii.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 536
; TotalNumSgprs: 16
; NumVgprs: 9
; NumAgprs: 0
; TotalNumVgprs: 9
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 32768 bytes/workgroup (compile time only)
; SGPRBlocks: 12
; VGPRBlocks: 10
; NumSGPRsForWavesPerEU: 102
; NumVGPRsForWavesPerEU: 81
; AccumOffset: 12
; Occupancy: 5
; WaveLimiterHint : 0
; COMPUTE_PGM_RSRC2:SCRATCH_EN: 0
; COMPUTE_PGM_RSRC2:USER_SGPR: 2
; COMPUTE_PGM_RSRC2:TRAP_HANDLER: 0
; COMPUTE_PGM_RSRC2:TGID_X_EN: 1
; COMPUTE_PGM_RSRC2:TGID_Y_EN: 0
; COMPUTE_PGM_RSRC2:TGID_Z_EN: 0
; COMPUTE_PGM_RSRC2:TIDIG_COMP_CNT: 0
; COMPUTE_PGM_RSRC3_GFX90A:ACCUM_OFFSET: 2
; COMPUTE_PGM_RSRC3_GFX90A:TG_SPLIT: 0
	.section	.text._Z5benchILi5ELi128ELi8ELi0ELi0EEvPKiS1_Piii,"axG",@progbits,_Z5benchILi5ELi128ELi8ELi0ELi0EEvPKiS1_Piii,comdat
	.protected	_Z5benchILi5ELi128ELi8ELi0ELi0EEvPKiS1_Piii ; -- Begin function _Z5benchILi5ELi128ELi8ELi0ELi0EEvPKiS1_Piii
	.globl	_Z5benchILi5ELi128ELi8ELi0ELi0EEvPKiS1_Piii
	.p2align	8
	.type	_Z5benchILi5ELi128ELi8ELi0ELi0EEvPKiS1_Piii,@function
_Z5benchILi5ELi128ELi8ELi0ELi0EEvPKiS1_Piii: ; @_Z5benchILi5ELi128ELi8ELi0ELi0EEvPKiS1_Piii
	.cfi_startproc
; %bb.0:
	.cfi_escape 0x0f, 0x04, 0x30, 0x36, 0xe9, 0x02 ; CFA is 0 in private_wave aspace
	.cfi_undefined 16
	s_load_dword s3, s[0:1], 0x2c
	s_waitcnt lgkmcnt(0)
	s_and_b32 s3, s3, 0xffff
	s_cmp_lg_u32 s3, 1
	s_cbranch_scc1 .LBB27_7
; %bb.1:
	v_sub_u32_e32 v1, 0x1ffe, v0
	v_lshrrev_b32_e32 v1, 1, v1
	v_add_u32_e32 v2, 1, v1
	v_lshlrev_b32_e32 v4, 2, v0
	v_and_b32_e32 v3, 0x1ff8, v2
	v_add_u32_e32 v6, 64, v4
	s_mov_b32 s6, 0
	s_mov_b64 s[4:5], 0
	v_mov_b32_e32 v5, 0
	s_mov_b32 s7, 0
.LBB27_2:                               ; =>This Inner Loop Header: Depth=1
	s_add_i32 s7, s7, 8
	v_lshl_add_u32 v7, s6, 2, v4
	s_add_i32 s6, s6, 16
	v_add_u32_e32 v8, 64, v6
	v_cmp_eq_u32_e32 vcc, s7, v3
	v_mov_b32_e32 v1, v6
	s_or_b64 s[4:5], vcc, s[4:5]
	v_mov_b32_e32 v6, v8
	ds_write2_b32 v7, v5, v5 offset1:1
	ds_write2_b32 v7, v5, v5 offset0:2 offset1:3
	ds_write2_b32 v7, v5, v5 offset0:4 offset1:5
	ds_write2_b32 v7, v5, v5 offset0:6 offset1:7
	ds_write2_b32 v7, v5, v5 offset0:8 offset1:9
	ds_write2_b32 v7, v5, v5 offset0:10 offset1:11
	ds_write2_b32 v7, v5, v5 offset0:12 offset1:13
	ds_write2_b32 v7, v5, v5 offset0:14 offset1:15
	s_andn2_b64 exec, exec, s[4:5]
	s_cbranch_execnz .LBB27_2
; %bb.3:
	s_or_b64 exec, exec, s[4:5]
	v_and_b32_e32 v2, 7, v2
	v_cmp_ne_u32_e32 vcc, 0, v2
	s_and_saveexec_b64 s[4:5], vcc
	s_cbranch_execz .LBB27_6
; %bb.4:
	v_sub_u32_e32 v2, 0, v2
	s_mov_b64 s[6:7], 0
	v_mov_b32_e32 v3, 0
.LBB27_5:                               ; =>This Inner Loop Header: Depth=1
	v_add_co_u32_e32 v2, vcc, 1, v2
	ds_write2_b32 v1, v3, v3 offset1:1
	s_or_b64 s[6:7], vcc, s[6:7]
	v_add_u32_e32 v1, 8, v1
	s_andn2_b64 exec, exec, s[6:7]
	s_cbranch_execnz .LBB27_5
.LBB27_6:
	s_or_b64 exec, exec, s[4:5]
	v_sub_u32_e32 v2, 0x2000, v0
	v_and_b32_e32 v3, 0x3ffe, v2
	v_add_u32_e32 v1, v0, v3
	v_cmp_ne_u32_e64 s[6:7], v2, v3
	s_and_saveexec_b64 s[4:5], s[6:7]
	s_cbranch_execnz .LBB27_8
	s_branch .LBB27_10
.LBB27_7:
	s_mov_b64 s[6:7], -1
	v_mov_b32_e32 v1, v0
	s_and_saveexec_b64 s[4:5], s[6:7]
	s_cbranch_execz .LBB27_10
.LBB27_8:
	v_lshlrev_b32_e32 v2, 2, v1
	s_lshl_b32 s8, s3, 2
	s_mov_b64 s[6:7], 0
	v_mov_b32_e32 v3, 0
	s_movk_i32 s9, 0x1fff
.LBB27_9:                               ; =>This Inner Loop Header: Depth=1
	v_add_u32_e32 v1, s3, v1
	v_cmp_lt_u32_e32 vcc, s9, v1
	ds_write_b32 v2, v3
	s_or_b64 s[6:7], vcc, s[6:7]
	v_add_u32_e32 v2, s8, v2
	s_andn2_b64 exec, exec, s[6:7]
	s_cbranch_execnz .LBB27_9
.LBB27_10:
	s_or_b64 exec, exec, s[4:5]
	s_load_dwordx2 s[4:5], s[0:1], 0x18
	s_waitcnt lgkmcnt(0)
	s_barrier
	s_cmp_lt_i32 s4, 1
	s_cbranch_scc1 .LBB27_13
; %bb.11:
	s_load_dwordx2 s[6:7], s[0:1], 0x0
	v_and_b32_e32 v1, 63, v0
	v_lshlrev_b32_e32 v1, 2, v1
	s_waitcnt lgkmcnt(0)
	global_load_dword v2, v1, s[6:7]
	v_mov_b32_e32 v1, 0
	.p2align	5, , 4
.LBB27_12:                              ; =>This Inner Loop Header: Depth=1
	s_waitcnt vmcnt(0)
	;;#ASMSTART
	ds_read2_b64 v[4:7], v2 offset1:0x80
	;;#ASMEND
	;;#ASMSTART
	ds_read2_b64 v[8:11], v2 offset1:0x80
	;;#ASMEND
	;;#ASMSTART
	ds_read2_b64 v[12:15], v2 offset1:0x80
	;;#ASMEND
	;;#ASMSTART
	ds_read2_b64 v[16:19], v2 offset1:0x80
	;;#ASMEND
	;;#ASMSTART
	ds_read2_b64 v[20:23], v2 offset1:0x80
	;;#ASMEND
	;;#ASMSTART
	ds_read2_b64 v[24:27], v2 offset1:0x80
	;;#ASMEND
	;;#ASMSTART
	ds_read2_b64 v[28:31], v2 offset1:0x80
	;;#ASMEND
	;;#ASMSTART
	ds_read2_b64 v[32:35], v2 offset1:0x80
	;;#ASMEND
	s_add_i32 s4, s4, -1
	;;#ASMSTART
	s_waitcnt lgkmcnt(0)
	;;#ASMEND
	s_cmp_lg_u32 s4, 0
	v_xor_b32_e32 v3, v7, v4
	v_xor_b32_e32 v3, v11, v3
	v_xor_b32_e32 v3, v3, v8
	v_xor_b32_e32 v3, v15, v3
	v_xor_b32_e32 v3, v3, v12
	v_xor_b32_e32 v3, v19, v3
	v_xor_b32_e32 v3, v3, v16
	v_xor_b32_e32 v3, v23, v3
	v_xor_b32_e32 v3, v3, v20
	v_xor_b32_e32 v3, v27, v3
	v_xor_b32_e32 v3, v3, v24
	v_xor_b32_e32 v3, v31, v3
	v_xor_b32_e32 v3, v3, v28
	v_xor_b32_e32 v3, v35, v3
	v_xor_b32_e32 v4, v3, v32
	v_bitop3_b32 v3, v3, s5, v32 bitop3:0x48
	v_xor_b32_e32 v1, v4, v1
	v_add_u32_e32 v2, v3, v2
	s_cbranch_scc1 .LBB27_12
	s_branch .LBB27_14
.LBB27_13:
	v_mov_b32_e32 v1, 0
.LBB27_14:
	s_load_dwordx2 s[0:1], s[0:1], 0x10
	s_mul_i32 s2, s2, s3
	v_add_u32_e32 v2, s2, v0
	v_mov_b32_e32 v3, 0
	s_waitcnt lgkmcnt(0)
	v_lshl_add_u64 v[2:3], v[2:3], 2, s[0:1]
	global_store_dword v[2:3], v1, off
	s_endpgm
.Lfunc_end27:
	.size	_Z5benchILi5ELi128ELi8ELi0ELi0EEvPKiS1_Piii, .Lfunc_end27-_Z5benchILi5ELi128ELi8ELi0ELi0EEvPKiS1_Piii
	.cfi_endproc
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel _Z5benchILi5ELi128ELi8ELi0ELi0EEvPKiS1_Piii
		.amdhsa_group_segment_fixed_size 32768
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size 288
		.amdhsa_user_sgpr_count 2
		.amdhsa_user_sgpr_dispatch_ptr 0
		.amdhsa_user_sgpr_queue_ptr 0
		.amdhsa_user_sgpr_kernarg_segment_ptr 1
		.amdhsa_user_sgpr_dispatch_id 0
		.amdhsa_user_sgpr_kernarg_preload_length 0
		.amdhsa_user_sgpr_kernarg_preload_offset 0
		.amdhsa_user_sgpr_private_segment_size 0
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_enable_private_segment 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 81
		.amdhsa_next_free_sgpr 96
		.amdhsa_accum_offset 36
		.amdhsa_reserve_vcc 1
		.amdhsa_float_round_mode_32 0
		.amdhsa_float_round_mode_16_64 0
		.amdhsa_float_denorm_mode_32 3
		.amdhsa_float_denorm_mode_16_64 3
		.amdhsa_dx10_clamp 1
		.amdhsa_ieee_mode 1
		.amdhsa_fp16_overflow 0
		.amdhsa_tg_split 0
		.amdhsa_exception_fp_ieee_invalid_op 0
		.amdhsa_exception_fp_denorm_src 0
		.amdhsa_exception_fp_ieee_div_zero 0
		.amdhsa_exception_fp_ieee_overflow 0
		.amdhsa_exception_fp_ieee_underflow 0
		.amdhsa_exception_fp_ieee_inexact 0
		.amdhsa_exception_int_div_zero 0
	.end_amdhsa_kernel
	.section	.text._Z5benchILi5ELi128ELi8ELi0ELi0EEvPKiS1_Piii,"axG",@progbits,_Z5benchILi5ELi128ELi8ELi0ELi0EEvPKiS1_Piii,comdat
                                        ; -- End function
	.set .L_Z5benchILi5ELi128ELi8ELi0ELi0EEvPKiS1_Piii.num_vgpr, 36
	.set .L_Z5benchILi5ELi128ELi8ELi0ELi0EEvPKiS1_Piii.num_agpr, 0
	.set .L_Z5benchILi5ELi128ELi8ELi0ELi0EEvPKiS1_Piii.numbered_sgpr, 10
	.set .L_Z5benchILi5ELi128ELi8ELi0ELi0EEvPKiS1_Piii.num_named_barrier, 0
	.set .L_Z5benchILi5ELi128ELi8ELi0ELi0EEvPKiS1_Piii.private_seg_size, 0
	.set .L_Z5benchILi5ELi128ELi8ELi0ELi0EEvPKiS1_Piii.uses_vcc, 1
	.set .L_Z5benchILi5ELi128ELi8ELi0ELi0EEvPKiS1_Piii.uses_flat_scratch, 0
	.set .L_Z5benchILi5ELi128ELi8ELi0ELi0EEvPKiS1_Piii.has_dyn_sized_stack, 0
	.set .L_Z5benchILi5ELi128ELi8ELi0ELi0EEvPKiS1_Piii.has_recursion, 0
	.set .L_Z5benchILi5ELi128ELi8ELi0ELi0EEvPKiS1_Piii.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 704
; TotalNumSgprs: 16
; NumVgprs: 36
; NumAgprs: 0
; TotalNumVgprs: 36
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 32768 bytes/workgroup (compile time only)
; SGPRBlocks: 12
; VGPRBlocks: 10
; NumSGPRsForWavesPerEU: 102
; NumVGPRsForWavesPerEU: 81
; AccumOffset: 36
; Occupancy: 5
; WaveLimiterHint : 0
; COMPUTE_PGM_RSRC2:SCRATCH_EN: 0
; COMPUTE_PGM_RSRC2:USER_SGPR: 2
; COMPUTE_PGM_RSRC2:TRAP_HANDLER: 0
; COMPUTE_PGM_RSRC2:TGID_X_EN: 1
; COMPUTE_PGM_RSRC2:TGID_Y_EN: 0
; COMPUTE_PGM_RSRC2:TGID_Z_EN: 0
; COMPUTE_PGM_RSRC2:TIDIG_COMP_CNT: 0
; COMPUTE_PGM_RSRC3_GFX90A:ACCUM_OFFSET: 8
; COMPUTE_PGM_RSRC3_GFX90A:TG_SPLIT: 0
	.section	.text._Z5benchILi3ELi0ELi1ELi1ELi0EEvPKiS1_Piii,"axG",@progbits,_Z5benchILi3ELi0ELi1ELi1ELi0EEvPKiS1_Piii,comdat
	.protected	_Z5benchILi3ELi0ELi1ELi1ELi0EEvPKiS1_Piii ; -- Begin function _Z5benchILi3ELi0ELi1ELi1ELi0EEvPKiS1_Piii
	.globl	_Z5benchILi3ELi0ELi1ELi1ELi0EEvPKiS1_Piii
	.p2align	8
	.type	_Z5benchILi3ELi0ELi1ELi1ELi0EEvPKiS1_Piii,@function
_Z5benchILi3ELi0ELi1ELi1ELi0EEvPKiS1_Piii: ; @_Z5benchILi3ELi0ELi1ELi1ELi0EEvPKiS1_Piii
	.cfi_startproc
; %bb.0:
	.cfi_escape 0x0f, 0x04, 0x30, 0x36, 0xe9, 0x02 ; CFA is 0 in private_wave aspace
	.cfi_undefined 16
	s_load_dword s3, s[0:1], 0x2c
	s_waitcnt lgkmcnt(0)
	s_and_b32 s3, s3, 0xffff
	s_cmp_lg_u32 s3, 1
	s_cbranch_scc1 .LBB28_7
; %bb.1:
	v_sub_u32_e32 v1, 0x1ffe, v0
	v_lshrrev_b32_e32 v1, 1, v1
	v_add_u32_e32 v2, 1, v1
	v_lshlrev_b32_e32 v4, 2, v0
	v_and_b32_e32 v3, 0x1ff8, v2
	v_add_u32_e32 v6, 64, v4
	s_mov_b32 s6, 0
	s_mov_b64 s[4:5], 0
	v_mov_b32_e32 v5, 0
	s_mov_b32 s7, 0
.LBB28_2:                               ; =>This Inner Loop Header: Depth=1
	s_add_i32 s7, s7, 8
	v_lshl_add_u32 v7, s6, 2, v4
	s_add_i32 s6, s6, 16
	v_add_u32_e32 v8, 64, v6
	v_cmp_eq_u32_e32 vcc, s7, v3
	v_mov_b32_e32 v1, v6
	s_or_b64 s[4:5], vcc, s[4:5]
	v_mov_b32_e32 v6, v8
	ds_write2_b32 v7, v5, v5 offset1:1
	ds_write2_b32 v7, v5, v5 offset0:2 offset1:3
	ds_write2_b32 v7, v5, v5 offset0:4 offset1:5
	ds_write2_b32 v7, v5, v5 offset0:6 offset1:7
	ds_write2_b32 v7, v5, v5 offset0:8 offset1:9
	ds_write2_b32 v7, v5, v5 offset0:10 offset1:11
	ds_write2_b32 v7, v5, v5 offset0:12 offset1:13
	ds_write2_b32 v7, v5, v5 offset0:14 offset1:15
	s_andn2_b64 exec, exec, s[4:5]
	s_cbranch_execnz .LBB28_2
; %bb.3:
	s_or_b64 exec, exec, s[4:5]
	v_and_b32_e32 v2, 7, v2
	v_cmp_ne_u32_e32 vcc, 0, v2
	s_and_saveexec_b64 s[4:5], vcc
	s_cbranch_execz .LBB28_6
; %bb.4:
	v_sub_u32_e32 v2, 0, v2
	s_mov_b64 s[6:7], 0
	v_mov_b32_e32 v3, 0
.LBB28_5:                               ; =>This Inner Loop Header: Depth=1
	v_add_co_u32_e32 v2, vcc, 1, v2
	ds_write2_b32 v1, v3, v3 offset1:1
	s_or_b64 s[6:7], vcc, s[6:7]
	v_add_u32_e32 v1, 8, v1
	s_andn2_b64 exec, exec, s[6:7]
	s_cbranch_execnz .LBB28_5
.LBB28_6:
	s_or_b64 exec, exec, s[4:5]
	v_sub_u32_e32 v2, 0x2000, v0
	v_and_b32_e32 v3, 0x3ffe, v2
	v_add_u32_e32 v1, v0, v3
	v_cmp_ne_u32_e64 s[6:7], v2, v3
	s_and_saveexec_b64 s[4:5], s[6:7]
	s_cbranch_execnz .LBB28_8
	s_branch .LBB28_10
.LBB28_7:
	s_mov_b64 s[6:7], -1
	v_mov_b32_e32 v1, v0
	s_and_saveexec_b64 s[4:5], s[6:7]
	s_cbranch_execz .LBB28_10
.LBB28_8:
	v_lshlrev_b32_e32 v2, 2, v1
	s_lshl_b32 s8, s3, 2
	s_mov_b64 s[6:7], 0
	v_mov_b32_e32 v3, 0
	s_movk_i32 s9, 0x1fff
.LBB28_9:                               ; =>This Inner Loop Header: Depth=1
	v_add_u32_e32 v1, s3, v1
	v_cmp_lt_u32_e32 vcc, s9, v1
	ds_write_b32 v2, v3
	s_or_b64 s[6:7], vcc, s[6:7]
	v_add_u32_e32 v2, s8, v2
	s_andn2_b64 exec, exec, s[6:7]
	s_cbranch_execnz .LBB28_9
.LBB28_10:
	s_or_b64 exec, exec, s[4:5]
	s_load_dwordx2 s[4:5], s[0:1], 0x18
	v_mov_b32_e32 v1, 0
	s_waitcnt lgkmcnt(0)
	s_barrier
	s_cmp_lt_i32 s4, 1
	s_cbranch_scc1 .LBB28_13
; %bb.11:
	s_load_dwordx2 s[6:7], s[0:1], 0x0
	v_and_b32_e32 v2, 63, v0
	v_lshlrev_b32_e32 v2, 2, v2
	s_waitcnt lgkmcnt(0)
	global_load_dword v2, v2, s[6:7]
	s_mov_b32 s6, 0
	.p2align	5, , 4
.LBB28_12:                              ; =>This Inner Loop Header: Depth=1
	s_and_b32 s7, s6, 0xf0
	s_waitcnt vmcnt(0)
	v_add_u32_e32 v3, s7, v2
	;;#ASMSTART
	ds_read_b128 v[4:7], v3
	;;#ASMEND
	s_add_i32 s4, s4, -1
	;;#ASMSTART
	s_waitcnt lgkmcnt(0)
	;;#ASMEND
	s_add_i32 s6, s6, 16
	v_xor_b32_e32 v3, v4, v7
	v_bitop3_b32 v4, v4, s5, v7 bitop3:0x48
	v_xor_b32_e32 v1, v3, v1
	s_cmp_lg_u32 s4, 0
	v_add_u32_e32 v2, v4, v2
	s_cbranch_scc1 .LBB28_12
	s_branch .LBB28_14
.LBB28_13:
	v_mov_b32_e32 v1, 0
.LBB28_14:
	s_load_dwordx2 s[0:1], s[0:1], 0x10
	s_mul_i32 s2, s2, s3
	v_add_u32_e32 v2, s2, v0
	v_mov_b32_e32 v3, 0
	s_waitcnt lgkmcnt(0)
	v_lshl_add_u64 v[2:3], v[2:3], 2, s[0:1]
	global_store_dword v[2:3], v1, off
	s_endpgm
.Lfunc_end28:
	.size	_Z5benchILi3ELi0ELi1ELi1ELi0EEvPKiS1_Piii, .Lfunc_end28-_Z5benchILi3ELi0ELi1ELi1ELi0EEvPKiS1_Piii
	.cfi_endproc
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel _Z5benchILi3ELi0ELi1ELi1ELi0EEvPKiS1_Piii
		.amdhsa_group_segment_fixed_size 32768
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size 288
		.amdhsa_user_sgpr_count 2
		.amdhsa_user_sgpr_dispatch_ptr 0
		.amdhsa_user_sgpr_queue_ptr 0
		.amdhsa_user_sgpr_kernarg_segment_ptr 1
		.amdhsa_user_sgpr_dispatch_id 0
		.amdhsa_user_sgpr_kernarg_preload_length 0
		.amdhsa_user_sgpr_kernarg_preload_offset 0
		.amdhsa_user_sgpr_private_segment_size 0
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_enable_private_segment 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 81
		.amdhsa_next_free_sgpr 96
		.amdhsa_accum_offset 12
		.amdhsa_reserve_vcc 1
		.amdhsa_float_round_mode_32 0
		.amdhsa_float_round_mode_16_64 0
		.amdhsa_float_denorm_mode_32 3
		.amdhsa_float_denorm_mode_16_64 3
		.amdhsa_dx10_clamp 1
		.amdhsa_ieee_mode 1
		.amdhsa_fp16_overflow 0
		.amdhsa_tg_split 0
		.amdhsa_exception_fp_ieee_invalid_op 0
		.amdhsa_exception_fp_denorm_src 0
		.amdhsa_exception_fp_ieee_div_zero 0
		.amdhsa_exception_fp_ieee_overflow 0
		.amdhsa_exception_fp_ieee_underflow 0
		.amdhsa_exception_fp_ieee_inexact 0
		.amdhsa_exception_int_div_zero 0
	.end_amdhsa_kernel
	.section	.text._Z5benchILi3ELi0ELi1ELi1ELi0EEvPKiS1_Piii,"axG",@progbits,_Z5benchILi3ELi0ELi1ELi1ELi0EEvPKiS1_Piii,comdat
                                        ; -- End function
	.set .L_Z5benchILi3ELi0ELi1ELi1ELi0EEvPKiS1_Piii.num_vgpr, 9
	.set .L_Z5benchILi3ELi0ELi1ELi1ELi0EEvPKiS1_Piii.num_agpr, 0
	.set .L_Z5benchILi3ELi0ELi1ELi1ELi0EEvPKiS1_Piii.numbered_sgpr, 10
	.set .L_Z5benchILi3ELi0ELi1ELi1ELi0EEvPKiS1_Piii.num_named_barrier, 0
	.set .L_Z5benchILi3ELi0ELi1ELi1ELi0EEvPKiS1_Piii.private_seg_size, 0
	.set .L_Z5benchILi3ELi0ELi1ELi1ELi0EEvPKiS1_Piii.uses_vcc, 1
	.set .L_Z5benchILi3ELi0ELi1ELi1ELi0EEvPKiS1_Piii.uses_flat_scratch, 0
	.set .L_Z5benchILi3ELi0ELi1ELi1ELi0EEvPKiS1_Piii.has_dyn_sized_stack, 0
	.set .L_Z5benchILi3ELi0ELi1ELi1ELi0EEvPKiS1_Piii.has_recursion, 0
	.set .L_Z5benchILi3ELi0ELi1ELi1ELi0EEvPKiS1_Piii.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 584
; TotalNumSgprs: 16
; NumVgprs: 9
; NumAgprs: 0
; TotalNumVgprs: 9
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 32768 bytes/workgroup (compile time only)
; SGPRBlocks: 12
; VGPRBlocks: 10
; NumSGPRsForWavesPerEU: 102
; NumVGPRsForWavesPerEU: 81
; AccumOffset: 12
; Occupancy: 5
; WaveLimiterHint : 0
; COMPUTE_PGM_RSRC2:SCRATCH_EN: 0
; COMPUTE_PGM_RSRC2:USER_SGPR: 2
; COMPUTE_PGM_RSRC2:TRAP_HANDLER: 0
; COMPUTE_PGM_RSRC2:TGID_X_EN: 1
; COMPUTE_PGM_RSRC2:TGID_Y_EN: 0
; COMPUTE_PGM_RSRC2:TGID_Z_EN: 0
; COMPUTE_PGM_RSRC2:TIDIG_COMP_CNT: 0
; COMPUTE_PGM_RSRC3_GFX90A:ACCUM_OFFSET: 2
; COMPUTE_PGM_RSRC3_GFX90A:TG_SPLIT: 0
	.section	.text._Z5benchILi3ELi0ELi8ELi1ELi0EEvPKiS1_Piii,"axG",@progbits,_Z5benchILi3ELi0ELi8ELi1ELi0EEvPKiS1_Piii,comdat
	.protected	_Z5benchILi3ELi0ELi8ELi1ELi0EEvPKiS1_Piii ; -- Begin function _Z5benchILi3ELi0ELi8ELi1ELi0EEvPKiS1_Piii
	.globl	_Z5benchILi3ELi0ELi8ELi1ELi0EEvPKiS1_Piii
	.p2align	8
	.type	_Z5benchILi3ELi0ELi8ELi1ELi0EEvPKiS1_Piii,@function
_Z5benchILi3ELi0ELi8ELi1ELi0EEvPKiS1_Piii: ; @_Z5benchILi3ELi0ELi8ELi1ELi0EEvPKiS1_Piii
	.cfi_startproc
; %bb.0:
	.cfi_escape 0x0f, 0x04, 0x30, 0x36, 0xe9, 0x02 ; CFA is 0 in private_wave aspace
	.cfi_undefined 16
	s_load_dword s3, s[0:1], 0x2c
	s_waitcnt lgkmcnt(0)
	s_and_b32 s3, s3, 0xffff
	s_cmp_lg_u32 s3, 1
	s_cbranch_scc1 .LBB29_7
; %bb.1:
	v_sub_u32_e32 v1, 0x1ffe, v0
	v_lshrrev_b32_e32 v1, 1, v1
	v_add_u32_e32 v2, 1, v1
	v_lshlrev_b32_e32 v4, 2, v0
	v_and_b32_e32 v3, 0x1ff8, v2
	v_add_u32_e32 v6, 64, v4
	s_mov_b32 s6, 0
	s_mov_b64 s[4:5], 0
	v_mov_b32_e32 v5, 0
	s_mov_b32 s7, 0
.LBB29_2:                               ; =>This Inner Loop Header: Depth=1
	s_add_i32 s7, s7, 8
	v_lshl_add_u32 v7, s6, 2, v4
	s_add_i32 s6, s6, 16
	v_add_u32_e32 v8, 64, v6
	v_cmp_eq_u32_e32 vcc, s7, v3
	v_mov_b32_e32 v1, v6
	s_or_b64 s[4:5], vcc, s[4:5]
	v_mov_b32_e32 v6, v8
	ds_write2_b32 v7, v5, v5 offset1:1
	ds_write2_b32 v7, v5, v5 offset0:2 offset1:3
	ds_write2_b32 v7, v5, v5 offset0:4 offset1:5
	ds_write2_b32 v7, v5, v5 offset0:6 offset1:7
	ds_write2_b32 v7, v5, v5 offset0:8 offset1:9
	ds_write2_b32 v7, v5, v5 offset0:10 offset1:11
	ds_write2_b32 v7, v5, v5 offset0:12 offset1:13
	ds_write2_b32 v7, v5, v5 offset0:14 offset1:15
	s_andn2_b64 exec, exec, s[4:5]
	s_cbranch_execnz .LBB29_2
; %bb.3:
	s_or_b64 exec, exec, s[4:5]
	v_and_b32_e32 v2, 7, v2
	v_cmp_ne_u32_e32 vcc, 0, v2
	s_and_saveexec_b64 s[4:5], vcc
	s_cbranch_execz .LBB29_6
; %bb.4:
	v_sub_u32_e32 v2, 0, v2
	s_mov_b64 s[6:7], 0
	v_mov_b32_e32 v3, 0
.LBB29_5:                               ; =>This Inner Loop Header: Depth=1
	v_add_co_u32_e32 v2, vcc, 1, v2
	ds_write2_b32 v1, v3, v3 offset1:1
	s_or_b64 s[6:7], vcc, s[6:7]
	v_add_u32_e32 v1, 8, v1
	s_andn2_b64 exec, exec, s[6:7]
	s_cbranch_execnz .LBB29_5
.LBB29_6:
	s_or_b64 exec, exec, s[4:5]
	v_sub_u32_e32 v2, 0x2000, v0
	v_and_b32_e32 v3, 0x3ffe, v2
	v_add_u32_e32 v1, v0, v3
	v_cmp_ne_u32_e64 s[6:7], v2, v3
	s_and_saveexec_b64 s[4:5], s[6:7]
	s_cbranch_execnz .LBB29_8
	s_branch .LBB29_10
.LBB29_7:
	s_mov_b64 s[6:7], -1
	v_mov_b32_e32 v1, v0
	s_and_saveexec_b64 s[4:5], s[6:7]
	s_cbranch_execz .LBB29_10
.LBB29_8:
	v_lshlrev_b32_e32 v2, 2, v1
	s_lshl_b32 s8, s3, 2
	s_mov_b64 s[6:7], 0
	v_mov_b32_e32 v3, 0
	s_movk_i32 s9, 0x1fff
.LBB29_9:                               ; =>This Inner Loop Header: Depth=1
	v_add_u32_e32 v1, s3, v1
	v_cmp_lt_u32_e32 vcc, s9, v1
	ds_write_b32 v2, v3
	s_or_b64 s[6:7], vcc, s[6:7]
	v_add_u32_e32 v2, s8, v2
	s_andn2_b64 exec, exec, s[6:7]
	s_cbranch_execnz .LBB29_9
.LBB29_10:
	s_or_b64 exec, exec, s[4:5]
	s_load_dwordx2 s[4:5], s[0:1], 0x18
	v_mov_b32_e32 v1, 0
	s_waitcnt lgkmcnt(0)
	s_barrier
	s_cmp_lt_i32 s4, 1
	s_cbranch_scc1 .LBB29_13
; %bb.11:
	s_load_dwordx2 s[6:7], s[0:1], 0x0
	v_and_b32_e32 v2, 63, v0
	v_lshlrev_b32_e32 v2, 2, v2
	s_waitcnt lgkmcnt(0)
	global_load_dword v2, v2, s[6:7]
	s_mov_b32 s6, 0
.LBB29_12:                              ; =>This Inner Loop Header: Depth=1
	s_and_b32 s7, s6, 8
	s_waitcnt vmcnt(0)
	v_lshl_add_u32 v3, s7, 4, v2
	v_add_u32_e32 v12, 16, v3
	v_add_u32_e32 v16, 32, v3
	v_add_u32_e32 v20, 48, v3
	v_add_u32_e32 v24, 64, v3
	v_add_u32_e32 v28, 0x50, v3
	v_add_u32_e32 v32, 0x60, v3
	;;#ASMSTART
	ds_read_b128 v[4:7], v3
	;;#ASMEND
	;;#ASMSTART
	ds_read_b128 v[8:11], v12
	;;#ASMEND
	;;#ASMSTART
	ds_read_b128 v[12:15], v16
	;;#ASMEND
	;;#ASMSTART
	ds_read_b128 v[16:19], v20
	;;#ASMEND
	;;#ASMSTART
	ds_read_b128 v[20:23], v24
	;;#ASMEND
	;;#ASMSTART
	ds_read_b128 v[24:27], v28
	;;#ASMEND
	;;#ASMSTART
	ds_read_b128 v[28:31], v32
	;;#ASMEND
	v_add_u32_e32 v3, 0x70, v3
	;;#ASMSTART
	ds_read_b128 v[32:35], v3
	;;#ASMEND
	s_add_i32 s4, s4, -1
	;;#ASMSTART
	s_waitcnt lgkmcnt(0)
	;;#ASMEND
	s_add_i32 s6, s6, 8
	v_xor_b32_e32 v3, v7, v4
	v_xor_b32_e32 v3, v11, v3
	v_xor_b32_e32 v3, v3, v8
	v_xor_b32_e32 v3, v15, v3
	v_xor_b32_e32 v3, v3, v12
	v_xor_b32_e32 v3, v19, v3
	v_xor_b32_e32 v3, v3, v16
	v_xor_b32_e32 v3, v23, v3
	v_xor_b32_e32 v3, v3, v20
	v_xor_b32_e32 v3, v27, v3
	v_xor_b32_e32 v3, v3, v24
	v_xor_b32_e32 v3, v31, v3
	v_xor_b32_e32 v3, v3, v28
	v_xor_b32_e32 v3, v35, v3
	v_xor_b32_e32 v4, v3, v32
	v_bitop3_b32 v3, v3, s5, v32 bitop3:0x48
	v_xor_b32_e32 v1, v4, v1
	s_cmp_lg_u32 s4, 0
	v_add_u32_e32 v2, v3, v2
	s_cbranch_scc1 .LBB29_12
	s_branch .LBB29_14
.LBB29_13:
	v_mov_b32_e32 v1, 0
.LBB29_14:
	s_load_dwordx2 s[0:1], s[0:1], 0x10
	s_mul_i32 s2, s2, s3
	v_add_u32_e32 v2, s2, v0
	v_mov_b32_e32 v3, 0
	s_waitcnt lgkmcnt(0)
	v_lshl_add_u64 v[2:3], v[2:3], 2, s[0:1]
	global_store_dword v[2:3], v1, off
	s_endpgm
.Lfunc_end29:
	.size	_Z5benchILi3ELi0ELi8ELi1ELi0EEvPKiS1_Piii, .Lfunc_end29-_Z5benchILi3ELi0ELi8ELi1ELi0EEvPKiS1_Piii
	.cfi_endproc
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel _Z5benchILi3ELi0ELi8ELi1ELi0EEvPKiS1_Piii
		.amdhsa_group_segment_fixed_size 32768
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size 288
		.amdhsa_user_sgpr_count 2
		.amdhsa_user_sgpr_dispatch_ptr 0
		.amdhsa_user_sgpr_queue_ptr 0
		.amdhsa_user_sgpr_kernarg_segment_ptr 1
		.amdhsa_user_sgpr_dispatch_id 0
		.amdhsa_user_sgpr_kernarg_preload_length 0
		.amdhsa_user_sgpr_kernarg_preload_offset 0
		.amdhsa_user_sgpr_private_segment_size 0
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_enable_private_segment 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 81
		.amdhsa_next_free_sgpr 96
		.amdhsa_accum_offset 36
		.amdhsa_reserve_vcc 1
		.amdhsa_float_round_mode_32 0
		.amdhsa_float_round_mode_16_64 0
		.amdhsa_float_denorm_mode_32 3
		.amdhsa_float_denorm_mode_16_64 3
		.amdhsa_dx10_clamp 1
		.amdhsa_ieee_mode 1
		.amdhsa_fp16_overflow 0
		.amdhsa_tg_split 0
		.amdhsa_exception_fp_ieee_invalid_op 0
		.amdhsa_exception_fp_denorm_src 0
		.amdhsa_exception_fp_ieee_div_zero 0
		.amdhsa_exception_fp_ieee_overflow 0
		.amdhsa_exception_fp_ieee_underflow 0
		.amdhsa_exception_fp_ieee_inexact 0
		.amdhsa_exception_int_div_zero 0
	.end_amdhsa_kernel
	.section	.text._Z5benchILi3ELi0ELi8ELi1ELi0EEvPKiS1_Piii,"axG",@progbits,_Z5benchILi3ELi0ELi8ELi1ELi0EEvPKiS1_Piii,comdat
                                        ; -- End function
	.set .L_Z5benchILi3ELi0ELi8ELi1ELi0EEvPKiS1_Piii.num_vgpr, 36
	.set .L_Z5benchILi3ELi0ELi8ELi1ELi0EEvPKiS1_Piii.num_agpr, 0
	.set .L_Z5benchILi3ELi0ELi8ELi1ELi0EEvPKiS1_Piii.numbered_sgpr, 10
	.set .L_Z5benchILi3ELi0ELi8ELi1ELi0EEvPKiS1_Piii.num_named_barrier, 0
	.set .L_Z5benchILi3ELi0ELi8ELi1ELi0EEvPKiS1_Piii.private_seg_size, 0
	.set .L_Z5benchILi3ELi0ELi8ELi1ELi0EEvPKiS1_Piii.uses_vcc, 1
	.set .L_Z5benchILi3ELi0ELi8ELi1ELi0EEvPKiS1_Piii.uses_flat_scratch, 0
	.set .L_Z5benchILi3ELi0ELi8ELi1ELi0EEvPKiS1_Piii.has_dyn_sized_stack, 0
	.set .L_Z5benchILi3ELi0ELi8ELi1ELi0EEvPKiS1_Piii.has_recursion, 0
	.set .L_Z5benchILi3ELi0ELi8ELi1ELi0EEvPKiS1_Piii.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 764
; TotalNumSgprs: 16
; NumVgprs: 36
; NumAgprs: 0
; TotalNumVgprs: 36
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 32768 bytes/workgroup (compile time only)
; SGPRBlocks: 12
; VGPRBlocks: 10
; NumSGPRsForWavesPerEU: 102
; NumVGPRsForWavesPerEU: 81
; AccumOffset: 36
; Occupancy: 5
; WaveLimiterHint : 0
; COMPUTE_PGM_RSRC2:SCRATCH_EN: 0
; COMPUTE_PGM_RSRC2:USER_SGPR: 2
; COMPUTE_PGM_RSRC2:TRAP_HANDLER: 0
; COMPUTE_PGM_RSRC2:TGID_X_EN: 1
; COMPUTE_PGM_RSRC2:TGID_Y_EN: 0
; COMPUTE_PGM_RSRC2:TGID_Z_EN: 0
; COMPUTE_PGM_RSRC2:TIDIG_COMP_CNT: 0
; COMPUTE_PGM_RSRC3_GFX90A:ACCUM_OFFSET: 8
; COMPUTE_PGM_RSRC3_GFX90A:TG_SPLIT: 0
	.section	.text._Z5benchILi3ELi0ELi1ELi1ELi1EEvPKiS1_Piii,"axG",@progbits,_Z5benchILi3ELi0ELi1ELi1ELi1EEvPKiS1_Piii,comdat
	.protected	_Z5benchILi3ELi0ELi1ELi1ELi1EEvPKiS1_Piii ; -- Begin function _Z5benchILi3ELi0ELi1ELi1ELi1EEvPKiS1_Piii
	.globl	_Z5benchILi3ELi0ELi1ELi1ELi1EEvPKiS1_Piii
	.p2align	8
	.type	_Z5benchILi3ELi0ELi1ELi1ELi1EEvPKiS1_Piii,@function
_Z5benchILi3ELi0ELi1ELi1ELi1EEvPKiS1_Piii: ; @_Z5benchILi3ELi0ELi1ELi1ELi1EEvPKiS1_Piii
	.cfi_startproc
; %bb.0:
	.cfi_escape 0x0f, 0x04, 0x30, 0x36, 0xe9, 0x02 ; CFA is 0 in private_wave aspace
	.cfi_undefined 16
	s_load_dword s3, s[0:1], 0x2c
	s_waitcnt lgkmcnt(0)
	s_and_b32 s3, s3, 0xffff
	s_cmp_lg_u32 s3, 1
	s_cbranch_scc1 .LBB30_7
; %bb.1:
	v_sub_u32_e32 v1, 0x1ffe, v0
	v_lshrrev_b32_e32 v1, 1, v1
	v_add_u32_e32 v2, 1, v1
	v_lshlrev_b32_e32 v4, 2, v0
	v_and_b32_e32 v3, 0x1ff8, v2
	v_add_u32_e32 v6, 64, v4
	s_mov_b32 s6, 0
	s_mov_b64 s[4:5], 0
	v_mov_b32_e32 v5, 0
	s_mov_b32 s7, 0
.LBB30_2:                               ; =>This Inner Loop Header: Depth=1
	s_add_i32 s7, s7, 8
	v_lshl_add_u32 v7, s6, 2, v4
	s_add_i32 s6, s6, 16
	v_add_u32_e32 v8, 64, v6
	v_cmp_eq_u32_e32 vcc, s7, v3
	v_mov_b32_e32 v1, v6
	s_or_b64 s[4:5], vcc, s[4:5]
	v_mov_b32_e32 v6, v8
	ds_write2_b32 v7, v5, v5 offset1:1
	ds_write2_b32 v7, v5, v5 offset0:2 offset1:3
	ds_write2_b32 v7, v5, v5 offset0:4 offset1:5
	ds_write2_b32 v7, v5, v5 offset0:6 offset1:7
	ds_write2_b32 v7, v5, v5 offset0:8 offset1:9
	ds_write2_b32 v7, v5, v5 offset0:10 offset1:11
	ds_write2_b32 v7, v5, v5 offset0:12 offset1:13
	ds_write2_b32 v7, v5, v5 offset0:14 offset1:15
	s_andn2_b64 exec, exec, s[4:5]
	s_cbranch_execnz .LBB30_2
; %bb.3:
	s_or_b64 exec, exec, s[4:5]
	v_and_b32_e32 v2, 7, v2
	v_cmp_ne_u32_e32 vcc, 0, v2
	s_and_saveexec_b64 s[4:5], vcc
	s_cbranch_execz .LBB30_6
; %bb.4:
	v_sub_u32_e32 v2, 0, v2
	s_mov_b64 s[6:7], 0
	v_mov_b32_e32 v3, 0
.LBB30_5:                               ; =>This Inner Loop Header: Depth=1
	v_add_co_u32_e32 v2, vcc, 1, v2
	ds_write2_b32 v1, v3, v3 offset1:1
	s_or_b64 s[6:7], vcc, s[6:7]
	v_add_u32_e32 v1, 8, v1
	s_andn2_b64 exec, exec, s[6:7]
	s_cbranch_execnz .LBB30_5
.LBB30_6:
	s_or_b64 exec, exec, s[4:5]
	v_sub_u32_e32 v2, 0x2000, v0
	v_and_b32_e32 v3, 0x3ffe, v2
	v_add_u32_e32 v1, v0, v3
	v_cmp_ne_u32_e64 s[6:7], v2, v3
	s_and_saveexec_b64 s[4:5], s[6:7]
	s_cbranch_execnz .LBB30_8
	s_branch .LBB30_10
.LBB30_7:
	s_mov_b64 s[6:7], -1
	v_mov_b32_e32 v1, v0
	s_and_saveexec_b64 s[4:5], s[6:7]
	s_cbranch_execz .LBB30_10
.LBB30_8:
	v_lshlrev_b32_e32 v2, 2, v1
	s_lshl_b32 s8, s3, 2
	s_mov_b64 s[6:7], 0
	v_mov_b32_e32 v3, 0
	s_movk_i32 s9, 0x1fff
.LBB30_9:                               ; =>This Inner Loop Header: Depth=1
	v_add_u32_e32 v1, s3, v1
	v_cmp_lt_u32_e32 vcc, s9, v1
	ds_write_b32 v2, v3
	s_or_b64 s[6:7], vcc, s[6:7]
	v_add_u32_e32 v2, s8, v2
	s_andn2_b64 exec, exec, s[6:7]
	s_cbranch_execnz .LBB30_9
.LBB30_10:
	s_or_b64 exec, exec, s[4:5]
	s_load_dwordx8 s[4:11], s[0:1], 0x0
	v_mov_b32_e32 v1, 0
	s_waitcnt lgkmcnt(0)
	s_barrier
	s_cmp_lt_i32 s10, 1
	s_cbranch_scc1 .LBB30_13
; %bb.11:
	v_and_b32_e32 v2, 63, v0
	v_lshlrev_b32_e32 v4, 2, v2
	global_load_dword v2, v4, s[6:7]
	global_load_dword v3, v4, s[4:5]
	s_mov_b32 s0, 0
	.p2align	5, , 4
.LBB30_12:                              ; =>This Inner Loop Header: Depth=1
	s_waitcnt vmcnt(1)
	v_bitop3_b32 v4, s0, v2, 15 bitop3:0x6c
	s_waitcnt vmcnt(0)
	v_lshl_add_u32 v8, v4, 4, v3
	;;#ASMSTART
	ds_read_b128 v[4:7], v8
	;;#ASMEND
	s_add_i32 s0, s0, 1
	;;#ASMSTART
	s_waitcnt lgkmcnt(0)
	;;#ASMEND
	s_cmp_lg_u32 s10, s0
	v_xor_b32_e32 v5, v4, v7
	v_bitop3_b32 v4, v4, s11, v7 bitop3:0x48
	v_xor_b32_e32 v1, v5, v1
	v_add_u32_e32 v3, v4, v3
	s_cbranch_scc1 .LBB30_12
	s_branch .LBB30_14
.LBB30_13:
	v_mov_b32_e32 v1, 0
.LBB30_14:
	s_mul_i32 s2, s2, s3
	v_mov_b32_e32 v2, s8
	v_mov_b32_e32 v3, s9
	v_add_u32_e32 v4, s2, v0
	v_mov_b32_e32 v5, 0
	v_lshl_add_u64 v[2:3], v[4:5], 2, v[2:3]
	global_store_dword v[2:3], v1, off
	s_endpgm
.Lfunc_end30:
	.size	_Z5benchILi3ELi0ELi1ELi1ELi1EEvPKiS1_Piii, .Lfunc_end30-_Z5benchILi3ELi0ELi1ELi1ELi1EEvPKiS1_Piii
	.cfi_endproc
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel _Z5benchILi3ELi0ELi1ELi1ELi1EEvPKiS1_Piii
		.amdhsa_group_segment_fixed_size 32768
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size 288
		.amdhsa_user_sgpr_count 2
		.amdhsa_user_sgpr_dispatch_ptr 0
		.amdhsa_user_sgpr_queue_ptr 0
		.amdhsa_user_sgpr_kernarg_segment_ptr 1
		.amdhsa_user_sgpr_dispatch_id 0
		.amdhsa_user_sgpr_kernarg_preload_length 0
		.amdhsa_user_sgpr_kernarg_preload_offset 0
		.amdhsa_user_sgpr_private_segment_size 0
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_enable_private_segment 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 81
		.amdhsa_next_free_sgpr 96
		.amdhsa_accum_offset 12
		.amdhsa_reserve_vcc 1
		.amdhsa_float_round_mode_32 0
		.amdhsa_float_round_mode_16_64 0
		.amdhsa_float_denorm_mode_32 3
		.amdhsa_float_denorm_mode_16_64 3
		.amdhsa_dx10_clamp 1
		.amdhsa_ieee_mode 1
		.amdhsa_fp16_overflow 0
		.amdhsa_tg_split 0
		.amdhsa_exception_fp_ieee_invalid_op 0
		.amdhsa_exception_fp_denorm_src 0
		.amdhsa_exception_fp_ieee_div_zero 0
		.amdhsa_exception_fp_ieee_overflow 0
		.amdhsa_exception_fp_ieee_underflow 0
		.amdhsa_exception_fp_ieee_inexact 0
		.amdhsa_exception_int_div_zero 0
	.end_amdhsa_kernel
	.section	.text._Z5benchILi3ELi0ELi1ELi1ELi1EEvPKiS1_Piii,"axG",@progbits,_Z5benchILi3ELi0ELi1ELi1ELi1EEvPKiS1_Piii,comdat
                                        ; -- End function
	.set .L_Z5benchILi3ELi0ELi1ELi1ELi1EEvPKiS1_Piii.num_vgpr, 9
	.set .L_Z5benchILi3ELi0ELi1ELi1ELi1EEvPKiS1_Piii.num_agpr, 0
	.set .L_Z5benchILi3ELi0ELi1ELi1ELi1EEvPKiS1_Piii.numbered_sgpr, 12
	.set .L_Z5benchILi3ELi0ELi1ELi1ELi1EEvPKiS1_Piii.num_named_barrier, 0
	.set .L_Z5benchILi3ELi0ELi1ELi1ELi1EEvPKiS1_Piii.private_seg_size, 0
	.set .L_Z5benchILi3ELi0ELi1ELi1ELi1EEvPKiS1_Piii.uses_vcc, 1
	.set .L_Z5benchILi3ELi0ELi1ELi1ELi1EEvPKiS1_Piii.uses_flat_scratch, 0
	.set .L_Z5benchILi3ELi0ELi1ELi1ELi1EEvPKiS1_Piii.has_dyn_sized_stack, 0
	.set .L_Z5benchILi3ELi0ELi1ELi1ELi1EEvPKiS1_Piii.has_recursion, 0
	.set .L_Z5benchILi3ELi0ELi1ELi1ELi1EEvPKiS1_Piii.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 552
; TotalNumSgprs: 18
; NumVgprs: 9
; NumAgprs: 0
; TotalNumVgprs: 9
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 32768 bytes/workgroup (compile time only)
; SGPRBlocks: 12
; VGPRBlocks: 10
; NumSGPRsForWavesPerEU: 102
; NumVGPRsForWavesPerEU: 81
; AccumOffset: 12
; Occupancy: 5
; WaveLimiterHint : 0
; COMPUTE_PGM_RSRC2:SCRATCH_EN: 0
; COMPUTE_PGM_RSRC2:USER_SGPR: 2
; COMPUTE_PGM_RSRC2:TRAP_HANDLER: 0
; COMPUTE_PGM_RSRC2:TGID_X_EN: 1
; COMPUTE_PGM_RSRC2:TGID_Y_EN: 0
; COMPUTE_PGM_RSRC2:TGID_Z_EN: 0
; COMPUTE_PGM_RSRC2:TIDIG_COMP_CNT: 0
; COMPUTE_PGM_RSRC3_GFX90A:ACCUM_OFFSET: 2
; COMPUTE_PGM_RSRC3_GFX90A:TG_SPLIT: 0
	.section	.text._Z5benchILi3ELi0ELi8ELi1ELi1EEvPKiS1_Piii,"axG",@progbits,_Z5benchILi3ELi0ELi8ELi1ELi1EEvPKiS1_Piii,comdat
	.protected	_Z5benchILi3ELi0ELi8ELi1ELi1EEvPKiS1_Piii ; -- Begin function _Z5benchILi3ELi0ELi8ELi1ELi1EEvPKiS1_Piii
	.globl	_Z5benchILi3ELi0ELi8ELi1ELi1EEvPKiS1_Piii
	.p2align	8
	.type	_Z5benchILi3ELi0ELi8ELi1ELi1EEvPKiS1_Piii,@function
_Z5benchILi3ELi0ELi8ELi1ELi1EEvPKiS1_Piii: ; @_Z5benchILi3ELi0ELi8ELi1ELi1EEvPKiS1_Piii
	.cfi_startproc
; %bb.0:
	.cfi_escape 0x0f, 0x04, 0x30, 0x36, 0xe9, 0x02 ; CFA is 0 in private_wave aspace
	.cfi_undefined 16
	s_load_dword s3, s[0:1], 0x2c
	s_add_u32 s12, s0, 32
	s_addc_u32 s13, s1, 0
	s_waitcnt lgkmcnt(0)
	s_and_b32 s3, s3, 0xffff
	s_cmp_lg_u32 s3, 1
	s_cbranch_scc1 .LBB31_7
; %bb.1:
	v_sub_u32_e32 v1, 0x1ffe, v0
	v_lshrrev_b32_e32 v1, 1, v1
	v_add_u32_e32 v2, 1, v1
	v_lshlrev_b32_e32 v4, 2, v0
	v_and_b32_e32 v3, 0x1ff8, v2
	v_add_u32_e32 v6, 64, v4
	s_mov_b32 s6, 0
	s_mov_b64 s[4:5], 0
	v_mov_b32_e32 v5, 0
	s_mov_b32 s7, 0
.LBB31_2:                               ; =>This Inner Loop Header: Depth=1
	s_add_i32 s7, s7, 8
	v_lshl_add_u32 v7, s6, 2, v4
	s_add_i32 s6, s6, 16
	v_add_u32_e32 v8, 64, v6
	v_cmp_eq_u32_e32 vcc, s7, v3
	v_mov_b32_e32 v1, v6
	s_or_b64 s[4:5], vcc, s[4:5]
	v_mov_b32_e32 v6, v8
	ds_write2_b32 v7, v5, v5 offset1:1
	ds_write2_b32 v7, v5, v5 offset0:2 offset1:3
	ds_write2_b32 v7, v5, v5 offset0:4 offset1:5
	ds_write2_b32 v7, v5, v5 offset0:6 offset1:7
	ds_write2_b32 v7, v5, v5 offset0:8 offset1:9
	ds_write2_b32 v7, v5, v5 offset0:10 offset1:11
	ds_write2_b32 v7, v5, v5 offset0:12 offset1:13
	ds_write2_b32 v7, v5, v5 offset0:14 offset1:15
	s_andn2_b64 exec, exec, s[4:5]
	s_cbranch_execnz .LBB31_2
; %bb.3:
	s_or_b64 exec, exec, s[4:5]
	v_and_b32_e32 v2, 7, v2
	v_cmp_ne_u32_e32 vcc, 0, v2
	s_and_saveexec_b64 s[4:5], vcc
	s_cbranch_execz .LBB31_6
; %bb.4:
	v_sub_u32_e32 v2, 0, v2
	s_mov_b64 s[6:7], 0
	v_mov_b32_e32 v3, 0
.LBB31_5:                               ; =>This Inner Loop Header: Depth=1
	v_add_co_u32_e32 v2, vcc, 1, v2
	ds_write2_b32 v1, v3, v3 offset1:1
	s_or_b64 s[6:7], vcc, s[6:7]
	v_add_u32_e32 v1, 8, v1
	s_andn2_b64 exec, exec, s[6:7]
	s_cbranch_execnz .LBB31_5
.LBB31_6:
	s_or_b64 exec, exec, s[4:5]
	v_sub_u32_e32 v2, 0x2000, v0
	v_and_b32_e32 v3, 0x3ffe, v2
	v_add_u32_e32 v1, v0, v3
	v_cmp_ne_u32_e64 s[6:7], v2, v3
	s_and_saveexec_b64 s[4:5], s[6:7]
	s_cbranch_execnz .LBB31_8
	s_branch .LBB31_10
.LBB31_7:
	s_mov_b64 s[6:7], -1
	v_mov_b32_e32 v1, v0
	s_and_saveexec_b64 s[4:5], s[6:7]
	s_cbranch_execz .LBB31_10
.LBB31_8:
	v_lshlrev_b32_e32 v2, 2, v1
	s_lshl_b32 s8, s3, 2
	s_mov_b64 s[6:7], 0
	v_mov_b32_e32 v3, 0
	s_movk_i32 s9, 0x1fff
.LBB31_9:                               ; =>This Inner Loop Header: Depth=1
	v_add_u32_e32 v1, s3, v1
	v_cmp_lt_u32_e32 vcc, s9, v1
	ds_write_b32 v2, v3
	s_or_b64 s[6:7], vcc, s[6:7]
	v_add_u32_e32 v2, s8, v2
	s_andn2_b64 exec, exec, s[6:7]
	s_cbranch_execnz .LBB31_9
.LBB31_10:
	s_or_b64 exec, exec, s[4:5]
	s_load_dwordx8 s[4:11], s[0:1], 0x0
	v_mov_b32_e32 v1, 0
	s_waitcnt lgkmcnt(0)
	s_barrier
	s_cmp_lt_i32 s10, 1
	s_cbranch_scc1 .LBB31_14
; %bb.11:
	v_and_b32_e32 v2, 63, v0
	v_lshlrev_b32_e32 v4, 2, v2
	global_load_dword v2, v4, s[6:7]
	global_load_dword v3, v4, s[4:5]
	s_mov_b32 s0, 0
.LBB31_12:                              ; =>This Inner Loop Header: Depth=1
	s_and_b32 s1, s0, 8
	s_waitcnt vmcnt(1)
	v_bitop3_b32 v4, s0, v2, 8 bitop3:0x6c
	v_bitop3_b32 v9, s1, v2, 1 bitop3:0x36
	v_bitop3_b32 v10, s1, v2, 2 bitop3:0x36
	v_bitop3_b32 v11, s1, v2, 3 bitop3:0x36
	v_bitop3_b32 v12, s1, v2, 4 bitop3:0x36
	v_bitop3_b32 v13, s1, v2, 5 bitop3:0x36
	v_bitop3_b32 v14, s1, v2, 6 bitop3:0x36
	s_waitcnt vmcnt(0)
	v_lshl_add_u32 v8, v4, 4, v3
	v_bitop3_b32 v15, s1, v2, 7 bitop3:0x36
	v_lshl_add_u32 v16, v9, 4, v3
	v_lshl_add_u32 v17, v10, 4, v3
	v_lshl_add_u32 v20, v11, 4, v3
	v_lshl_add_u32 v24, v12, 4, v3
	v_lshl_add_u32 v28, v13, 4, v3
	v_lshl_add_u32 v32, v14, 4, v3
	;;#ASMSTART
	ds_read_b128 v[4:7], v8
	;;#ASMEND
	v_lshl_add_u32 v36, v15, 4, v3
	;;#ASMSTART
	ds_read_b128 v[8:11], v16
	;;#ASMEND
	;;#ASMSTART
	ds_read_b128 v[12:15], v17
	;;#ASMEND
	;;#ASMSTART
	ds_read_b128 v[16:19], v20
	;;#ASMEND
	;;#ASMSTART
	ds_read_b128 v[20:23], v24
	;;#ASMEND
	;;#ASMSTART
	ds_read_b128 v[24:27], v28
	;;#ASMEND
	;;#ASMSTART
	ds_read_b128 v[28:31], v32
	;;#ASMEND
	;;#ASMSTART
	ds_read_b128 v[32:35], v36
	;;#ASMEND
	s_add_i32 s10, s10, -1
	;;#ASMSTART
	s_waitcnt lgkmcnt(0)
	;;#ASMEND
	s_add_i32 s0, s0, 8
	v_xor_b32_e32 v4, v7, v4
	v_xor_b32_e32 v4, v11, v4
	v_xor_b32_e32 v4, v4, v8
	v_xor_b32_e32 v4, v15, v4
	v_xor_b32_e32 v4, v4, v12
	v_xor_b32_e32 v4, v19, v4
	v_xor_b32_e32 v4, v4, v16
	v_xor_b32_e32 v4, v23, v4
	v_xor_b32_e32 v4, v4, v20
	v_xor_b32_e32 v4, v27, v4
	v_xor_b32_e32 v4, v4, v24
	v_xor_b32_e32 v4, v31, v4
	v_xor_b32_e32 v4, v4, v28
	v_xor_b32_e32 v4, v35, v4
	v_xor_b32_e32 v5, v4, v32
	v_bitop3_b32 v4, v4, s11, v32 bitop3:0x48
	s_cmp_lg_u32 s10, 0
	v_xor_b32_e32 v1, v5, v1
	v_add_u32_e32 v3, v4, v3
	s_cbranch_scc1 .LBB31_12
; %bb.13:
	s_load_dword s0, s[12:13], 0xc
	s_waitcnt lgkmcnt(0)
	s_and_b32 s3, s0, 0xffff
	s_branch .LBB31_15
.LBB31_14:
	v_mov_b32_e32 v1, 0
.LBB31_15:
	s_mul_i32 s2, s2, s3
	v_mov_b32_e32 v2, s8
	v_mov_b32_e32 v3, s9
	v_add_u32_e32 v4, s2, v0
	v_mov_b32_e32 v5, 0
	v_lshl_add_u64 v[2:3], v[4:5], 2, v[2:3]
	global_store_dword v[2:3], v1, off
	s_endpgm
.Lfunc_end31:
	.size	_Z5benchILi3ELi0ELi8ELi1ELi1EEvPKiS1_Piii, .Lfunc_end31-_Z5benchILi3ELi0ELi8ELi1ELi1EEvPKiS1_Piii
	.cfi_endproc
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel _Z5benchILi3ELi0ELi8ELi1ELi1EEvPKiS1_Piii
		.amdhsa_group_segment_fixed_size 32768
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size 288
		.amdhsa_user_sgpr_count 2
		.amdhsa_user_sgpr_dispatch_ptr 0
		.amdhsa_user_sgpr_queue_ptr 0
		.amdhsa_user_sgpr_kernarg_segment_ptr 1
		.amdhsa_user_sgpr_dispatch_id 0
		.amdhsa_user_sgpr_kernarg_preload_length 0
		.amdhsa_user_sgpr_kernarg_preload_offset 0
		.amdhsa_user_sgpr_private_segment_size 0
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_enable_private_segment 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 81
		.amdhsa_next_free_sgpr 96
		.amdhsa_accum_offset 40
		.amdhsa_reserve_vcc 1
		.amdhsa_float_round_mode_32 0
		.amdhsa_float_round_mode_16_64 0
		.amdhsa_float_denorm_mode_32 3
		.amdhsa_float_denorm_mode_16_64 3
		.amdhsa_dx10_clamp 1
		.amdhsa_ieee_mode 1
		.amdhsa_fp16_overflow 0
		.amdhsa_tg_split 0
		.amdhsa_exception_fp_ieee_invalid_op 0
		.amdhsa_exception_fp_denorm_src 0
		.amdhsa_exception_fp_ieee_div_zero 0
		.amdhsa_exception_fp_ieee_overflow 0
		.amdhsa_exception_fp_ieee_underflow 0
		.amdhsa_exception_fp_ieee_inexact 0
		.amdhsa_exception_int_div_zero 0
	.end_amdhsa_kernel
	.section	.text._Z5benchILi3ELi0ELi8ELi1ELi1EEvPKiS1_Piii,"axG",@progbits,_Z5benchILi3ELi0ELi8ELi1ELi1EEvPKiS1_Piii,comdat
                                        ; -- End function
	.set .L_Z5benchILi3ELi0ELi8ELi1ELi1EEvPKiS1_Piii.num_vgpr, 37
	.set .L_Z5benchILi3ELi0ELi8ELi1ELi1EEvPKiS1_Piii.num_agpr, 0
	.set .L_Z5benchILi3ELi0ELi8ELi1ELi1EEvPKiS1_Piii.numbered_sgpr, 14
	.set .L_Z5benchILi3ELi0ELi8ELi1ELi1EEvPKiS1_Piii.num_named_barrier, 0
	.set .L_Z5benchILi3ELi0ELi8ELi1ELi1EEvPKiS1_Piii.private_seg_size, 0
	.set .L_Z5benchILi3ELi0ELi8ELi1ELi1EEvPKiS1_Piii.uses_vcc, 1
	.set .L_Z5benchILi3ELi0ELi8ELi1ELi1EEvPKiS1_Piii.uses_flat_scratch, 0
	.set .L_Z5benchILi3ELi0ELi8ELi1ELi1EEvPKiS1_Piii.has_dyn_sized_stack, 0
	.set .L_Z5benchILi3ELi0ELi8ELi1ELi1EEvPKiS1_Piii.has_recursion, 0
	.set .L_Z5benchILi3ELi0ELi8ELi1ELi1EEvPKiS1_Piii.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 868
; TotalNumSgprs: 20
; NumVgprs: 37
; NumAgprs: 0
; TotalNumVgprs: 37
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 32768 bytes/workgroup (compile time only)
; SGPRBlocks: 12
; VGPRBlocks: 10
; NumSGPRsForWavesPerEU: 102
; NumVGPRsForWavesPerEU: 81
; AccumOffset: 40
; Occupancy: 5
; WaveLimiterHint : 0
; COMPUTE_PGM_RSRC2:SCRATCH_EN: 0
; COMPUTE_PGM_RSRC2:USER_SGPR: 2
; COMPUTE_PGM_RSRC2:TRAP_HANDLER: 0
; COMPUTE_PGM_RSRC2:TGID_X_EN: 1
; COMPUTE_PGM_RSRC2:TGID_Y_EN: 0
; COMPUTE_PGM_RSRC2:TGID_Z_EN: 0
; COMPUTE_PGM_RSRC2:TIDIG_COMP_CNT: 0
; COMPUTE_PGM_RSRC3_GFX90A:ACCUM_OFFSET: 9
; COMPUTE_PGM_RSRC3_GFX90A:TG_SPLIT: 0
	.section	.AMDGPU.gpr_maximums,"",@progbits
	.set amdgpu.max_num_vgpr, 0
	.set amdgpu.max_num_agpr, 0
	.set amdgpu.max_num_sgpr, 0
	.set amdgpu.max_num_named_barrier, 0
	.section	.AMDGPU.csdata,"",@progbits
	.type	__hip_cuid_76680ff253c57167,@object ; @__hip_cuid_76680ff253c57167
	.section	.bss,"aw",@nobits
	.globl	__hip_cuid_76680ff253c57167
__hip_cuid_76680ff253c57167:
	.byte	0                               ; 0x0
	.size	__hip_cuid_76680ff253c57167, 1

	.ident	"AMD clang version 23.0.0git (https://github.com/ROCm/llvm-project.git 8f497e0992fb7513f7f78a6f6b6f1056c375e961)"
	.section	".note.GNU-stack","",@progbits
	.addrsig
	.addrsig_sym __hip_cuid_76680ff253c57167
	.amdgpu_metadata
---
amdhsa.kernels:
  - .agpr_count:     0
    .args:
      - .address_space:  global
        .offset:         0
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         8
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         16
        .size:           8
        .value_kind:     global_buffer
      - .offset:         24
        .size:           4
        .value_kind:     by_value
      - .offset:         28
        .size:           4
        .value_kind:     by_value
      - .offset:         32
        .size:           4
        .value_kind:     hidden_block_count_x
      - .offset:         36
        .size:           4
        .value_kind:     hidden_block_count_y
      - .offset:         40
        .size:           4
        .value_kind:     hidden_block_count_z
      - .offset:         44
        .size:           2
        .value_kind:     hidden_group_size_x
      - .offset:         46
        .size:           2
        .value_kind:     hidden_group_size_y
      - .offset:         48
        .size:           2
        .value_kind:     hidden_group_size_z
      - .offset:         50
        .size:           2
        .value_kind:     hidden_remainder_x
      - .offset:         52
        .size:           2
        .value_kind:     hidden_remainder_y
      - .offset:         54
        .size:           2
        .value_kind:     hidden_remainder_z
      - .offset:         72
        .size:           8
        .value_kind:     hidden_global_offset_x
      - .offset:         80
        .size:           8
        .value_kind:     hidden_global_offset_y
      - .offset:         88
        .size:           8
        .value_kind:     hidden_global_offset_z
      - .offset:         96
        .size:           2
        .value_kind:     hidden_grid_dims
    .gfx1250_revision: B0
    .group_segment_fixed_size: 32768
    .kernarg_segment_align: 8
    .kernarg_segment_size: 288
    .language:       OpenCL C
    .language_version:
      - 2
      - 0
    .max_flat_workgroup_size: 256
    .name:           _Z5benchILi0ELi0ELi1ELi0ELi0EEvPKiS1_Piii
    .private_segment_fixed_size: 0
    .sgpr_count:     16
    .sgpr_spill_count: 0
    .symbol:         _Z5benchILi0ELi0ELi1ELi0ELi0EEvPKiS1_Piii.kd
    .uniform_work_group_size: 1
    .uses_dynamic_stack: false
    .vgpr_count:     9
    .vgpr_spill_count: 0
    .wavefront_size: 64
  - .agpr_count:     0
    .args:
      - .address_space:  global
        .offset:         0
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         8
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         16
        .size:           8
        .value_kind:     global_buffer
      - .offset:         24
        .size:           4
        .value_kind:     by_value
      - .offset:         28
        .size:           4
        .value_kind:     by_value
      - .offset:         32
        .size:           4
        .value_kind:     hidden_block_count_x
      - .offset:         36
        .size:           4
        .value_kind:     hidden_block_count_y
      - .offset:         40
        .size:           4
        .value_kind:     hidden_block_count_z
      - .offset:         44
        .size:           2
        .value_kind:     hidden_group_size_x
      - .offset:         46
        .size:           2
        .value_kind:     hidden_group_size_y
      - .offset:         48
        .size:           2
        .value_kind:     hidden_group_size_z
      - .offset:         50
        .size:           2
        .value_kind:     hidden_remainder_x
      - .offset:         52
        .size:           2
        .value_kind:     hidden_remainder_y
      - .offset:         54
        .size:           2
        .value_kind:     hidden_remainder_z
      - .offset:         72
        .size:           8
        .value_kind:     hidden_global_offset_x
      - .offset:         80
        .size:           8
        .value_kind:     hidden_global_offset_y
      - .offset:         88
        .size:           8
        .value_kind:     hidden_global_offset_z
      - .offset:         96
        .size:           2
        .value_kind:     hidden_grid_dims
    .gfx1250_revision: B0
    .group_segment_fixed_size: 32768
    .kernarg_segment_align: 8
    .kernarg_segment_size: 288
    .language:       OpenCL C
    .language_version:
      - 2
      - 0
    .max_flat_workgroup_size: 256
    .name:           _Z5benchILi0ELi0ELi8ELi0ELi0EEvPKiS1_Piii
    .private_segment_fixed_size: 0
    .sgpr_count:     16
    .sgpr_spill_count: 0
    .symbol:         _Z5benchILi0ELi0ELi8ELi0ELi0EEvPKiS1_Piii.kd
    .uniform_work_group_size: 1
    .uses_dynamic_stack: false
    .vgpr_count:     11
    .vgpr_spill_count: 0
    .wavefront_size: 64
  - .agpr_count:     0
    .args:
      - .address_space:  global
        .offset:         0
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         8
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         16
        .size:           8
        .value_kind:     global_buffer
      - .offset:         24
        .size:           4
        .value_kind:     by_value
      - .offset:         28
        .size:           4
        .value_kind:     by_value
      - .offset:         32
        .size:           4
        .value_kind:     hidden_block_count_x
      - .offset:         36
        .size:           4
        .value_kind:     hidden_block_count_y
      - .offset:         40
        .size:           4
        .value_kind:     hidden_block_count_z
      - .offset:         44
        .size:           2
        .value_kind:     hidden_group_size_x
      - .offset:         46
        .size:           2
        .value_kind:     hidden_group_size_y
      - .offset:         48
        .size:           2
        .value_kind:     hidden_group_size_z
      - .offset:         50
        .size:           2
        .value_kind:     hidden_remainder_x
      - .offset:         52
        .size:           2
        .value_kind:     hidden_remainder_y
      - .offset:         54
        .size:           2
        .value_kind:     hidden_remainder_z
      - .offset:         72
        .size:           8
        .value_kind:     hidden_global_offset_x
      - .offset:         80
        .size:           8
        .value_kind:     hidden_global_offset_y
      - .offset:         88
        .size:           8
        .value_kind:     hidden_global_offset_z
      - .offset:         96
        .size:           2
        .value_kind:     hidden_grid_dims
    .gfx1250_revision: B0
    .group_segment_fixed_size: 32768
    .kernarg_segment_align: 8
    .kernarg_segment_size: 288
    .language:       OpenCL C
    .language_version:
      - 2
      - 0
    .max_flat_workgroup_size: 256
    .name:           _Z5benchILi1ELi0ELi1ELi0ELi0EEvPKiS1_Piii
    .private_segment_fixed_size: 0
    .sgpr_count:     16
    .sgpr_spill_count: 0
    .symbol:         _Z5benchILi1ELi0ELi1ELi0ELi0EEvPKiS1_Piii.kd
    .uniform_work_group_size: 1
    .uses_dynamic_stack: false
    .vgpr_count:     9
    .vgpr_spill_count: 0
    .wavefront_size: 64
  - .agpr_count:     0
    .args:
      - .address_space:  global
        .offset:         0
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         8
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         16
        .size:           8
        .value_kind:     global_buffer
      - .offset:         24
        .size:           4
        .value_kind:     by_value
      - .offset:         28
        .size:           4
        .value_kind:     by_value
      - .offset:         32
        .size:           4
        .value_kind:     hidden_block_count_x
      - .offset:         36
        .size:           4
        .value_kind:     hidden_block_count_y
      - .offset:         40
        .size:           4
        .value_kind:     hidden_block_count_z
      - .offset:         44
        .size:           2
        .value_kind:     hidden_group_size_x
      - .offset:         46
        .size:           2
        .value_kind:     hidden_group_size_y
      - .offset:         48
        .size:           2
        .value_kind:     hidden_group_size_z
      - .offset:         50
        .size:           2
        .value_kind:     hidden_remainder_x
      - .offset:         52
        .size:           2
        .value_kind:     hidden_remainder_y
      - .offset:         54
        .size:           2
        .value_kind:     hidden_remainder_z
      - .offset:         72
        .size:           8
        .value_kind:     hidden_global_offset_x
      - .offset:         80
        .size:           8
        .value_kind:     hidden_global_offset_y
      - .offset:         88
        .size:           8
        .value_kind:     hidden_global_offset_z
      - .offset:         96
        .size:           2
        .value_kind:     hidden_grid_dims
    .gfx1250_revision: B0
    .group_segment_fixed_size: 32768
    .kernarg_segment_align: 8
    .kernarg_segment_size: 288
    .language:       OpenCL C
    .language_version:
      - 2
      - 0
    .max_flat_workgroup_size: 256
    .name:           _Z5benchILi1ELi0ELi8ELi0ELi0EEvPKiS1_Piii
    .private_segment_fixed_size: 0
    .sgpr_count:     16
    .sgpr_spill_count: 0
    .symbol:         _Z5benchILi1ELi0ELi8ELi0ELi0EEvPKiS1_Piii.kd
    .uniform_work_group_size: 1
    .uses_dynamic_stack: false
    .vgpr_count:     11
    .vgpr_spill_count: 0
    .wavefront_size: 64
  - .agpr_count:     0
    .args:
      - .address_space:  global
        .offset:         0
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         8
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         16
        .size:           8
        .value_kind:     global_buffer
      - .offset:         24
        .size:           4
        .value_kind:     by_value
      - .offset:         28
        .size:           4
        .value_kind:     by_value
      - .offset:         32
        .size:           4
        .value_kind:     hidden_block_count_x
      - .offset:         36
        .size:           4
        .value_kind:     hidden_block_count_y
      - .offset:         40
        .size:           4
        .value_kind:     hidden_block_count_z
      - .offset:         44
        .size:           2
        .value_kind:     hidden_group_size_x
      - .offset:         46
        .size:           2
        .value_kind:     hidden_group_size_y
      - .offset:         48
        .size:           2
        .value_kind:     hidden_group_size_z
      - .offset:         50
        .size:           2
        .value_kind:     hidden_remainder_x
      - .offset:         52
        .size:           2
        .value_kind:     hidden_remainder_y
      - .offset:         54
        .size:           2
        .value_kind:     hidden_remainder_z
      - .offset:         72
        .size:           8
        .value_kind:     hidden_global_offset_x
      - .offset:         80
        .size:           8
        .value_kind:     hidden_global_offset_y
      - .offset:         88
        .size:           8
        .value_kind:     hidden_global_offset_z
      - .offset:         96
        .size:           2
        .value_kind:     hidden_grid_dims
    .gfx1250_revision: B0
    .group_segment_fixed_size: 32768
    .kernarg_segment_align: 8
    .kernarg_segment_size: 288
    .language:       OpenCL C
    .language_version:
      - 2
      - 0
    .max_flat_workgroup_size: 256
    .name:           _Z5benchILi2ELi0ELi1ELi0ELi0EEvPKiS1_Piii
    .private_segment_fixed_size: 0
    .sgpr_count:     16
    .sgpr_spill_count: 0
    .symbol:         _Z5benchILi2ELi0ELi1ELi0ELi0EEvPKiS1_Piii.kd
    .uniform_work_group_size: 1
    .uses_dynamic_stack: false
    .vgpr_count:     9
    .vgpr_spill_count: 0
    .wavefront_size: 64
  - .agpr_count:     0
    .args:
      - .address_space:  global
        .offset:         0
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         8
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         16
        .size:           8
        .value_kind:     global_buffer
      - .offset:         24
        .size:           4
        .value_kind:     by_value
      - .offset:         28
        .size:           4
        .value_kind:     by_value
      - .offset:         32
        .size:           4
        .value_kind:     hidden_block_count_x
      - .offset:         36
        .size:           4
        .value_kind:     hidden_block_count_y
      - .offset:         40
        .size:           4
        .value_kind:     hidden_block_count_z
      - .offset:         44
        .size:           2
        .value_kind:     hidden_group_size_x
      - .offset:         46
        .size:           2
        .value_kind:     hidden_group_size_y
      - .offset:         48
        .size:           2
        .value_kind:     hidden_group_size_z
      - .offset:         50
        .size:           2
        .value_kind:     hidden_remainder_x
      - .offset:         52
        .size:           2
        .value_kind:     hidden_remainder_y
      - .offset:         54
        .size:           2
        .value_kind:     hidden_remainder_z
      - .offset:         72
        .size:           8
        .value_kind:     hidden_global_offset_x
      - .offset:         80
        .size:           8
        .value_kind:     hidden_global_offset_y
      - .offset:         88
        .size:           8
        .value_kind:     hidden_global_offset_z
      - .offset:         96
        .size:           2
        .value_kind:     hidden_grid_dims
    .gfx1250_revision: B0
    .group_segment_fixed_size: 32768
    .kernarg_segment_align: 8
    .kernarg_segment_size: 288
    .language:       OpenCL C
    .language_version:
      - 2
      - 0
    .max_flat_workgroup_size: 256
    .name:           _Z5benchILi2ELi0ELi8ELi0ELi0EEvPKiS1_Piii
    .private_segment_fixed_size: 0
    .sgpr_count:     16
    .sgpr_spill_count: 0
    .symbol:         _Z5benchILi2ELi0ELi8ELi0ELi0EEvPKiS1_Piii.kd
    .uniform_work_group_size: 1
    .uses_dynamic_stack: false
    .vgpr_count:     20
    .vgpr_spill_count: 0
    .wavefront_size: 64
  - .agpr_count:     0
    .args:
      - .address_space:  global
        .offset:         0
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         8
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         16
        .size:           8
        .value_kind:     global_buffer
      - .offset:         24
        .size:           4
        .value_kind:     by_value
      - .offset:         28
        .size:           4
        .value_kind:     by_value
      - .offset:         32
        .size:           4
        .value_kind:     hidden_block_count_x
      - .offset:         36
        .size:           4
        .value_kind:     hidden_block_count_y
      - .offset:         40
        .size:           4
        .value_kind:     hidden_block_count_z
      - .offset:         44
        .size:           2
        .value_kind:     hidden_group_size_x
      - .offset:         46
        .size:           2
        .value_kind:     hidden_group_size_y
      - .offset:         48
        .size:           2
        .value_kind:     hidden_group_size_z
      - .offset:         50
        .size:           2
        .value_kind:     hidden_remainder_x
      - .offset:         52
        .size:           2
        .value_kind:     hidden_remainder_y
      - .offset:         54
        .size:           2
        .value_kind:     hidden_remainder_z
      - .offset:         72
        .size:           8
        .value_kind:     hidden_global_offset_x
      - .offset:         80
        .size:           8
        .value_kind:     hidden_global_offset_y
      - .offset:         88
        .size:           8
        .value_kind:     hidden_global_offset_z
      - .offset:         96
        .size:           2
        .value_kind:     hidden_grid_dims
    .gfx1250_revision: B0
    .group_segment_fixed_size: 32768
    .kernarg_segment_align: 8
    .kernarg_segment_size: 288
    .language:       OpenCL C
    .language_version:
      - 2
      - 0
    .max_flat_workgroup_size: 256
    .name:           _Z5benchILi3ELi0ELi1ELi0ELi0EEvPKiS1_Piii
    .private_segment_fixed_size: 0
    .sgpr_count:     16
    .sgpr_spill_count: 0
    .symbol:         _Z5benchILi3ELi0ELi1ELi0ELi0EEvPKiS1_Piii.kd
    .uniform_work_group_size: 1
    .uses_dynamic_stack: false
    .vgpr_count:     9
    .vgpr_spill_count: 0
    .wavefront_size: 64
  - .agpr_count:     0
    .args:
      - .address_space:  global
        .offset:         0
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         8
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         16
        .size:           8
        .value_kind:     global_buffer
      - .offset:         24
        .size:           4
        .value_kind:     by_value
      - .offset:         28
        .size:           4
        .value_kind:     by_value
      - .offset:         32
        .size:           4
        .value_kind:     hidden_block_count_x
      - .offset:         36
        .size:           4
        .value_kind:     hidden_block_count_y
      - .offset:         40
        .size:           4
        .value_kind:     hidden_block_count_z
      - .offset:         44
        .size:           2
        .value_kind:     hidden_group_size_x
      - .offset:         46
        .size:           2
        .value_kind:     hidden_group_size_y
      - .offset:         48
        .size:           2
        .value_kind:     hidden_group_size_z
      - .offset:         50
        .size:           2
        .value_kind:     hidden_remainder_x
      - .offset:         52
        .size:           2
        .value_kind:     hidden_remainder_y
      - .offset:         54
        .size:           2
        .value_kind:     hidden_remainder_z
      - .offset:         72
        .size:           8
        .value_kind:     hidden_global_offset_x
      - .offset:         80
        .size:           8
        .value_kind:     hidden_global_offset_y
      - .offset:         88
        .size:           8
        .value_kind:     hidden_global_offset_z
      - .offset:         96
        .size:           2
        .value_kind:     hidden_grid_dims
    .gfx1250_revision: B0
    .group_segment_fixed_size: 32768
    .kernarg_segment_align: 8
    .kernarg_segment_size: 288
    .language:       OpenCL C
    .language_version:
      - 2
      - 0
    .max_flat_workgroup_size: 256
    .name:           _Z5benchILi3ELi0ELi8ELi0ELi0EEvPKiS1_Piii
    .private_segment_fixed_size: 0
    .sgpr_count:     16
    .sgpr_spill_count: 0
    .symbol:         _Z5benchILi3ELi0ELi8ELi0ELi0EEvPKiS1_Piii.kd
    .uniform_work_group_size: 1
    .uses_dynamic_stack: false
    .vgpr_count:     36
    .vgpr_spill_count: 0
    .wavefront_size: 64
  - .agpr_count:     0
    .args:
      - .address_space:  global
        .offset:         0
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         8
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         16
        .size:           8
        .value_kind:     global_buffer
      - .offset:         24
        .size:           4
        .value_kind:     by_value
      - .offset:         28
        .size:           4
        .value_kind:     by_value
      - .offset:         32
        .size:           4
        .value_kind:     hidden_block_count_x
      - .offset:         36
        .size:           4
        .value_kind:     hidden_block_count_y
      - .offset:         40
        .size:           4
        .value_kind:     hidden_block_count_z
      - .offset:         44
        .size:           2
        .value_kind:     hidden_group_size_x
      - .offset:         46
        .size:           2
        .value_kind:     hidden_group_size_y
      - .offset:         48
        .size:           2
        .value_kind:     hidden_group_size_z
      - .offset:         50
        .size:           2
        .value_kind:     hidden_remainder_x
      - .offset:         52
        .size:           2
        .value_kind:     hidden_remainder_y
      - .offset:         54
        .size:           2
        .value_kind:     hidden_remainder_z
      - .offset:         72
        .size:           8
        .value_kind:     hidden_global_offset_x
      - .offset:         80
        .size:           8
        .value_kind:     hidden_global_offset_y
      - .offset:         88
        .size:           8
        .value_kind:     hidden_global_offset_z
      - .offset:         96
        .size:           2
        .value_kind:     hidden_grid_dims
    .gfx1250_revision: B0
    .group_segment_fixed_size: 32768
    .kernarg_segment_align: 8
    .kernarg_segment_size: 288
    .language:       OpenCL C
    .language_version:
      - 2
      - 0
    .max_flat_workgroup_size: 256
    .name:           _Z5benchILi4ELi1ELi1ELi0ELi0EEvPKiS1_Piii
    .private_segment_fixed_size: 0
    .sgpr_count:     16
    .sgpr_spill_count: 0
    .symbol:         _Z5benchILi4ELi1ELi1ELi0ELi0EEvPKiS1_Piii.kd
    .uniform_work_group_size: 1
    .uses_dynamic_stack: false
    .vgpr_count:     9
    .vgpr_spill_count: 0
    .wavefront_size: 64
  - .agpr_count:     0
    .args:
      - .address_space:  global
        .offset:         0
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         8
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         16
        .size:           8
        .value_kind:     global_buffer
      - .offset:         24
        .size:           4
        .value_kind:     by_value
      - .offset:         28
        .size:           4
        .value_kind:     by_value
      - .offset:         32
        .size:           4
        .value_kind:     hidden_block_count_x
      - .offset:         36
        .size:           4
        .value_kind:     hidden_block_count_y
      - .offset:         40
        .size:           4
        .value_kind:     hidden_block_count_z
      - .offset:         44
        .size:           2
        .value_kind:     hidden_group_size_x
      - .offset:         46
        .size:           2
        .value_kind:     hidden_group_size_y
      - .offset:         48
        .size:           2
        .value_kind:     hidden_group_size_z
      - .offset:         50
        .size:           2
        .value_kind:     hidden_remainder_x
      - .offset:         52
        .size:           2
        .value_kind:     hidden_remainder_y
      - .offset:         54
        .size:           2
        .value_kind:     hidden_remainder_z
      - .offset:         72
        .size:           8
        .value_kind:     hidden_global_offset_x
      - .offset:         80
        .size:           8
        .value_kind:     hidden_global_offset_y
      - .offset:         88
        .size:           8
        .value_kind:     hidden_global_offset_z
      - .offset:         96
        .size:           2
        .value_kind:     hidden_grid_dims
    .gfx1250_revision: B0
    .group_segment_fixed_size: 32768
    .kernarg_segment_align: 8
    .kernarg_segment_size: 288
    .language:       OpenCL C
    .language_version:
      - 2
      - 0
    .max_flat_workgroup_size: 256
    .name:           _Z5benchILi4ELi1ELi8ELi0ELi0EEvPKiS1_Piii
    .private_segment_fixed_size: 0
    .sgpr_count:     16
    .sgpr_spill_count: 0
    .symbol:         _Z5benchILi4ELi1ELi8ELi0ELi0EEvPKiS1_Piii.kd
    .uniform_work_group_size: 1
    .uses_dynamic_stack: false
    .vgpr_count:     20
    .vgpr_spill_count: 0
    .wavefront_size: 64
  - .agpr_count:     0
    .args:
      - .address_space:  global
        .offset:         0
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         8
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         16
        .size:           8
        .value_kind:     global_buffer
      - .offset:         24
        .size:           4
        .value_kind:     by_value
      - .offset:         28
        .size:           4
        .value_kind:     by_value
      - .offset:         32
        .size:           4
        .value_kind:     hidden_block_count_x
      - .offset:         36
        .size:           4
        .value_kind:     hidden_block_count_y
      - .offset:         40
        .size:           4
        .value_kind:     hidden_block_count_z
      - .offset:         44
        .size:           2
        .value_kind:     hidden_group_size_x
      - .offset:         46
        .size:           2
        .value_kind:     hidden_group_size_y
      - .offset:         48
        .size:           2
        .value_kind:     hidden_group_size_z
      - .offset:         50
        .size:           2
        .value_kind:     hidden_remainder_x
      - .offset:         52
        .size:           2
        .value_kind:     hidden_remainder_y
      - .offset:         54
        .size:           2
        .value_kind:     hidden_remainder_z
      - .offset:         72
        .size:           8
        .value_kind:     hidden_global_offset_x
      - .offset:         80
        .size:           8
        .value_kind:     hidden_global_offset_y
      - .offset:         88
        .size:           8
        .value_kind:     hidden_global_offset_z
      - .offset:         96
        .size:           2
        .value_kind:     hidden_grid_dims
    .gfx1250_revision: B0
    .group_segment_fixed_size: 32768
    .kernarg_segment_align: 8
    .kernarg_segment_size: 288
    .language:       OpenCL C
    .language_version:
      - 2
      - 0
    .max_flat_workgroup_size: 256
    .name:           _Z5benchILi4ELi32ELi1ELi0ELi0EEvPKiS1_Piii
    .private_segment_fixed_size: 0
    .sgpr_count:     16
    .sgpr_spill_count: 0
    .symbol:         _Z5benchILi4ELi32ELi1ELi0ELi0EEvPKiS1_Piii.kd
    .uniform_work_group_size: 1
    .uses_dynamic_stack: false
    .vgpr_count:     9
    .vgpr_spill_count: 0
    .wavefront_size: 64
  - .agpr_count:     0
    .args:
      - .address_space:  global
        .offset:         0
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         8
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         16
        .size:           8
        .value_kind:     global_buffer
      - .offset:         24
        .size:           4
        .value_kind:     by_value
      - .offset:         28
        .size:           4
        .value_kind:     by_value
      - .offset:         32
        .size:           4
        .value_kind:     hidden_block_count_x
      - .offset:         36
        .size:           4
        .value_kind:     hidden_block_count_y
      - .offset:         40
        .size:           4
        .value_kind:     hidden_block_count_z
      - .offset:         44
        .size:           2
        .value_kind:     hidden_group_size_x
      - .offset:         46
        .size:           2
        .value_kind:     hidden_group_size_y
      - .offset:         48
        .size:           2
        .value_kind:     hidden_group_size_z
      - .offset:         50
        .size:           2
        .value_kind:     hidden_remainder_x
      - .offset:         52
        .size:           2
        .value_kind:     hidden_remainder_y
      - .offset:         54
        .size:           2
        .value_kind:     hidden_remainder_z
      - .offset:         72
        .size:           8
        .value_kind:     hidden_global_offset_x
      - .offset:         80
        .size:           8
        .value_kind:     hidden_global_offset_y
      - .offset:         88
        .size:           8
        .value_kind:     hidden_global_offset_z
      - .offset:         96
        .size:           2
        .value_kind:     hidden_grid_dims
    .gfx1250_revision: B0
    .group_segment_fixed_size: 32768
    .kernarg_segment_align: 8
    .kernarg_segment_size: 288
    .language:       OpenCL C
    .language_version:
      - 2
      - 0
    .max_flat_workgroup_size: 256
    .name:           _Z5benchILi4ELi32ELi8ELi0ELi0EEvPKiS1_Piii
    .private_segment_fixed_size: 0
    .sgpr_count:     16
    .sgpr_spill_count: 0
    .symbol:         _Z5benchILi4ELi32ELi8ELi0ELi0EEvPKiS1_Piii.kd
    .uniform_work_group_size: 1
    .uses_dynamic_stack: false
    .vgpr_count:     20
    .vgpr_spill_count: 0
    .wavefront_size: 64
  - .agpr_count:     0
    .args:
      - .address_space:  global
        .offset:         0
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         8
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         16
        .size:           8
        .value_kind:     global_buffer
      - .offset:         24
        .size:           4
        .value_kind:     by_value
      - .offset:         28
        .size:           4
        .value_kind:     by_value
      - .offset:         32
        .size:           4
        .value_kind:     hidden_block_count_x
      - .offset:         36
        .size:           4
        .value_kind:     hidden_block_count_y
      - .offset:         40
        .size:           4
        .value_kind:     hidden_block_count_z
      - .offset:         44
        .size:           2
        .value_kind:     hidden_group_size_x
      - .offset:         46
        .size:           2
        .value_kind:     hidden_group_size_y
      - .offset:         48
        .size:           2
        .value_kind:     hidden_group_size_z
      - .offset:         50
        .size:           2
        .value_kind:     hidden_remainder_x
      - .offset:         52
        .size:           2
        .value_kind:     hidden_remainder_y
      - .offset:         54
        .size:           2
        .value_kind:     hidden_remainder_z
      - .offset:         72
        .size:           8
        .value_kind:     hidden_global_offset_x
      - .offset:         80
        .size:           8
        .value_kind:     hidden_global_offset_y
      - .offset:         88
        .size:           8
        .value_kind:     hidden_global_offset_z
      - .offset:         96
        .size:           2
        .value_kind:     hidden_grid_dims
    .gfx1250_revision: B0
    .group_segment_fixed_size: 32768
    .kernarg_segment_align: 8
    .kernarg_segment_size: 288
    .language:       OpenCL C
    .language_version:
      - 2
      - 0
    .max_flat_workgroup_size: 256
    .name:           _Z5benchILi4ELi64ELi1ELi0ELi0EEvPKiS1_Piii
    .private_segment_fixed_size: 0
    .sgpr_count:     16
    .sgpr_spill_count: 0
    .symbol:         _Z5benchILi4ELi64ELi1ELi0ELi0EEvPKiS1_Piii.kd
    .uniform_work_group_size: 1
    .uses_dynamic_stack: false
    .vgpr_count:     9
    .vgpr_spill_count: 0
    .wavefront_size: 64
  - .agpr_count:     0
    .args:
      - .address_space:  global
        .offset:         0
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         8
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         16
        .size:           8
        .value_kind:     global_buffer
      - .offset:         24
        .size:           4
        .value_kind:     by_value
      - .offset:         28
        .size:           4
        .value_kind:     by_value
      - .offset:         32
        .size:           4
        .value_kind:     hidden_block_count_x
      - .offset:         36
        .size:           4
        .value_kind:     hidden_block_count_y
      - .offset:         40
        .size:           4
        .value_kind:     hidden_block_count_z
      - .offset:         44
        .size:           2
        .value_kind:     hidden_group_size_x
      - .offset:         46
        .size:           2
        .value_kind:     hidden_group_size_y
      - .offset:         48
        .size:           2
        .value_kind:     hidden_group_size_z
      - .offset:         50
        .size:           2
        .value_kind:     hidden_remainder_x
      - .offset:         52
        .size:           2
        .value_kind:     hidden_remainder_y
      - .offset:         54
        .size:           2
        .value_kind:     hidden_remainder_z
      - .offset:         72
        .size:           8
        .value_kind:     hidden_global_offset_x
      - .offset:         80
        .size:           8
        .value_kind:     hidden_global_offset_y
      - .offset:         88
        .size:           8
        .value_kind:     hidden_global_offset_z
      - .offset:         96
        .size:           2
        .value_kind:     hidden_grid_dims
    .gfx1250_revision: B0
    .group_segment_fixed_size: 32768
    .kernarg_segment_align: 8
    .kernarg_segment_size: 288
    .language:       OpenCL C
    .language_version:
      - 2
      - 0
    .max_flat_workgroup_size: 256
    .name:           _Z5benchILi4ELi64ELi8ELi0ELi0EEvPKiS1_Piii
    .private_segment_fixed_size: 0
    .sgpr_count:     16
    .sgpr_spill_count: 0
    .symbol:         _Z5benchILi4ELi64ELi8ELi0ELi0EEvPKiS1_Piii.kd
    .uniform_work_group_size: 1
    .uses_dynamic_stack: false
    .vgpr_count:     20
    .vgpr_spill_count: 0
    .wavefront_size: 64
  - .agpr_count:     0
    .args:
      - .address_space:  global
        .offset:         0
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         8
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         16
        .size:           8
        .value_kind:     global_buffer
      - .offset:         24
        .size:           4
        .value_kind:     by_value
      - .offset:         28
        .size:           4
        .value_kind:     by_value
      - .offset:         32
        .size:           4
        .value_kind:     hidden_block_count_x
      - .offset:         36
        .size:           4
        .value_kind:     hidden_block_count_y
      - .offset:         40
        .size:           4
        .value_kind:     hidden_block_count_z
      - .offset:         44
        .size:           2
        .value_kind:     hidden_group_size_x
      - .offset:         46
        .size:           2
        .value_kind:     hidden_group_size_y
      - .offset:         48
        .size:           2
        .value_kind:     hidden_group_size_z
      - .offset:         50
        .size:           2
        .value_kind:     hidden_remainder_x
      - .offset:         52
        .size:           2
        .value_kind:     hidden_remainder_y
      - .offset:         54
        .size:           2
        .value_kind:     hidden_remainder_z
      - .offset:         72
        .size:           8
        .value_kind:     hidden_global_offset_x
      - .offset:         80
        .size:           8
        .value_kind:     hidden_global_offset_y
      - .offset:         88
        .size:           8
        .value_kind:     hidden_global_offset_z
      - .offset:         96
        .size:           2
        .value_kind:     hidden_grid_dims
    .gfx1250_revision: B0
    .group_segment_fixed_size: 32768
    .kernarg_segment_align: 8
    .kernarg_segment_size: 288
    .language:       OpenCL C
    .language_version:
      - 2
      - 0
    .max_flat_workgroup_size: 256
    .name:           _Z5benchILi4ELi128ELi1ELi0ELi0EEvPKiS1_Piii
    .private_segment_fixed_size: 0
    .sgpr_count:     16
    .sgpr_spill_count: 0
    .symbol:         _Z5benchILi4ELi128ELi1ELi0ELi0EEvPKiS1_Piii.kd
    .uniform_work_group_size: 1
    .uses_dynamic_stack: false
    .vgpr_count:     9
    .vgpr_spill_count: 0
    .wavefront_size: 64
  - .agpr_count:     0
    .args:
      - .address_space:  global
        .offset:         0
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         8
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         16
        .size:           8
        .value_kind:     global_buffer
      - .offset:         24
        .size:           4
        .value_kind:     by_value
      - .offset:         28
        .size:           4
        .value_kind:     by_value
      - .offset:         32
        .size:           4
        .value_kind:     hidden_block_count_x
      - .offset:         36
        .size:           4
        .value_kind:     hidden_block_count_y
      - .offset:         40
        .size:           4
        .value_kind:     hidden_block_count_z
      - .offset:         44
        .size:           2
        .value_kind:     hidden_group_size_x
      - .offset:         46
        .size:           2
        .value_kind:     hidden_group_size_y
      - .offset:         48
        .size:           2
        .value_kind:     hidden_group_size_z
      - .offset:         50
        .size:           2
        .value_kind:     hidden_remainder_x
      - .offset:         52
        .size:           2
        .value_kind:     hidden_remainder_y
      - .offset:         54
        .size:           2
        .value_kind:     hidden_remainder_z
      - .offset:         72
        .size:           8
        .value_kind:     hidden_global_offset_x
      - .offset:         80
        .size:           8
        .value_kind:     hidden_global_offset_y
      - .offset:         88
        .size:           8
        .value_kind:     hidden_global_offset_z
      - .offset:         96
        .size:           2
        .value_kind:     hidden_grid_dims
    .gfx1250_revision: B0
    .group_segment_fixed_size: 32768
    .kernarg_segment_align: 8
    .kernarg_segment_size: 288
    .language:       OpenCL C
    .language_version:
      - 2
      - 0
    .max_flat_workgroup_size: 256
    .name:           _Z5benchILi4ELi128ELi8ELi0ELi0EEvPKiS1_Piii
    .private_segment_fixed_size: 0
    .sgpr_count:     16
    .sgpr_spill_count: 0
    .symbol:         _Z5benchILi4ELi128ELi8ELi0ELi0EEvPKiS1_Piii.kd
    .uniform_work_group_size: 1
    .uses_dynamic_stack: false
    .vgpr_count:     20
    .vgpr_spill_count: 0
    .wavefront_size: 64
  - .agpr_count:     0
    .args:
      - .address_space:  global
        .offset:         0
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         8
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         16
        .size:           8
        .value_kind:     global_buffer
      - .offset:         24
        .size:           4
        .value_kind:     by_value
      - .offset:         28
        .size:           4
        .value_kind:     by_value
      - .offset:         32
        .size:           4
        .value_kind:     hidden_block_count_x
      - .offset:         36
        .size:           4
        .value_kind:     hidden_block_count_y
      - .offset:         40
        .size:           4
        .value_kind:     hidden_block_count_z
      - .offset:         44
        .size:           2
        .value_kind:     hidden_group_size_x
      - .offset:         46
        .size:           2
        .value_kind:     hidden_group_size_y
      - .offset:         48
        .size:           2
        .value_kind:     hidden_group_size_z
      - .offset:         50
        .size:           2
        .value_kind:     hidden_remainder_x
      - .offset:         52
        .size:           2
        .value_kind:     hidden_remainder_y
      - .offset:         54
        .size:           2
        .value_kind:     hidden_remainder_z
      - .offset:         72
        .size:           8
        .value_kind:     hidden_global_offset_x
      - .offset:         80
        .size:           8
        .value_kind:     hidden_global_offset_y
      - .offset:         88
        .size:           8
        .value_kind:     hidden_global_offset_z
      - .offset:         96
        .size:           2
        .value_kind:     hidden_grid_dims
    .gfx1250_revision: B0
    .group_segment_fixed_size: 32768
    .kernarg_segment_align: 8
    .kernarg_segment_size: 288
    .language:       OpenCL C
    .language_version:
      - 2
      - 0
    .max_flat_workgroup_size: 256
    .name:           _Z5benchILi4ELi192ELi1ELi0ELi0EEvPKiS1_Piii
    .private_segment_fixed_size: 0
    .sgpr_count:     16
    .sgpr_spill_count: 0
    .symbol:         _Z5benchILi4ELi192ELi1ELi0ELi0EEvPKiS1_Piii.kd
    .uniform_work_group_size: 1
    .uses_dynamic_stack: false
    .vgpr_count:     9
    .vgpr_spill_count: 0
    .wavefront_size: 64
  - .agpr_count:     0
    .args:
      - .address_space:  global
        .offset:         0
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         8
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         16
        .size:           8
        .value_kind:     global_buffer
      - .offset:         24
        .size:           4
        .value_kind:     by_value
      - .offset:         28
        .size:           4
        .value_kind:     by_value
      - .offset:         32
        .size:           4
        .value_kind:     hidden_block_count_x
      - .offset:         36
        .size:           4
        .value_kind:     hidden_block_count_y
      - .offset:         40
        .size:           4
        .value_kind:     hidden_block_count_z
      - .offset:         44
        .size:           2
        .value_kind:     hidden_group_size_x
      - .offset:         46
        .size:           2
        .value_kind:     hidden_group_size_y
      - .offset:         48
        .size:           2
        .value_kind:     hidden_group_size_z
      - .offset:         50
        .size:           2
        .value_kind:     hidden_remainder_x
      - .offset:         52
        .size:           2
        .value_kind:     hidden_remainder_y
      - .offset:         54
        .size:           2
        .value_kind:     hidden_remainder_z
      - .offset:         72
        .size:           8
        .value_kind:     hidden_global_offset_x
      - .offset:         80
        .size:           8
        .value_kind:     hidden_global_offset_y
      - .offset:         88
        .size:           8
        .value_kind:     hidden_global_offset_z
      - .offset:         96
        .size:           2
        .value_kind:     hidden_grid_dims
    .gfx1250_revision: B0
    .group_segment_fixed_size: 32768
    .kernarg_segment_align: 8
    .kernarg_segment_size: 288
    .language:       OpenCL C
    .language_version:
      - 2
      - 0
    .max_flat_workgroup_size: 256
    .name:           _Z5benchILi4ELi192ELi8ELi0ELi0EEvPKiS1_Piii
    .private_segment_fixed_size: 0
    .sgpr_count:     16
    .sgpr_spill_count: 0
    .symbol:         _Z5benchILi4ELi192ELi8ELi0ELi0EEvPKiS1_Piii.kd
    .uniform_work_group_size: 1
    .uses_dynamic_stack: false
    .vgpr_count:     20
    .vgpr_spill_count: 0
    .wavefront_size: 64
  - .agpr_count:     0
    .args:
      - .address_space:  global
        .offset:         0
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         8
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         16
        .size:           8
        .value_kind:     global_buffer
      - .offset:         24
        .size:           4
        .value_kind:     by_value
      - .offset:         28
        .size:           4
        .value_kind:     by_value
      - .offset:         32
        .size:           4
        .value_kind:     hidden_block_count_x
      - .offset:         36
        .size:           4
        .value_kind:     hidden_block_count_y
      - .offset:         40
        .size:           4
        .value_kind:     hidden_block_count_z
      - .offset:         44
        .size:           2
        .value_kind:     hidden_group_size_x
      - .offset:         46
        .size:           2
        .value_kind:     hidden_group_size_y
      - .offset:         48
        .size:           2
        .value_kind:     hidden_group_size_z
      - .offset:         50
        .size:           2
        .value_kind:     hidden_remainder_x
      - .offset:         52
        .size:           2
        .value_kind:     hidden_remainder_y
      - .offset:         54
        .size:           2
        .value_kind:     hidden_remainder_z
      - .offset:         72
        .size:           8
        .value_kind:     hidden_global_offset_x
      - .offset:         80
        .size:           8
        .value_kind:     hidden_global_offset_y
      - .offset:         88
        .size:           8
        .value_kind:     hidden_global_offset_z
      - .offset:         96
        .size:           2
        .value_kind:     hidden_grid_dims
    .gfx1250_revision: B0
    .group_segment_fixed_size: 32768
    .kernarg_segment_align: 8
    .kernarg_segment_size: 288
    .language:       OpenCL C
    .language_version:
      - 2
      - 0
    .max_flat_workgroup_size: 256
    .name:           _Z5benchILi5ELi1ELi1ELi0ELi0EEvPKiS1_Piii
    .private_segment_fixed_size: 0
    .sgpr_count:     16
    .sgpr_spill_count: 0
    .symbol:         _Z5benchILi5ELi1ELi1ELi0ELi0EEvPKiS1_Piii.kd
    .uniform_work_group_size: 1
    .uses_dynamic_stack: false
    .vgpr_count:     9
    .vgpr_spill_count: 0
    .wavefront_size: 64
  - .agpr_count:     0
    .args:
      - .address_space:  global
        .offset:         0
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         8
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         16
        .size:           8
        .value_kind:     global_buffer
      - .offset:         24
        .size:           4
        .value_kind:     by_value
      - .offset:         28
        .size:           4
        .value_kind:     by_value
      - .offset:         32
        .size:           4
        .value_kind:     hidden_block_count_x
      - .offset:         36
        .size:           4
        .value_kind:     hidden_block_count_y
      - .offset:         40
        .size:           4
        .value_kind:     hidden_block_count_z
      - .offset:         44
        .size:           2
        .value_kind:     hidden_group_size_x
      - .offset:         46
        .size:           2
        .value_kind:     hidden_group_size_y
      - .offset:         48
        .size:           2
        .value_kind:     hidden_group_size_z
      - .offset:         50
        .size:           2
        .value_kind:     hidden_remainder_x
      - .offset:         52
        .size:           2
        .value_kind:     hidden_remainder_y
      - .offset:         54
        .size:           2
        .value_kind:     hidden_remainder_z
      - .offset:         72
        .size:           8
        .value_kind:     hidden_global_offset_x
      - .offset:         80
        .size:           8
        .value_kind:     hidden_global_offset_y
      - .offset:         88
        .size:           8
        .value_kind:     hidden_global_offset_z
      - .offset:         96
        .size:           2
        .value_kind:     hidden_grid_dims
    .gfx1250_revision: B0
    .group_segment_fixed_size: 32768
    .kernarg_segment_align: 8
    .kernarg_segment_size: 288
    .language:       OpenCL C
    .language_version:
      - 2
      - 0
    .max_flat_workgroup_size: 256
    .name:           _Z5benchILi5ELi1ELi8ELi0ELi0EEvPKiS1_Piii
    .private_segment_fixed_size: 0
    .sgpr_count:     16
    .sgpr_spill_count: 0
    .symbol:         _Z5benchILi5ELi1ELi8ELi0ELi0EEvPKiS1_Piii.kd
    .uniform_work_group_size: 1
    .uses_dynamic_stack: false
    .vgpr_count:     36
    .vgpr_spill_count: 0
    .wavefront_size: 64
  - .agpr_count:     0
    .args:
      - .address_space:  global
        .offset:         0
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         8
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         16
        .size:           8
        .value_kind:     global_buffer
      - .offset:         24
        .size:           4
        .value_kind:     by_value
      - .offset:         28
        .size:           4
        .value_kind:     by_value
      - .offset:         32
        .size:           4
        .value_kind:     hidden_block_count_x
      - .offset:         36
        .size:           4
        .value_kind:     hidden_block_count_y
      - .offset:         40
        .size:           4
        .value_kind:     hidden_block_count_z
      - .offset:         44
        .size:           2
        .value_kind:     hidden_group_size_x
      - .offset:         46
        .size:           2
        .value_kind:     hidden_group_size_y
      - .offset:         48
        .size:           2
        .value_kind:     hidden_group_size_z
      - .offset:         50
        .size:           2
        .value_kind:     hidden_remainder_x
      - .offset:         52
        .size:           2
        .value_kind:     hidden_remainder_y
      - .offset:         54
        .size:           2
        .value_kind:     hidden_remainder_z
      - .offset:         72
        .size:           8
        .value_kind:     hidden_global_offset_x
      - .offset:         80
        .size:           8
        .value_kind:     hidden_global_offset_y
      - .offset:         88
        .size:           8
        .value_kind:     hidden_global_offset_z
      - .offset:         96
        .size:           2
        .value_kind:     hidden_grid_dims
    .gfx1250_revision: B0
    .group_segment_fixed_size: 32768
    .kernarg_segment_align: 8
    .kernarg_segment_size: 288
    .language:       OpenCL C
    .language_version:
      - 2
      - 0
    .max_flat_workgroup_size: 256
    .name:           _Z5benchILi5ELi16ELi1ELi0ELi0EEvPKiS1_Piii
    .private_segment_fixed_size: 0
    .sgpr_count:     16
    .sgpr_spill_count: 0
    .symbol:         _Z5benchILi5ELi16ELi1ELi0ELi0EEvPKiS1_Piii.kd
    .uniform_work_group_size: 1
    .uses_dynamic_stack: false
    .vgpr_count:     9
    .vgpr_spill_count: 0
    .wavefront_size: 64
  - .agpr_count:     0
    .args:
      - .address_space:  global
        .offset:         0
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         8
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         16
        .size:           8
        .value_kind:     global_buffer
      - .offset:         24
        .size:           4
        .value_kind:     by_value
      - .offset:         28
        .size:           4
        .value_kind:     by_value
      - .offset:         32
        .size:           4
        .value_kind:     hidden_block_count_x
      - .offset:         36
        .size:           4
        .value_kind:     hidden_block_count_y
      - .offset:         40
        .size:           4
        .value_kind:     hidden_block_count_z
      - .offset:         44
        .size:           2
        .value_kind:     hidden_group_size_x
      - .offset:         46
        .size:           2
        .value_kind:     hidden_group_size_y
      - .offset:         48
        .size:           2
        .value_kind:     hidden_group_size_z
      - .offset:         50
        .size:           2
        .value_kind:     hidden_remainder_x
      - .offset:         52
        .size:           2
        .value_kind:     hidden_remainder_y
      - .offset:         54
        .size:           2
        .value_kind:     hidden_remainder_z
      - .offset:         72
        .size:           8
        .value_kind:     hidden_global_offset_x
      - .offset:         80
        .size:           8
        .value_kind:     hidden_global_offset_y
      - .offset:         88
        .size:           8
        .value_kind:     hidden_global_offset_z
      - .offset:         96
        .size:           2
        .value_kind:     hidden_grid_dims
    .gfx1250_revision: B0
    .group_segment_fixed_size: 32768
    .kernarg_segment_align: 8
    .kernarg_segment_size: 288
    .language:       OpenCL C
    .language_version:
      - 2
      - 0
    .max_flat_workgroup_size: 256
    .name:           _Z5benchILi5ELi16ELi8ELi0ELi0EEvPKiS1_Piii
    .private_segment_fixed_size: 0
    .sgpr_count:     16
    .sgpr_spill_count: 0
    .symbol:         _Z5benchILi5ELi16ELi8ELi0ELi0EEvPKiS1_Piii.kd
    .uniform_work_group_size: 1
    .uses_dynamic_stack: false
    .vgpr_count:     36
    .vgpr_spill_count: 0
    .wavefront_size: 64
  - .agpr_count:     0
    .args:
      - .address_space:  global
        .offset:         0
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         8
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         16
        .size:           8
        .value_kind:     global_buffer
      - .offset:         24
        .size:           4
        .value_kind:     by_value
      - .offset:         28
        .size:           4
        .value_kind:     by_value
      - .offset:         32
        .size:           4
        .value_kind:     hidden_block_count_x
      - .offset:         36
        .size:           4
        .value_kind:     hidden_block_count_y
      - .offset:         40
        .size:           4
        .value_kind:     hidden_block_count_z
      - .offset:         44
        .size:           2
        .value_kind:     hidden_group_size_x
      - .offset:         46
        .size:           2
        .value_kind:     hidden_group_size_y
      - .offset:         48
        .size:           2
        .value_kind:     hidden_group_size_z
      - .offset:         50
        .size:           2
        .value_kind:     hidden_remainder_x
      - .offset:         52
        .size:           2
        .value_kind:     hidden_remainder_y
      - .offset:         54
        .size:           2
        .value_kind:     hidden_remainder_z
      - .offset:         72
        .size:           8
        .value_kind:     hidden_global_offset_x
      - .offset:         80
        .size:           8
        .value_kind:     hidden_global_offset_y
      - .offset:         88
        .size:           8
        .value_kind:     hidden_global_offset_z
      - .offset:         96
        .size:           2
        .value_kind:     hidden_grid_dims
    .gfx1250_revision: B0
    .group_segment_fixed_size: 32768
    .kernarg_segment_align: 8
    .kernarg_segment_size: 288
    .language:       OpenCL C
    .language_version:
      - 2
      - 0
    .max_flat_workgroup_size: 256
    .name:           _Z5benchILi5ELi32ELi1ELi0ELi0EEvPKiS1_Piii
    .private_segment_fixed_size: 0
    .sgpr_count:     16
    .sgpr_spill_count: 0
    .symbol:         _Z5benchILi5ELi32ELi1ELi0ELi0EEvPKiS1_Piii.kd
    .uniform_work_group_size: 1
    .uses_dynamic_stack: false
    .vgpr_count:     9
    .vgpr_spill_count: 0
    .wavefront_size: 64
  - .agpr_count:     0
    .args:
      - .address_space:  global
        .offset:         0
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         8
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         16
        .size:           8
        .value_kind:     global_buffer
      - .offset:         24
        .size:           4
        .value_kind:     by_value
      - .offset:         28
        .size:           4
        .value_kind:     by_value
      - .offset:         32
        .size:           4
        .value_kind:     hidden_block_count_x
      - .offset:         36
        .size:           4
        .value_kind:     hidden_block_count_y
      - .offset:         40
        .size:           4
        .value_kind:     hidden_block_count_z
      - .offset:         44
        .size:           2
        .value_kind:     hidden_group_size_x
      - .offset:         46
        .size:           2
        .value_kind:     hidden_group_size_y
      - .offset:         48
        .size:           2
        .value_kind:     hidden_group_size_z
      - .offset:         50
        .size:           2
        .value_kind:     hidden_remainder_x
      - .offset:         52
        .size:           2
        .value_kind:     hidden_remainder_y
      - .offset:         54
        .size:           2
        .value_kind:     hidden_remainder_z
      - .offset:         72
        .size:           8
        .value_kind:     hidden_global_offset_x
      - .offset:         80
        .size:           8
        .value_kind:     hidden_global_offset_y
      - .offset:         88
        .size:           8
        .value_kind:     hidden_global_offset_z
      - .offset:         96
        .size:           2
        .value_kind:     hidden_grid_dims
    .gfx1250_revision: B0
    .group_segment_fixed_size: 32768
    .kernarg_segment_align: 8
    .kernarg_segment_size: 288
    .language:       OpenCL C
    .language_version:
      - 2
      - 0
    .max_flat_workgroup_size: 256
    .name:           _Z5benchILi5ELi32ELi8ELi0ELi0EEvPKiS1_Piii
    .private_segment_fixed_size: 0
    .sgpr_count:     16
    .sgpr_spill_count: 0
    .symbol:         _Z5benchILi5ELi32ELi8ELi0ELi0EEvPKiS1_Piii.kd
    .uniform_work_group_size: 1
    .uses_dynamic_stack: false
    .vgpr_count:     36
    .vgpr_spill_count: 0
    .wavefront_size: 64
  - .agpr_count:     0
    .args:
      - .address_space:  global
        .offset:         0
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         8
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         16
        .size:           8
        .value_kind:     global_buffer
      - .offset:         24
        .size:           4
        .value_kind:     by_value
      - .offset:         28
        .size:           4
        .value_kind:     by_value
      - .offset:         32
        .size:           4
        .value_kind:     hidden_block_count_x
      - .offset:         36
        .size:           4
        .value_kind:     hidden_block_count_y
      - .offset:         40
        .size:           4
        .value_kind:     hidden_block_count_z
      - .offset:         44
        .size:           2
        .value_kind:     hidden_group_size_x
      - .offset:         46
        .size:           2
        .value_kind:     hidden_group_size_y
      - .offset:         48
        .size:           2
        .value_kind:     hidden_group_size_z
      - .offset:         50
        .size:           2
        .value_kind:     hidden_remainder_x
      - .offset:         52
        .size:           2
        .value_kind:     hidden_remainder_y
      - .offset:         54
        .size:           2
        .value_kind:     hidden_remainder_z
      - .offset:         72
        .size:           8
        .value_kind:     hidden_global_offset_x
      - .offset:         80
        .size:           8
        .value_kind:     hidden_global_offset_y
      - .offset:         88
        .size:           8
        .value_kind:     hidden_global_offset_z
      - .offset:         96
        .size:           2
        .value_kind:     hidden_grid_dims
    .gfx1250_revision: B0
    .group_segment_fixed_size: 32768
    .kernarg_segment_align: 8
    .kernarg_segment_size: 288
    .language:       OpenCL C
    .language_version:
      - 2
      - 0
    .max_flat_workgroup_size: 256
    .name:           _Z5benchILi5ELi64ELi1ELi0ELi0EEvPKiS1_Piii
    .private_segment_fixed_size: 0
    .sgpr_count:     16
    .sgpr_spill_count: 0
    .symbol:         _Z5benchILi5ELi64ELi1ELi0ELi0EEvPKiS1_Piii.kd
    .uniform_work_group_size: 1
    .uses_dynamic_stack: false
    .vgpr_count:     9
    .vgpr_spill_count: 0
    .wavefront_size: 64
  - .agpr_count:     0
    .args:
      - .address_space:  global
        .offset:         0
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         8
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         16
        .size:           8
        .value_kind:     global_buffer
      - .offset:         24
        .size:           4
        .value_kind:     by_value
      - .offset:         28
        .size:           4
        .value_kind:     by_value
      - .offset:         32
        .size:           4
        .value_kind:     hidden_block_count_x
      - .offset:         36
        .size:           4
        .value_kind:     hidden_block_count_y
      - .offset:         40
        .size:           4
        .value_kind:     hidden_block_count_z
      - .offset:         44
        .size:           2
        .value_kind:     hidden_group_size_x
      - .offset:         46
        .size:           2
        .value_kind:     hidden_group_size_y
      - .offset:         48
        .size:           2
        .value_kind:     hidden_group_size_z
      - .offset:         50
        .size:           2
        .value_kind:     hidden_remainder_x
      - .offset:         52
        .size:           2
        .value_kind:     hidden_remainder_y
      - .offset:         54
        .size:           2
        .value_kind:     hidden_remainder_z
      - .offset:         72
        .size:           8
        .value_kind:     hidden_global_offset_x
      - .offset:         80
        .size:           8
        .value_kind:     hidden_global_offset_y
      - .offset:         88
        .size:           8
        .value_kind:     hidden_global_offset_z
      - .offset:         96
        .size:           2
        .value_kind:     hidden_grid_dims
    .gfx1250_revision: B0
    .group_segment_fixed_size: 32768
    .kernarg_segment_align: 8
    .kernarg_segment_size: 288
    .language:       OpenCL C
    .language_version:
      - 2
      - 0
    .max_flat_workgroup_size: 256
    .name:           _Z5benchILi5ELi64ELi8ELi0ELi0EEvPKiS1_Piii
    .private_segment_fixed_size: 0
    .sgpr_count:     16
    .sgpr_spill_count: 0
    .symbol:         _Z5benchILi5ELi64ELi8ELi0ELi0EEvPKiS1_Piii.kd
    .uniform_work_group_size: 1
    .uses_dynamic_stack: false
    .vgpr_count:     36
    .vgpr_spill_count: 0
    .wavefront_size: 64
  - .agpr_count:     0
    .args:
      - .address_space:  global
        .offset:         0
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         8
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         16
        .size:           8
        .value_kind:     global_buffer
      - .offset:         24
        .size:           4
        .value_kind:     by_value
      - .offset:         28
        .size:           4
        .value_kind:     by_value
      - .offset:         32
        .size:           4
        .value_kind:     hidden_block_count_x
      - .offset:         36
        .size:           4
        .value_kind:     hidden_block_count_y
      - .offset:         40
        .size:           4
        .value_kind:     hidden_block_count_z
      - .offset:         44
        .size:           2
        .value_kind:     hidden_group_size_x
      - .offset:         46
        .size:           2
        .value_kind:     hidden_group_size_y
      - .offset:         48
        .size:           2
        .value_kind:     hidden_group_size_z
      - .offset:         50
        .size:           2
        .value_kind:     hidden_remainder_x
      - .offset:         52
        .size:           2
        .value_kind:     hidden_remainder_y
      - .offset:         54
        .size:           2
        .value_kind:     hidden_remainder_z
      - .offset:         72
        .size:           8
        .value_kind:     hidden_global_offset_x
      - .offset:         80
        .size:           8
        .value_kind:     hidden_global_offset_y
      - .offset:         88
        .size:           8
        .value_kind:     hidden_global_offset_z
      - .offset:         96
        .size:           2
        .value_kind:     hidden_grid_dims
    .gfx1250_revision: B0
    .group_segment_fixed_size: 32768
    .kernarg_segment_align: 8
    .kernarg_segment_size: 288
    .language:       OpenCL C
    .language_version:
      - 2
      - 0
    .max_flat_workgroup_size: 256
    .name:           _Z5benchILi5ELi128ELi1ELi0ELi0EEvPKiS1_Piii
    .private_segment_fixed_size: 0
    .sgpr_count:     16
    .sgpr_spill_count: 0
    .symbol:         _Z5benchILi5ELi128ELi1ELi0ELi0EEvPKiS1_Piii.kd
    .uniform_work_group_size: 1
    .uses_dynamic_stack: false
    .vgpr_count:     9
    .vgpr_spill_count: 0
    .wavefront_size: 64
  - .agpr_count:     0
    .args:
      - .address_space:  global
        .offset:         0
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         8
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         16
        .size:           8
        .value_kind:     global_buffer
      - .offset:         24
        .size:           4
        .value_kind:     by_value
      - .offset:         28
        .size:           4
        .value_kind:     by_value
      - .offset:         32
        .size:           4
        .value_kind:     hidden_block_count_x
      - .offset:         36
        .size:           4
        .value_kind:     hidden_block_count_y
      - .offset:         40
        .size:           4
        .value_kind:     hidden_block_count_z
      - .offset:         44
        .size:           2
        .value_kind:     hidden_group_size_x
      - .offset:         46
        .size:           2
        .value_kind:     hidden_group_size_y
      - .offset:         48
        .size:           2
        .value_kind:     hidden_group_size_z
      - .offset:         50
        .size:           2
        .value_kind:     hidden_remainder_x
      - .offset:         52
        .size:           2
        .value_kind:     hidden_remainder_y
      - .offset:         54
        .size:           2
        .value_kind:     hidden_remainder_z
      - .offset:         72
        .size:           8
        .value_kind:     hidden_global_offset_x
      - .offset:         80
        .size:           8
        .value_kind:     hidden_global_offset_y
      - .offset:         88
        .size:           8
        .value_kind:     hidden_global_offset_z
      - .offset:         96
        .size:           2
        .value_kind:     hidden_grid_dims
    .gfx1250_revision: B0
    .group_segment_fixed_size: 32768
    .kernarg_segment_align: 8
    .kernarg_segment_size: 288
    .language:       OpenCL C
    .language_version:
      - 2
      - 0
    .max_flat_workgroup_size: 256
    .name:           _Z5benchILi5ELi128ELi8ELi0ELi0EEvPKiS1_Piii
    .private_segment_fixed_size: 0
    .sgpr_count:     16
    .sgpr_spill_count: 0
    .symbol:         _Z5benchILi5ELi128ELi8ELi0ELi0EEvPKiS1_Piii.kd
    .uniform_work_group_size: 1
    .uses_dynamic_stack: false
    .vgpr_count:     36
    .vgpr_spill_count: 0
    .wavefront_size: 64
  - .agpr_count:     0
    .args:
      - .address_space:  global
        .offset:         0
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         8
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         16
        .size:           8
        .value_kind:     global_buffer
      - .offset:         24
        .size:           4
        .value_kind:     by_value
      - .offset:         28
        .size:           4
        .value_kind:     by_value
      - .offset:         32
        .size:           4
        .value_kind:     hidden_block_count_x
      - .offset:         36
        .size:           4
        .value_kind:     hidden_block_count_y
      - .offset:         40
        .size:           4
        .value_kind:     hidden_block_count_z
      - .offset:         44
        .size:           2
        .value_kind:     hidden_group_size_x
      - .offset:         46
        .size:           2
        .value_kind:     hidden_group_size_y
      - .offset:         48
        .size:           2
        .value_kind:     hidden_group_size_z
      - .offset:         50
        .size:           2
        .value_kind:     hidden_remainder_x
      - .offset:         52
        .size:           2
        .value_kind:     hidden_remainder_y
      - .offset:         54
        .size:           2
        .value_kind:     hidden_remainder_z
      - .offset:         72
        .size:           8
        .value_kind:     hidden_global_offset_x
      - .offset:         80
        .size:           8
        .value_kind:     hidden_global_offset_y
      - .offset:         88
        .size:           8
        .value_kind:     hidden_global_offset_z
      - .offset:         96
        .size:           2
        .value_kind:     hidden_grid_dims
    .gfx1250_revision: B0
    .group_segment_fixed_size: 32768
    .kernarg_segment_align: 8
    .kernarg_segment_size: 288
    .language:       OpenCL C
    .language_version:
      - 2
      - 0
    .max_flat_workgroup_size: 256
    .name:           _Z5benchILi3ELi0ELi1ELi1ELi0EEvPKiS1_Piii
    .private_segment_fixed_size: 0
    .sgpr_count:     16
    .sgpr_spill_count: 0
    .symbol:         _Z5benchILi3ELi0ELi1ELi1ELi0EEvPKiS1_Piii.kd
    .uniform_work_group_size: 1
    .uses_dynamic_stack: false
    .vgpr_count:     9
    .vgpr_spill_count: 0
    .wavefront_size: 64
  - .agpr_count:     0
    .args:
      - .address_space:  global
        .offset:         0
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         8
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         16
        .size:           8
        .value_kind:     global_buffer
      - .offset:         24
        .size:           4
        .value_kind:     by_value
      - .offset:         28
        .size:           4
        .value_kind:     by_value
      - .offset:         32
        .size:           4
        .value_kind:     hidden_block_count_x
      - .offset:         36
        .size:           4
        .value_kind:     hidden_block_count_y
      - .offset:         40
        .size:           4
        .value_kind:     hidden_block_count_z
      - .offset:         44
        .size:           2
        .value_kind:     hidden_group_size_x
      - .offset:         46
        .size:           2
        .value_kind:     hidden_group_size_y
      - .offset:         48
        .size:           2
        .value_kind:     hidden_group_size_z
      - .offset:         50
        .size:           2
        .value_kind:     hidden_remainder_x
      - .offset:         52
        .size:           2
        .value_kind:     hidden_remainder_y
      - .offset:         54
        .size:           2
        .value_kind:     hidden_remainder_z
      - .offset:         72
        .size:           8
        .value_kind:     hidden_global_offset_x
      - .offset:         80
        .size:           8
        .value_kind:     hidden_global_offset_y
      - .offset:         88
        .size:           8
        .value_kind:     hidden_global_offset_z
      - .offset:         96
        .size:           2
        .value_kind:     hidden_grid_dims
    .gfx1250_revision: B0
    .group_segment_fixed_size: 32768
    .kernarg_segment_align: 8
    .kernarg_segment_size: 288
    .language:       OpenCL C
    .language_version:
      - 2
      - 0
    .max_flat_workgroup_size: 256
    .name:           _Z5benchILi3ELi0ELi8ELi1ELi0EEvPKiS1_Piii
    .private_segment_fixed_size: 0
    .sgpr_count:     16
    .sgpr_spill_count: 0
    .symbol:         _Z5benchILi3ELi0ELi8ELi1ELi0EEvPKiS1_Piii.kd
    .uniform_work_group_size: 1
    .uses_dynamic_stack: false
    .vgpr_count:     36
    .vgpr_spill_count: 0
    .wavefront_size: 64
  - .agpr_count:     0
    .args:
      - .address_space:  global
        .offset:         0
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         8
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         16
        .size:           8
        .value_kind:     global_buffer
      - .offset:         24
        .size:           4
        .value_kind:     by_value
      - .offset:         28
        .size:           4
        .value_kind:     by_value
      - .offset:         32
        .size:           4
        .value_kind:     hidden_block_count_x
      - .offset:         36
        .size:           4
        .value_kind:     hidden_block_count_y
      - .offset:         40
        .size:           4
        .value_kind:     hidden_block_count_z
      - .offset:         44
        .size:           2
        .value_kind:     hidden_group_size_x
      - .offset:         46
        .size:           2
        .value_kind:     hidden_group_size_y
      - .offset:         48
        .size:           2
        .value_kind:     hidden_group_size_z
      - .offset:         50
        .size:           2
        .value_kind:     hidden_remainder_x
      - .offset:         52
        .size:           2
        .value_kind:     hidden_remainder_y
      - .offset:         54
        .size:           2
        .value_kind:     hidden_remainder_z
      - .offset:         72
        .size:           8
        .value_kind:     hidden_global_offset_x
      - .offset:         80
        .size:           8
        .value_kind:     hidden_global_offset_y
      - .offset:         88
        .size:           8
        .value_kind:     hidden_global_offset_z
      - .offset:         96
        .size:           2
        .value_kind:     hidden_grid_dims
    .gfx1250_revision: B0
    .group_segment_fixed_size: 32768
    .kernarg_segment_align: 8
    .kernarg_segment_size: 288
    .language:       OpenCL C
    .language_version:
      - 2
      - 0
    .max_flat_workgroup_size: 256
    .name:           _Z5benchILi3ELi0ELi1ELi1ELi1EEvPKiS1_Piii
    .private_segment_fixed_size: 0
    .sgpr_count:     18
    .sgpr_spill_count: 0
    .symbol:         _Z5benchILi3ELi0ELi1ELi1ELi1EEvPKiS1_Piii.kd
    .uniform_work_group_size: 1
    .uses_dynamic_stack: false
    .vgpr_count:     9
    .vgpr_spill_count: 0
    .wavefront_size: 64
  - .agpr_count:     0
    .args:
      - .address_space:  global
        .offset:         0
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         8
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         16
        .size:           8
        .value_kind:     global_buffer
      - .offset:         24
        .size:           4
        .value_kind:     by_value
      - .offset:         28
        .size:           4
        .value_kind:     by_value
      - .offset:         32
        .size:           4
        .value_kind:     hidden_block_count_x
      - .offset:         36
        .size:           4
        .value_kind:     hidden_block_count_y
      - .offset:         40
        .size:           4
        .value_kind:     hidden_block_count_z
      - .offset:         44
        .size:           2
        .value_kind:     hidden_group_size_x
      - .offset:         46
        .size:           2
        .value_kind:     hidden_group_size_y
      - .offset:         48
        .size:           2
        .value_kind:     hidden_group_size_z
      - .offset:         50
        .size:           2
        .value_kind:     hidden_remainder_x
      - .offset:         52
        .size:           2
        .value_kind:     hidden_remainder_y
      - .offset:         54
        .size:           2
        .value_kind:     hidden_remainder_z
      - .offset:         72
        .size:           8
        .value_kind:     hidden_global_offset_x
      - .offset:         80
        .size:           8
        .value_kind:     hidden_global_offset_y
      - .offset:         88
        .size:           8
        .value_kind:     hidden_global_offset_z
      - .offset:         96
        .size:           2
        .value_kind:     hidden_grid_dims
    .gfx1250_revision: B0
    .group_segment_fixed_size: 32768
    .kernarg_segment_align: 8
    .kernarg_segment_size: 288
    .language:       OpenCL C
    .language_version:
      - 2
      - 0
    .max_flat_workgroup_size: 256
    .name:           _Z5benchILi3ELi0ELi8ELi1ELi1EEvPKiS1_Piii
    .private_segment_fixed_size: 0
    .sgpr_count:     20
    .sgpr_spill_count: 0
    .symbol:         _Z5benchILi3ELi0ELi8ELi1ELi1EEvPKiS1_Piii.kd
    .uniform_work_group_size: 1
    .uses_dynamic_stack: false
    .vgpr_count:     37
    .vgpr_spill_count: 0
    .wavefront_size: 64
amdhsa.target:   amdgcn-amd-amdhsa--gfx950
amdhsa.version:
  - 1
  - 2
...

	.end_amdgpu_metadata
