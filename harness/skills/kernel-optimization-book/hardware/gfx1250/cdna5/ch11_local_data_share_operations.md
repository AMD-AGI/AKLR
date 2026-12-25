<!-- page 157 -->

# Chapter 11. Local Data Share Operations

Local data store (LDS) is a low-latency, RAM scratchpad for temporary data storage and for sharing data between threads within a work-group. Accessing data through LDS may be significantly lower latency and higher bandwidth than going through memory.

For compute workloads, it allows a simple method to pass data between threads in different waves within the same work-group.

The high bandwidth of the LDS memory is achieved not only through its proximity to the ALUs, but also through simultaneous access to its memory banks. Thus, it is possible to concurrently execute many store or load operations simultaneously. If, however, more than one access attempt is made to the same bank at the same time, a bank conflict occurs. In this case, for indexed and atomic operations, the hardware is designed to prevent the attempted concurrent accesses to the same bank by turning them into serial accesses. This can decrease the effective bandwidth of the LDS. For increased throughput (optimal efficiency), therefore, it is important to avoid bank conflicts. A knowledge of request scheduling and address mapping can be key to help achieving this.

Data can be loaded into LDS either by transferring it from VGPRs to LDS using "DS" instructions, or by loading in from memory. When loading from memory, the data may be loaded into VGPRs first or for some types of loads it may be loaded directly into LDS from memory. To store data from LDS to global memory, data can be read from LDS into VGPRs and then stored, or stored directly from LDS to memory using "ASYNC" stores. To make effective use of the LDS, a shader program must perform many operations on what is transferred between global memory and LDS.

LDS space is allocated per work-group or wave (when work-groups not used) and recorded in dedicated LDS-base/size (allocation) registers that are not writable by the shader. These restrict all LDS accesses to the space owned by the work-group or wave.

## 11.1. Overview

The LDS memories and Compute Unit Cache (WGP$) share the same physical memory space: 320KB of LDS and 64KB of WGP$. The LDS is split into 64 banks, each of which is 4-bytes wide.

### 11.1.1. LDS Access Methods

LDS may be accessed via:

**Indexed load/store and Atomic ops**

Load/store address comes from a VGPR and data to/from VGPR.

LDS-ops require up to 3 inputs: 2data+1addr and immediate return VGPR.

**TDM (Tensor Data Move)**

A dedicated DMA unit can move tensor data between global memory and LDS: Tensor Data Mover Instructions

**Async Global-LDS ops**

There is a set of asynchronous LDS-Memory loads and store instructions: Asynchronous Memory Load and

<!-- page 158 -->

## 11.2. Data Share Indexed and Atomic Access

The data-share can perform indexed and atomic data share operations.

Indexed and atomic operations supply a unique address per work-item from the VGPRs to the LDS, and supply or return unique data per work-item back to VGPRs. Due to the internal banked structure of LDS, operations can complete in as little as one cycle, or take many more, depending upon the number of bank conflicts (addresses that map to the same memory bank).

Indexed operations are simple LDS load and store operations that read data from, and return data to, VGPRs.

Atomic operations are arithmetic operations that combine data from VGPRs and data in LDS, and write the result back to LDS. Atomic operations have the option of returning the LDS "pre-op" value to VGPRs.

LDS Indexed and atomic instructions use DScnt to track when they have completed. DScnt is incremented as each instruction is issued, and decremented when they have completed execution. LDS instructions stay in order with other LDS instructions from the same wave.

The table below lists and briefly describes the LDS instruction fields.

![](images/x684.png)

_Table 68. VDS Instruction Fields_

|**Field**|**Size**|**Description**|
|---|---|---|
|OP|8|LDS opcode.|
|OFFSET0|8|Immediate address offset. Interpretation varies with opcode:<br>**Instructions with one address**: combine the offset fields into a 16-bit unsigned byte offset: {offset1,<br>offset0}.|
|OFFSET1|8|**Instructions that have 2 addresses**(e.g. {LOAD, STORE, XCHG}_2ADDR): use the offsets separately as 2 8-<br>bit unsigned offsets. Each offset is multiplied by 4 for 8, 16 and 32-bit data; multiplied by 8 for 64-bit data.|
|VDST|8|VGPR to which result is written: either from LDS-load or atomic return value.|
|ADDR|8|VGPR that supplies the byte address offset.|
|DATA0|8|VGPR that supplies first data source.|
|DATA1|8|VGPR that supplies second data source.|
|M0|16|Unsigned byte Offset[15:0] used for: ds_load_addtid_b32, ds_store_addtid_b32|

The M0 register is not used for most LDS-indexed operations: only the "ADDTID" instructions read M0 and for these it represents a byte address.

_Table 69. LDS Indexed Load/Store_

|**Load / Store**|**Description**|
|---|---|
|DS_LOAD_{B32,B64,B96,B128,U8,I8,U16,I16}|Load one value per thread into VGPRs; if signed, sign extend to<br>DWORD; zero extend if unsigned.|
|DS_LOAD_2ADDR_{B32,B64}|Load two values at unique addresses.|
|DS_LOAD_2ADDR_STRIDE64_{B32,B64}|Load 2 values at unique addresses; offset *= 64.|

|**Load / Store**|**Description**|
|---|---|
|DS_STORE_{B8,B16,B32,B64,B96,B128}|Store one value from VGPR to LDS.|
|DS_STORE_2ADDR_{B32,B64}|Store two values.|
|DS_STORE_2ADDR_STRIDE64_{B32,B64}|Store two values, offset *= 64.|
|DS_STOREXCHG_RTN_{B32,B64}|Exchange GPR with LDS-memory.|
|DS_STOREXCHG_2ADDR_RTN_{B32,B64}|Exchange two separate GPRs with LDS-memory.|
|DS_STOREXCHG_2ADDR_STRIDE64_RTN_{B32,B64}|Exchange GPR with LDS-memory; offset *= 64.|
|"D16 ops" - Load ops write only 16bits of VGPR, low or high; Store ops use 16bits of VGPR:||
|DS_STORE_{B8, B16}_D16_HI|Store 8 or 16 bits using high 16 bits of VGPR.|
|DS_LOAD_{U8, I8, U16}_D16|Load unsigned or signed 8 or 16 bits into low-half of VGPR|
|DS_LOAD_{U8, I8, U16}_D16_HI|Load unsigned or signed 8 or 16 bits into high-half of VGPR|
|DS_LOAD_ADDTID_B32<br>DS_STORE_ADDTID_B32|Load and store B32, using thread-ID as part of the address-offset.|
|**Other non-load/store ops not considered "atomic ops" because they do not read or write LDS**||
|DS_PERMUTE_B32<br>DS_BPERMUTE_B32<br>DS_BPERMUTE_FI_B32|Forward & Backward permute. Does not write any LDS memory. See<br>LDS Lane-permute Ops for details.|
|DS_SWIZZLE_B32|DWORD swizzle; no data is written to LDS memory.|

<!-- page 159 -->

**Single Address Instructions**

```
LDS_Addr = LDS_BASE + VGPR[ADDR] + {OFFSET1,OFFSET0}
```

**Double Address Instructions**

```
LDS_Addr0 = LDS_BASE + VGPR[ADDR] + OFFSET0*ADJ +
LDS_Addr1 = LDS_BASE + VGPR[ADDR] + OFFSET1*ADJ +
   Where ADJ = 4 for 8, 16 and 32-bit data types; and ADJ = 8 for 64-bit.
```

The double address instructions are: LOAD_2ADDR*, STORE_2ADDR*, and STOREXCHG_2ADDR_*. The address comes from VGPR, and both VGPR[ADDR] and OFFSET are byte addresses. At the time of wave creation, LDS_BASE is assigned to the physical LDS region owned by this wave or work-group.

**DS_{LOAD,STORE}_ADDTID Addressing**

```
LDS_Addr = LDS_BASE + {OFFSET1, OFFSET0} + TID(0..63)*4 + M0
  Note: no part of the address comes from a VGPR.  M0 must be DWORD-aligned.
```

The "ADDTID" (add thread-id) is a separate form where the base address for the instruction is common to all threads, but then each thread has a fixed offset added in based on its thread-ID within the wave. This allows a convenient way to quickly transfer data between VGPRs and LDS without having to use a VGPR to supply an address.

### 11.2.1. LDS Atomic Ops

Atomic ops combine data from a VGPR with data in LDS, write the result back to LDS memory and optionally return the "pre-op" value from LDS memory back to a VGPR. When multiple lanes in a wave access the same LDS location there it is not specified in which order the lanes perform their operations, only that each lane

<!-- page 160 -->

performs the complete read-modify-write operation before another lane operates on the data.

**LDS_Addr0 = LDS_BASE + VGPR[ADDR] + {OFFSET1,OFFSET0}**

VGPR[ADDR] is a byte address. VGPRs 0,1 and dst are double-GPRs for doubles data. VGPR data sources can only be VGPRs or constant values, not SGPRs. Floating point atomic ops use the MODE register to control denormal flushing behavior.

|**Atomic Opcodes**<br>**Instruction Fields**: op, offset0, offset1, vdst, addr, data0, data1||||
|---|---|---|---|
|**32-bit no return**|**32-bit with return**|**64-bit no return**|**64-bit with return**|
|ds_add_u32|ds_add_rtn_u32|ds_add_u64|ds_add_rtn_u64|
|ds_sub_u32|ds_sub_rtn_u32|ds_sub_u64|ds_sub_rtn_u64|
|ds_rsub_u32|ds_rsub_rtn_u32|ds_rsub_u64|ds_rsub_rtn_u64|
|ds_inc_u32|ds_inc_rtn_u32|ds_inc_u64|ds_inc_rtn_u64|
|ds_dec_u32|ds_dec_rtn_u32|ds_dec_u64|ds_dec_rtn_u64|
|ds_min_{u32,i32}|ds_min_rtn_{u32,i32}|ds_min_{u64,i64}|ds_min_rtn_{u64,i64}|
|ds_max_{u32,i32}|ds_max_rtn_{u32,i32}|ds_max_{u64,i64}|ds_max_rtn_{u64,i64}|
|ds_min_num_f32|ds_min_num_rtn_f32|ds_min_num_f64|ds_min_num_rtn_f64|
|ds_max_num_f32|ds_max_num_rtn_f32|ds_max_num_f64|ds_max_num_rtn_f64|
|ds_and_b32|ds_and_rtn_b32|ds_and_b64|ds_and_rtn_b64|
|ds_or_b32|ds_or_rtn_b32|ds_or_b64|ds_or_rtn_b64|
|ds_xor_b32|ds_xor_rtn_b32|ds_xor_b64|ds_xor_rtn_b64|
|ds_mskor_b32|ds_mskor_rtn_b32|ds_mskor_b64|ds_mskor_rtn_b64|
|ds_cmpstore_b32|ds_cmpstore_rtn_b32|ds_cmpstore_b64|ds_cmpstore_rtn_b64|
|ds_add_f32|ds_add_rtn_f32|||
|ds_pk_add_f16|ds_pk_add_rtn_f16|||
|ds_pk_add_bf16|ds_pk_add_rtn_bf16|||
|ds_add_f64|ds_add_rtn_f64|||
||ds_storexchg_rtn_b32||ds_storexchg_rtn_b64|
||ds_storexchg_2addr_rtn_b32||ds_storexchg_2addr_rtn_b64|
||ds_storexchg_2addr_stride64_rtn_b<br>32||ds_storexchg_2addr_stride64_rtn_b<br>64|
||ds_condxchg32_rtn_b64|||
|ds_clampsub_u32|ds_clampsub_rtn_u32|||
|ds_condsub_u32|ds_condsub_rtn_u32|||
|ds_consume|Subtract countBits(EXEC) from memory, return pre-op value.|||
|ds_append|Add countBits(EXEC) to memory, return pre-op value.|||
|64-bit no-return:|DS_ATOMIC_ASYNC_BARRIER_ARRIVE_B64|||
|64-bit with-return:|DS_ATOMIC_BARRIER_ARRIVE_RTN_B64|||

DS_APPEND and DS_CONSUME are unusual in that they modify only a single LDS location, not one per thread, and return that value to all lanes.

<!-- page 161 -->

### 11.2.2. LDS Barrier Atomic Instructions

This section describes a split work-group barrier that uses LDS memory for the barrier state, and instructions that manipulate the barrier. Split barriers allow data sharing across waves without blocking barriers.

Basic Barrier Primitives:

- bar.arrive(BarrierID)

- phase = bar.arrive(BarrierID)

- bar.wait(BarrierID, phase)

The barrier in LDS memory is a 64-bit structure with the following contents listed below. The "pending count" and "phase" fields have configurable width: 21, 28, 29, 31 or 32 bits. _When width==32 bits, there is no "phase"._

"Phase" changes each time the barrier is completed (all waves have arrived). Bar.wait(phase) waits until the local phase (wave’s phase) does not match the global (barrier’s) phase. While they are equal, the barrier is not yet met. Waves in a workgroup may be sleeping between polling the barrier state. When the phase changes, waves belonging to the same workgroup are awoken from S_SLEEP. _It is the shader program’s responsibility to prevent the phases from drifting more than "1" apart._

_Table 70. LDS Barrier Contents_

|**Data Bits**|**Meaning**|
|---|---|
|[ WIDTH-1 .. 0]|Pending Count|
|[ 31 .. WIDTH ]|Phase|
|[ 47 .. 32 ]|Init Count|
|[ 63 .. 48 ]|_zeros_|

![](images/x684.png)

|**Field**|**Size**|**Description**|
|---|---|---|
|OP|8|DS_ATOMIC_ASYNC_BARRIER_ARRIVE_B64 : barrier arrive that follows (and stays in order with)<br>other ASYNC ops. Uses ASYNCcnt.<br>DS_ATOMIC_BARRIER_ARRIVE_RTN_B64 : barrier arrive that follows other LDS ops and returns pre-<br>op barrier value. Uses DScnt.|
|OFFSET0|8|LDS address-offset LSBs|
|OFFSET1|8|LDS address-offset MSBs|
|VDST|8|VGPR-pair to return data to for DS_ATOMIC_BARRIER_ARRIVE_RTN_B64; unused for<br>DS_ATOMIC_ASYNC_BARRIER_ARRIVE_B64.|
|ADDR|8|VGPR that supplies LDS address.|
|DATA0|8|VGPR that supplies "update_value" for DS_ATOMIC_BARRIER_ARRIVE_RTN_B64; unused for<br>DS_ATOMIC_ASYNC_BARRIER_ARRIVE_B64 (value is 1).|
|DATA1|8|Unused - set to zero.|
|(M0)|16|Unused / ignored.|

"Arrive" instructions cause the barrier count to be decremented and if the result is negative, decrement the phase and reset the pending-count to the Init-Count.

**DS_ATOMIC_ASYNC_BARRIER_ARRIVE_B64 :**

Stays in order with ASYNC loads to LDS, and uses ASYNCcnt to track its completion. Indicates that barrier is advanced after all previous GLOBAL_ASYNC_LOAD ops have completed. (Instruction issues without waiting,

<!-- page 162 -->

but is blocked in LDS from executing until previous ops are done).

**DS_ATOMIC_BARRIER_ARRIVE_RTN_B64 :**

This is executed as an ordinary LDS operation — it is ordered with other LDS operations and its completion is tracked using DScnt.

```
The barrier structure is located in LDS memory at:
    LDS_ADDR = LDS_BASE + VGPR[ADDR] + {InstOffset1,InstOffset0}
```

The LDS barrier is typically initialized with the thread count: number of active threads in the work-group, and the phase to zero. _It may be useful in some cases to initialize the count to: number of threads minus one._ It may also be initialized with a transaction-count necessary to complete the barrier: decrement both on thread-arrival and transaction completion. DS_ATOMIC_ASYNC_BARRIER_ARRIVE_B64 can be used to signal "arrive" after a transaction completes - it follows previous async operations including TDM.

```
For DS_ATOMIC_ASYNC_BARRIER_ARRIVE_B64 only: Wait for all previous GLOBAL_ASYNC_LOADs
// Read Old Value
old_value = LDS[addr].B64
{old_value.zero, old_value.init_count} = LDS[addr+1].B32
old_value.bar_state = LDS[addr].B32
// Subtract update_val from barrier state:
// Update_Val = VGPR for DS_ATOMIC_BARRIER_ARRIVE_RTN_B64; "1" for DS_ATOMIC_ASYNC_BARRIER_ARRIVE_B64
new_value.bar_state = old_value.bar_state – update_val
{new_value.phase, new_value.pending_count} = new_value.bar_state
// Check for roll-under (the pending_count is initialized to COUNT-1)
if (WIDTH == 32 && new_value.pending_count[31] == 1) {
       // if barrier is met (send wake up signal, and re-initialize the pending count)
       send wake_up signal to waves in this workgroup (for sleeping waves on s_sleep)
       // Store to LDS (updated phase + re-initialize the pending count)
       LDS[addr].B32 = {new_value.phase, old_value.init_count}
} else {
       // Store to LDS (update the pending count)
       LDS[addr].B32 = new_value
}
If (op == DS_ATOMIC_BARRIER_ARRIVE_RTN) {
    return old_value;  // (64-bit)
}
```

#### 11.2.2.1. LDS Barriers with TDM

Tensor loads may indicate "arrive when complete". The arrive sequence is executed after the tensor completes moving data. This is specified in the TDM’s memory descriptor (D#).

<!-- page 163 -->

### 11.2.3. LDS Lane-permute Ops

DS_PERMUTE instructions allow data to be swizzled arbitrarily across 32 lanes for wave32, Two versions of the instruction are provided: forward (scatter) and backward (gather).

These instructions use the LDS hardware but do not use any memory storage, and may be used by waves that have not allocated any LDS space. The instructions supply a data value from VGPRs and an index value per lane.

- ds_permute_b32 : Dst[index[0..31]] = src[0..31] _Where [0..31] is the lane number_

- ds_bpermute_b32 : Dst[0..31] = src[index[0..31]]

The EXEC mask is honored for both reading the source and writing the destination, except for DS_BPERMUTE_FI_B32 which reads all lanes and EXEC applies only to which lanes to write. Index values out of range wrap around: for wave32, only index bits [6:2] are used, the other bits of the index are ignored. Reading from disabled lanes returns zero.

In the instruction word: VDST is the dest VGPR, ADDR is the index VGPR, and DATA0 is the source data VGPR. Note that index values are in bytes (so multiply by 4), and have the 'offset0' field added to them before use.

![](images/x702.png)

### 11.2.4. LDS to VGPR Matrix Load with Transpose

These instructions allow matrix data to be copied from LDS to VGPRs and transpose the data on the way. These are similar to the global transpose ops: WMMA Matrix Load Ops with Transpose. For these instruction, the EXEC mask is ignored and treated as if it were all ones.

**Note** these load-transpose instructions are wave32-only.

|**Instruction**|**Global Equivalent**|**Description**|
|---|---|---|
|DS_LOAD_TR16_B128|GLOBAL_LOAD_TR16_B128|Load A or B matrix with element-size of 16bits into VGPRs<br>from LDS and transpose.|
|DS_LOAD_TR8_B64|GLOBAL_LOAD_TR8_B64|Load A or B matrix with element-size of 8bits into VGPRs<br>from LDS and transpose.|

|**Instruction**|**Global Equivalent**|**Description**|
|---|---|---|
|DS_LOAD_TR6_B96|GLOBAL_LOAD_TR6_B96|Load A or B matrix with element-size of 6bits into VGPRs<br>from LDS and transpose.|
|DS_LOAD_TR4_B64|GLOBAL_LOAD_TR4_B64|Load A or B matrix with element-size of 4bits into VGPRs<br>from LDS and transpose.|

<!-- page 164 -->
