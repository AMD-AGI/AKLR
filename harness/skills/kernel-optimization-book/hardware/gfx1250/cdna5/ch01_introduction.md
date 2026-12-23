<!-- page 12 -->

# Chapter 1. Introduction

This document describes the instruction set and shader program accessible state for CDNA5 devices.

The AMD CDNA5 processor implements a parallel micro-architecture that provides a platform for general-purpose data parallel applications.

**This document may make reference to "wave64" but this device supports only wave32.**

## 1.1. Terminology

The following terminology and conventions are used in this document:

_Table 1._ **Conventions**

|*|Any number of alphanumeric characters in the name of a code format, parameter, or instruction.|
|---|---|
|[1,2)|A range that includes the left-most value (in this case, 1), but excludes the right-most value (in this<br>case, 2).|
|[1,2]|A range that includes both the left-most and right-most values.|
|{x \| y} or {x, y}|One of the multiple options listed. In this case, X or Y. For example, S_AND_{B32, B64} defines<br>two legal instructions: S_AND_B32 and S_AND_B64.|
|0.0|A floating-point value.|
|1011b|A binary value, in this example a 4-bit value.|
|'b0010|A binary value of unspecified size.|
|32’b0010|A 32-bit binary value. Binary values may include underscores for readability and can be ignored<br>when parsing the value. If fewer than 32 bits are shown, the upper bits are assumed to be zero.|
|0x1A|A hexadecimal value.|
|'h123|A hexadecimal value.|
|24’h01A3B4|A 24-bit hexadecimal value.|
|7:4<br>[7:4]|A bit range, from bit 7 to bit 4, inclusive. The high-order bit is shown first. May be enclosed in<br>brackets.|
|_italicized word or phrase_|The first use of a term or concept basic to the understanding of GPU-based computing.|

_Table 2._ **Basic Terms**

|**Term**|**Description**|
|---|---|
|CDNA5 Processor|The CDNA5 shader processor is a scalar and vector ALU with memory access designed to run<br>complex programs on behalf of a wave.|
|Kernel|A program executed by the shader processor for each work-item submitted to it.|
|Shader Program|Same meaning as "Kernel": CS (Compute Shader).|
|Dispatch|A dispatch launches a 1D, 2D, or 3D grid of work to the CDNA5 processor array.|
|Work-group|A work-group is a collection of waves that have the ability to synchronize with each other with<br>barriers; they also can share data through the Local Data Share. Waves in a work-group all run on<br>the same WGP.|
|Work-group Cluster|A collection of workgroups running on the same shader engine that may synchronize and share<br>data loaded from memory.|
|Wave|A collection of 32 work-items that execute in parallel on a single CDNA5 processor.|
|Work-item|A single element of work: one element from the dispatch grid|
|Thread|A synonym for "work-item".|
|Lane|A synonym for "work-item" typically used only when describing VALU operations.|

|**Term**|**Description**|
|---|---|
|SA|Shader Array. A collection of workgroup processors|
|SE|Shader Engine. A collection of shader arrays.|
|SGPR|Scalar General Purpose Registers. 32-bit registers that are shared by work-items in each wave.|
|VGPR|Vector General Purpose Registers. 32-bit registers that are private to each work-item in a wave.|
|LDS|Local Data Share. A multi-bank scratch memory allocated to waves or work-groups|
|TDM|Tensor Data Mover - DMA transfers of matrix data.|
|VMEM|Vector Memory. Refers to LDS, Global, Flat and Scratch memory.|
|SIMD|Single Instruction Multiple Data. In this document a SIMD refers to the Vector ALU unit that<br>processes instructions for a single wave.|
|SIMD32|Single Instruction Multiple Data that operates on 32 work-items in parallel.|
|CWSR|Compute Wave Save-Restore (context switch)|
|VMID|Virtual Memory ID: a 4-bit identifier related to the process currently running|
|Literal Constant|A 32-bit or 64-bit integer or float constant that is placed in the instruction stream.|
|Scalar ALU (SALU)|The scalar ALU operates on one value per wave and manages all control flow.|
|Vector ALU (VALU)|The vector ALU maintains Vector GPRs that are unique for each work-item and execute arithmetic<br>operations uniquely on each work-item.|
|Work-group Processor<br>(WGP)|The basic unit of shader computation hardware, including scalar & vector ALU’s and memory, as<br>well as LDS and scalar caches._In some contexts this is also referred to as a "Double Compute Unit" or_<br>_"Compute Unit Pair"._|
|Compute Unit (CU)|One half of a WGP. Contains 2 SIMD32’s that share one path to memory.|
|Microcode format|The microcode format describes the bit patterns used to encode instructions. Each instruction is<br>32-bits or more, in units of 32-bits.|
|Instruction|An instruction is the basic unit of the kernel. Instructions include: vector ALU, scalar ALU,<br>memory transfer, and control flow operations.|
|Buffer Resource (V#)|A buffer resource descriptor describes a buffer in memory: address, data format, stride, etc.|
|DPP|Data Parallel Primitives: VALU instructions that can pass data between work-items|
|LSB|Least Significant Bit|
|MSB|Most Significant Bit|
|DWORD|32-bit data|
|SHORT|16-bit data|
|BYTE|8-bit data|
|$|Cache. Frequently used as a suffix abbreviation, as in "Inst$" to mean "Instruction Cache".|
|K|Constant. Occasionally used to refer to constants, constant-buffers or constant-cache ("K$")|

<!-- page 13 -->

_Table 3._ **Instruction suffixes have the following definitions:**

|**Format**|**Meaning**|
|---|---|
|B32|binary(untyped data) 32-bit|
|B64|binary(untyped data) 64-bit|
|F16|floating-point 16-bit (sign + exp5 + mant10)|
|F32|floating-point 32-bit (IEEE 754 single-precision float) (sign + exp8 + mant23)|
|F64|floating-point 64-bit (IEEE 754 double-precision float) (sign + exp11 + mant52)|
|BF16|floating-point 16-bit for machine learning ("bfloat16"). (sign + exp8 + mant7)|
|FP8|floating-point 8-bit (also called "F8"): (sign + exp4 + mant3)|
|BF8|floating-point 8-bit : (sign + exp5 + mant2)|
|FP6|floating-point 6-bit : (sign + exp2 + mant3)|
|BF6|floating-point 6-bit : (sign + exp3 + mant2)|
|FP4|floating-point 4-bit : (sign + exp2 + mant1)|
|I8|signed 8-bit integer|

|**Format**|**Meaning**|
|---|---|
|I16|signed 16-bit integer|
|I32|signed 32-bit integer|
|I64|signed 64-bit integer|
|U8|unsigned 8-bit integer|
|U16|unsigned 16-bit integer|
|U32|unsigned 32-bit integer|
|U64|unsigned 64-bit integer|
|D.i|Destination that is a signed integer|
|D.u|Destination that is an unsigned integer|
|D.f|Destination that is a float|
|S*.i|Source that is a signed integer._E.g. S2.i means "source 2 is a signed integer"_|
|S*.u|Source that is an unsigned integer|
|S*.f|Source that is a float|

<!-- page 14 -->

If an instruction has two suffixes (for example, _I32_F32), the first suffix indicates the destination type, the second the source type.

The following abbreviations are used in instruction definitions:

- D = destination

- U = unsigned integer

- S = source

- SCC = scalar condition code

- I = signed integer

- B = bitfield

Note: .u or .i specifies to interpret the argument as an unsigned or signed integer.

## 1.2. Hardware Overview

The figure below shows a block diagram of the AMD CDNA5 Generation series processors:

<!-- page 15 -->

![Figure 1. AMD CDNA5 Generation Series Block Diagram](images/x85.png)

_Figure 1. AMD CDNA5 Generation Series Block Diagram_

The CDNA5 device includes a data-parallel processor array, a command processor, a memory controller, and other logic (not shown). The command processor reads commands that the host has written to memory mapped registers in the system-memory address space. The command processor sends hardware-generated interrupts to the host when the command is completed. The memory controller has direct access to all device memory and the host-specified areas of system memory. To satisfy read and write requests, the memory controller performs the functions of a direct-memory access (DMA) controller, including computing memory address offsets based on the format of the requested data in memory.

In the CDNA5 environment, a complete application includes two parts:

- a program running on the host processor, and

- programs, called shader programs or kernels, running on the CDNA5 processor.

The CDNA5 programs are controlled by a driver running on the host that:

- Sets internal base-address and other configuration registers,

- Specifies the data domain on which the CDNA5 processor is to operate,

- Invalidates and flushes caches on the CDNA5 processor, and

- Causes the CDNA5 processor to begin execution of a program.

### 1.2.1. Work-Group Processor

The processor array is the heart of the CDNA5 processor. The array is organized as a set of **Work-Group Processor** (WGP) pipelines, each independent from the others, that operate in parallel on streams of floating-point or integer data.

The WGP processor pipelines can process data or, through the memory controller, transfer data to, or from, memory. Computation in a WGP processor pipeline can be made conditional. Outputs written to memory can also be made conditional.

<!-- page 16 -->

When it receives a request, the WGP processor pipeline loads instructions and data from memory, begins execution, and continues until the end of the kernel. As kernels are running, the processor array hardware automatically fetches instructions from memory into on-chip caches; software plays no role in this. Kernels can load data from off-chip memory into on-chip general-purpose registers (GPRs) and caches.

The CDNA5 devices can detect floating point exceptions in hardware and can generate interrupts to the host. These exceptions can be recorded for post-execution analysis.

The CDNA5 processor hides memory latency by keeping track of potentially hundreds of work-items in various stages of execution, and by overlapping compute operations with memory-access operations.

### 1.2.2. Cache System Hierarchy

The memory system is divided into a number of levels of hierarchy. The figure below shows the memory hierarchy that is available to each work-item. _The actual number of GPRs may differ from what is shown in the image below._

![Figure 2. Shared Memory Hierarchy](images/x92.png)

_Figure 2. Shared Memory Hierarchy_

"R/W" = read/write cache.

#### 1.2.2.1. Local Data Share (LDS)

Work-items within a work-group may share data with other work-items in the same work-group through the cache-memory system, or through the local shared memory (LDS).

Each workgroup processor (WGP) has a local memory unit that serves as both Local Data Share (LDS) and as the WGP-cache (WGP$). The unit may be configured to allocate space differently between LDS and WGP$. LDS is commonly used as a scratch-pad memory for passing data between work-items within a workgroup. The WGP$ handles all memory loads and stores and facilitates data reuse.

Each pair of SIMDs connects to the WGP$ and a Tensor Data Mover (TDM) that can move large blocks of structured data between external memory and LDS.

<!-- page 17 -->

The LDS/WGP$ memory is constructed as a set of 32-bit wide memories ("banks"), with subsequent addresses going to different banks. The LDS has atomic-math operations that can read-modify-write LDS data locations and optionally return the value before the operation occurred (the "pre-op" value).

### 1.2.3. Device Memory

The AMD CDNA5 devices offer several methods for access to off-chip memory from the shader processor within each WGP. On the primary read path, the device consists of multiple channels of L2 cache that provides data to read-only caches per WGP (the WGP$). The L2 cache is a read/write cache with atomic units that lets each shader processor complete unordered atomic accesses that return the initial value. Specific cache-less load instructions can force data to be retrieved from device memory during an execution of a load clause.

The instruction cache provides shader instructions to each SIMD, and the constant cache provides access to scalar constants. Both of these caches are read-only.

Each shader processor provides the destination address on which the atomic operation acts, the data to be used in the atomic operation, and a return address for the read/write atomic unit to store the pre-op value in memory.

Each store or atomic operation can receive an acknowledgment from the cache system to the requesting shader processor upon completing the write at the requested cache scope, or for atomics-with-return value, upon receiving the "pre-op" value from memory. This acknowledgment enables one shader processor to implement a fence to maintain serial consistency by ensuring all writes have been posted to memory prior to completing a subsequent write. In this manner, the system can maintain a relaxed consistency model between all parallel work-items operating on the system. Each scatter write from a given shader processor to a given memory channel maintains order.
