<!-- page 18 -->

# Chapter 2. Shader Concepts

CDNA5 shader programs (kernels) are programs executed by the shader processor. Conceptually, the shader program is executed independently on every work-item, but in reality the processor groups up to 32 work items into a wave, that executes the shader program on all 32 work-items in one pass ("wave32").

The CDNA5 processor consists primarily of:

- A scalar ALU, that operates on one value per wave (common to all work-items)

- A vector ALU, that operates on unique values per work-item

- Local data storage, that allows work-items within a work-group to communicate and share data

- Scalar memory, that can transfer data to SGPRs from memory through a cache

- Vector memory, that can transfer data between VGPRs and memory

Program control flow is handled using scalar ALU instructions. This includes if/else, branches and looping. Scalar ALU (SALU) and memory instructions work on an entire wave and operate on up to two SGPRs, as well as literal constants.

Vector memory and ALU instructions operate on all work-items in the wave at one time. In order to support branching and conditional execution, every wave has an EXECute mask that determines which work-items are active at that moment, and which are dormant. Active work-items execute the vector instruction, and dormant ones treat the instruction as a NOP. The EXEC mask can be written at any time by Scalar ALU instructions or vector ALU comparisons.

Vector ALU instructions can typically take up to three arguments, which can come from VGPRs, SGPRs, or literal constants that are part of the instruction stream. They operate on all work-items enabled by the EXEC mask. Vector compare and add-with-carry-out return a bit-per-work-item mask back to the SGPRs to indicate, per work-item, which had a "true" result from the compare or generated a carry-out.

Vector memory instructions transfer data between VGPRs and memory. Each work-item supplies its own memory address and supplies or receives unique data. These instructions are also subject to the EXEC mask.

## 2.1. Shader Types

### 2.1.1. Compute Shaders

Compute kernels (shaders) are generic programs that can run on the CDNA5 processor, taking data from memory, processing it, and writing results back to memory. Compute kernels are created by a dispatch, which causes the CDNA5 processors to run the kernel over all of the work-items in a 1D, 2D, or 3D grid of data. The CDNA5 processor walks through this grid and generates waves, which then run the compute kernel. Each work-item is initialized with its unique address (index) within the grid. Based on this index, the work-item computes the address of the data it is required to work on and what to do with the results.

## 2.2. Work-groups

A work-group is a collection of waves that can share data through LDS and can synchronize at a barrier. _A barrier is a synchronization primitive that makes each wave reach a given point in the shader before any wave proceeds._

<!-- page 19 -->

Waves in a work-group are all issued to the same WGP but can run on any of the 4 SIMD32s and can share data through LDS. The WGP supports up to 32 work-groups with a maximum of 1024 work-items per work-group.

Waves in a work-group may share an allocation of LDS space up to 320kB. Work-groups consisting of a single wave do not count against the limit of 32. _They do not allocate a barrier resource, and barrier ops are treated as S_NOP._

Waves in a workgroup are distributed across the 4 SIMDs within the WGP. They may share data through the WGP-cache or L0 memory cache and synchronize using barriers.

## 2.3. Workgroup Clusters

Workgroup clusters are collections of workgroups that are scheduled on the same shader engine in order to work cooperatively. These workgroups can synchronize through cluster-wide barriers and use multicast loads (see: Multicast Loads) to broadcast load data to multiple workgroups. Clusters may be 1D, 2D or 3D and have up to 16 workgroups in a cluster, but each workgroup in a cluster runs on a separate WGP. WGP’s may simultaneously host multiple workgroups - each from a different cluster. Each workgroup in a cluster is the same size, and each cluster in the dispatch is the same size.

The grid hierarchy with clusters is: Grid → Cluster → Workgroup → Wave → Work-item.

![](images/x108.png)

Waves in a cluster may synchronize through a single cluster-wide split-barrier (signal + arrive). _There is another shared cluster-wide barrier for trap synchronization._

Clusters of a single workgroup are not considered a cluster. Waves are identified as being part of a cluster based on ClusterID==0 (not in cluster) or >=1 (in cluster). When not in a cluster, cluster-barrier instructions (including the message) are disabled (become NOP).

<!-- page 20 -->

### 2.3.1. Cluster State

When waves are in a cluster, they gain additional state informing them of their position in the grid and logical identity within the cluster.

|**State**|**Location**|**Meaning**|
|---|---|---|
|WG_in_Cluster[3:0]|wave state<br>(IB_STS2)|Logical workgroup ID: 0..(number of workgroups in cluster minus 1)._Persists_<br>_across context-switch._|
|Cluster_ID[3:0]|wave state<br>(IB_STS2)|Physical cluster ID: 0 = not in cluster; 1-15 = clusterID 1-15 (not CWSR invariant)|
|Cluster ID Z[15:0]|TTMP7[31:16]|Cluster position within grid (Z dimension) in units of workgroup-size-Z.|
|Cluster ID Y[15:0]|TTMP7[15:0]|Cluster position within grid (Y dimension) in units of workgroup-size-Y.|
|Cluster ID X[31:0]|TTMP9[31:0]|Cluster position within grid (X dimension) in units of workgroup-size-X.|
|flat_NWG[3:0]|TTMP6[27:24]|flat number of workgroups in the cluster, minus 1|
|nwg_z[3:0]|TTMP6[23:20]|number of workgroups in the cluster in Z dimension, minus 1|
|nwg_y[3:0]|TTMP6[19:16]|number of workgroups in the cluster in Y dimension, minus 1|
|nwg_x[3:0]|TTMP6[15:12]|number of workgroups in the cluster in X dimension, minus 1|
|wg_z[3:0]|TTMP6[11:8]|workgroup in cluster ID Z (position in cluster), in units of workgroup-size-Z|
|wg_y[3:0]|TTMP6[7:4]|workgroup in cluster ID Y (position in cluster), in units of workgroup-size-y|
|wg_x[3:0]|TTMP6[3:0]|workgroup in cluster ID X (position in cluster), in units of workgroup-size-x|

State readable in IB_STS2: IB_STS2.clusterID, IB_STS2.wg_in_cluster.

Both are initialized to zero (non-cluster) or with cluster status when the wave starts.

## 2.4. Shader Padding Requirement

Due to aggressive instruction prefetching used in CDNA5 devices, the user must pad all shaders with 64 extra DWORDs (256 bytes) of data past the end of the shader. It is recommended to use the S_CODE_END instruction as padding to make it easier to identify the end of a shader when debugging. This ensures that if the instruction prefetch hardware goes beyond the end of the shader, it may not reach into uninitialized memory (or unmapped memory pages).

If the user has enabled additional "prefetch-at-wave-launch", then padding must be sufficient to cover that as well.
