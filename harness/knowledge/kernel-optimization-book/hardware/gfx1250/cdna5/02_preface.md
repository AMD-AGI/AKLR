<!-- page 10 -->

# Preface

## About This Document

This document describes the current environment, organization and program state of AMD "CDNA5" Generation devices. It details the instruction set and the microcode formats native to this family of processors that are accessible to programmers and compilers.

The document specifies the instructions (including the format of each type of instruction) and the relevant program state (including how the program state interacts with the instructions). Some instruction fields are mutually dependent; not all possible settings for all fields are legal. This document specifies the valid combinations.

The main purposes of this document are to:

1. Specify the language constructs and behavior, including the organization of each type of instruction in both text syntax and binary format

2. Provide a reference of instruction operation that compiler writers can use to maximize performance of the processor

## Audience

This document is intended for programmers writing application and system software, including operating systems, compilers, loaders, linkers, device drivers, and system utilities. It assumes that programmers are writing compute-intensive parallel applications and assumes an understanding of requisite programming practices.

## Organization

This document begins with an overview of the AMD CDNA5 processors' hardware and programming environment. Subsequent chapters cover:

1. Organization of CDNA5 programs

2. Program state that is maintained

3. Program flow

4. Scalar ALU operations

5. Vector ALU operations

6. Scalar memory operations

7. Vector memory operations

8. Flat memory instructions

9. Data share operations

10. Detailed specification of each microcode format

11. Instruction details, first by the microcode format to which they belong, then in alphabetic order

<!-- page 11 -->

## Related Documents

- AMD LLVM GPU documentation: https://llvm.org/docs/AMDGPUUsage.html

- ROCm on Radeon: https://rocm.docs.amd.com/projects/radeon/en/latest/index.html

- HIP Documentation: https://rocm.docs.amd.com/projects/HIP/en/latest/

- The OpenCL™ Specification: https://www.khronos.org/opencl/

Third party content may be licensed to you directly by the third party that owns the content and is not licensed to you by AMD. ALL LINKED THIRD PARTY CONTENT IS PROVIDED 'AS IS' WITHOUT A WARRANTY OF ANY KIND. USE OF SUCH THIRD PARTY CONTENT IS DONE AT YOUR SOLE DISCRETION AND UNDER NO CIRCUMSTANCES WILL AMD BE LIABLE TO YOU FOR ANY THIRD PARTY CONTENT. YOU ASSUME ALL RISK AND ARE SOLELY RESPONSIBILITY FOR ANY DAMAGES THAT MAY ARISE FROM YOUR USE OF THIRD PARTY CONTENT.

## Additional Information

For more information on AMD GPU architectures please visit https://gpuopen.com/amd-gpu-architecture-programming-documentation/

For information concerning AMD AI and HPC development, please see: http://developer.amd.com/
