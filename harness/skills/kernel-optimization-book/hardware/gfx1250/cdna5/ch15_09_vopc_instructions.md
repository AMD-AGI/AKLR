<!-- page 377 -->

## 15.9. VOPC Instructions

The bitfield map for VOPC is:

![](images/x350.png)

```
    SRC0  = First operand for instruction.
    VSRC1 = Second operand for instruction.
    OP    = Instruction opcode.
    All VOPC instructions can alternatively be encoded in the VOP3 format.
```

Compare instructions perform the same compare operation on each lane (work-Item or thread) using that lane’s private data, and producing a 1 bit result per lane into VCC or EXEC.

Instructions in this format may use a 32-bit literal constant that occurs immediately after the instruction.

Most compare instructions fall into one of two categories:

- Ones that can use one of 16 compare operations (floating point types). "{COMPF}"

- Ones that can use one of 8 compare operations (integer types). "{COMPI}"

The opcode number is such that for these the opcode number can be calculated from a base opcode number for the data type, plus an offset for the specific compare operation.

_Table 118. Float Compare Operations_

|**Compare Operation**|**Opcode Offset**|**Description**|
|---|---|---|
|F|0|D.u = 0|
|LT|1|D.u = (S0 < S1)|
|EQ|2|D.u = (S0 == S1)|
|LE|3|D.u = (S0 <= S1)|
|GT|4|D.u = (S0 > S1)|
|LG|5|D.u = (S0 <> S1)|
|GE|6|D.u = (S0 >= S1)|
|O|7|D.u = (!isNaN(S0) && !isNaN(S1))|
|U|8|D.u = (isNaN(S0)\|\|isNaN(S1))|
|NGE|9|D.u = !(S0 >= S1)|
|NLG|10|D.u = !(S0 <> S1)|
|NGT|11|D.u = !(S0 > S1)|
|NLE|12|D.u = !(S0 <= S1)|
|NEQ|13|D.u = !(S0 == S1)|
|NLT|14|D.u = !(S0 < S1)|
|TRU|15|D.u = 1|

_Table 119. Instructions with Sixteen Compare Operations_

|**Instruction**|**Description**|**Hex Range**|
|---|---|---|
|V_CMP_{COMPF}_F16|16-bit float compare. Writes VCC/SGPR.|0x20 to 0x2F|
|V_CMPX_{COMPF}_F16|16-bit float compare. Writes EXEC.|0x30 to 0x3F|
|V_CMP_{COMPF}_F32|32-bit float compare. Writes VCC/SGPR.|0x40 to 0x4F|

|**Instruction**|**Description**|**Hex Range**|
|---|---|---|
|V_CMPX_{COMPF}_F32|32-bit float compare. Writes EXEC.|0x50 to 0x5F|
|V_CMP_{COMPF}_F64|64-bit float compare. Writes VCC/SGPR.|0x60 to 0x6F|
|V_CMPX_{COMPF}_F64|64-bit float compare. Writes EXEC.|0x70 to 0x7F|

<!-- page 378 -->

_Table 120. Integer Compare Operations_

|**Compare Operation**|**Opcode Offset**|**Description**|
|---|---|---|
|F|0|D.u = 0|
|LT|1|D.u = (S0 < S1)|
|EQ|2|D.u = (S0 == S1)|
|LE|3|D.u = (S0 <= S1)|
|GT|4|D.u = (S0 > S1)|
|NE|5|D.u = (S0 <> S1)|
|GE|6|D.u = (S0 >= S1)|
|TRU|7|D.u = 1|

_Table 121. Instructions with Eight Compare Operations_

|**Instruction**|**Description**|**Hex Range**|
|---|---|---|
|V_CMP_{COMPI}_I16|16-bit signed integer compare. Writes VCC/SGPR.|0xA0 - 0xA7|
|V_CMP_{COMPI}_U16|16-bit unsigned integer compare. Writes VCC/SGPR.|0xA8 - 0xAF|
|V_CMPX_{COMPI}_I16|16-bit signed integer compare. Writes EXEC.|0xB0 - 0xB7|
|V_CMPX_{COMPI}_U16|16-bit unsigned integer compare. Writes EXEC.|0xB8 - 0xBF|
|V_CMP_{COMPI}_I32|32-bit signed integer compare. Writes VCC/SGPR.|0xC0 - 0xC7|
|V_CMP_{COMPI}_U32|32-bit unsigned integer compare. Writes VCC/SGPR.|0xC8 - 0xCF|
|V_CMPX_{COMPI}_I32|32-bit signed integer compare. Writes EXEC.|0xD0 - 0xD7|
|V_CMPX_{COMPI}_U32|32-bit unsigned integer compare. Writes EXEC.|0xD8 - 0xDF|
|V_CMP_{COMPI}_I64|64-bit signed integer compare. Writes VCC/SGPR.|0xE0 - 0xE7|
|V_CMP_{COMPI}_U64|64-bit unsigned integer compare. Writes VCC/SGPR.|0xE8 - 0xEF|
|V_CMPX_{COMPI}_I64|64-bit signed integer compare. Writes EXEC.|0xF0 - 0xF7|
|V_CMPX_{COMPI}_U64|64-bit unsigned integer compare. Writes EXEC.|0xF8 - 0xFF|

#### V_CMP_LT_F16

Opcode: 1

Set the per-lane condition code to 1 iff the first input is less than the second input. Store the result into VCC or a scalar register.

**Expression**

```
D0.u64[laneId] = S0.f16 < S1.f16;
// D0 = VCC in VOPC encoding.
```

**Notes**

Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

<!-- page 379 -->

#### V_CMP_EQ_F16

Opcode: 2

Set the per-lane condition code to 1 iff the first input is equal to the second input. Store the result into VCC or a scalar register.

**Expression**

```
D0.u64[laneId] = S0.f16 == S1.f16;
// D0 = VCC in VOPC encoding.
```

**Notes**

Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMP_LE_F16

Opcode: 3

Set the per-lane condition code to 1 iff the first input is less than or equal to the second input. Store the result into VCC or a scalar register.

**Expression**

```
D0.u64[laneId] = S0.f16 <= S1.f16;
// D0 = VCC in VOPC encoding.
```

**Notes**

Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMP_GT_F16

Opcode: 4

Set the per-lane condition code to 1 iff the first input is greater than the second input. Store the result into VCC or a scalar register.

**Expression**

```
D0.u64[laneId] = S0.f16 > S1.f16;
// D0 = VCC in VOPC encoding.
```

**Notes**

Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMP_LG_F16

Opcode: 5

<!-- page 380 -->

Set the per-lane condition code to 1 iff the first input is less than or greater than the second input. Store the result into VCC or a scalar register.

**Expression**

```
D0.u64[laneId] = S0.f16 <> S1.f16;
// D0 = VCC in VOPC encoding.
```

**Notes**

Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMP_GE_F16

Opcode: 6

Set the per-lane condition code to 1 iff the first input is greater than or equal to the second input. Store the result into VCC or a scalar register.

**Expression**

```
D0.u64[laneId] = S0.f16 >= S1.f16;
// D0 = VCC in VOPC encoding.
```

**Notes**

Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMP_O_F16

Opcode: 7

Set the per-lane condition code to 1 iff the first input is orderable to the second input. Store the result into VCC or a scalar register.

**Expression**

```
D0.u64[laneId] = (!isNAN(64'F(S0.f16)) && !isNAN(64'F(S1.f16)));
// D0 = VCC in VOPC encoding.
```

**Notes**

Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMP_U_F16

Opcode: 8

Set the per-lane condition code to 1 iff the first input is not orderable to the second input. Store the result into

<!-- page 381 -->

VCC or a scalar register.

**Expression**

```
D0.u64[laneId] = (isNAN(64'F(S0.f16)) || isNAN(64'F(S1.f16)));
// D0 = VCC in VOPC encoding.
```

**Notes**

Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMP_NGE_F16

Opcode: 9

Set the per-lane condition code to 1 iff the first input is not greater than or equal to the second input. Store the result into VCC or a scalar register.

**Expression**

```
D0.u64[laneId] = !(S0.f16 >= S1.f16);
// With NAN inputs this is not the same operation as <
// D0 = VCC in VOPC encoding.
```

**Notes**

Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMP_NLG_F16

Opcode: 10

Set the per-lane condition code to 1 iff the first input is not less than or greater than the second input. Store the result into VCC or a scalar register.

**Expression**

```
D0.u64[laneId] = !(S0.f16 <> S1.f16);
// With NAN inputs this is not the same operation as ==
// D0 = VCC in VOPC encoding.
```

**Notes**

Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMP_NGT_F16

Opcode: 11

<!-- page 382 -->

Set the per-lane condition code to 1 iff the first input is not greater than the second input. Store the result into VCC or a scalar register.

**Expression**

```
D0.u64[laneId] = !(S0.f16 > S1.f16);
// With NAN inputs this is not the same operation as <=
// D0 = VCC in VOPC encoding.
```

**Notes**

Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMP_NLE_F16

Opcode: 12

Set the per-lane condition code to 1 iff the first input is not less than or equal to the second input. Store the result into VCC or a scalar register.

**Expression**

```
D0.u64[laneId] = !(S0.f16 <= S1.f16);
// With NAN inputs this is not the same operation as >
// D0 = VCC in VOPC encoding.
```

**Notes**

Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMP_NEQ_F16

Opcode: 13

Set the per-lane condition code to 1 iff the first input is not equal to the second input. Store the result into VCC or a scalar register.

**Expression**

```
D0.u64[laneId] = !(S0.f16 == S1.f16);
// With NAN inputs this is not the same operation as !=
// D0 = VCC in VOPC encoding.
```

**Notes**

Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

<!-- page 383 -->

#### V_CMP_NLT_F16

Opcode: 14

Set the per-lane condition code to 1 iff the first input is not less than the second input. Store the result into VCC or a scalar register.

**Expression**

```
D0.u64[laneId] = !(S0.f16 < S1.f16);
// With NAN inputs this is not the same operation as >=
// D0 = VCC in VOPC encoding.
```

**Notes**

Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMP_LT_F32

Opcode: 17

Set the per-lane condition code to 1 iff the first input is less than the second input. Store the result into VCC or a scalar register.

**Expression**

```
D0.u64[laneId] = S0.f32 < S1.f32;
// D0 = VCC in VOPC encoding.
```

**Notes**

Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMP_EQ_F32

Opcode: 18

Set the per-lane condition code to 1 iff the first input is equal to the second input. Store the result into VCC or a scalar register.

**Expression**

```
D0.u64[laneId] = S0.f32 == S1.f32;
// D0 = VCC in VOPC encoding.
```

**Notes**

Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

<!-- page 384 -->

#### V_CMP_LE_F32

Opcode: 19

Set the per-lane condition code to 1 iff the first input is less than or equal to the second input. Store the result into VCC or a scalar register.

**Expression**

```
D0.u64[laneId] = S0.f32 <= S1.f32;
// D0 = VCC in VOPC encoding.
```

**Notes**

Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMP_GT_F32

Opcode: 20

Set the per-lane condition code to 1 iff the first input is greater than the second input. Store the result into VCC or a scalar register.

**Expression**

```
D0.u64[laneId] = S0.f32 > S1.f32;
// D0 = VCC in VOPC encoding.
```

**Notes**

Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMP_LG_F32

Opcode: 21

Set the per-lane condition code to 1 iff the first input is less than or greater than the second input. Store the result into VCC or a scalar register.

**Expression**

```
D0.u64[laneId] = S0.f32 <> S1.f32;
// D0 = VCC in VOPC encoding.
```

**Notes**

Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMP_GE_F32

Opcode: 22

<!-- page 385 -->

Set the per-lane condition code to 1 iff the first input is greater than or equal to the second input. Store the result into VCC or a scalar register.

**Expression**

```
D0.u64[laneId] = S0.f32 >= S1.f32;
// D0 = VCC in VOPC encoding.
```

**Notes**

Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMP_O_F32

Opcode: 23

Set the per-lane condition code to 1 iff the first input is orderable to the second input. Store the result into VCC or a scalar register.

**Expression**

```
D0.u64[laneId] = (!isNAN(64'F(S0.f32)) && !isNAN(64'F(S1.f32)));
// D0 = VCC in VOPC encoding.
```

**Notes**

Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMP_U_F32

Opcode: 24

Set the per-lane condition code to 1 iff the first input is not orderable to the second input. Store the result into VCC or a scalar register.

**Expression**

```
D0.u64[laneId] = (isNAN(64'F(S0.f32)) || isNAN(64'F(S1.f32)));
// D0 = VCC in VOPC encoding.
```

**Notes**

Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMP_NGE_F32

Opcode: 25

Set the per-lane condition code to 1 iff the first input is not greater than or equal to the second input. Store the

<!-- page 386 -->

result into VCC or a scalar register.

**Expression**

```
D0.u64[laneId] = !(S0.f32 >= S1.f32);
// With NAN inputs this is not the same operation as <
// D0 = VCC in VOPC encoding.
```

**Notes**

Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMP_NLG_F32

Opcode: 26

Set the per-lane condition code to 1 iff the first input is not less than or greater than the second input. Store the result into VCC or a scalar register.

**Expression**

```
D0.u64[laneId] = !(S0.f32 <> S1.f32);
// With NAN inputs this is not the same operation as ==
// D0 = VCC in VOPC encoding.
```

**Notes**

Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMP_NGT_F32

Opcode: 27

Set the per-lane condition code to 1 iff the first input is not greater than the second input. Store the result into VCC or a scalar register.

**Expression**

```
D0.u64[laneId] = !(S0.f32 > S1.f32);
// With NAN inputs this is not the same operation as <=
// D0 = VCC in VOPC encoding.
```

**Notes**

Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMP_NLE_F32

Opcode: 28

<!-- page 387 -->

Set the per-lane condition code to 1 iff the first input is not less than or equal to the second input. Store the result into VCC or a scalar register.

**Expression**

```
D0.u64[laneId] = !(S0.f32 <= S1.f32);
// With NAN inputs this is not the same operation as >
// D0 = VCC in VOPC encoding.
```

**Notes**

Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMP_NEQ_F32

Opcode: 29

Set the per-lane condition code to 1 iff the first input is not equal to the second input. Store the result into VCC or a scalar register.

**Expression**

```
D0.u64[laneId] = !(S0.f32 == S1.f32);
// With NAN inputs this is not the same operation as !=
// D0 = VCC in VOPC encoding.
```

**Notes**

Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMP_NLT_F32

Opcode: 30

Set the per-lane condition code to 1 iff the first input is not less than the second input. Store the result into VCC or a scalar register.

**Expression**

```
D0.u64[laneId] = !(S0.f32 < S1.f32);
// With NAN inputs this is not the same operation as >=
// D0 = VCC in VOPC encoding.
```

**Notes**

Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

<!-- page 388 -->

#### V_CMP_LT_F64

Opcode: 33

Set the per-lane condition code to 1 iff the first input is less than the second input. Store the result into VCC or a scalar register.

**Expression**

```
D0.u64[laneId] = S0.f64 < S1.f64;
// D0 = VCC in VOPC encoding.
```

**Notes**

Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMP_EQ_F64

Opcode: 34

Set the per-lane condition code to 1 iff the first input is equal to the second input. Store the result into VCC or a scalar register.

**Expression**

```
D0.u64[laneId] = S0.f64 == S1.f64;
// D0 = VCC in VOPC encoding.
```

**Notes**

Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMP_LE_F64

Opcode: 35

Set the per-lane condition code to 1 iff the first input is less than or equal to the second input. Store the result into VCC or a scalar register.

**Expression**

```
D0.u64[laneId] = S0.f64 <= S1.f64;
// D0 = VCC in VOPC encoding.
```

**Notes**

Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMP_GT_F64

Opcode: 36

<!-- page 389 -->

Set the per-lane condition code to 1 iff the first input is greater than the second input. Store the result into VCC or a scalar register.

**Expression**

```
D0.u64[laneId] = S0.f64 > S1.f64;
// D0 = VCC in VOPC encoding.
```

**Notes**

Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMP_LG_F64

Opcode: 37

Set the per-lane condition code to 1 iff the first input is less than or greater than the second input. Store the result into VCC or a scalar register.

**Expression**

```
D0.u64[laneId] = S0.f64 <> S1.f64;
// D0 = VCC in VOPC encoding.
```

**Notes**

Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMP_GE_F64

Opcode: 38

Set the per-lane condition code to 1 iff the first input is greater than or equal to the second input. Store the result into VCC or a scalar register.

**Expression**

```
D0.u64[laneId] = S0.f64 >= S1.f64;
// D0 = VCC in VOPC encoding.
```

**Notes**

Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMP_O_F64

Opcode: 39

Set the per-lane condition code to 1 iff the first input is orderable to the second input. Store the result into VCC

<!-- page 390 -->

or a scalar register.

**Expression**

```
D0.u64[laneId] = (!isNAN(S0.f64) && !isNAN(S1.f64));
// D0 = VCC in VOPC encoding.
```

**Notes**

Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMP_U_F64

Opcode: 40

Set the per-lane condition code to 1 iff the first input is not orderable to the second input. Store the result into VCC or a scalar register.

**Expression**

```
D0.u64[laneId] = (isNAN(S0.f64) || isNAN(S1.f64));
// D0 = VCC in VOPC encoding.
```

**Notes**

Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMP_NGE_F64

Opcode: 41

Set the per-lane condition code to 1 iff the first input is not greater than or equal to the second input. Store the result into VCC or a scalar register.

**Expression**

```
D0.u64[laneId] = !(S0.f64 >= S1.f64);
// With NAN inputs this is not the same operation as <
// D0 = VCC in VOPC encoding.
```

**Notes**

Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMP_NLG_F64

Opcode: 42

Set the per-lane condition code to 1 iff the first input is not less than or greater than the second input. Store the

<!-- page 391 -->

result into VCC or a scalar register.

**Expression**

```
D0.u64[laneId] = !(S0.f64 <> S1.f64);
// With NAN inputs this is not the same operation as ==
// D0 = VCC in VOPC encoding.
```

**Notes**

Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMP_NGT_F64

Opcode: 43

Set the per-lane condition code to 1 iff the first input is not greater than the second input. Store the result into VCC or a scalar register.

**Expression**

```
D0.u64[laneId] = !(S0.f64 > S1.f64);
// With NAN inputs this is not the same operation as <=
// D0 = VCC in VOPC encoding.
```

**Notes**

Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMP_NLE_F64

Opcode: 44

Set the per-lane condition code to 1 iff the first input is not less than or equal to the second input. Store the result into VCC or a scalar register.

**Expression**

```
D0.u64[laneId] = !(S0.f64 <= S1.f64);
// With NAN inputs this is not the same operation as >
// D0 = VCC in VOPC encoding.
```

**Notes**

Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMP_NEQ_F64

Opcode: 45

<!-- page 392 -->

Set the per-lane condition code to 1 iff the first input is not equal to the second input. Store the result into VCC or a scalar register.

**Expression**

```
D0.u64[laneId] = !(S0.f64 == S1.f64);
// With NAN inputs this is not the same operation as !=
// D0 = VCC in VOPC encoding.
```

**Notes**

Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMP_NLT_F64

Opcode: 46

Set the per-lane condition code to 1 iff the first input is not less than the second input. Store the result into VCC or a scalar register.

**Expression**

```
D0.u64[laneId] = !(S0.f64 < S1.f64);
// With NAN inputs this is not the same operation as >=
// D0 = VCC in VOPC encoding.
```

**Notes**

Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMP_LT_I16

Opcode: 49

Set the per-lane condition code to 1 iff the first input is less than the second input. Store the result into VCC or a scalar register.

**Expression**

```
D0.u64[laneId] = S0.i16 < S1.i16;
// D0 = VCC in VOPC encoding.
```

**Notes**

Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMP_EQ_I16

Opcode: 50

<!-- page 393 -->

Set the per-lane condition code to 1 iff the first input is equal to the second input. Store the result into VCC or a scalar register.

**Expression**

```
D0.u64[laneId] = S0.i16 == S1.i16;
// D0 = VCC in VOPC encoding.
```

**Notes**

Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMP_LE_I16

Opcode: 51

Set the per-lane condition code to 1 iff the first input is less than or equal to the second input. Store the result into VCC or a scalar register.

**Expression**

```
D0.u64[laneId] = S0.i16 <= S1.i16;
// D0 = VCC in VOPC encoding.
```

**Notes**

Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMP_GT_I16

Opcode: 52

Set the per-lane condition code to 1 iff the first input is greater than the second input. Store the result into VCC or a scalar register.

**Expression**

```
D0.u64[laneId] = S0.i16 > S1.i16;
// D0 = VCC in VOPC encoding.
```

**Notes**

Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMP_NE_I16

Opcode: 53

Set the per-lane condition code to 1 iff the first input is not equal to the second input. Store the result into VCC

<!-- page 394 -->

or a scalar register.

**Expression**

```
D0.u64[laneId] = S0.i16 <> S1.i16;
// D0 = VCC in VOPC encoding.
```

**Notes**

Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMP_GE_I16

Opcode: 54

Set the per-lane condition code to 1 iff the first input is greater than or equal to the second input. Store the result into VCC or a scalar register.

**Expression**

```
D0.u64[laneId] = S0.i16 >= S1.i16;
// D0 = VCC in VOPC encoding.
```

**Notes**

Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMP_LT_U16

Opcode: 57

Set the per-lane condition code to 1 iff the first input is less than the second input. Store the result into VCC or a scalar register.

**Expression**

```
D0.u64[laneId] = S0.u16 < S1.u16;
// D0 = VCC in VOPC encoding.
```

**Notes**

Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMP_EQ_U16

Opcode: 58

Set the per-lane condition code to 1 iff the first input is equal to the second input. Store the result into VCC or a scalar register.

<!-- page 395 -->

**Expression**

```
D0.u64[laneId] = S0.u16 == S1.u16;
// D0 = VCC in VOPC encoding.
```

**Notes**

Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMP_LE_U16

Opcode: 59

Set the per-lane condition code to 1 iff the first input is less than or equal to the second input. Store the result into VCC or a scalar register.

**Expression**

```
D0.u64[laneId] = S0.u16 <= S1.u16;
// D0 = VCC in VOPC encoding.
```

**Notes**

Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMP_GT_U16

Opcode: 60

Set the per-lane condition code to 1 iff the first input is greater than the second input. Store the result into VCC or a scalar register.

**Expression**

```
D0.u64[laneId] = S0.u16 > S1.u16;
// D0 = VCC in VOPC encoding.
```

**Notes**

Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMP_NE_U16

Opcode: 61

Set the per-lane condition code to 1 iff the first input is not equal to the second input. Store the result into VCC or a scalar register.

**Expression**

<!-- page 396 -->

```
D0.u64[laneId] = S0.u16 <> S1.u16;
// D0 = VCC in VOPC encoding.
```

**Notes**

Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMP_GE_U16

Opcode: 62

Set the per-lane condition code to 1 iff the first input is greater than or equal to the second input. Store the result into VCC or a scalar register.

**Expression**

```
D0.u64[laneId] = S0.u16 >= S1.u16;
// D0 = VCC in VOPC encoding.
```

**Notes**

Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMP_LT_I32

Opcode: 65

Set the per-lane condition code to 1 iff the first input is less than the second input. Store the result into VCC or a scalar register.

**Expression**

```
D0.u64[laneId] = S0.i32 < S1.i32;
// D0 = VCC in VOPC encoding.
```

**Notes**

Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMP_EQ_I32

Opcode: 66

Set the per-lane condition code to 1 iff the first input is equal to the second input. Store the result into VCC or a scalar register.

**Expression**

<!-- page 397 -->

```
D0.u64[laneId] = S0.i32 == S1.i32;
// D0 = VCC in VOPC encoding.
```

**Notes**

Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMP_LE_I32

Opcode: 67

Set the per-lane condition code to 1 iff the first input is less than or equal to the second input. Store the result into VCC or a scalar register.

**Expression**

```
D0.u64[laneId] = S0.i32 <= S1.i32;
// D0 = VCC in VOPC encoding.
```

**Notes**

Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMP_GT_I32

Opcode: 68

Set the per-lane condition code to 1 iff the first input is greater than the second input. Store the result into VCC or a scalar register.

**Expression**

```
D0.u64[laneId] = S0.i32 > S1.i32;
// D0 = VCC in VOPC encoding.
```

**Notes**

Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMP_NE_I32

Opcode: 69

Set the per-lane condition code to 1 iff the first input is not equal to the second input. Store the result into VCC or a scalar register.

**Expression**

<!-- page 398 -->

```
D0.u64[laneId] = S0.i32 <> S1.i32;
// D0 = VCC in VOPC encoding.
```

**Notes**

Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMP_GE_I32

Opcode: 70

Set the per-lane condition code to 1 iff the first input is greater than or equal to the second input. Store the result into VCC or a scalar register.

**Expression**

```
D0.u64[laneId] = S0.i32 >= S1.i32;
// D0 = VCC in VOPC encoding.
```

**Notes**

Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMP_LT_U32

Opcode: 73

Set the per-lane condition code to 1 iff the first input is less than the second input. Store the result into VCC or a scalar register.

**Expression**

```
D0.u64[laneId] = S0.u32 < S1.u32;
// D0 = VCC in VOPC encoding.
```

**Notes**

Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMP_EQ_U32

Opcode: 74

Set the per-lane condition code to 1 iff the first input is equal to the second input. Store the result into VCC or a scalar register.

**Expression**

<!-- page 399 -->

```
D0.u64[laneId] = S0.u32 == S1.u32;
// D0 = VCC in VOPC encoding.
```

**Notes**

Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMP_LE_U32

Opcode: 75

Set the per-lane condition code to 1 iff the first input is less than or equal to the second input. Store the result into VCC or a scalar register.

**Expression**

```
D0.u64[laneId] = S0.u32 <= S1.u32;
// D0 = VCC in VOPC encoding.
```

**Notes**

Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMP_GT_U32

Opcode: 76

Set the per-lane condition code to 1 iff the first input is greater than the second input. Store the result into VCC or a scalar register.

**Expression**

```
D0.u64[laneId] = S0.u32 > S1.u32;
// D0 = VCC in VOPC encoding.
```

**Notes**

Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMP_NE_U32

Opcode: 77

Set the per-lane condition code to 1 iff the first input is not equal to the second input. Store the result into VCC or a scalar register.

**Expression**

<!-- page 400 -->

```
D0.u64[laneId] = S0.u32 <> S1.u32;
// D0 = VCC in VOPC encoding.
```

**Notes**

Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMP_GE_U32

Opcode: 78

Set the per-lane condition code to 1 iff the first input is greater than or equal to the second input. Store the result into VCC or a scalar register.

**Expression**

```
D0.u64[laneId] = S0.u32 >= S1.u32;
// D0 = VCC in VOPC encoding.
```

**Notes**

Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMP_LT_I64

Opcode: 81

Set the per-lane condition code to 1 iff the first input is less than the second input. Store the result into VCC or a scalar register.

**Expression**

```
D0.u64[laneId] = S0.i64 < S1.i64;
// D0 = VCC in VOPC encoding.
```

**Notes**

Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMP_EQ_I64

Opcode: 82

Set the per-lane condition code to 1 iff the first input is equal to the second input. Store the result into VCC or a scalar register.

**Expression**

<!-- page 401 -->

```
D0.u64[laneId] = S0.i64 == S1.i64;
// D0 = VCC in VOPC encoding.
```

**Notes**

Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMP_LE_I64

Opcode: 83

Set the per-lane condition code to 1 iff the first input is less than or equal to the second input. Store the result into VCC or a scalar register.

**Expression**

```
D0.u64[laneId] = S0.i64 <= S1.i64;
// D0 = VCC in VOPC encoding.
```

**Notes**

Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMP_GT_I64

Opcode: 84

Set the per-lane condition code to 1 iff the first input is greater than the second input. Store the result into VCC or a scalar register.

**Expression**

```
D0.u64[laneId] = S0.i64 > S1.i64;
// D0 = VCC in VOPC encoding.
```

**Notes**

Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMP_NE_I64

Opcode: 85

Set the per-lane condition code to 1 iff the first input is not equal to the second input. Store the result into VCC or a scalar register.

**Expression**

<!-- page 402 -->

```
D0.u64[laneId] = S0.i64 <> S1.i64;
// D0 = VCC in VOPC encoding.
```

**Notes**

Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMP_GE_I64

Opcode: 86

Set the per-lane condition code to 1 iff the first input is greater than or equal to the second input. Store the result into VCC or a scalar register.

**Expression**

```
D0.u64[laneId] = S0.i64 >= S1.i64;
// D0 = VCC in VOPC encoding.
```

**Notes**

Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMP_LT_U64

Opcode: 89

Set the per-lane condition code to 1 iff the first input is less than the second input. Store the result into VCC or a scalar register.

**Expression**

```
D0.u64[laneId] = S0.u64 < S1.u64;
// D0 = VCC in VOPC encoding.
```

**Notes**

Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMP_EQ_U64

Opcode: 90

Set the per-lane condition code to 1 iff the first input is equal to the second input. Store the result into VCC or a scalar register.

**Expression**

<!-- page 403 -->

```
D0.u64[laneId] = S0.u64 == S1.u64;
// D0 = VCC in VOPC encoding.
```

**Notes**

Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMP_LE_U64

Opcode: 91

Set the per-lane condition code to 1 iff the first input is less than or equal to the second input. Store the result into VCC or a scalar register.

**Expression**

```
D0.u64[laneId] = S0.u64 <= S1.u64;
// D0 = VCC in VOPC encoding.
```

**Notes**

Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMP_GT_U64

Opcode: 92

Set the per-lane condition code to 1 iff the first input is greater than the second input. Store the result into VCC or a scalar register.

**Expression**

```
D0.u64[laneId] = S0.u64 > S1.u64;
// D0 = VCC in VOPC encoding.
```

**Notes**

Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMP_NE_U64

Opcode: 93

Set the per-lane condition code to 1 iff the first input is not equal to the second input. Store the result into VCC or a scalar register.

**Expression**

<!-- page 404 -->

```
D0.u64[laneId] = S0.u64 <> S1.u64;
// D0 = VCC in VOPC encoding.
```

**Notes**

Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMP_GE_U64

Opcode: 94

Set the per-lane condition code to 1 iff the first input is greater than or equal to the second input. Store the result into VCC or a scalar register.

**Expression**

```
D0.u64[laneId] = S0.u64 >= S1.u64;
// D0 = VCC in VOPC encoding.
```

**Notes**

Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMP_CLASS_F16

Opcode: 125

Evaluate the IEEE numeric class function specified as a 10 bit mask in the second input on the first input, a half-precision float, and set the per-lane condition code to the result. Store the result into VCC or a scalar register.

The IEEE class function reports true if the floating point value is _any_ of the numeric types selected in the 10 bit mask according to the following list:

|Bit|Condition|
|---|---|
|S1.u[0]|value is a signaling NAN.|
|S1.u[1]|value is a quiet NAN.|
|S1.u[2]|value is negative infinity.|
|S1.u[3]|value is a negative normal value.|
|S1.u[4]|value is a negative denormal value.|
|S1.u[5]|value is negative zero.|
|S1.u[6]|value is positive zero.|
|S1.u[7]|value is a positive denormal value.|
|S1.u[8]|value is a positive normal value.|
|S1.u[9]|value is positive infinity.|

**Expression**

<!-- page 405 -->

```
declare result : 1'U;
if isSignalNAN(64'F(S0.f16)) then
    result = S1.u32[0]
elsif isQuietNAN(64'F(S0.f16)) then
    result = S1.u32[1]
elsif exponent(S0.f16) == 31 then
    // +-INF
    result = S1.u32[sign(S0.f16) ? 2 : 9]
elsif exponent(S0.f16) > 0 then
    // +-normal value
    result = S1.u32[sign(S0.f16) ? 3 : 8]
elsif 64'F(abs(S0.f16)) > 0.0 then
    // +-denormal value
    result = S1.u32[sign(S0.f16) ? 4 : 7]
else
    // +-0.0
    result = S1.u32[sign(S0.f16) ? 5 : 6]
endif;
D0.u64[laneId] = result;
// D0 = VCC in VOPC encoding.
```

**Notes**

Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMP_CLASS_F32

Opcode: 126

Evaluate the IEEE numeric class function specified as a 10 bit mask in the second input on the first input, a single-precision float, and set the per-lane condition code to the result. Store the result into VCC or a scalar register.

The IEEE class function reports true if the floating point value is _any_ of the numeric types selected in the 10 bit mask according to the following list:

|Bit|Condition|
|---|---|
|S1.u[0]|value is a signaling NAN.|
|S1.u[1]|value is a quiet NAN.|
|S1.u[2]|value is negative infinity.|
|S1.u[3]|value is a negative normal value.|
|S1.u[4]|value is a negative denormal value.|
|S1.u[5]|value is negative zero.|
|S1.u[6]|value is positive zero.|
|S1.u[7]|value is a positive denormal value.|
|S1.u[8]|value is a positive normal value.|
|S1.u[9]|value is positive infinity.|

**Expression**

```
declare result : 1'U;
if isSignalNAN(64'F(S0.f32)) then
    result = S1.u32[0]
elsif isQuietNAN(64'F(S0.f32)) then
    result = S1.u32[1]
elsif exponent(S0.f32) == 255 then
    // +-INF
    result = S1.u32[sign(S0.f32) ? 2 : 9]
elsif exponent(S0.f32) > 0 then
    // +-normal value
    result = S1.u32[sign(S0.f32) ? 3 : 8]
elsif 64'F(abs(S0.f32)) > 0.0 then
    // +-denormal value
    result = S1.u32[sign(S0.f32) ? 4 : 7]
else
    // +-0.0
    result = S1.u32[sign(S0.f32) ? 5 : 6]
endif;
D0.u64[laneId] = result;
// D0 = VCC in VOPC encoding.
```

<!-- page 406 -->

**Notes**

Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMP_CLASS_F64

Opcode: 127

Evaluate the IEEE numeric class function specified as a 10 bit mask in the second input on the first input, a double-precision float, and set the per-lane condition code to the result. Store the result into VCC or a scalar register.

The IEEE class function reports true if the floating point value is _any_ of the numeric types selected in the 10 bit mask according to the following list:

|Bit|Condition|
|---|---|
|S1.u[0]|value is a signaling NAN.|
|S1.u[1]|value is a quiet NAN.|
|S1.u[2]|value is negative infinity.|
|S1.u[3]|value is a negative normal value.|
|S1.u[4]|value is a negative denormal value.|
|S1.u[5]|value is negative zero.|
|S1.u[6]|value is positive zero.|
|S1.u[7]|value is a positive denormal value.|
|S1.u[8]|value is a positive normal value.|
|S1.u[9]|value is positive infinity.|

**Expression**

```
declare result : 1'U;
if isSignalNAN(S0.f64) then
    result = S1.u32[0]
elsif isQuietNAN(S0.f64) then
    result = S1.u32[1]
elsif exponent(S0.f64) == 2047 then
    // +-INF
    result = S1.u32[sign(S0.f64) ? 2 : 9]
elsif exponent(S0.f64) > 0 then
    // +-normal value
    result = S1.u32[sign(S0.f64) ? 3 : 8]
elsif abs(S0.f64) > 0.0 then
    // +-denormal value
    result = S1.u32[sign(S0.f64) ? 4 : 7]
else
    // +-0.0
    result = S1.u32[sign(S0.f64) ? 5 : 6]
endif;
D0.u64[laneId] = result;
// D0 = VCC in VOPC encoding.
```

<!-- page 407 -->

**Notes**

Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMPX_LT_F16

Opcode: 129

Set the per-lane condition code to 1 iff the first input is less than the second input. Store the result into the EXEC mask.

**Expression**

```
EXEC.u64[laneId] = S0.f16 < S1.f16
```

**Notes**

Write only EXEC. SDST must be set to EXEC_LO. Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMPX_EQ_F16

Opcode: 130

Set the per-lane condition code to 1 iff the first input is equal to the second input. Store the result into the EXEC mask.

**Expression**

```
EXEC.u64[laneId] = S0.f16 == S1.f16
```

**Notes**

Write only EXEC. SDST must be set to EXEC_LO. Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

<!-- page 408 -->

#### V_CMPX_LE_F16

Opcode: 131

Set the per-lane condition code to 1 iff the first input is less than or equal to the second input. Store the result into the EXEC mask.

**Expression**

```
EXEC.u64[laneId] = S0.f16 <= S1.f16
```

**Notes**

Write only EXEC. SDST must be set to EXEC_LO. Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMPX_GT_F16

Opcode: 132

Set the per-lane condition code to 1 iff the first input is greater than the second input. Store the result into the EXEC mask.

**Expression**

```
EXEC.u64[laneId] = S0.f16 > S1.f16
```

**Notes**

Write only EXEC. SDST must be set to EXEC_LO. Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMPX_LG_F16

Opcode: 133

Set the per-lane condition code to 1 iff the first input is less than or greater than the second input. Store the result into the EXEC mask.

**Expression**

```
EXEC.u64[laneId] = S0.f16 <> S1.f16
```

**Notes**

Write only EXEC. SDST must be set to EXEC_LO. Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMPX_GE_F16

Opcode: 134

Set the per-lane condition code to 1 iff the first input is greater than or equal to the second input. Store the

<!-- page 409 -->

result into the EXEC mask.

**Expression**

```
EXEC.u64[laneId] = S0.f16 >= S1.f16
```

**Notes**

Write only EXEC. SDST must be set to EXEC_LO. Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMPX_O_F16

Opcode: 135

Set the per-lane condition code to 1 iff the first input is orderable to the second input. Store the result into the EXEC mask.

**Expression**

```
EXEC.u64[laneId] = (!isNAN(64'F(S0.f16)) && !isNAN(64'F(S1.f16)))
```

**Notes**

Write only EXEC. SDST must be set to EXEC_LO. Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMPX_U_F16

Opcode: 136

Set the per-lane condition code to 1 iff the first input is not orderable to the second input. Store the result into the EXEC mask.

**Expression**

```
EXEC.u64[laneId] = (isNAN(64'F(S0.f16)) || isNAN(64'F(S1.f16)))
```

**Notes**

Write only EXEC. SDST must be set to EXEC_LO. Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMPX_NGE_F16

Opcode: 137

Set the per-lane condition code to 1 iff the first input is not greater than or equal to the second input. Store the result into the EXEC mask.

**Expression**

<!-- page 410 -->

```
EXEC.u64[laneId] = !(S0.f16 >= S1.f16);
// With NAN inputs this is not the same operation as <
```

**Notes**

Write only EXEC. SDST must be set to EXEC_LO. Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMPX_NLG_F16

Opcode: 138

Set the per-lane condition code to 1 iff the first input is not less than or greater than the second input. Store the result into the EXEC mask.

**Expression**

```
EXEC.u64[laneId] = !(S0.f16 <> S1.f16);
// With NAN inputs this is not the same operation as ==
```

**Notes**

Write only EXEC. SDST must be set to EXEC_LO. Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMPX_NGT_F16

Opcode: 139

Set the per-lane condition code to 1 iff the first input is not greater than the second input. Store the result into the EXEC mask.

**Expression**

```
EXEC.u64[laneId] = !(S0.f16 > S1.f16);
// With NAN inputs this is not the same operation as <=
```

**Notes**

Write only EXEC. SDST must be set to EXEC_LO. Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMPX_NLE_F16

Opcode: 140

Set the per-lane condition code to 1 iff the first input is not less than or equal to the second input. Store the result into the EXEC mask.

**Expression**

<!-- page 411 -->

```
EXEC.u64[laneId] = !(S0.f16 <= S1.f16);
// With NAN inputs this is not the same operation as >
```

**Notes**

Write only EXEC. SDST must be set to EXEC_LO. Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMPX_NEQ_F16

Opcode: 141

Set the per-lane condition code to 1 iff the first input is not equal to the second input. Store the result into the EXEC mask.

**Expression**

```
EXEC.u64[laneId] = !(S0.f16 == S1.f16);
// With NAN inputs this is not the same operation as !=
```

**Notes**

Write only EXEC. SDST must be set to EXEC_LO. Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMPX_NLT_F16

Opcode: 142

Set the per-lane condition code to 1 iff the first input is not less than the second input. Store the result into the EXEC mask.

**Expression**

```
EXEC.u64[laneId] = !(S0.f16 < S1.f16);
// With NAN inputs this is not the same operation as >=
```

**Notes**

Write only EXEC. SDST must be set to EXEC_LO. Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMPX_LT_F32

Opcode: 145

Set the per-lane condition code to 1 iff the first input is less than the second input. Store the result into the EXEC mask.

**Expression**

<!-- page 412 -->

```
EXEC.u64[laneId] = S0.f32 < S1.f32
```

**Notes**

Write only EXEC. SDST must be set to EXEC_LO. Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMPX_EQ_F32

Opcode: 146

Set the per-lane condition code to 1 iff the first input is equal to the second input. Store the result into the EXEC mask.

**Expression**

```
EXEC.u64[laneId] = S0.f32 == S1.f32
```

**Notes**

Write only EXEC. SDST must be set to EXEC_LO. Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMPX_LE_F32

Opcode: 147

Set the per-lane condition code to 1 iff the first input is less than or equal to the second input. Store the result into the EXEC mask.

**Expression**

```
EXEC.u64[laneId] = S0.f32 <= S1.f32
```

**Notes**

Write only EXEC. SDST must be set to EXEC_LO. Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMPX_GT_F32

Opcode: 148

Set the per-lane condition code to 1 iff the first input is greater than the second input. Store the result into the EXEC mask.

**Expression**

```
EXEC.u64[laneId] = S0.f32 > S1.f32
```

<!-- page 413 -->

**Notes**

Write only EXEC. SDST must be set to EXEC_LO. Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMPX_LG_F32

Opcode: 149

Set the per-lane condition code to 1 iff the first input is less than or greater than the second input. Store the result into the EXEC mask.

**Expression**

```
EXEC.u64[laneId] = S0.f32 <> S1.f32
```

**Notes**

Write only EXEC. SDST must be set to EXEC_LO. Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMPX_GE_F32

Opcode: 150

Set the per-lane condition code to 1 iff the first input is greater than or equal to the second input. Store the result into the EXEC mask.

**Expression**

```
EXEC.u64[laneId] = S0.f32 >= S1.f32
```

**Notes**

Write only EXEC. SDST must be set to EXEC_LO. Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMPX_O_F32

Opcode: 151

Set the per-lane condition code to 1 iff the first input is orderable to the second input. Store the result into the EXEC mask.

**Expression**

```
EXEC.u64[laneId] = (!isNAN(64'F(S0.f32)) && !isNAN(64'F(S1.f32)))
```

**Notes**

Write only EXEC. SDST must be set to EXEC_LO. Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

<!-- page 414 -->

#### V_CMPX_U_F32

Opcode: 152

Set the per-lane condition code to 1 iff the first input is not orderable to the second input. Store the result into the EXEC mask.

**Expression**

```
EXEC.u64[laneId] = (isNAN(64'F(S0.f32)) || isNAN(64'F(S1.f32)))
```

**Notes**

Write only EXEC. SDST must be set to EXEC_LO. Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMPX_NGE_F32

Opcode: 153

Set the per-lane condition code to 1 iff the first input is not greater than or equal to the second input. Store the result into the EXEC mask.

**Expression**

```
EXEC.u64[laneId] = !(S0.f32 >= S1.f32);
// With NAN inputs this is not the same operation as <
```

**Notes**

Write only EXEC. SDST must be set to EXEC_LO. Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMPX_NLG_F32

Opcode: 154

Set the per-lane condition code to 1 iff the first input is not less than or greater than the second input. Store the result into the EXEC mask.

**Expression**

```
EXEC.u64[laneId] = !(S0.f32 <> S1.f32);
// With NAN inputs this is not the same operation as ==
```

**Notes**

Write only EXEC. SDST must be set to EXEC_LO. Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMPX_NGT_F32

Opcode: 155

<!-- page 415 -->

Set the per-lane condition code to 1 iff the first input is not greater than the second input. Store the result into the EXEC mask.

**Expression**

```
EXEC.u64[laneId] = !(S0.f32 > S1.f32);
// With NAN inputs this is not the same operation as <=
```

**Notes**

Write only EXEC. SDST must be set to EXEC_LO. Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMPX_NLE_F32

Opcode: 156

Set the per-lane condition code to 1 iff the first input is not less than or equal to the second input. Store the result into the EXEC mask.

**Expression**

```
EXEC.u64[laneId] = !(S0.f32 <= S1.f32);
// With NAN inputs this is not the same operation as >
```

**Notes**

Write only EXEC. SDST must be set to EXEC_LO. Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMPX_NEQ_F32

Opcode: 157

Set the per-lane condition code to 1 iff the first input is not equal to the second input. Store the result into the EXEC mask.

**Expression**

```
EXEC.u64[laneId] = !(S0.f32 == S1.f32);
// With NAN inputs this is not the same operation as !=
```

**Notes**

Write only EXEC. SDST must be set to EXEC_LO. Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMPX_NLT_F32

Opcode: 158

Set the per-lane condition code to 1 iff the first input is not less than the second input. Store the result into the

<!-- page 416 -->

EXEC mask.

**Expression**

```
EXEC.u64[laneId] = !(S0.f32 < S1.f32);
// With NAN inputs this is not the same operation as >=
```

**Notes**

Write only EXEC. SDST must be set to EXEC_LO. Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMPX_LT_F64

Opcode: 161

Set the per-lane condition code to 1 iff the first input is less than the second input. Store the result into the EXEC mask.

**Expression**

```
EXEC.u64[laneId] = S0.f64 < S1.f64
```

**Notes**

Write only EXEC. SDST must be set to EXEC_LO. Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMPX_EQ_F64

Opcode: 162

Set the per-lane condition code to 1 iff the first input is equal to the second input. Store the result into the EXEC mask.

**Expression**

```
EXEC.u64[laneId] = S0.f64 == S1.f64
```

**Notes**

Write only EXEC. SDST must be set to EXEC_LO. Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMPX_LE_F64

Opcode: 163

Set the per-lane condition code to 1 iff the first input is less than or equal to the second input. Store the result into the EXEC mask.

**Expression**

<!-- page 417 -->

```
EXEC.u64[laneId] = S0.f64 <= S1.f64
```

**Notes**

Write only EXEC. SDST must be set to EXEC_LO. Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMPX_GT_F64

Opcode: 164

Set the per-lane condition code to 1 iff the first input is greater than the second input. Store the result into the EXEC mask.

**Expression**

```
EXEC.u64[laneId] = S0.f64 > S1.f64
```

**Notes**

Write only EXEC. SDST must be set to EXEC_LO. Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMPX_LG_F64

Opcode: 165

Set the per-lane condition code to 1 iff the first input is less than or greater than the second input. Store the result into the EXEC mask.

**Expression**

```
EXEC.u64[laneId] = S0.f64 <> S1.f64
```

**Notes**

Write only EXEC. SDST must be set to EXEC_LO. Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMPX_GE_F64

Opcode: 166

Set the per-lane condition code to 1 iff the first input is greater than or equal to the second input. Store the result into the EXEC mask.

**Expression**

```
EXEC.u64[laneId] = S0.f64 >= S1.f64
```

<!-- page 418 -->

**Notes**

Write only EXEC. SDST must be set to EXEC_LO. Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMPX_O_F64

Opcode: 167

Set the per-lane condition code to 1 iff the first input is orderable to the second input. Store the result into the EXEC mask.

**Expression**

```
EXEC.u64[laneId] = (!isNAN(S0.f64) && !isNAN(S1.f64))
```

**Notes**

Write only EXEC. SDST must be set to EXEC_LO. Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMPX_U_F64

Opcode: 168

Set the per-lane condition code to 1 iff the first input is not orderable to the second input. Store the result into the EXEC mask.

**Expression**

```
EXEC.u64[laneId] = (isNAN(S0.f64) || isNAN(S1.f64))
```

**Notes**

Write only EXEC. SDST must be set to EXEC_LO. Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMPX_NGE_F64

Opcode: 169

Set the per-lane condition code to 1 iff the first input is not greater than or equal to the second input. Store the result into the EXEC mask.

**Expression**

```
EXEC.u64[laneId] = !(S0.f64 >= S1.f64);
// With NAN inputs this is not the same operation as <
```

**Notes**

Write only EXEC. SDST must be set to EXEC_LO. Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

<!-- page 419 -->

#### V_CMPX_NLG_F64

Opcode: 170

Set the per-lane condition code to 1 iff the first input is not less than or greater than the second input. Store the result into the EXEC mask.

**Expression**

```
EXEC.u64[laneId] = !(S0.f64 <> S1.f64);
// With NAN inputs this is not the same operation as ==
```

**Notes**

Write only EXEC. SDST must be set to EXEC_LO. Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMPX_NGT_F64

Opcode: 171

Set the per-lane condition code to 1 iff the first input is not greater than the second input. Store the result into the EXEC mask.

**Expression**

```
EXEC.u64[laneId] = !(S0.f64 > S1.f64);
// With NAN inputs this is not the same operation as <=
```

**Notes**

Write only EXEC. SDST must be set to EXEC_LO. Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMPX_NLE_F64

Opcode: 172

Set the per-lane condition code to 1 iff the first input is not less than or equal to the second input. Store the result into the EXEC mask.

**Expression**

```
EXEC.u64[laneId] = !(S0.f64 <= S1.f64);
// With NAN inputs this is not the same operation as >
```

**Notes**

Write only EXEC. SDST must be set to EXEC_LO. Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

<!-- page 420 -->

#### V_CMPX_NEQ_F64

Opcode: 173

Set the per-lane condition code to 1 iff the first input is not equal to the second input. Store the result into the EXEC mask.

**Expression**

```
EXEC.u64[laneId] = !(S0.f64 == S1.f64);
// With NAN inputs this is not the same operation as !=
```

**Notes**

Write only EXEC. SDST must be set to EXEC_LO. Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMPX_NLT_F64

Opcode: 174

Set the per-lane condition code to 1 iff the first input is not less than the second input. Store the result into the EXEC mask.

**Expression**

```
EXEC.u64[laneId] = !(S0.f64 < S1.f64);
// With NAN inputs this is not the same operation as >=
```

**Notes**

Write only EXEC. SDST must be set to EXEC_LO. Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMPX_LT_I16

Opcode: 177

Set the per-lane condition code to 1 iff the first input is less than the second input. Store the result into the EXEC mask.

**Expression**

```
EXEC.u64[laneId] = S0.i16 < S1.i16
```

**Notes**

Write only EXEC. SDST must be set to EXEC_LO. Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMPX_EQ_I16

Opcode: 178

<!-- page 421 -->

Set the per-lane condition code to 1 iff the first input is equal to the second input. Store the result into the EXEC mask.

**Expression**

```
EXEC.u64[laneId] = S0.i16 == S1.i16
```

**Notes**

Write only EXEC. SDST must be set to EXEC_LO. Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMPX_LE_I16

Opcode: 179

Set the per-lane condition code to 1 iff the first input is less than or equal to the second input. Store the result into the EXEC mask.

**Expression**

```
EXEC.u64[laneId] = S0.i16 <= S1.i16
```

**Notes**

Write only EXEC. SDST must be set to EXEC_LO. Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMPX_GT_I16

Opcode: 180

Set the per-lane condition code to 1 iff the first input is greater than the second input. Store the result into the EXEC mask.

**Expression**

```
EXEC.u64[laneId] = S0.i16 > S1.i16
```

**Notes**

Write only EXEC. SDST must be set to EXEC_LO. Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMPX_NE_I16

Opcode: 181

Set the per-lane condition code to 1 iff the first input is not equal to the second input. Store the result into the EXEC mask.

**Expression**

<!-- page 422 -->

```
EXEC.u64[laneId] = S0.i16 <> S1.i16
```

**Notes**

Write only EXEC. SDST must be set to EXEC_LO. Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMPX_GE_I16

Opcode: 182

Set the per-lane condition code to 1 iff the first input is greater than or equal to the second input. Store the result into the EXEC mask.

**Expression**

```
EXEC.u64[laneId] = S0.i16 >= S1.i16
```

**Notes**

Write only EXEC. SDST must be set to EXEC_LO. Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMPX_LT_U16

Opcode: 185

Set the per-lane condition code to 1 iff the first input is less than the second input. Store the result into the EXEC mask.

**Expression**

```
EXEC.u64[laneId] = S0.u16 < S1.u16
```

**Notes**

Write only EXEC. SDST must be set to EXEC_LO. Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMPX_EQ_U16

Opcode: 186

Set the per-lane condition code to 1 iff the first input is equal to the second input. Store the result into the EXEC mask.

**Expression**

```
EXEC.u64[laneId] = S0.u16 == S1.u16
```

<!-- page 423 -->

**Notes**

Write only EXEC. SDST must be set to EXEC_LO. Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMPX_LE_U16

Opcode: 187

Set the per-lane condition code to 1 iff the first input is less than or equal to the second input. Store the result into the EXEC mask.

**Expression**

```
EXEC.u64[laneId] = S0.u16 <= S1.u16
```

**Notes**

Write only EXEC. SDST must be set to EXEC_LO. Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMPX_GT_U16

Opcode: 188

Set the per-lane condition code to 1 iff the first input is greater than the second input. Store the result into the EXEC mask.

**Expression**

```
EXEC.u64[laneId] = S0.u16 > S1.u16
```

**Notes**

Write only EXEC. SDST must be set to EXEC_LO. Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMPX_NE_U16

Opcode: 189

Set the per-lane condition code to 1 iff the first input is not equal to the second input. Store the result into the EXEC mask.

**Expression**

```
EXEC.u64[laneId] = S0.u16 <> S1.u16
```

**Notes**

Write only EXEC. SDST must be set to EXEC_LO. Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

<!-- page 424 -->

#### V_CMPX_GE_U16

Opcode: 190

Set the per-lane condition code to 1 iff the first input is greater than or equal to the second input. Store the result into the EXEC mask.

**Expression**

```
EXEC.u64[laneId] = S0.u16 >= S1.u16
```

**Notes**

Write only EXEC. SDST must be set to EXEC_LO. Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMPX_LT_I32

Opcode: 193

Set the per-lane condition code to 1 iff the first input is less than the second input. Store the result into the EXEC mask.

**Expression**

```
EXEC.u64[laneId] = S0.i32 < S1.i32
```

**Notes**

Write only EXEC. SDST must be set to EXEC_LO. Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMPX_EQ_I32

Opcode: 194

Set the per-lane condition code to 1 iff the first input is equal to the second input. Store the result into the EXEC mask.

**Expression**

```
EXEC.u64[laneId] = S0.i32 == S1.i32
```

**Notes**

Write only EXEC. SDST must be set to EXEC_LO. Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMPX_LE_I32

Opcode: 195

Set the per-lane condition code to 1 iff the first input is less than or equal to the second input. Store the result

<!-- page 425 -->

into the EXEC mask.

**Expression**

```
EXEC.u64[laneId] = S0.i32 <= S1.i32
```

**Notes**

Write only EXEC. SDST must be set to EXEC_LO. Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMPX_GT_I32

Opcode: 196

Set the per-lane condition code to 1 iff the first input is greater than the second input. Store the result into the EXEC mask.

**Expression**

```
EXEC.u64[laneId] = S0.i32 > S1.i32
```

**Notes**

Write only EXEC. SDST must be set to EXEC_LO. Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMPX_NE_I32

Opcode: 197

Set the per-lane condition code to 1 iff the first input is not equal to the second input. Store the result into the EXEC mask.

**Expression**

```
EXEC.u64[laneId] = S0.i32 <> S1.i32
```

**Notes**

Write only EXEC. SDST must be set to EXEC_LO. Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMPX_GE_I32

Opcode: 198

Set the per-lane condition code to 1 iff the first input is greater than or equal to the second input. Store the result into the EXEC mask.

**Expression**

<!-- page 426 -->

```
EXEC.u64[laneId] = S0.i32 >= S1.i32
```

**Notes**

Write only EXEC. SDST must be set to EXEC_LO. Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMPX_LT_U32

Opcode: 201

Set the per-lane condition code to 1 iff the first input is less than the second input. Store the result into the EXEC mask.

**Expression**

```
EXEC.u64[laneId] = S0.u32 < S1.u32
```

**Notes**

Write only EXEC. SDST must be set to EXEC_LO. Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMPX_EQ_U32

Opcode: 202

Set the per-lane condition code to 1 iff the first input is equal to the second input. Store the result into the EXEC mask.

**Expression**

```
EXEC.u64[laneId] = S0.u32 == S1.u32
```

**Notes**

Write only EXEC. SDST must be set to EXEC_LO. Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMPX_LE_U32

Opcode: 203

Set the per-lane condition code to 1 iff the first input is less than or equal to the second input. Store the result into the EXEC mask.

**Expression**

```
EXEC.u64[laneId] = S0.u32 <= S1.u32
```

<!-- page 427 -->

**Notes**

Write only EXEC. SDST must be set to EXEC_LO. Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMPX_GT_U32

Opcode: 204

Set the per-lane condition code to 1 iff the first input is greater than the second input. Store the result into the EXEC mask.

**Expression**

```
EXEC.u64[laneId] = S0.u32 > S1.u32
```

**Notes**

Write only EXEC. SDST must be set to EXEC_LO. Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMPX_NE_U32

Opcode: 205

Set the per-lane condition code to 1 iff the first input is not equal to the second input. Store the result into the EXEC mask.

**Expression**

```
EXEC.u64[laneId] = S0.u32 <> S1.u32
```

**Notes**

Write only EXEC. SDST must be set to EXEC_LO. Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMPX_GE_U32

Opcode: 206

Set the per-lane condition code to 1 iff the first input is greater than or equal to the second input. Store the result into the EXEC mask.

**Expression**

```
EXEC.u64[laneId] = S0.u32 >= S1.u32
```

**Notes**

Write only EXEC. SDST must be set to EXEC_LO. Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

<!-- page 428 -->

#### V_CMPX_LT_I64

Opcode: 209

Set the per-lane condition code to 1 iff the first input is less than the second input. Store the result into the EXEC mask.

**Expression**

```
EXEC.u64[laneId] = S0.i64 < S1.i64
```

**Notes**

Write only EXEC. SDST must be set to EXEC_LO. Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMPX_EQ_I64

Opcode: 210

Set the per-lane condition code to 1 iff the first input is equal to the second input. Store the result into the EXEC mask.

**Expression**

```
EXEC.u64[laneId] = S0.i64 == S1.i64
```

**Notes**

Write only EXEC. SDST must be set to EXEC_LO. Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMPX_LE_I64

Opcode: 211

Set the per-lane condition code to 1 iff the first input is less than or equal to the second input. Store the result into the EXEC mask.

**Expression**

```
EXEC.u64[laneId] = S0.i64 <= S1.i64
```

**Notes**

Write only EXEC. SDST must be set to EXEC_LO. Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMPX_GT_I64

Opcode: 212

Set the per-lane condition code to 1 iff the first input is greater than the second input. Store the result into the

<!-- page 429 -->

EXEC mask.

**Expression**

```
EXEC.u64[laneId] = S0.i64 > S1.i64
```

**Notes**

Write only EXEC. SDST must be set to EXEC_LO. Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMPX_NE_I64

Opcode: 213

Set the per-lane condition code to 1 iff the first input is not equal to the second input. Store the result into the EXEC mask.

**Expression**

```
EXEC.u64[laneId] = S0.i64 <> S1.i64
```

**Notes**

Write only EXEC. SDST must be set to EXEC_LO. Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMPX_GE_I64

Opcode: 214

Set the per-lane condition code to 1 iff the first input is greater than or equal to the second input. Store the result into the EXEC mask.

**Expression**

```
EXEC.u64[laneId] = S0.i64 >= S1.i64
```

**Notes**

Write only EXEC. SDST must be set to EXEC_LO. Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMPX_LT_U64

Opcode: 217

Set the per-lane condition code to 1 iff the first input is less than the second input. Store the result into the EXEC mask.

**Expression**

<!-- page 430 -->

```
EXEC.u64[laneId] = S0.u64 < S1.u64
```

**Notes**

Write only EXEC. SDST must be set to EXEC_LO. Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMPX_EQ_U64

Opcode: 218

Set the per-lane condition code to 1 iff the first input is equal to the second input. Store the result into the EXEC mask.

**Expression**

```
EXEC.u64[laneId] = S0.u64 == S1.u64
```

**Notes**

Write only EXEC. SDST must be set to EXEC_LO. Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMPX_LE_U64

Opcode: 219

Set the per-lane condition code to 1 iff the first input is less than or equal to the second input. Store the result into the EXEC mask.

**Expression**

```
EXEC.u64[laneId] = S0.u64 <= S1.u64
```

**Notes**

Write only EXEC. SDST must be set to EXEC_LO. Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMPX_GT_U64

Opcode: 220

Set the per-lane condition code to 1 iff the first input is greater than the second input. Store the result into the EXEC mask.

**Expression**

```
EXEC.u64[laneId] = S0.u64 > S1.u64
```

<!-- page 431 -->

**Notes**

Write only EXEC. SDST must be set to EXEC_LO. Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMPX_NE_U64

Opcode: 221

Set the per-lane condition code to 1 iff the first input is not equal to the second input. Store the result into the EXEC mask.

**Expression**

```
EXEC.u64[laneId] = S0.u64 <> S1.u64
```

**Notes**

Write only EXEC. SDST must be set to EXEC_LO. Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMPX_GE_U64

Opcode: 222

Set the per-lane condition code to 1 iff the first input is greater than or equal to the second input. Store the result into the EXEC mask.

**Expression**

```
EXEC.u64[laneId] = S0.u64 >= S1.u64
```

**Notes**

Write only EXEC. SDST must be set to EXEC_LO. Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMPX_CLASS_F16

Opcode: 253

Evaluate the IEEE numeric class function specified as a 10 bit mask in the second input on the first input, a half-precision float, and set the per-lane condition code to the result. Store the result into the EXEC mask.

The IEEE class function reports true if the floating point value is _any_ of the numeric types selected in the 10 bit mask according to the following list:

|Bit|Condition|
|---|---|
|S1.u[0]|value is a signaling NAN.|
|S1.u[1]|value is a quiet NAN.|
|S1.u[2]|value is negative infinity.|
|S1.u[3]|value is a negative normal value.|

|S1.u[4]|value is a negative denormal value.|
|---|---|
|S1.u[5]|value is negative zero.|
|S1.u[6]|value is positive zero.|
|S1.u[7]|value is a positive denormal value.|
|S1.u[8]|value is a positive normal value.|
|S1.u[9]|value is positive infinity.|

<!-- page 432 -->

**Expression**

```
declare result : 1'U;
if isSignalNAN(64'F(S0.f16)) then
    result = S1.u32[0]
elsif isQuietNAN(64'F(S0.f16)) then
    result = S1.u32[1]
elsif exponent(S0.f16) == 31 then
    // +-INF
    result = S1.u32[sign(S0.f16) ? 2 : 9]
elsif exponent(S0.f16) > 0 then
    // +-normal value
    result = S1.u32[sign(S0.f16) ? 3 : 8]
elsif 64'F(abs(S0.f16)) > 0.0 then
    // +-denormal value
    result = S1.u32[sign(S0.f16) ? 4 : 7]
else
    // +-0.0
    result = S1.u32[sign(S0.f16) ? 5 : 6]
endif;
EXEC.u64[laneId] = result
```

**Notes**

Write only EXEC. SDST must be set to EXEC_LO. Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMPX_CLASS_F32

Opcode: 254

Evaluate the IEEE numeric class function specified as a 10 bit mask in the second input on the first input, a single-precision float, and set the per-lane condition code to the result. Store the result into the EXEC mask.

The IEEE class function reports true if the floating point value is _any_ of the numeric types selected in the 10 bit mask according to the following list:

|Bit|Condition|
|---|---|
|S1.u[0]|value is a signaling NAN.|
|S1.u[1]|value is a quiet NAN.|
|S1.u[2]|value is negative infinity.|
|S1.u[3]|value is a negative normal value.|
|S1.u[4]|value is a negative denormal value.|
|S1.u[5]|value is negative zero.|
|S1.u[6]|value is positive zero.|
|S1.u[7]|value is a positive denormal value.|

<!-- page 433 -->

S1.u[8] value is a positive normal value. S1.u[9] value is positive infinity.

**Expression**

```
declare result : 1'U;
if isSignalNAN(64'F(S0.f32)) then
    result = S1.u32[0]
elsif isQuietNAN(64'F(S0.f32)) then
    result = S1.u32[1]
elsif exponent(S0.f32) == 255 then
    // +-INF
    result = S1.u32[sign(S0.f32) ? 2 : 9]
elsif exponent(S0.f32) > 0 then
    // +-normal value
    result = S1.u32[sign(S0.f32) ? 3 : 8]
elsif 64'F(abs(S0.f32)) > 0.0 then
    // +-denormal value
    result = S1.u32[sign(S0.f32) ? 4 : 7]
else
    // +-0.0
    result = S1.u32[sign(S0.f32) ? 5 : 6]
endif;
EXEC.u64[laneId] = result
```

**Notes**

Write only EXEC. SDST must be set to EXEC_LO. Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

#### V_CMPX_CLASS_F64

Opcode: 255

Evaluate the IEEE numeric class function specified as a 10 bit mask in the second input on the first input, a double-precision float, and set the per-lane condition code to the result. Store the result into the EXEC mask.

The IEEE class function reports true if the floating point value is _any_ of the numeric types selected in the 10 bit mask according to the following list:

|Bit|Condition|
|---|---|
|S1.u[0]|value is a signaling NAN.|
|S1.u[1]|value is a quiet NAN.|
|S1.u[2]|value is negative infinity.|
|S1.u[3]|value is a negative normal value.|
|S1.u[4]|value is a negative denormal value.|
|S1.u[5]|value is negative zero.|
|S1.u[6]|value is positive zero.|
|S1.u[7]|value is a positive denormal value.|
|S1.u[8]|value is a positive normal value.|
|S1.u[9]|value is positive infinity.|

**Expression**

<!-- page 434 -->

```
declare result : 1'U;
if isSignalNAN(S0.f64) then
    result = S1.u32[0]
elsif isQuietNAN(S0.f64) then
    result = S1.u32[1]
elsif exponent(S0.f64) == 2047 then
    // +-INF
    result = S1.u32[sign(S0.f64) ? 2 : 9]
elsif exponent(S0.f64) > 0 then
    // +-normal value
    result = S1.u32[sign(S0.f64) ? 3 : 8]
elsif abs(S0.f64) > 0.0 then
    // +-denormal value
    result = S1.u32[sign(S0.f64) ? 4 : 7]
else
    // +-0.0
    result = S1.u32[sign(S0.f64) ? 5 : 6]
endif;
EXEC.u64[laneId] = result
```

**Notes**

Write only EXEC. SDST must be set to EXEC_LO. Signal 'invalid' on sNAN's, and also on qNAN's if clamp is set.

### 15.9.1. VOPC using VOP3 encoding

Instructions in this format may also be encoded as VOP3. VOP3 allows access to the extra control bits (e.g. ABS, OMOD) at the expense of a larger instruction word. The VOP3 opcode is: VOPC opcode + 0x000.

When the CLAMP microcode bit is set to 1, these compare instructions signal an exception when either of the inputs is NaN. When CLAMP is set to zero, NaN does not signal an exception. The second eight VOPC instructions have {OP8} embedded in them. This refers to each of the compare operations listed below.

![](images/x352.png)
