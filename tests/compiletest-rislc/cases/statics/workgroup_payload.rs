#![allow(dead_code)]

use risl::prelude::*;

struct CpuOnly {
    value: u32,
}

#[gpu]
struct GpuData {
    flag: bool,
    index: usize,
    offset: isize,
}

#[gpu]
struct InvalidGpuData {
    value: u64,
}

#[shader_module]
mod shader {
    use super::*;

    #[workgroup_shared]
    static U64: Workgroup<u64>;
    //~^ ERROR: the payload type of a workgroup-shared static must be Workgroup-compatible

    #[workgroup_shared]
    static I64: Workgroup<i64>;
    //~^ ERROR: the payload type of a workgroup-shared static must be Workgroup-compatible

    #[workgroup_shared]
    static F64: Workgroup<f64>;
    //~^ ERROR: the payload type of a workgroup-shared static must be Workgroup-compatible

    #[workgroup_shared]
    static ARRAY: Workgroup<[[u64; 2]; 3]>;
    //~^ ERROR: the payload type of a workgroup-shared static must be Workgroup-compatible

    struct Nested<T> {
        values: [T; 2],
    }

    struct Inner {
        value: u16,
    }

    #[workgroup_shared]
    static NESTED: Workgroup<Nested<Inner>>;
    //~^ ERROR: the payload type of a workgroup-shared static must be Workgroup-compatible

    #[workgroup_shared]
    static CPU_ONLY: Workgroup<CpuOnly>;
    //~^ ERROR: the payload type of a workgroup-shared static must be Workgroup-compatible

    #[workgroup_shared]
    static INVALID_GPU_DATA: Workgroup<InvalidGpuData>;
    //~^ ERROR: the payload type of a workgroup-shared static must be Workgroup-compatible

    enum Enum {
        Value(u32),
    }

    #[workgroup_shared]
    static ENUM: Workgroup<Enum>;
    //~^ ERROR: the payload type of a workgroup-shared static must be Workgroup-compatible

    #[workgroup_shared]
    static TUPLE: Workgroup<(u32, (f32, u64))>;
    //~^ ERROR: the payload type of a workgroup-shared static must be Workgroup-compatible

    #[workgroup_shared]
    static FUNCTION_POINTER: Workgroup<[fn(); 0]>;
    //~^ ERROR: the payload type of a workgroup-shared static must be Workgroup-compatible

    type InvalidAlias = Workgroup<Nested<u64>>;

    #[workgroup_shared]
    static ALIAS: InvalidAlias;
    //~^ ERROR: the payload type of a workgroup-shared static must be Workgroup-compatible

    trait Payload {
        type Value;
    }

    struct Invalid;

    impl Payload for Invalid {
        type Value = Workgroup<u64>;
    }

    #[workgroup_shared]
    static PROJECTION: <Invalid as Payload>::Value;
    //~^ ERROR: the payload type of a workgroup-shared static must be Workgroup-compatible

    #[workgroup_shared]
    static TUPLE_STRUCT: Workgroup<(u32, CpuOnly)>;
    //~^ ERROR: the payload type of a workgroup-shared static must be Workgroup-compatible

    struct Primitives {
        b: bool,
        u: u32,
        i: i32,
        f: f32,
        us: usize,
        is: isize,
        v2u: vec2_u32,
        v2i: vec2_i32,
        v2f: vec2_f32,
        v3u: vec3_u32,
        v3i: vec3_i32,
        v3f: vec3_f32,
        v4u: vec4_u32,
        v4i: vec4_i32,
        v4f: vec4_f32,
        m22: mat2x2_f32,
        m23: mat2x3_f32,
        m24: mat2x4_f32,
        m32: mat3x2_f32,
        m33: mat3x3_f32,
        m34: mat3x4_f32,
        m42: mat4x2_f32,
        m43: mat4x3_f32,
        m44: mat4x4_f32,
    }

    #[workgroup_shared]
    static VALID_PRIMITIVES: Workgroup<Primitives>;

    #[workgroup_shared]
    static VALID_BOOL: Workgroup<bool>;

    #[workgroup_shared]
    static VALID_USIZE: Workgroup<usize>;

    #[workgroup_shared]
    static VALID_ISIZE: Workgroup<isize>;

    #[workgroup_shared]
    static VALID_GPU_DATA: Workgroup<GpuData>;

    #[workgroup_shared]
    static VALID_ARRAY: Workgroup<[[Nested<GpuData>; 2]; 3]>;

    #[workgroup_shared]
    static VALID_EMPTY_ARRAY: Workgroup<[bool; 0]>;

    type ValidAlias = Workgroup<Nested<isize>>;

    #[workgroup_shared]
    static VALID_ALIAS: ValidAlias;

    struct Valid;

    impl Payload for Valid {
        type Value = ValidAlias;
    }

    #[workgroup_shared]
    static VALID_PROJECTION: <Valid as Payload>::Value;

    mod nested {
        pub struct Data {
            pub value: usize,
        }
    }

    #[workgroup_shared]
    static VALID_IMPLICIT_GPU: Workgroup<nested::Data>;

    #[workgroup_shared]
    static VALID_TUPLE: Workgroup<(u32, (f32,), GpuData, ())>;

    #[workgroup_shared]
    static VALID_NESTED_TUPLE: Workgroup<[Nested<(bool, usize, isize)>; 2]>;

    #[workgroup_shared]
    static VALID_UNIT: Workgroup<()>;
}
