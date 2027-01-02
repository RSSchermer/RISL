#![allow(dead_code)]

use risl::prelude::*;

struct CpuOnly {
    value: u32,
}

#[gpu]
struct GpuData {
    value: vec4_f32,
}

#[gpu]
struct InvalidGpuData {
    flag: bool,
}

#[shader_module]
mod shader {
    use super::*;

    #[resource(group = 0, binding = 0)]
    static BOOL: StorageMut<bool>;
    //~^ ERROR: the payload type of a `StorageMut` resource must be StorageMut-compatible

    #[resource(group = 0, binding = 1)]
    static USIZE: StorageMut<usize>;
    //~^ ERROR: the payload type of a `StorageMut` resource must be StorageMut-compatible

    #[resource(group = 0, binding = 2)]
    static ISIZE: StorageMut<isize>;
    //~^ ERROR: the payload type of a `StorageMut` resource must be StorageMut-compatible

    #[resource(group = 0, binding = 3)]
    static U8: StorageMut<u8>;
    //~^ ERROR: the payload type of a `StorageMut` resource must be StorageMut-compatible

    #[resource(group = 0, binding = 4)]
    static U64: StorageMut<u64>;
    //~^ ERROR: the payload type of a `StorageMut` resource must be StorageMut-compatible

    #[resource(group = 0, binding = 5)]
    static F64: StorageMut<f64>;
    //~^ ERROR: the payload type of a `StorageMut` resource must be StorageMut-compatible

    #[resource(group = 0, binding = 6)]
    static ARRAY: StorageMut<[[bool; 2]; 3]>;
    //~^ ERROR: the payload type of a `StorageMut` resource must be StorageMut-compatible

    #[resource(group = 0, binding = 7)]
    static EMPTY_ARRAY: StorageMut<[bool; 0]>;
    //~^ ERROR: the payload type of a `StorageMut` resource must be StorageMut-compatible

    #[resource(group = 0, binding = 8)]
    static BOOL_SLICE: StorageMut<[bool]>;
    //~^ ERROR: the payload type of a `StorageMut` resource must be StorageMut-compatible

    #[resource(group = 0, binding = 9)]
    static USIZE_SLICE: StorageMut<[usize]>;
    //~^ ERROR: the payload type of a `StorageMut` resource must be StorageMut-compatible

    #[resource(group = 0, binding = 10)]
    static ISIZE_SLICE: StorageMut<[isize]>;
    //~^ ERROR: the payload type of a `StorageMut` resource must be StorageMut-compatible

    struct Nested<T: ?Sized> {
        count: u32,
        values: T,
    }

    struct Inner {
        index: usize,
    }

    #[resource(group = 0, binding = 11)]
    static NESTED: StorageMut<Nested<[Inner; 2]>>;
    //~^ ERROR: the payload type of a `StorageMut` resource must be StorageMut-compatible

    #[resource(group = 0, binding = 12)]
    static SLICE_TAIL: StorageMut<Nested<[bool]>>;
    //~^ ERROR: the payload type of a `StorageMut` resource must be StorageMut-compatible

    #[resource(group = 0, binding = 13)]
    static STRUCT_SLICE: StorageMut<[InvalidGpuData]>;
    //~^ ERROR: the payload type of a `StorageMut` resource must be StorageMut-compatible

    #[resource(group = 0, binding = 14)]
    static CPU_ONLY: StorageMut<CpuOnly>;
    //~^ ERROR: the payload type of a `StorageMut` resource must be StorageMut-compatible

    enum Enum {
        Value(u32),
    }

    #[resource(group = 0, binding = 15)]
    static ENUM: StorageMut<Enum>;
    //~^ ERROR: the payload type of a `StorageMut` resource must be StorageMut-compatible

    #[resource(group = 0, binding = 16)]
    static TUPLE: StorageMut<(u32, (f32, bool))>;
    //~^ ERROR: the payload type of a `StorageMut` resource must be StorageMut-compatible

    #[resource(group = 0, binding = 17)]
    static REFERENCE: StorageMut<&'static u32>;
    //~^ ERROR: the payload type of a `StorageMut` resource must be StorageMut-compatible

    #[resource(group = 0, binding = 18)]
    static SLICE_REFERENCE: StorageMut<&'static [u32]>;
    //~^ ERROR: the payload type of a `StorageMut` resource must be StorageMut-compatible

    #[resource(group = 0, binding = 19)]
    static FUNCTION_POINTER: StorageMut<fn()>;
    //~^ ERROR: the payload type of a `StorageMut` resource must be StorageMut-compatible

    type InvalidAlias = StorageMut<Nested<[isize]>>;

    #[resource(group = 0, binding = 20)]
    static ALIAS: InvalidAlias;
    //~^ ERROR: the payload type of a `StorageMut` resource must be StorageMut-compatible

    trait Payload {
        type Value;
    }

    struct Invalid;

    impl Payload for Invalid {
        type Value = StorageMut<[bool]>;
    }

    #[resource(group = 0, binding = 21)]
    static PROJECTION: <Invalid as Payload>::Value;
    //~^ ERROR: the payload type of a `StorageMut` resource must be StorageMut-compatible

    #[resource(group = 0, binding = 22)]
    static TUPLE_STRUCT: StorageMut<(u32, CpuOnly)>;
    //~^ ERROR: the payload type of a `StorageMut` resource must be StorageMut-compatible

    #[resource(group = 0, binding = 23)]
    static TUPLE_SLICE: StorageMut<(u32, [bool])>;
    //~^ ERROR: the payload type of a `StorageMut` resource must be StorageMut-compatible

    struct Primitives {
        u: u32,
        i: i32,
        f: f32,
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

    #[resource(group = 1, binding = 0)]
    static VALID_PRIMITIVES: StorageMut<Primitives>;

    #[resource(group = 1, binding = 1)]
    static VALID_GPU_DATA: StorageMut<GpuData>;

    #[resource(group = 1, binding = 2)]
    static VALID_ARRAY: StorageMut<[[Nested<vec3_f32>; 2]; 3]>;

    #[resource(group = 1, binding = 3)]
    static VALID_EMPTY_ARRAY: StorageMut<[u32; 0]>;

    #[resource(group = 1, binding = 4)]
    static VALID_SLICE: StorageMut<[u32]>;

    #[resource(group = 1, binding = 5)]
    static VALID_STRUCT_SLICE: StorageMut<[GpuData]>;

    #[resource(group = 1, binding = 6)]
    static VALID_ARRAY_SLICE: StorageMut<[[vec2_f32; 2]]>;

    #[resource(group = 1, binding = 7)]
    static VALID_SLICE_TAIL: StorageMut<Nested<Nested<[vec4_u32]>>>;

    type ValidAlias = StorageMut<Nested<[f32]>>;

    #[resource(group = 1, binding = 8)]
    static VALID_ALIAS: ValidAlias;

    struct Valid;

    impl Payload for Valid {
        type Value = ValidAlias;
    }

    #[resource(group = 1, binding = 9)]
    static VALID_PROJECTION: <Valid as Payload>::Value;

    mod nested {
        pub struct Data {
            pub value: i32,
        }
    }

    #[resource(group = 1, binding = 10)]
    static VALID_IMPLICIT_GPU: StorageMut<nested::Data>;

    #[resource(group = 1, binding = 11)]
    static VALID_TUPLE: StorageMut<(u32, (f32,), GpuData, ())>;

    #[resource(group = 1, binding = 12)]
    static VALID_NESTED_TUPLE: StorageMut<[Nested<(u32, f32)>; 2]>;

    #[resource(group = 1, binding = 13)]
    static VALID_UNIT: StorageMut<()>;

    #[resource(group = 1, binding = 14)]
    static VALID_TUPLE_SLICE: StorageMut<(u32, [f32])>;
}
