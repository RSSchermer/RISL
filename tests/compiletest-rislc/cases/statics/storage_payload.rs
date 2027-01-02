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
    static BOOL: Storage<bool>;
    //~^ ERROR: the payload type of a `Storage` resource must be Storage-compatible

    #[resource(group = 0, binding = 1)]
    static USIZE: Storage<usize>;
    //~^ ERROR: the payload type of a `Storage` resource must be Storage-compatible

    #[resource(group = 0, binding = 2)]
    static ISIZE: Storage<isize>;
    //~^ ERROR: the payload type of a `Storage` resource must be Storage-compatible

    #[resource(group = 0, binding = 3)]
    static U8: Storage<u8>;
    //~^ ERROR: the payload type of a `Storage` resource must be Storage-compatible

    #[resource(group = 0, binding = 4)]
    static U64: Storage<u64>;
    //~^ ERROR: the payload type of a `Storage` resource must be Storage-compatible

    #[resource(group = 0, binding = 5)]
    static F64: Storage<f64>;
    //~^ ERROR: the payload type of a `Storage` resource must be Storage-compatible

    #[resource(group = 0, binding = 6)]
    static ARRAY: Storage<[[bool; 2]; 3]>;
    //~^ ERROR: the payload type of a `Storage` resource must be Storage-compatible

    #[resource(group = 0, binding = 7)]
    static EMPTY_ARRAY: Storage<[bool; 0]>;
    //~^ ERROR: the payload type of a `Storage` resource must be Storage-compatible

    #[resource(group = 0, binding = 8)]
    static BOOL_SLICE: Storage<[bool]>;
    //~^ ERROR: the payload type of a `Storage` resource must be Storage-compatible

    #[resource(group = 0, binding = 9)]
    static USIZE_SLICE: Storage<[usize]>;
    //~^ ERROR: the payload type of a `Storage` resource must be Storage-compatible

    #[resource(group = 0, binding = 10)]
    static ISIZE_SLICE: Storage<[isize]>;
    //~^ ERROR: the payload type of a `Storage` resource must be Storage-compatible

    struct Nested<T: ?Sized> {
        count: u32,
        values: T,
    }

    struct Inner {
        index: usize,
    }

    #[resource(group = 0, binding = 11)]
    static NESTED: Storage<Nested<[Inner; 2]>>;
    //~^ ERROR: the payload type of a `Storage` resource must be Storage-compatible

    #[resource(group = 0, binding = 12)]
    static SLICE_TAIL: Storage<Nested<[bool]>>;
    //~^ ERROR: the payload type of a `Storage` resource must be Storage-compatible

    #[resource(group = 0, binding = 13)]
    static STRUCT_SLICE: Storage<[InvalidGpuData]>;
    //~^ ERROR: the payload type of a `Storage` resource must be Storage-compatible

    #[resource(group = 0, binding = 14)]
    static CPU_ONLY: Storage<CpuOnly>;
    //~^ ERROR: the payload type of a `Storage` resource must be Storage-compatible

    enum Enum {
        Value(u32),
    }

    #[resource(group = 0, binding = 15)]
    static ENUM: Storage<Enum>;
    //~^ ERROR: the payload type of a `Storage` resource must be Storage-compatible

    #[resource(group = 0, binding = 16)]
    static TUPLE: Storage<(u32, (f32, bool))>;
    //~^ ERROR: the payload type of a `Storage` resource must be Storage-compatible

    #[resource(group = 0, binding = 17)]
    static REFERENCE: Storage<&'static u32>;
    //~^ ERROR: the payload type of a `Storage` resource must be Storage-compatible

    #[resource(group = 0, binding = 18)]
    static SLICE_REFERENCE: Storage<&'static [u32]>;
    //~^ ERROR: the payload type of a `Storage` resource must be Storage-compatible

    #[resource(group = 0, binding = 19)]
    static FUNCTION_POINTER: Storage<fn()>;
    //~^ ERROR: the payload type of a `Storage` resource must be Storage-compatible

    type InvalidAlias = Storage<Nested<[isize]>>;

    #[resource(group = 0, binding = 20)]
    static ALIAS: InvalidAlias;
    //~^ ERROR: the payload type of a `Storage` resource must be Storage-compatible

    trait Payload {
        type Value;
    }

    struct Invalid;

    impl Payload for Invalid {
        type Value = Storage<[bool]>;
    }

    #[resource(group = 0, binding = 21)]
    static PROJECTION: <Invalid as Payload>::Value;
    //~^ ERROR: the payload type of a `Storage` resource must be Storage-compatible

    #[resource(group = 0, binding = 22)]
    static TUPLE_STRUCT: Storage<(u32, CpuOnly)>;
    //~^ ERROR: the payload type of a `Storage` resource must be Storage-compatible

    #[resource(group = 0, binding = 23)]
    static TUPLE_SLICE: Storage<(u32, [bool])>;
    //~^ ERROR: the payload type of a `Storage` resource must be Storage-compatible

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
    static VALID_PRIMITIVES: Storage<Primitives>;

    #[resource(group = 1, binding = 1)]
    static VALID_GPU_DATA: Storage<GpuData>;

    #[resource(group = 1, binding = 2)]
    static VALID_ARRAY: Storage<[[Nested<vec3_f32>; 2]; 3]>;

    #[resource(group = 1, binding = 3)]
    static VALID_EMPTY_ARRAY: Storage<[u32; 0]>;

    #[resource(group = 1, binding = 4)]
    static VALID_SLICE: Storage<[u32]>;

    #[resource(group = 1, binding = 5)]
    static VALID_STRUCT_SLICE: Storage<[GpuData]>;

    #[resource(group = 1, binding = 6)]
    static VALID_ARRAY_SLICE: Storage<[[vec2_f32; 2]]>;

    #[resource(group = 1, binding = 7)]
    static VALID_SLICE_TAIL: Storage<Nested<Nested<[vec4_u32]>>>;

    type ValidAlias = Storage<Nested<[f32]>>;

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
    static VALID_IMPLICIT_GPU: Storage<nested::Data>;

    #[resource(group = 1, binding = 11)]
    static VALID_TUPLE: Storage<(u32, (f32,), GpuData, ())>;

    #[resource(group = 1, binding = 12)]
    static VALID_NESTED_TUPLE: Storage<[Nested<(u32, f32)>; 2]>;

    #[resource(group = 1, binding = 13)]
    static VALID_UNIT: Storage<()>;

    #[resource(group = 1, binding = 14)]
    static VALID_TUPLE_SLICE: Storage<(u32, [f32])>;
}
