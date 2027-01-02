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
    static BOOL: Uniform<bool>;
    //~^ ERROR: the payload type of a `Uniform` resource must be Uniform-compatible

    #[resource(group = 0, binding = 1)]
    static USIZE: Uniform<usize>;
    //~^ ERROR: the payload type of a `Uniform` resource must be Uniform-compatible

    #[resource(group = 0, binding = 2)]
    static ISIZE: Uniform<isize>;
    //~^ ERROR: the payload type of a `Uniform` resource must be Uniform-compatible

    #[resource(group = 0, binding = 3)]
    static U8: Uniform<u8>;
    //~^ ERROR: the payload type of a `Uniform` resource must be Uniform-compatible

    #[resource(group = 0, binding = 4)]
    static U64: Uniform<u64>;
    //~^ ERROR: the payload type of a `Uniform` resource must be Uniform-compatible

    #[resource(group = 0, binding = 5)]
    static F64: Uniform<f64>;
    //~^ ERROR: the payload type of a `Uniform` resource must be Uniform-compatible

    #[resource(group = 0, binding = 6)]
    static ARRAY: Uniform<[[bool; 2]; 3]>;
    //~^ ERROR: the payload type of a `Uniform` resource must be Uniform-compatible

    #[resource(group = 0, binding = 7)]
    static EMPTY_ARRAY: Uniform<[bool; 0]>;
    //~^ ERROR: the payload type of a `Uniform` resource must be Uniform-compatible

    struct Nested<T> {
        values: [T; 2],
    }

    struct Inner {
        index: usize,
    }

    #[resource(group = 0, binding = 8)]
    static NESTED: Uniform<Nested<Inner>>;
    //~^ ERROR: the payload type of a `Uniform` resource must be Uniform-compatible

    #[resource(group = 0, binding = 9)]
    static CPU_ONLY: Uniform<CpuOnly>;
    //~^ ERROR: the payload type of a `Uniform` resource must be Uniform-compatible

    #[resource(group = 0, binding = 10)]
    static INVALID_GPU_DATA: Uniform<InvalidGpuData>;
    //~^ ERROR: the payload type of a `Uniform` resource must be Uniform-compatible

    enum Enum {
        Value(u32),
    }

    #[resource(group = 0, binding = 11)]
    static ENUM: Uniform<Enum>;
    //~^ ERROR: the payload type of a `Uniform` resource must be Uniform-compatible

    #[resource(group = 0, binding = 12)]
    static TUPLE: Uniform<(u32, (f32, bool))>;
    //~^ ERROR: the payload type of a `Uniform` resource must be Uniform-compatible

    #[resource(group = 0, binding = 13)]
    static REFERENCE: Uniform<&'static u32>;
    //~^ ERROR: the payload type of a `Uniform` resource must be Uniform-compatible

    #[resource(group = 0, binding = 14)]
    static SLICE_REFERENCE: Uniform<&'static [u32]>;
    //~^ ERROR: the payload type of a `Uniform` resource must be Uniform-compatible

    #[resource(group = 0, binding = 15)]
    static FUNCTION_POINTER: Uniform<fn()>;
    //~^ ERROR: the payload type of a `Uniform` resource must be Uniform-compatible

    type InvalidAlias = Uniform<Nested<bool>>;

    #[resource(group = 0, binding = 16)]
    static ALIAS: InvalidAlias;
    //~^ ERROR: the payload type of a `Uniform` resource must be Uniform-compatible

    trait Payload {
        type Value;
    }

    struct Invalid;

    impl Payload for Invalid {
        type Value = Uniform<bool>;
    }

    #[resource(group = 0, binding = 17)]
    static PROJECTION: <Invalid as Payload>::Value;
    //~^ ERROR: the payload type of a `Uniform` resource must be Uniform-compatible

    #[resource(group = 0, binding = 18)]
    static TUPLE_STRUCT: Uniform<(u32, CpuOnly)>;
    //~^ ERROR: the payload type of a `Uniform` resource must be Uniform-compatible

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
    static VALID_PRIMITIVES: Uniform<Primitives>;

    #[resource(group = 1, binding = 1)]
    static VALID_GPU_DATA: Uniform<GpuData>;

    #[resource(group = 1, binding = 2)]
    static VALID_ARRAY: Uniform<[[Nested<vec3_f32>; 2]; 3]>;

    #[resource(group = 1, binding = 3)]
    static VALID_EMPTY_ARRAY: Uniform<[u32; 0]>;

    type ValidAlias = Uniform<Nested<f32>>;

    #[resource(group = 1, binding = 4)]
    static VALID_ALIAS: ValidAlias;

    struct Valid;

    impl Payload for Valid {
        type Value = ValidAlias;
    }

    #[resource(group = 1, binding = 5)]
    static VALID_PROJECTION: <Valid as Payload>::Value;

    mod nested {
        pub struct Data {
            pub value: i32,
        }
    }

    #[resource(group = 1, binding = 6)]
    static VALID_IMPLICIT_GPU: Uniform<nested::Data>;

    #[resource(group = 1, binding = 7)]
    static VALID_TUPLE: Uniform<(u32, (f32,), GpuData, ())>;

    #[resource(group = 1, binding = 8)]
    static VALID_NESTED_TUPLE: Uniform<[Nested<(u32, f32)>; 2]>;

    #[resource(group = 1, binding = 9)]
    static VALID_UNIT: Uniform<()>;
}
