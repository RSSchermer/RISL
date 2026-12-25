#![allow(non_camel_case_types)]

use risl_macros::impl_mat_mul;

use super::gpu;
use super::vector::{vec2_f32, vec3_f32, vec4_f32};

#[gpu]
#[derive(Clone, Copy, PartialEq, Debug, Default)]
#[repr(C)]
#[cfg_attr(rislc, rislc::primitive(mat2x2_f32))]
pub struct mat2x2_f32(pub vec2_f32, pub vec2_f32);

#[gpu]
#[derive(Clone, Copy, PartialEq, Debug, Default)]
#[repr(C)]
#[cfg_attr(rislc, rislc::primitive(mat2x3_f32))]
pub struct mat2x3_f32(pub vec3_f32, pub vec3_f32);

#[gpu]
#[derive(Clone, Copy, PartialEq, Debug, Default)]
#[repr(C)]
#[cfg_attr(rislc, rislc::primitive(mat2x4_f32))]
pub struct mat2x4_f32(pub vec4_f32, pub vec4_f32);

#[gpu]
#[derive(Clone, Copy, PartialEq, Debug, Default)]
#[repr(C)]
#[cfg_attr(rislc, rislc::primitive(mat3x2_f32))]
pub struct mat3x2_f32(pub vec2_f32, pub vec2_f32, pub vec2_f32);

#[gpu]
#[derive(Clone, Copy, PartialEq, Debug, Default)]
#[repr(C)]
#[cfg_attr(rislc, rislc::primitive(mat3x3_f32))]
pub struct mat3x3_f32(pub vec3_f32, pub vec3_f32, pub vec3_f32);

#[gpu]
#[derive(Clone, Copy, PartialEq, Debug, Default)]
#[repr(C)]
#[cfg_attr(rislc, rislc::primitive(mat3x4_f32))]
pub struct mat3x4_f32(pub vec4_f32, pub vec4_f32, pub vec4_f32);

#[gpu]
#[derive(Clone, Copy, PartialEq, Debug, Default)]
#[repr(C)]
#[cfg_attr(rislc, rislc::primitive(mat4x2_f32))]
pub struct mat4x2_f32(pub vec2_f32, pub vec2_f32, pub vec2_f32, pub vec2_f32);

#[gpu]
#[derive(Clone, Copy, PartialEq, Debug, Default)]
#[repr(C)]
#[cfg_attr(rislc, rislc::primitive(mat4x3_f32))]
pub struct mat4x3_f32(pub vec3_f32, pub vec3_f32, pub vec3_f32, pub vec3_f32);

#[gpu]
#[derive(Clone, Copy, PartialEq, Debug, Default)]
#[repr(C)]
#[cfg_attr(rislc, rislc::primitive(mat4x4_f32))]
pub struct mat4x4_f32(pub vec4_f32, pub vec4_f32, pub vec4_f32, pub vec4_f32);

impl_mat_mul!(mat<2, 2> * mat<2, 2>);
impl_mat_mul!(mat<2, 3> * mat<2, 2>);
impl_mat_mul!(mat<2, 4> * mat<2, 2>);

impl_mat_mul!(mat<3, 2> * mat<2, 3>);
impl_mat_mul!(mat<3, 3> * mat<2, 3>);
impl_mat_mul!(mat<3, 4> * mat<2, 3>);

impl_mat_mul!(mat<4, 2> * mat<2, 4>);
impl_mat_mul!(mat<4, 3> * mat<2, 4>);
impl_mat_mul!(mat<4, 4> * mat<2, 4>);

impl_mat_mul!(mat<2, 2> * mat<3, 2>);
impl_mat_mul!(mat<2, 3> * mat<3, 2>);
impl_mat_mul!(mat<2, 4> * mat<3, 2>);

impl_mat_mul!(mat<3, 2> * mat<3, 3>);
impl_mat_mul!(mat<3, 3> * mat<3, 3>);
impl_mat_mul!(mat<3, 4> * mat<3, 3>);

impl_mat_mul!(mat<4, 2> * mat<3, 4>);
impl_mat_mul!(mat<4, 3> * mat<3, 4>);
impl_mat_mul!(mat<4, 4> * mat<3, 4>);

impl_mat_mul!(mat<2, 2> * mat<4, 2>);
impl_mat_mul!(mat<2, 3> * mat<4, 2>);
impl_mat_mul!(mat<2, 4> * mat<4, 2>);

impl_mat_mul!(mat<3, 2> * mat<4, 3>);
impl_mat_mul!(mat<3, 3> * mat<4, 3>);
impl_mat_mul!(mat<3, 4> * mat<4, 3>);

impl_mat_mul!(mat<4, 2> * mat<4, 4>);
impl_mat_mul!(mat<4, 3> * mat<4, 4>);
impl_mat_mul!(mat<4, 4> * mat<4, 4>);

impl_mat_mul!(mat<2, 2> * vec<2>);
impl_mat_mul!(mat<2, 3> * vec<2>);
impl_mat_mul!(mat<2, 4> * vec<2>);

impl_mat_mul!(mat<3, 2> * vec<3>);
impl_mat_mul!(mat<3, 3> * vec<3>);
impl_mat_mul!(mat<3, 4> * vec<3>);

impl_mat_mul!(mat<4, 2> * vec<4>);
impl_mat_mul!(mat<4, 3> * vec<4>);
impl_mat_mul!(mat<4, 4> * vec<4>);

impl_mat_mul!(vec<2> * mat<2, 2>);
impl_mat_mul!(vec<2> * mat<3, 2>);
impl_mat_mul!(vec<2> * mat<4, 2>);

impl_mat_mul!(vec<3> * mat<2, 3>);
impl_mat_mul!(vec<3> * mat<3, 3>);
impl_mat_mul!(vec<3> * mat<4, 3>);

impl_mat_mul!(vec<4> * mat<2, 4>);
impl_mat_mul!(vec<4> * mat<3, 4>);
impl_mat_mul!(vec<4> * mat<4, 4>);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_mat_mat_mul() {
        let a = mat2x2_f32(vec2_f32(1.0, 2.0), vec2_f32(3.0, 4.0));
        let b = mat3x2_f32(vec2_f32(1.0, 2.0), vec2_f32(3.0, 4.0), vec2_f32(5.0, 6.0));

        let product = a * b;

        assert_eq!(
            product,
            mat3x2_f32(
                vec2_f32(7.0, 10.0),
                vec2_f32(15.0, 22.0),
                vec2_f32(23.0, 34.0)
            )
        );
    }

    #[test]
    fn test_mat_vec_mul() {
        let a = mat2x3_f32(vec3_f32(1.0, 2.0, 3.0), vec3_f32(4.0, 5.0, 6.0));
        let b = vec2_f32(1.0, 2.0);

        let product = a * b;

        assert_eq!(product, vec3_f32(9.0, 12.0, 15.0));
    }

    #[test]
    fn test_vec_mat_mul() {
        let a = vec2_f32(1.0, 2.0);
        let b = mat3x2_f32(vec2_f32(1.0, 2.0), vec2_f32(3.0, 4.0), vec2_f32(5.0, 6.0));

        let product = a * b;

        assert_eq!(product, vec3_f32(5.0, 11.0, 17.0));
    }
}
