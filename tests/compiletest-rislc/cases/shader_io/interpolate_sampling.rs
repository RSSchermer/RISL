#![allow(dead_code)]

use risl::prelude::*;

#[shader_module]
mod shader {
    use risl::prelude::*;

    #[fragment]
    fn invalid_interpolated_arguments(
        #[location(0)]
        #[interpolate(perspective, first)]
        //~^ ERROR: the `perspective` interpolation type requires sampling mode `center`, `centroid`, or `sample`
        perspective_first: f32,
        #[location(1)]
        #[interpolate(perspective, either)]
        //~^ ERROR: the `perspective` interpolation type requires sampling mode `center`, `centroid`, or `sample`
        perspective_either: f32,
        #[location(2)]
        #[interpolate(linear, first)]
        //~^ ERROR: the `linear` interpolation type requires sampling mode `center`, `centroid`, or `sample`
        linear_first: f32,
        #[location(3)]
        #[interpolate(linear, either)]
        //~^ ERROR: the `linear` interpolation type requires sampling mode `center`, `centroid`, or `sample`
        linear_either: f32,
        #[location(4)]
        #[interpolate(flat, center)]
        //~^ ERROR: the `flat` interpolation type requires sampling mode `first` or `either`
        flat_center: f32,
        #[location(5)]
        #[interpolate(flat, centroid)]
        //~^ ERROR: the `flat` interpolation type requires sampling mode `first` or `either`
        flat_centroid: f32,
        #[location(6)]
        #[interpolate(flat, sample)]
        //~^ ERROR: the `flat` interpolation type requires sampling mode `first` or `either`
        flat_sample: f32,
    ) {
    }

    #[shader_io]
    struct InvalidInput {
        #[location(0)]
        #[interpolate(perspective, first)]
        //~^ ERROR: the `perspective` interpolation type requires sampling mode `center`, `centroid`, or `sample`
        perspective_first: f32,
        #[location(1)]
        #[interpolate(perspective, either)]
        //~^ ERROR: the `perspective` interpolation type requires sampling mode `center`, `centroid`, or `sample`
        perspective_either: f32,
        #[location(2)]
        #[interpolate(linear, first)]
        //~^ ERROR: the `linear` interpolation type requires sampling mode `center`, `centroid`, or `sample`
        linear_first: f32,
        #[location(3)]
        #[interpolate(linear, either)]
        //~^ ERROR: the `linear` interpolation type requires sampling mode `center`, `centroid`, or `sample`
        linear_either: f32,
        #[location(4)]
        #[interpolate(flat, center)]
        //~^ ERROR: the `flat` interpolation type requires sampling mode `first` or `either`
        flat_center: f32,
        #[location(5)]
        #[interpolate(flat, centroid)]
        //~^ ERROR: the `flat` interpolation type requires sampling mode `first` or `either`
        flat_centroid: f32,
        #[location(6)]
        #[interpolate(flat, sample)]
        //~^ ERROR: the `flat` interpolation type requires sampling mode `first` or `either`
        flat_sample: f32,
    }

    #[fragment]
    fn invalid_interpolated_struct(input: InvalidInput) {}

    #[fragment]
    fn valid_interpolated_arguments(
        #[location(0)]
        #[interpolate(perspective, center)]
        perspective_center: f32,
        #[location(1)]
        #[interpolate(perspective, centroid)]
        perspective_centroid: f32,
        #[location(2)]
        #[interpolate(perspective, sample)]
        perspective_sample: f32,
        #[location(3)]
        #[interpolate(linear, center)]
        linear_center: f32,
        #[location(4)]
        #[interpolate(linear, centroid)]
        linear_centroid: f32,
        #[location(5)]
        #[interpolate(linear, sample)]
        linear_sample: f32,
        #[location(6)]
        #[interpolate(flat, first)]
        flat_first: f32,
        #[location(7)]
        #[interpolate(flat, either)]
        flat_either: f32,
        #[location(8)]
        #[interpolate(perspective)]
        perspective_default: f32,
        #[location(9)]
        #[interpolate(linear)]
        linear_default: f32,
        #[location(10)]
        #[interpolate(flat)]
        flat_default: f32,
    ) {
    }

    #[shader_io]
    struct ValidInput {
        #[location(0)]
        #[interpolate(perspective, center)]
        perspective_center: f32,
        #[location(1)]
        #[interpolate(perspective, centroid)]
        perspective_centroid: f32,
        #[location(2)]
        #[interpolate(perspective, sample)]
        perspective_sample: f32,
        #[location(3)]
        #[interpolate(linear, center)]
        linear_center: f32,
        #[location(4)]
        #[interpolate(linear, centroid)]
        linear_centroid: f32,
        #[location(5)]
        #[interpolate(linear, sample)]
        linear_sample: f32,
        #[location(6)]
        #[interpolate(flat, first)]
        flat_first: f32,
        #[location(7)]
        #[interpolate(flat, either)]
        flat_either: f32,
        #[location(8)]
        #[interpolate(perspective)]
        perspective_default: f32,
        #[location(9)]
        #[interpolate(linear)]
        linear_default: f32,
        #[location(10)]
        #[interpolate(flat)]
        flat_default: f32,
    }

    #[fragment]
    fn valid_interpolated_struct(input: ValidInput) {}
}
