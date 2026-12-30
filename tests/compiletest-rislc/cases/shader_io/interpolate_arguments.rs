#![allow(dead_code)]

use risl::prelude::*;

#[shader_module]
mod shader {
    use risl::prelude::*;

    #[fragment]
    fn invalid_interpolated_arguments(
        #[location(0)]
        #[interpolate()]
        //~^ ERROR: the `interpolate` attribute expects at least one and at most two arguments
        missing_argument: f32,
        #[location(1)]
        #[interpolate(perspective, center, sample)]
        //~^ ERROR: the `interpolate` attribute expects at least one and at most two arguments
        too_many_arguments: f32,
        #[location(2)]
        #[interpolate(smooth)]
        //~^ ERROR: expected an identifier for an interpolation type name token
        unknown_type: f32,
        #[location(3)]
        #[interpolate(perspective, pixel)]
        //~^ ERROR: expected an identifier for an interpolation sampling name token
        unknown_sampling: f32,
        #[location(4)]
        #[interpolate(0)]
        //~^ ERROR: expected an identifier for an interpolation type name token
        non_identifier_type: f32,
        #[location(5)]
        #[interpolate(perspective, "center")]
        //~^ ERROR: expected an identifier for an interpolation sampling name token
        non_identifier_sampling: f32,
    ) {
    }

    #[shader_io]
    struct InvalidInput {
        #[location(0)]
        #[interpolate()]
        //~^ ERROR: the `interpolate` attribute expects at least one and at most two arguments
        missing_argument: f32,

        #[location(1)]
        #[interpolate(perspective, center, sample)]
        //~^ ERROR: the `interpolate` attribute expects at least one and at most two arguments
        too_many_arguments: f32,

        #[location(2)]
        #[interpolate(smooth)]
        //~^ ERROR: expected an identifier for an interpolation type name token
        unknown_type: f32,

        #[location(3)]
        #[interpolate(perspective, pixel)]
        //~^ ERROR: expected an identifier for an interpolation sampling name token
        unknown_sampling: f32,

        #[location(4)]
        #[interpolate(0)]
        //~^ ERROR: expected an identifier for an interpolation type name token
        non_identifier_type: f32,

        #[location(5)]
        #[interpolate(perspective, "center")]
        //~^ ERROR: expected an identifier for an interpolation sampling name token
        non_identifier_sampling: f32,
    }

    #[fragment]
    fn invalid_interpolated_struct(input: InvalidInput) {}

    #[fragment]
    fn valid_interpolated_arguments(
        #[location(0)]
        #[interpolate(perspective)]
        perspective_default: f32,
        #[location(1)]
        #[interpolate(linear, center)]
        linear_center: f32,
        #[location(2)]
        #[interpolate(perspective, centroid)]
        perspective_centroid: f32,
        #[location(3)]
        #[interpolate(linear, sample)]
        linear_sample: f32,
        #[location(4)]
        #[interpolate(flat, first)]
        flat_first: f32,
        #[location(5)]
        #[interpolate(flat, either)]
        flat_either: f32,
    ) {
    }

    #[shader_io]
    struct ValidInput {
        #[location(0)]
        #[interpolate(perspective)]
        perspective_default: f32,
        #[location(1)]
        #[interpolate(linear, center)]
        linear_center: f32,
        #[location(2)]
        #[interpolate(perspective, centroid)]
        perspective_centroid: f32,
        #[location(3)]
        #[interpolate(linear, sample)]
        linear_sample: f32,
        #[location(4)]
        #[interpolate(flat, first)]
        flat_first: f32,
        #[location(5)]
        #[interpolate(flat, either)]
        flat_either: f32,
    }

    #[fragment]
    fn valid_interpolated_struct(input: ValidInput) {}
}
