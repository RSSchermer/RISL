#![allow(dead_code)]

use risl::prelude::*;

#[shader_module]
mod shader {
    use risl::prelude::*;

    #[fragment]
    fn duplicate_interpolate_argument(
        #[location(0)]
        #[interpolate(perspective)]
        #[interpolate(linear, centroid)]
        //~^ ERROR: duplicate `interpolate` attribute definition
        value: f32,
    ) {
    }

    #[shader_io]
    struct InvalidInput {
        #[location(0)]
        #[interpolate(perspective)]
        #[interpolate(linear, centroid)]
        //~^ ERROR: duplicate `interpolate` attribute definition
        value: f32,
    }

    #[fragment]
    fn duplicate_interpolate_field(input: InvalidInput) {}
}
