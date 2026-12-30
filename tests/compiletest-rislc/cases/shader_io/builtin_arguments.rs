#![allow(dead_code)]

use risl::prelude::*;

#[shader_module]
mod shader {
    use risl::prelude::*;

    #[compute]
    fn invalid_builtin_arguments(
        #[builtin()]
        //~^ ERROR: the `builtin` attribute expects one argument
        missing_argument: u32,
        #[builtin(local_invocation_index, global_invocation_id)]
        //~^ ERROR: the `builtin` attribute expects one argument
        multiple_arguments: u32,
        #[builtin(unknown_builtin)]
        //~^ ERROR: expected an identifier for a builtin name token
        unknown_name: u32,
        #[builtin(0)]
        //~^ ERROR: expected an identifier for a builtin name token
        integer_argument: u32,
        #[builtin("position")]
        //~^ ERROR: expected an identifier for a builtin name token
        string_argument: vec4_f32,
    ) {
    }

    #[shader_io]
    struct InvalidInput {
        #[builtin()]
        //~^ ERROR: the `builtin` attribute expects one argument
        missing_argument: u32,

        #[builtin(local_invocation_index, global_invocation_id)]
        //~^ ERROR: the `builtin` attribute expects one argument
        multiple_arguments: u32,

        #[builtin(unknown_builtin)]
        //~^ ERROR: expected an identifier for a builtin name token
        unknown_name: u32,

        #[builtin(0)]
        //~^ ERROR: expected an identifier for a builtin name token
        integer_argument: u32,

        #[builtin("position")]
        //~^ ERROR: expected an identifier for a builtin name token
        string_argument: vec4_f32,
    }

    #[compute]
    fn invalid_builtin_struct(input: InvalidInput) {}

    #[compute]
    fn valid_builtin_arguments(
        #[builtin(local_invocation_index)] local_index: u32,
        #[builtin(global_invocation_id)] global_id: vec3_u32,
    ) {
    }

    #[shader_io]
    struct ValidInput {
        #[builtin(local_invocation_index)]
        local_index: u32,
        #[builtin(global_invocation_id)]
        global_id: vec3_u32,
    }

    #[compute]
    fn valid_builtin_struct(input: ValidInput) {}
}
