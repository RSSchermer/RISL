#![cfg(feature = "test_adt_struct_zero_sized_field")]

use risl::gpu;

#[gpu]
struct Marker {
    inner: (),
}

#[gpu]
fn visit_inner(_inner: &(), calls: &mut u32) {
    *calls += 1;
}

#[gpu]
fn visit(marker: &Marker, calls: &mut u32) {
    visit_inner(&marker.inner, calls);
}

mod scalar {
    use std::error::Error;

    use behavioral_tests_macros::test_runner;
    use empa::abi;
    use futures::FutureExt;

    use super::*;

    #[gpu]
    struct Value {
        value: u32,
        marker: Marker,
    }

    #[derive(Copy, Clone, abi::Sized, PartialEq, Default, Debug)]
    #[gpu]
    struct Results {
        value: u32,
        calls: u32,
    }

    test_runner! {
        name: Runner,
        inputs: {
            VALUE: u32 as Uniform<u32>,
        },
        result: Results,
        shader: {
            let value = Value {
                value: *VALUE,
                marker: Marker { inner: () },
            };
            let mut calls = 0;

            visit(&value.marker, &mut calls);

            unsafe {
                *RESULT.as_mut_unchecked() = Results {
                    value: value.value,
                    calls,
                };
            }
        },
    }

    async fn run() -> Result<(), Box<dyn Error>> {
        let runner = Runner::init().await?;

        // Borrowing an erased nested field preserves both the scalar and the call's effect.
        assert_eq!(runner.run(7).await?, Results { value: 7, calls: 1 });

        Ok(())
    }

    #[test]
    fn test() {
        pollster::block_on(run().map(|res| res.unwrap()));
    }
}

mod scalar_pair {
    use std::error::Error;

    use behavioral_tests_macros::test_runner;
    use empa::abi;
    use futures::FutureExt;

    use super::*;

    #[gpu]
    struct Value {
        first: u32,
        marker: Marker,
        second: u32,
    }

    #[derive(Copy, Clone, abi::Sized, PartialEq, Default, Debug)]
    #[gpu]
    struct Results {
        first: u32,
        second: u32,
        calls: u32,
    }

    test_runner! {
        name: Runner,
        inputs: {
            FIRST: u32 as Uniform<u32>,
            SECOND: u32 as Uniform<u32>,
        },
        result: Results,
        shader: {
            let value = Value {
                first: *FIRST,
                marker: Marker { inner: () },
                second: *SECOND,
            };
            let mut calls = 0;

            visit(&value.marker, &mut calls);

            unsafe {
                *RESULT.as_mut_unchecked() = Results {
                    first: value.first,
                    second: value.second,
                    calls,
                };
            }
        },
    }

    async fn run() -> Result<(), Box<dyn Error>> {
        let runner = Runner::init().await?;

        // The zero-sized middle field must not shift either nonzero field's SLIR index.
        assert_eq!(
            runner.run(11, 37).await?,
            Results {
                first: 11,
                second: 37,
                calls: 1,
            }
        );

        Ok(())
    }

    #[test]
    fn test() {
        pollster::block_on(run().map(|res| res.unwrap()));
    }
}
