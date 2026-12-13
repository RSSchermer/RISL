#![cfg(feature = "test_array_into_iter_clone")]

// u32 exercises the direct value argument of array_iter_put.
mod direct {
    use std::error::Error;

    use behavioral_tests_macros::test_runner;
    use empa::abi;
    use futures::FutureExt;
    use risl::gpu;

    const NONE: u32 = u32::MAX;

    #[derive(Copy, Clone, abi::Sized, PartialEq, Default, Debug)]
    #[gpu]
    struct Results {
        original_len: u32,
        cloned_len: u32,
        cloned_slice_len: u32,
        cloned_slice: [u32; 4],
        original_values: [u32; 4],
        cloned_values: [u32; 4],
    }

    test_runner! {
        name: Runner,
        inputs: {
            VALUES: [u32; 4] as Storage<[u32; 4]>,
            FRONT: u32 as Uniform<u32>,
            BACK: u32 as Uniform<u32>,
        },
        result: Results,
        shader: {
            let mut iter = IntoIterator::into_iter(*VALUES.as_ref());

            for _ in 0..*FRONT {
                iter.next();
            }

            for _ in 0..*BACK {
                iter.next_back();
            }

            let mut cloned = iter.clone();
            let original_len = iter.len() as u32;
            let cloned_len = cloned.len() as u32;
            let cloned_slice_len = cloned.as_slice().len() as u32;
            let mut cloned_slice = [NONE; 4];

            let mut i = 0;

            for value in cloned.as_slice() {
                unsafe {
                    *cloned_slice.get_unchecked_mut(i) = *value;
                }

                i += 1;
            }

            let mut original_values = [NONE; 4];
            let mut cloned_values = [NONE; 4];

            for i in 0..4 {
                unsafe {
                    *original_values.get_unchecked_mut(i) = iter.next().unwrap_or(NONE);
                    *cloned_values.get_unchecked_mut(i) = cloned.next().unwrap_or(NONE);
                }
            }

            unsafe {
                *RESULT.as_mut_unchecked() = Results {
                    original_len,
                    cloned_len,
                    cloned_slice_len,
                    cloned_slice,
                    original_values,
                    cloned_values,
                };
            }
        },
    }

    async fn run() -> Result<(), Box<dyn Error>> {
        let runner = Runner::init().await?;
        let values = [10, 20, 30, 40];

        assert_eq!(
            runner.run(values, 1, 1).await?,
            Results {
                original_len: 2,
                cloned_len: 2,
                cloned_slice_len: 2,
                cloned_slice: [20, 30, NONE, NONE],
                original_values: [20, 30, NONE, NONE],
                cloned_values: [20, 30, NONE, NONE],
            }
        );
        assert_eq!(
            runner.run(values, 2, 2).await?,
            Results {
                original_len: 0,
                cloned_len: 0,
                cloned_slice_len: 0,
                cloned_slice: [NONE; 4],
                original_values: [NONE; 4],
                cloned_values: [NONE; 4],
            }
        );

        Ok(())
    }

    #[test]
    fn test() {
        pollster::block_on(run().map(|res| res.unwrap()));
    }
}

mod indirect {
    use std::error::Error;

    use behavioral_tests_macros::test_runner;
    use empa::abi;
    use futures::FutureExt;
    use risl::gpu;

    const NONE: [u32; 8] = [u32::MAX; 8];

    #[gpu]
    struct Item {
        a: u32,
        b: u32,
        c: u32,
        d: u32,
        e: u32,
        f: u32,
        g: u32,
        h: u32,
    }

    #[gpu]
    impl Clone for Item {
        fn clone(&self) -> Self {
            Item {
                a: self.a + 100,
                b: self.b,
                c: self.c,
                d: self.d,
                e: self.e,
                f: self.f,
                g: self.g,
                h: self.h,
            }
        }
    }

    #[gpu]
    fn item(value: u32) -> Item {
        Item {
            a: value,
            b: value + 1,
            c: value + 2,
            d: value + 3,
            e: value + 4,
            f: value + 5,
            g: value + 6,
            h: value + 7,
        }
    }

    #[gpu]
    fn fields(item: &Item) -> [u32; 8] {
        [
            item.a, item.b, item.c, item.d, item.e, item.f, item.g, item.h,
        ]
    }

    #[derive(Copy, Clone, abi::Sized, PartialEq, Default, Debug)]
    #[gpu]
    struct Results {
        original_len: u32,
        cloned_len: u32,
        cloned_slice_len: u32,
        cloned_slice: [[u32; 8]; 4],
        original_values: [[u32; 8]; 4],
        cloned_values: [[u32; 8]; 4],
    }

    test_runner! {
        name: Runner,
        inputs: {
            VALUES: [u32; 4] as Storage<[u32; 4]>,
            FRONT: u32 as Uniform<u32>,
            BACK: u32 as Uniform<u32>,
        },
        result: Results,
        shader: {
            let [a, b, c, d] = *VALUES.as_ref();
            let mut iter = IntoIterator::into_iter([item(a), item(b), item(c), item(d)]);

            for _ in 0..*FRONT {
                iter.next();
            }

            for _ in 0..*BACK {
                iter.next_back();
            }

            let mut cloned = iter.clone();
            let original_len = iter.len() as u32;
            let cloned_len = cloned.len() as u32;
            let cloned_slice_len = cloned.as_slice().len() as u32;
            let mut cloned_slice = [NONE; 4];

            let mut i = 0;

            for value in cloned.as_slice() {
                unsafe {
                    *cloned_slice.get_unchecked_mut(i) = fields(value);
                }

                i += 1;
            }

            let mut original_values = [NONE; 4];
            let mut cloned_values = [NONE; 4];

            for i in 0..4 {
                unsafe {
                    *original_values.get_unchecked_mut(i) =
                        iter.next().map(|value| fields(&value)).unwrap_or(NONE);
                    *cloned_values.get_unchecked_mut(i) =
                        cloned.next().map(|value| fields(&value)).unwrap_or(NONE);
                }
            }

            unsafe {
                *RESULT.as_mut_unchecked() = Results {
                    original_len,
                    cloned_len,
                    cloned_slice_len,
                    cloned_slice,
                    original_values,
                    cloned_values,
                };
            }
        },
    }

    async fn run() -> Result<(), Box<dyn Error>> {
        let runner = Runner::init().await?;
        let values = [10, 20, 30, 40];
        let b = [20, 21, 22, 23, 24, 25, 26, 27];
        let c = [30, 31, 32, 33, 34, 35, 36, 37];
        let cloned_b = [120, 21, 22, 23, 24, 25, 26, 27];
        let cloned_c = [130, 31, 32, 33, 34, 35, 36, 37];

        assert_eq!(
            runner.run(values, 1, 1).await?,
            Results {
                original_len: 2,
                cloned_len: 2,
                cloned_slice_len: 2,
                cloned_slice: [cloned_b, cloned_c, NONE, NONE],
                original_values: [b, c, NONE, NONE],
                cloned_values: [cloned_b, cloned_c, NONE, NONE],
            }
        );
        assert_eq!(
            runner.run(values, 2, 2).await?,
            Results {
                original_len: 0,
                cloned_len: 0,
                cloned_slice_len: 0,
                cloned_slice: [NONE; 4],
                original_values: [NONE; 4],
                cloned_values: [NONE; 4],
            }
        );

        Ok(())
    }

    #[test]
    fn test() {
        pollster::block_on(run().map(|res| res.unwrap()));
    }
}
