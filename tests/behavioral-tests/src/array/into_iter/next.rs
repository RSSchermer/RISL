#![cfg(feature = "test_array_into_iter_next")]

mod direct {
    use std::error::Error;

    use behavioral_tests_macros::test_runner;
    use futures::FutureExt;

    const NONE: u32 = u32::MAX;

    test_runner! {
        name: Runner,
        inputs: {
            VALUES: [u32; 3] as Storage<[u32; 3]>,
            PRECONSUME_BACK: u32 as Uniform<u32>,
        },
        result: [u32; 5],
        shader: {
            let mut iter = IntoIterator::into_iter(*VALUES.as_ref());

            let mut i = 0;

            while i < *PRECONSUME_BACK {
                iter.next_back();
                i += 1;
            }

            unsafe {
                let result = RESULT.as_mut_unchecked();

                let mut i = 0;

                while i < 5 {
                    *result.get_unchecked_mut(i) = iter.next().unwrap_or(NONE);
                    i += 1;
                }
            }
        },
    }

    async fn run() -> Result<(), Box<dyn Error>> {
        let runner = Runner::init().await?;

        assert_eq!(runner.run([10, 20, 30], 0).await?, [10, 20, 30, NONE, NONE]);
        assert_eq!(
            runner.run([10, 20, 30], 2).await?,
            [10, NONE, NONE, NONE, NONE]
        );
        assert_eq!(runner.run([10, 20, 30], 3).await?, [NONE; 5]);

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
    use futures::FutureExt;
    use risl::gpu;

    const NONE: [u32; 8] = [u32::MAX; 8];

    // Non-Copy aggregate: extracting an item uses an indirect return ABI.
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

    test_runner! {
        name: Runner,
        inputs: {
            VALUES: [u32; 3] as Storage<[u32; 3]>,
            PRECONSUME_BACK: u32 as Uniform<u32>,
        },
        result: [[u32; 8]; 5],
        shader: {
            let [a, b, c] = *VALUES.as_ref();
            let mut iter = IntoIterator::into_iter([item(a), item(b), item(c)]);

            let mut i = 0;

            while i < *PRECONSUME_BACK {
                iter.next_back();
                i += 1;
            }

            unsafe {
                let result = RESULT.as_mut_unchecked();
                let mut i = 0;

                while i < 5 {
                    *result.get_unchecked_mut(i) = iter.next().map(|v| {
                        [v.a, v.b, v.c, v.d, v.e, v.f, v.g, v.h]
                    }).unwrap_or(NONE);
                    i += 1;
                }
            }
        },
    }

    async fn run() -> Result<(), Box<dyn Error>> {
        let runner = Runner::init().await?;

        let a = [10, 11, 12, 13, 14, 15, 16, 17];
        let b = [20, 21, 22, 23, 24, 25, 26, 27];
        let c = [30, 31, 32, 33, 34, 35, 36, 37];

        assert_eq!(runner.run([10, 20, 30], 0).await?, [a, b, c, NONE, NONE]);
        assert_eq!(
            runner.run([10, 20, 30], 2).await?,
            [a, NONE, NONE, NONE, NONE]
        );
        assert_eq!(runner.run([10, 20, 30], 3).await?, [NONE; 5]);

        Ok(())
    }

    #[test]
    fn test() {
        pollster::block_on(run().map(|res| res.unwrap()));
    }
}

mod zero_sized {
    use std::error::Error;

    use behavioral_tests_macros::test_runner;
    use futures::FutureExt;
    use risl::gpu;

    #[gpu]
    #[repr(align(16))]
    struct Item;

    test_runner! {
        name: Runner,
        inputs: {
            PRECONSUME_BACK: u32 as Uniform<u32>,
        },
        result: [u32; 5],
        shader: {
            let mut iter = IntoIterator::into_iter([Item, Item, Item]);

            let mut i = 0;

            while i < *PRECONSUME_BACK {
                iter.next_back();
                i += 1;
            }

            unsafe {
                let result = RESULT.as_mut_unchecked();
                let mut i = 0;

                while i < 5 {
                    *result.get_unchecked_mut(i) = iter.next().is_some() as u32;
                    i += 1;
                }
            }
        },
    }

    async fn run() -> Result<(), Box<dyn Error>> {
        let runner = Runner::init().await?;

        assert_eq!(runner.run(0).await?, [1, 1, 1, 0, 0]);
        assert_eq!(runner.run(2).await?, [1, 0, 0, 0, 0]);
        assert_eq!(runner.run(3).await?, [0; 5]);

        Ok(())
    }

    #[test]
    fn test() {
        pollster::block_on(run().map(|res| res.unwrap()));
    }
}

mod zero_capacity {
    use std::error::Error;

    use behavioral_tests_macros::test_runner;
    use futures::FutureExt;

    const NONE: u32 = u32::MAX;

    test_runner! {
        name: Runner,
        inputs: {},
        result: [u32; 2],
        shader: {
            let values: [u32; 0] = [];
            let mut iter = IntoIterator::into_iter(values);

            unsafe {
                *RESULT.as_mut_unchecked() = [
                    iter.next().unwrap_or(NONE),
                    iter.next().unwrap_or(NONE),
                ];
            }
        },
    }

    async fn run() -> Result<(), Box<dyn Error>> {
        let runner = Runner::init().await?;

        assert_eq!(runner.run().await?, [NONE; 2]);

        Ok(())
    }

    #[test]
    fn test() {
        pollster::block_on(run().map(|res| res.unwrap()));
    }
}
