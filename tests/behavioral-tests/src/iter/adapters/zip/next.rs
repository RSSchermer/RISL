#![cfg(feature = "test_iter_adapters_zip_next")]

mod array {
    use std::error::Error;

    use behavioral_tests_macros::test_runner;
    use empa::abi;
    use futures::FutureExt;
    use risl::gpu;

    const NONE: u32 = u32::MAX;

    #[derive(Copy, Clone, abi::Sized, PartialEq, Default, Debug)]
    #[gpu]
    struct Results {
        a_values: [u32; 5],
        b_values: [u32; 5],
    }

    test_runner! {
        name: Runner,
        inputs: {
            A: [u32; 4] as Storage<[u32; 4]>,
            B: [u32; 4] as Storage<[u32; 4]>,
            A_START: u32 as Uniform<u32>,
            B_START: u32 as Uniform<u32>,
        },
        result: Results,
        shader: {
            let mut a = IntoIterator::into_iter(*A.as_ref());
            let mut b = IntoIterator::into_iter(*B.as_ref());

            for _ in 0..*A_START {
                a.next();
            }

            for _ in 0..*B_START {
                b.next();
            }

            let mut iter = a.zip(b);

            unsafe {
                let result = RESULT.as_mut_unchecked();

                for i in 0..5 {
                    let (a, b) = iter.next().unwrap_or((NONE, NONE));

                    *result.a_values.get_unchecked_mut(i) = a;
                    *result.b_values.get_unchecked_mut(i) = b;
                }
            }
        },
    }

    async fn run() -> Result<(), Box<dyn Error>> {
        let runner = Runner::init().await?;
        let a = [1, 2, 3, 4];
        let b = [5, 6, 7, 8];

        assert_eq!(
            runner.run(a, b, 1, 1).await?,
            Results {
                a_values: [2, 3, 4, NONE, NONE],
                b_values: [6, 7, 8, NONE, NONE],
            }
        );
        assert_eq!(
            runner.run(a, b, 2, 1).await?,
            Results {
                a_values: [3, 4, NONE, NONE, NONE],
                b_values: [6, 7, NONE, NONE, NONE],
            }
        );
        assert_eq!(
            runner.run(a, b, 1, 2).await?,
            Results {
                a_values: [2, 3, NONE, NONE, NONE],
                b_values: [7, 8, NONE, NONE, NONE],
            }
        );

        Ok(())
    }

    #[test]
    fn test() {
        pollster::block_on(run().map(|res| res.unwrap()));
    }
}

mod slice {
    use std::error::Error;

    use behavioral_tests_macros::test_runner;
    use empa::abi;
    use futures::FutureExt;
    use risl::gpu;

    const NONE: u32 = u32::MAX;

    #[derive(Copy, Clone, abi::Sized, PartialEq, Default, Debug)]
    #[gpu]
    struct Results {
        a_values: [u32; 5],
        b_values: [u32; 5],
    }

    test_runner! {
        name: Runner,
        inputs: {
            A: [u32] as Storage<[u32]>,
            B: [u32] as Storage<[u32]>,
            A_LEN: u32 as Uniform<u32>,
            B_LEN: u32 as Uniform<u32>,
        },
        result: Results,
        shader: {
            let a = unsafe { A.get_unchecked(..(*A_LEN as usize)) };
            let b = unsafe { B.get_unchecked(..(*B_LEN as usize)) };
            let mut iter = a.iter().zip(b.iter());

            unsafe {
                let result = RESULT.as_mut_unchecked();

                let mut i = 0;

                while i < 5 {
                    let (a, b) = match iter.next() {
                        Some((a, b)) => (*a, *b),
                        None => (NONE, NONE),
                    };

                    *result.a_values.get_unchecked_mut(i) = a;
                    *result.b_values.get_unchecked_mut(i) = b;

                    i += 1;
                }
            }
        },
    }

    async fn run() -> Result<(), Box<dyn Error>> {
        let runner = Runner::init().await?;
        let a: &[u32] = &[1, 2, 3];
        let b: &[u32] = &[4, 5, 6];

        // Equal-length slices yield corresponding items in order, followed by repeated None.
        assert_eq!(
            runner.run(a, b, 3, 3).await?,
            Results {
                a_values: [1, 2, 3, NONE, NONE],
                b_values: [4, 5, 6, NONE, NONE],
            }
        );
        // The left slice limits the number of pairs when it is shorter.
        assert_eq!(
            runner.run(a, b, 2, 3).await?,
            Results {
                a_values: [1, 2, NONE, NONE, NONE],
                b_values: [4, 5, NONE, NONE, NONE],
            }
        );
        // The right slice limits the number of pairs when it is shorter.
        assert_eq!(
            runner.run(a, b, 3, 2).await?,
            Results {
                a_values: [1, 2, NONE, NONE, NONE],
                b_values: [4, 5, NONE, NONE, NONE],
            }
        );
        // An empty left slice produces no pairs.
        assert_eq!(
            runner.run(a, b, 0, 3).await?,
            Results {
                a_values: [NONE, NONE, NONE, NONE, NONE],
                b_values: [NONE, NONE, NONE, NONE, NONE],
            }
        );
        // An empty right slice produces no pairs.
        assert_eq!(
            runner.run(a, b, 3, 0).await?,
            Results {
                a_values: [NONE, NONE, NONE, NONE, NONE],
                b_values: [NONE, NONE, NONE, NONE, NONE],
            }
        );

        Ok(())
    }

    #[test]
    fn test() {
        pollster::block_on(run().map(|res| res.unwrap()));
    }
}

mod cloned {
    use std::error::Error;

    use behavioral_tests_macros::test_runner;
    use empa::abi;
    use futures::FutureExt;
    use risl::gpu;

    const NONE: u32 = u32::MAX;

    #[derive(Copy, Clone, abi::Sized, PartialEq, Default, Debug)]
    #[gpu]
    struct Results {
        a_values: [u32; 5],
        b_values: [u32; 5],
    }

    test_runner! {
        name: Runner,
        inputs: {
            A: [u32] as Storage<[u32]>,
            B: [u32] as Storage<[u32]>,
        },
        result: Results,
        shader: {
            let mut iter = A.iter().cloned().zip(B.iter());

            unsafe {
                let result = RESULT.as_mut_unchecked();

                let mut i = 0;

                while i < 5 {
                    let (a, b) = match iter.next() {
                        Some((a, b)) => (a, *b),
                        None => (NONE, NONE),
                    };

                    *result.a_values.get_unchecked_mut(i) = a;
                    *result.b_values.get_unchecked_mut(i) = b;

                    i += 1;
                }
            }
        },
    }

    async fn run() -> Result<(), Box<dyn Error>> {
        let runner = Runner::init().await?;
        let a: &[u32] = &[1, 2, 3];
        let b: &[u32] = &[4, 5, 6];

        assert_eq!(
            runner.run(a, b).await?,
            Results {
                a_values: [1, 2, 3, NONE, NONE],
                b_values: [4, 5, 6, NONE, NONE],
            }
        );

        Ok(())
    }

    #[test]
    fn test() {
        pollster::block_on(run().map(|res| res.unwrap()));
    }
}

mod copied {
    use std::error::Error;

    use behavioral_tests_macros::test_runner;
    use empa::abi;
    use futures::FutureExt;
    use risl::gpu;

    const NONE: u32 = u32::MAX;

    #[derive(Copy, Clone, abi::Sized, PartialEq, Default, Debug)]
    #[gpu]
    struct Results {
        a_values: [u32; 5],
        b_values: [u32; 5],
    }

    test_runner! {
        name: Runner,
        inputs: {
            A: [u32] as Storage<[u32]>,
            B: [u32] as Storage<[u32]>,
        },
        result: Results,
        shader: {
            let mut iter = A.iter().copied().zip(B.iter());

            unsafe {
                let result = RESULT.as_mut_unchecked();

                let mut i = 0;

                while i < 5 {
                    let (a, b) = match iter.next() {
                        Some((a, b)) => (a, *b),
                        None => (NONE, NONE),
                    };

                    *result.a_values.get_unchecked_mut(i) = a;
                    *result.b_values.get_unchecked_mut(i) = b;

                    i += 1;
                }
            }
        },
    }

    async fn run() -> Result<(), Box<dyn Error>> {
        let runner = Runner::init().await?;
        let a: &[u32] = &[1, 2, 3];
        let b: &[u32] = &[4, 5, 6];

        assert_eq!(
            runner.run(a, b).await?,
            Results {
                a_values: [1, 2, 3, NONE, NONE],
                b_values: [4, 5, 6, NONE, NONE],
            }
        );

        Ok(())
    }

    #[test]
    fn test() {
        pollster::block_on(run().map(|res| res.unwrap()));
    }
}

mod fuse {
    use std::error::Error;

    use behavioral_tests_macros::test_runner;
    use empa::abi;
    use futures::FutureExt;
    use risl::gpu;

    const NONE: u32 = u32::MAX;

    #[derive(Copy, Clone, abi::Sized, PartialEq, Default, Debug)]
    #[gpu]
    struct Results {
        a_values: [u32; 5],
        b_values: [u32; 5],
    }

    test_runner! {
        name: Runner,
        inputs: {
            A: [u32] as Storage<[u32]>,
            B: [u32] as Storage<[u32]>,
        },
        result: Results,
        shader: {
            let mut iter = A.iter().fuse().zip(B.iter());

            unsafe {
                let result = RESULT.as_mut_unchecked();

                let mut i = 0;

                while i < 5 {
                    let (a, b) = match iter.next() {
                        Some((a, b)) => (*a, *b),
                        None => (NONE, NONE),
                    };

                    *result.a_values.get_unchecked_mut(i) = a;
                    *result.b_values.get_unchecked_mut(i) = b;

                    i += 1;
                }
            }
        },
    }

    async fn run() -> Result<(), Box<dyn Error>> {
        let runner = Runner::init().await?;
        let a: &[u32] = &[1, 2, 3];
        let b: &[u32] = &[4, 5, 6];

        assert_eq!(
            runner.run(a, b).await?,
            Results {
                a_values: [1, 2, 3, NONE, NONE],
                b_values: [4, 5, 6, NONE, NONE],
            }
        );

        Ok(())
    }

    #[test]
    fn test() {
        pollster::block_on(run().map(|res| res.unwrap()));
    }
}

mod map {
    use std::error::Error;

    use behavioral_tests_macros::test_runner;
    use empa::abi;
    use futures::FutureExt;
    use risl::gpu;

    const NONE: u32 = u32::MAX;

    #[derive(Copy, Clone, abi::Sized, PartialEq, Default, Debug)]
    #[gpu]
    struct Results {
        a_values: [u32; 5],
        b_values: [u32; 5],
    }

    test_runner! {
        name: Runner,
        inputs: {
            A: [u32] as Storage<[u32]>,
            B: [u32] as Storage<[u32]>,
        },
        result: Results,
        shader: {
            let mut iter = A.iter().map(|value| *value * 2).zip(B.iter());

            unsafe {
                let result = RESULT.as_mut_unchecked();

                let mut i = 0;

                while i < 5 {
                    let (a, b) = match iter.next() {
                        Some((a, b)) => (a, *b),
                        None => (NONE, NONE),
                    };

                    *result.a_values.get_unchecked_mut(i) = a;
                    *result.b_values.get_unchecked_mut(i) = b;

                    i += 1;
                }
            }
        },
    }

    async fn run() -> Result<(), Box<dyn Error>> {
        let runner = Runner::init().await?;
        let a: &[u32] = &[1, 2, 3];
        let b: &[u32] = &[4, 5, 6];

        assert_eq!(
            runner.run(a, b).await?,
            Results {
                a_values: [2, 4, 6, NONE, NONE],
                b_values: [4, 5, 6, NONE, NONE],
            }
        );

        Ok(())
    }

    #[test]
    fn test() {
        pollster::block_on(run().map(|res| res.unwrap()));
    }
}

mod enumerate {
    use std::error::Error;

    use behavioral_tests_macros::test_runner;
    use empa::abi;
    use futures::FutureExt;
    use risl::gpu;

    const NONE: u32 = u32::MAX;

    #[derive(Copy, Clone, abi::Sized, PartialEq, Default, Debug)]
    #[gpu]
    struct Results {
        indices: [u32; 5],
        a_values: [u32; 5],
        b_values: [u32; 5],
    }

    test_runner! {
        name: Runner,
        inputs: {
            A: [u32] as Storage<[u32]>,
            B: [u32] as Storage<[u32]>,
        },
        result: Results,
        shader: {
            let mut iter = A.iter().enumerate().zip(B.iter());

            unsafe {
                let result = RESULT.as_mut_unchecked();

                let mut i = 0;

                while i < 5 {
                    let (index, a, b) = match iter.next() {
                        Some(((index, a), b)) => (index as u32, *a, *b),
                        None => (NONE, NONE, NONE),
                    };

                    *result.indices.get_unchecked_mut(i) = index;
                    *result.a_values.get_unchecked_mut(i) = a;
                    *result.b_values.get_unchecked_mut(i) = b;

                    i += 1;
                }
            }
        },
    }

    async fn run() -> Result<(), Box<dyn Error>> {
        let runner = Runner::init().await?;
        let a: &[u32] = &[1, 2, 3];
        let b: &[u32] = &[4, 5, 6];

        assert_eq!(
            runner.run(a, b).await?,
            Results {
                indices: [0, 1, 2, NONE, NONE],
                a_values: [1, 2, 3, NONE, NONE],
                b_values: [4, 5, 6, NONE, NONE],
            }
        );

        Ok(())
    }

    #[test]
    fn test() {
        pollster::block_on(run().map(|res| res.unwrap()));
    }
}

mod skip {
    use std::error::Error;

    use behavioral_tests_macros::test_runner;
    use empa::abi;
    use futures::FutureExt;
    use risl::gpu;

    const NONE: u32 = u32::MAX;

    #[derive(Copy, Clone, abi::Sized, PartialEq, Default, Debug)]
    #[gpu]
    struct Results {
        a_values: [u32; 5],
        b_values: [u32; 5],
    }

    test_runner! {
        name: Runner,
        inputs: {
            A: [u32] as Storage<[u32]>,
            B: [u32] as Storage<[u32]>,
        },
        result: Results,
        shader: {
            let mut iter = A.iter().skip(1).zip(B.iter());

            unsafe {
                let result = RESULT.as_mut_unchecked();

                let mut i = 0;

                while i < 5 {
                    let (a, b) = match iter.next() {
                        Some((a, b)) => (*a, *b),
                        None => (NONE, NONE),
                    };

                    *result.a_values.get_unchecked_mut(i) = a;
                    *result.b_values.get_unchecked_mut(i) = b;

                    i += 1;
                }
            }
        },
    }

    async fn run() -> Result<(), Box<dyn Error>> {
        let runner = Runner::init().await?;
        let a: &[u32] = &[9, 1, 2, 3];
        let b: &[u32] = &[4, 5, 6];

        assert_eq!(
            runner.run(a, b).await?,
            Results {
                a_values: [1, 2, 3, NONE, NONE],
                b_values: [4, 5, 6, NONE, NONE],
            }
        );

        Ok(())
    }

    #[test]
    fn test() {
        pollster::block_on(run().map(|res| res.unwrap()));
    }
}

mod nested_zip {
    use std::error::Error;

    use behavioral_tests_macros::test_runner;
    use empa::abi;
    use futures::FutureExt;
    use risl::gpu;

    const NONE: u32 = u32::MAX;

    #[derive(Copy, Clone, abi::Sized, PartialEq, Default, Debug)]
    #[gpu]
    struct Results {
        a_values: [u32; 5],
        b_values: [u32; 5],
        c_values: [u32; 5],
    }

    test_runner! {
        name: Runner,
        inputs: {
            A: [u32] as Storage<[u32]>,
            B: [u32] as Storage<[u32]>,
            C: [u32] as Storage<[u32]>,
        },
        result: Results,
        shader: {
            let mut iter = A.iter().zip(B.iter()).zip(C.iter());

            unsafe {
                let result = RESULT.as_mut_unchecked();

                let mut i = 0;

                while i < 5 {
                    let (a, b, c) = match iter.next() {
                        Some(((a, b), c)) => (*a, *b, *c),
                        None => (NONE, NONE, NONE),
                    };

                    *result.a_values.get_unchecked_mut(i) = a;
                    *result.b_values.get_unchecked_mut(i) = b;
                    *result.c_values.get_unchecked_mut(i) = c;

                    i += 1;
                }
            }
        },
    }

    async fn run() -> Result<(), Box<dyn Error>> {
        let runner = Runner::init().await?;
        let a: &[u32] = &[1, 2, 3];
        let b: &[u32] = &[4, 5, 6];
        let c: &[u32] = &[7, 8, 9];

        assert_eq!(
            runner.run(a, b, c).await?,
            Results {
                a_values: [1, 2, 3, NONE, NONE],
                b_values: [4, 5, 6, NONE, NONE],
                c_values: [7, 8, 9, NONE, NONE],
            }
        );

        Ok(())
    }

    #[test]
    fn test() {
        pollster::block_on(run().map(|res| res.unwrap()));
    }
}
