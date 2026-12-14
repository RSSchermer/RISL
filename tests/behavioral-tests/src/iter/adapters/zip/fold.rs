#![cfg(feature = "test_iter_adapters_zip_fold")]

mod array {
    use std::error::Error;

    use behavioral_tests_macros::test_runner;
    use futures::FutureExt;

    test_runner! {
        name: Runner,
        inputs: {
            A: [u32; 4] as Storage<[u32; 4]>,
            B: [u32; 4] as Storage<[u32; 4]>,
            A_START: u32 as Uniform<u32>,
            B_START: u32 as Uniform<u32>,
            PRECONSUME: u32 as Uniform<u32>,
        },
        result: u32,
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

            for _ in 0..*PRECONSUME {
                iter.next();
            }

            let value = iter.fold(8, |acc, (a, b)| acc * 100 + a * 10 + b);

            unsafe {
                *RESULT.as_mut_unchecked() = value;
            }
        },
    }

    async fn run() -> Result<(), Box<dyn Error>> {
        let runner = Runner::init().await?;
        let a = [1, 2, 3, 4];
        let b = [5, 6, 7, 8];

        assert_eq!(runner.run(a, b, 1, 1, 0).await?, 8263748);
        assert_eq!(runner.run(a, b, 1, 1, 1).await?, 83748);
        assert_eq!(runner.run(a, b, 2, 1, 1).await?, 847);
        assert_eq!(runner.run(a, b, 1, 2, 1).await?, 838);
        assert_eq!(runner.run(a, b, 1, 1, 3).await?, 8);

        Ok(())
    }

    #[test]
    fn test() {
        pollster::block_on(run().map(|res| res.unwrap()));
    }
}

mod immutable {
    use std::error::Error;

    use behavioral_tests_macros::test_runner;
    use futures::FutureExt;

    test_runner! {
        name: Runner,
        inputs: {
            A: [u32] as Storage<[u32]>,
            B: [u32] as Storage<[u32]>,
            PRECONSUME: u32 as Uniform<u32>,
        },
        result: u32,
        shader: {
            let mut iter = A.iter().zip(B.iter());

            let mut i = 0;

            while i < *PRECONSUME {
                iter.next();
                i += 1;
            }

            let value = iter.fold(8, |acc, (a, b)| acc * 100 + *a * 10 + *b);

            unsafe {
                *RESULT.as_mut_unchecked() = value;
            }
        },
    }

    async fn run() -> Result<(), Box<dyn Error>> {
        let runner = Runner::init().await?;
        let a: &[u32] = &[1, 2, 3];
        let b: &[u32] = &[4, 5, 6];
        let a_short = &a[..2];
        let b_short = &b[..2];

        // Equal-length sources fold every pair in forward order.
        assert_eq!(runner.run(a, b, 0).await?, 8142536);
        // A shorter left iterator limits the fold.
        assert_eq!(runner.run(a_short, b, 0).await?, 81425);
        // A shorter right siterator limits the fold.
        assert_eq!(runner.run(a, b_short, 0).await?, 81425);
        // Pre-consuming an item starts the fold one item later for both iterators.
        assert_eq!(runner.run(a, b, 1).await?, 82536);
        // Folding an exhausted iterator preserves the initial accumulator, without invoking the
        // fold closure.
        assert_eq!(runner.run(a, b, 3).await?, 8);

        Ok(())
    }

    #[test]
    fn test() {
        pollster::block_on(run().map(|res| res.unwrap()));
    }
}

mod mutable {
    use std::error::Error;

    use behavioral_tests_macros::test_runner;
    use empa::abi;
    use futures::FutureExt;
    use risl::gpu;

    #[derive(Copy, Clone, abi::Sized, PartialEq, Default, Debug)]
    #[gpu]
    struct Results {
        value: u32,
        values: [u32; 3],
    }

    test_runner! {
        name: Runner,
        inputs: {
            A: [u32] as Storage<[u32]>,
            B: [u32] as Storage<[u32]>,
        },
        result: Results,
        shader: {
            let mut values = unsafe {
                [*A.get_unchecked(0), *A.get_unchecked(1), *A.get_unchecked(2)]
            };
            let iter = values.iter_mut().zip(B.iter());
            let value = iter.fold(8, |acc, (a, b)| {
                *a += *b;
                acc * 100 + *a
            });

            unsafe {
                *RESULT.as_mut_unchecked() = Results { value, values };
            }
        },
    }

    async fn run() -> Result<(), Box<dyn Error>> {
        let runner = Runner::init().await?;
        let a: &[u32] = &[1, 2, 3];
        let b: &[u32] = &[4, 5, 6];

        // Fold receives mutable references and persists each mutation in the source array.
        assert_eq!(
            runner.run(a, b).await?,
            Results {
                value: 8050709,
                values: [5, 7, 9],
            }
        );

        Ok(())
    }

    #[test]
    fn test() {
        pollster::block_on(run().map(|res| res.unwrap()));
    }
}
