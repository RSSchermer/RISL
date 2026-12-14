use empa::abi;
use risl::gpu;

#[derive(Copy, Clone, abi::Sized, PartialEq, Default, Debug)]
#[gpu]
struct Results {
    drop_counts: [u32; 4],
    retained_after_iter_drop: u32,
}

mod direct {
    use std::error::Error;

    use behavioral_tests_macros::test_runner;
    use futures::FutureExt;

    use super::super::ItemDirect;
    use super::Results;

    test_runner! {
        name: Runner,
        inputs: {
            VALUES: [u32; 4] as Storage<[u32; 4]>,
        },
        result: Results,
        shader: {
            let [a_seed, b_seed, c_seed, d_seed] = *VALUES.as_ref();
            let (mut a, mut b, mut c, mut d) = (a_seed, b_seed, c_seed, d_seed);
            let mut result = Results::default();
            let iter = IntoIterator::into_iter([
                ItemDirect::new(&mut a), 
                ItemDirect::new(&mut b),
                ItemDirect::new(&mut c), 
                ItemDirect::new(&mut d),
            ]);

            if let Some(retained) = iter.last() {
                // The call to last should have dropped the iterator, but should not yet have
                // invoked the Drop callback for the retained last item.
                result.retained_after_iter_drop = *retained.drops;
                drop(retained);
            }

            result.drop_counts = [a - a_seed, b - b_seed, c - c_seed, d - d_seed];

            unsafe {
                *RESULT.as_mut_unchecked() = result;
            }
        },
    }

    async fn run() -> Result<(), Box<dyn Error>> {
        let runner = Runner::init().await?;

        assert_eq!(
            runner.run([10, 20, 30, 40]).await?,
            Results {
                drop_counts: [1; 4],
                retained_after_iter_drop: 40,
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
    use futures::FutureExt;

    use super::super::ItemIndirect;
    use super::Results;

    test_runner! {
        name: Runner,
        inputs: {
            VALUES: [u32; 4] as Storage<[u32; 4]>,
        },
        result: Results,
        shader: {
            let [a_seed, b_seed, c_seed, d_seed] = *VALUES.as_ref();
            let (mut a, mut b, mut c, mut d) = (a_seed, b_seed, c_seed, d_seed);
            let mut result = Results::default();
            let iter = IntoIterator::into_iter([
                ItemIndirect::new(&mut a), 
                ItemIndirect::new(&mut b),
                ItemIndirect::new(&mut c), 
                ItemIndirect::new(&mut d),
            ]);

            if let Some(retained) = iter.last() {
                // The call to last should have dropped the iterator, but should not yet have
                // invoked the Drop callback for the retained last item.
                result.retained_after_iter_drop = *retained.drops;
                drop(retained);
            }

            result.drop_counts = [a - a_seed, b - b_seed, c - c_seed, d - d_seed];

            unsafe {
                *RESULT.as_mut_unchecked() = result;
            }
        },
    }

    async fn run() -> Result<(), Box<dyn Error>> {
        let runner = Runner::init().await?;

        assert_eq!(
            runner.run([10, 20, 30, 40]).await?,
            Results {
                drop_counts: [1; 4],
                retained_after_iter_drop: 40,
            }
        );

        Ok(())
    }

    #[test]
    fn test() {
        pollster::block_on(run().map(|res| res.unwrap()));
    }
}
