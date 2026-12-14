use empa::abi;
use risl::gpu;

#[derive(Copy, Clone, abi::Sized, PartialEq, Default, Debug)]
#[gpu]
struct Results {
    drop_counts: [u32; 4],
    retained_before_iter_drop: u32,
    retained_after_iter_drop: u32,
    skip_remainder: u32,
    remaining_len: u32,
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
            N: u32 as Uniform<u32>,
        },
        result: Results,
        shader: {
            let [a_seed, b_seed, c_seed, d_seed] = *VALUES.as_ref();
            let (mut a, mut b, mut c, mut d) = (a_seed, b_seed, c_seed, d_seed);
            let mut result = Results::default();
            let mut iter = IntoIterator::into_iter([
                ItemDirect::new(&mut a), 
                ItemDirect::new(&mut b),
                ItemDirect::new(&mut c), 
                ItemDirect::new(&mut d),
            ]);

            if let Some(retained) = iter.next_back() {
                // We've taken ownership of the last item. Now skip `N` items from the back by
                // calling advance_back_by, which should invoke their Drop callbacks, but not the
                // Drop callback for the retained last item. We then drop the iterator, which
                // should invoke the Drop callback for any remaining items, but not the Drop
                // callback for the retained last item.

                result.skip_remainder = match iter.advance_back_by(*N as usize) {
                    Ok(()) => 0,
                    Err(remaining) => remaining.get() as u32,
                };

                result.remaining_len = iter.len() as u32;

                // Verify that Drop was not yet invoked for the retained last item.
                result.retained_before_iter_drop = *retained.drops;

                drop(iter);

                // Verify that Drop still is not yet invoked for the retained last item.
                result.retained_after_iter_drop = *retained.drops;

                drop(retained);
            } else {
                drop(iter);
            }

            // Verify that Drop is now invoked exactly once for all items.
            result.drop_counts = [a - a_seed, b - b_seed, c - c_seed, d - d_seed];

            unsafe {
                *RESULT.as_mut_unchecked() = result;
            }
        },
    }

    async fn run() -> Result<(), Box<dyn Error>> {
        let runner = Runner::init().await?;
        let values = [10, 20, 30, 40];

        assert_eq!(
            runner.run(values, 1).await?,
            Results {
                drop_counts: [1; 4],
                retained_before_iter_drop: 40,
                retained_after_iter_drop: 40,
                skip_remainder: 0,
                remaining_len: 2,
            }
        );
        assert_eq!(
            runner.run(values, 5).await?,
            Results {
                drop_counts: [1; 4],
                retained_before_iter_drop: 40,
                retained_after_iter_drop: 40,
                skip_remainder: 2,
                remaining_len: 0,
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
            N: u32 as Uniform<u32>,
        },
        result: Results,
        shader: {
            let [a_seed, b_seed, c_seed, d_seed] = *VALUES.as_ref();
            let (mut a, mut b, mut c, mut d) = (a_seed, b_seed, c_seed, d_seed);
            let mut result = Results::default();
            let mut iter = IntoIterator::into_iter([
                ItemIndirect::new(&mut a), ItemIndirect::new(&mut b),
                ItemIndirect::new(&mut c), ItemIndirect::new(&mut d),
            ]);

            if let Some(retained) = iter.next_back() {
                // We've taken ownership of the last item. Now skip `N` items from the back by
                // calling advance_back_by, which should invoke their Drop callbacks, but not the
                // Drop callback for the retained last item. We then drop the iterator, which
                // should invoke the Drop callback for any remaining items, but not the Drop
                // callback for the retained last item.

                result.skip_remainder = match iter.advance_back_by(*N as usize) {
                    Ok(()) => 0,
                    Err(remaining) => remaining.get() as u32,
                };

                result.remaining_len = iter.len() as u32;

                // Verify that Drop was not yet invoked for the retained last item.
                result.retained_before_iter_drop = *retained.drops;

                drop(iter);

                // Verify that Drop still is not yet invoked for the retained last item.
                result.retained_after_iter_drop = *retained.drops;

                drop(retained);
            } else {
                drop(iter);
            }

            // Verify that Drop is now invoked exactly once for all items.
            result.drop_counts = [a - a_seed, b - b_seed, c - c_seed, d - d_seed];

            unsafe {
                *RESULT.as_mut_unchecked() = result;
            }
        },
    }

    async fn run() -> Result<(), Box<dyn Error>> {
        let runner = Runner::init().await?;
        let values = [10, 20, 30, 40];

        assert_eq!(
            runner.run(values, 1).await?,
            Results {
                drop_counts: [1; 4],
                retained_before_iter_drop: 40,
                retained_after_iter_drop: 40,
                skip_remainder: 0,
                remaining_len: 2,
            }
        );
        assert_eq!(
            runner.run(values, 5).await?,
            Results {
                drop_counts: [1; 4],
                retained_before_iter_drop: 40,
                retained_after_iter_drop: 40,
                skip_remainder: 2,
                remaining_len: 0,
            }
        );

        Ok(())
    }

    #[test]
    fn test() {
        pollster::block_on(run().map(|res| res.unwrap()));
    }
}
