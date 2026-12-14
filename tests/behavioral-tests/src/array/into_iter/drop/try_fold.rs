use empa::abi;
use risl::gpu;

const NONE: u32 = u32::MAX;

#[derive(Copy, Clone, abi::Sized, PartialEq, Default, Debug)]
#[gpu]
struct Results {
    drop_counts: [u32; 4],
    remaining_len: u32,
    fold_is_ok: u32,
    fold_value: u32,
    resumed: u32,
}

mod direct {
    use std::error::Error;

    use behavioral_tests_macros::test_runner;
    use futures::FutureExt;

    use super::super::ItemDirect;
    use super::{NONE, Results};

    test_runner! {
        name: Runner,
        inputs: {
            VALUES: [u32; 4] as Storage<[u32; 4]>,
            BREAK_AT: u32 as Uniform<u32>,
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

            let folded: Result<u32, u32> = iter.try_fold(0, |acc, value| {
                let sum = acc + *value.drops;

                if *value.drops == *BREAK_AT {
                    Err(sum)
                } else {
                    Ok(sum)
                }
            });

            match folded {
                Ok(value) => {
                    result.fold_is_ok = 1;
                    result.fold_value = value;
                }
                Err(value) => result.fold_value = value,
            }

            result.resumed = match iter.next() {
                Some(value) => *value.drops,
                None => NONE,
            };
            
            result.remaining_len = iter.len() as u32;
            
            drop(iter);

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
            runner.run(values, 20).await?,
            Results {
                drop_counts: [1; 4],
                remaining_len: 1,
                fold_is_ok: 0,
                fold_value: 30,
                resumed: 30,
            }
        );
        assert_eq!(
            runner.run(values, NONE).await?,
            Results {
                drop_counts: [1; 4],
                remaining_len: 0,
                fold_is_ok: 1,
                fold_value: 100,
                resumed: NONE,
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
    use super::{NONE, Results};

    test_runner! {
        name: Runner,
        inputs: {
            VALUES: [u32; 4] as Storage<[u32; 4]>,
            BREAK_AT: u32 as Uniform<u32>,
        },
        result: Results,
        shader: {
            let [a_seed, b_seed, c_seed, d_seed] = *VALUES.as_ref();
            let (mut a, mut b, mut c, mut d) = (a_seed, b_seed, c_seed, d_seed);
            let mut result = Results::default();
            let mut iter = IntoIterator::into_iter([
                ItemIndirect::new(&mut a), 
                ItemIndirect::new(&mut b),
                ItemIndirect::new(&mut c), 
                ItemIndirect::new(&mut d),
            ]);

            let folded: Result<u32, u32> = iter.try_fold(0, |acc, value| {
                let sum = acc + *value.drops;

                if *value.drops == *BREAK_AT {
                    Err(sum)
                } else {
                    Ok(sum)
                }
            });

            match folded {
                Ok(value) => {
                    result.fold_is_ok = 1;
                    result.fold_value = value;
                }
                Err(value) => result.fold_value = value,
            }

            result.resumed = match iter.next() {
                Some(value) => *value.drops,
                None => NONE,
            };
            
            result.remaining_len = iter.len() as u32;
            
            drop(iter);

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
            runner.run(values, 20).await?,
            Results {
                drop_counts: [1; 4],
                remaining_len: 1,
                fold_is_ok: 0,
                fold_value: 30,
                resumed: 30,
            }
        );
        assert_eq!(
            runner.run(values, NONE).await?,
            Results {
                drop_counts: [1; 4],
                remaining_len: 0,
                fold_is_ok: 1,
                fold_value: 100,
                resumed: NONE,
            }
        );

        Ok(())
    }

    #[test]
    fn test() {
        pollster::block_on(run().map(|res| res.unwrap()));
    }
}
