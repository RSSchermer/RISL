use risl_macros::gpu;

#[gpu]
#[cfg_attr(
    rislc,
    rislc::core_shim("core::result::Result::<T, E>::unwrap_unchecked")
)]
pub unsafe fn result_unwrap_unchecked<T, E>(this: Result<T, E>) -> T {
    // SAFETY: the caller guarantees Ok
    unsafe { this.ok().unwrap_unchecked() }
}

#[gpu]
#[cfg_attr(
    rislc,
    rislc::core_shim("core::result::Result::<T, E>::unwrap_err_unchecked")
)]
pub unsafe fn result_unwrap_err_unchecked<T, E>(this: Result<T, E>) -> E {
    // SAFETY: the caller guarantees Err
    unsafe { this.err().unwrap_unchecked() }
}
