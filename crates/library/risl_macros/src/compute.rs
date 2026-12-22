use proc_macro::TokenStream;
use proc_macro2::Span;
use quote::quote;
use syn::{FnArg, Item, LitInt, meta, parse_macro_input};

pub fn expand_attribute(attr: TokenStream, item: TokenStream) -> TokenStream {
    let mut x = LitInt::new("1", Span::call_site());
    let mut y = LitInt::new("1", Span::call_site());
    let mut z = LitInt::new("1", Span::call_site());

    let attr_parser = meta::parser(|meta| {
        if meta.path.is_ident("x") {
            x = meta.value()?.parse()?;
            Ok(())
        } else if meta.path.is_ident("y") {
            y = meta.value()?.parse()?;
            Ok(())
        } else if meta.path.is_ident("z") {
            z = meta.value()?.parse()?;
            Ok(())
        } else {
            Err(meta.error("unsupported property; expected `x`, `y`, or `z`"))
        }
    });

    parse_macro_input!(attr with attr_parser);

    let item = parse_macro_input!(item as Item);

    expand_item(item, x, y, z).into()
}

fn expand_item(item: Item, x: LitInt, y: LitInt, z: LitInt) -> proc_macro2::TokenStream {
    match item {
        Item::Fn(mut fn_decl) => {
            for input in &mut fn_decl.sig.inputs {
                let FnArg::Typed(arg) = input else {
                    continue;
                };

                for attr in &mut arg.attrs {
                    let path = attr.path();

                    if path.is_ident("location")
                        || path.is_ident("builtin")
                        || path.is_ident("invariant")
                        || path.is_ident("interpolate")
                        || path.is_ident("blend_src")
                    {
                        let meta = &attr.meta;

                        attr.meta = syn::parse_quote!(cfg_attr(rislc, rislc::#meta));
                    }
                }
            }

            quote! {
                #[allow(unused, unexpected_cfgs)]
                #[cfg_attr(rislc, rislc::compute(#x, #y, #z))]
                #fn_decl
            }
        }
        _ => quote! {
            compile_error!("the `compute` attribute can only be applied to functions");
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn expand(item: proc_macro2::TokenStream) -> proc_macro2::TokenStream {
        expand_item(
            syn::parse2(item).unwrap(),
            syn::parse_quote!(2),
            syn::parse_quote!(3),
            syn::parse_quote!(4),
        )
    }

    #[test]
    fn rewrites_supported_parameter_attributes() {
        for meta in [
            quote!(location(0)),
            quote!(builtin(global_invocation_id)),
            quote!(invariant),
            quote!(interpolate(flat)),
            quote!(blend_src(1)),
        ] {
            let actual = expand(quote! {
                fn main(#[#meta] value: u32) {}
            });
            let expected = quote! {
                #[allow(unused, unexpected_cfgs)]
                #[cfg_attr(rislc, rislc::compute(2, 3, 4))]
                fn main(#[cfg_attr(rislc, rislc::#meta)] value: u32) {}
            };

            assert_eq!(actual.to_string(), expected.to_string());
        }
    }

    #[test]
    fn rewrites_all_parameters_and_preserves_unrelated_attributes() {
        let actual = expand(quote! {
            #[doc = "entry point"]
            pub fn main(
                #[allow(unused_variables)]
                #[builtin(global_invocation_id)] id: [u32; 3],
                #[builtin(local_invocation_index)]
                #[cfg_attr(rislc, rislc::invariant)] index: u32,
                #[rislc::builtin(num_workgroups)]
                #[other::builtin(num_workgroups)] groups: [u32; 3],
            ) {
                let _ = (id, index, groups);
            }
        });
        let expected = quote! {
            #[allow(unused, unexpected_cfgs)]
            #[cfg_attr(rislc, rislc::compute(2, 3, 4))]
            #[doc = "entry point"]
            pub fn main(
                #[allow(unused_variables)]
                #[cfg_attr(rislc, rislc::builtin(global_invocation_id))] id: [u32; 3],
                #[cfg_attr(rislc, rislc::builtin(local_invocation_index))]
                #[cfg_attr(rislc, rislc::invariant)] index: u32,
                #[rislc::builtin(num_workgroups)]
                #[other::builtin(num_workgroups)] groups: [u32; 3],
            ) {
                let _ = (id, index, groups);
            }
        };

        assert_eq!(actual.to_string(), expected.to_string());
    }

    #[test]
    fn preserves_unannotated_functions_and_workgroup_dimensions() {
        let actual = expand(quote! {
            pub fn main(value: u32) -> u32 { value + 1 }
        });
        let expected = quote! {
            #[allow(unused, unexpected_cfgs)]
            #[cfg_attr(rislc, rislc::compute(2, 3, 4))]
            pub fn main(value: u32) -> u32 { value + 1 }
        };

        assert_eq!(actual.to_string(), expected.to_string());
    }

    #[test]
    fn rejects_non_function_items() {
        let actual = expand(quote!(
            struct NotAFunction;
        ));
        let expected = quote! {
            compile_error!("the `compute` attribute can only be applied to functions");
        };

        assert_eq!(actual.to_string(), expected.to_string());
    }

    #[test]
    fn rewritten_parameters_compile_without_rislc() {
        use std::io::Write;
        use std::process::{Command, Stdio};

        let expanded = expand(quote! {
            pub fn main(
                #[builtin(global_invocation_id)] id: [u32; 3],
                #[location(0)] #[invariant] value: u32,
                #[interpolate(flat)] #[blend_src(1)] other: u32,
            ) {
                let _ = (id, value, other);
            }
        });
        let mut rustc = Command::new("rustc")
            .args([
                "--crate-type=lib",
                "--edition=2024",
                "--emit=metadata",
                "-o",
                "-",
                "-",
            ])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        rustc
            .stdin
            .take()
            .unwrap()
            .write_all(expanded.to_string().as_bytes())
            .unwrap();
        let output = rustc.wait_with_output().unwrap();

        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
    }
}
