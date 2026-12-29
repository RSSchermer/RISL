use proc_macro::TokenStream;
use quote::quote;
use syn::spanned::Spanned;
use syn::{FnArg, Ident, Item};

pub fn expand_attribute(attr: TokenStream, item: TokenStream, kind: &str) -> TokenStream {
    expand_attribute_impl(attr.into(), item.into(), kind).into()
}

fn expand_attribute_impl(
    attr: proc_macro2::TokenStream,
    item: proc_macro2::TokenStream,
    kind: &str,
) -> proc_macro2::TokenStream {
    if !attr.is_empty() {
        let error = format!("the `{kind}` attribute does not accept any arguments");

        return quote! {
            compile_error!(#error);
        };
    }

    let item = match syn::parse2(item) {
        Ok(item) => item,
        Err(error) => return error.into_compile_error(),
    };

    let kind = Ident::new(kind, proc_macro2::Span::call_site());

    expand_item(item, &kind)
}

fn expand_item(item: Item, kind: &Ident) -> proc_macro2::TokenStream {
    match item {
        Item::Fn(mut fn_decl) => {
            for input in &mut fn_decl.sig.inputs {
                let FnArg::Typed(arg) = input else {
                    continue;
                };

                // Forward any attribute binding attributes to `rislc` tool attributes
                for attr in &mut arg.attrs {
                    let path = attr.path();

                    if path.is_ident("location")
                        || path.is_ident("builtin")
                        || path.is_ident("invariant")
                        || path.is_ident("interpolate")
                        || path.is_ident("blend_src")
                    {
                        let span = attr.span();
                        let meta = &attr.meta;

                        attr.meta = syn::parse_quote_spanned!(span=> cfg_attr(rislc, rislc::#meta));
                    }
                }
            }

            quote! {
                #[allow(unused, unexpected_cfgs)]
                #[cfg_attr(rislc, rislc::#kind)]
                #fn_decl
            }
        }
        _ => {
            let error = format!("the `{kind}` attribute can only be applied to functions");

            quote! {
                compile_error!(#error);
            }
        }
    }
}
