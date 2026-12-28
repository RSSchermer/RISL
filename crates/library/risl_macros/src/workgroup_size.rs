use proc_macro::TokenStream;
use proc_macro2::Span;
use quote::quote;
use syn::parse::Parser;
use syn::{Item, LitInt, Token, meta};

pub fn expand_attribute(attr: TokenStream, item: TokenStream) -> TokenStream {
    expand_attribute_impl(attr.into(), item.into()).into()
}

pub(crate) fn expand_attribute_impl(
    attr: proc_macro2::TokenStream,
    item: proc_macro2::TokenStream,
) -> proc_macro2::TokenStream {
    let mut x = LitInt::new("1", Span::call_site());
    let mut y = LitInt::new("1", Span::call_site());
    let mut z = LitInt::new("1", Span::call_site());

    let attr_parser = meta::parser(|meta| {
        let dimension = if meta.path.is_ident("x") {
            &mut x
        } else if meta.path.is_ident("y") {
            &mut y
        } else if meta.path.is_ident("z") {
            &mut z
        } else {
            return Err(meta.error("unsupported property; expected `x`, `y`, or `z`"));
        };

        let value = meta.value()?;

        if value.peek(Token![-]) {
            return Err(value.error("expected an unsigned integer literal"));
        }

        *dimension = value.parse()?;

        Ok(())
    });

    if let Err(error) = attr_parser.parse2(attr) {
        return error.into_compile_error();
    }

    let item = match syn::parse2(item) {
        Ok(item) => item,
        Err(error) => return error.into_compile_error(),
    };

    match item {
        Item::Fn(_) => quote! {
            #[allow(unexpected_cfgs)]
            #[cfg_attr(rislc, rislc::workgroup_size(#x, #y, #z))]
            #item
        },
        _ => quote! {
            compile_error!("the `workgroup_size` attribute can only be applied to functions");
        },
    }
}
