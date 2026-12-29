use proc_macro::TokenStream;
use quote::quote;
use syn::Item;

pub fn expand_attribute(attr: TokenStream, item: TokenStream) -> TokenStream {
    expand_attribute_impl(attr.into(), item.into()).into()
}

fn expand_attribute_impl(
    attr: proc_macro2::TokenStream,
    item: proc_macro2::TokenStream,
) -> proc_macro2::TokenStream {
    if !attr.is_empty() {
        return quote! {
            compile_error!("the `shader_module` attribute does not accept any arguments");
        };
    }

    let item = match syn::parse2::<Item>(item) {
        Ok(item) => item,
        Err(error) => return error.into_compile_error(),
    };

    match item {
        Item::Mod(module) => {
            let mut empty_module = module.clone();

            empty_module.attrs.retain(|attr| {
                let path = attr.path();

                path.is_ident("doc") || path.is_ident("cfg") || path.is_ident("cfg_attr")
            });
            empty_module.content = Some((Default::default(), Vec::new()));
            empty_module.semi = None;

            quote! {
                #[cfg(rislc)]
                #[rislc::shader_module]
                #module

                #[cfg(not(rislc))]
                #empty_module
            }
        }
        _ => quote! {
            compile_error!("the `shader_module` attribute can only be applied to `mod` items");
        },
    }
}
